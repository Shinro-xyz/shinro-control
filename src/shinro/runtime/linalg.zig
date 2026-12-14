// runtime/linalg.zig — fixed-size, comptime-shaped linear algebra for lowered graphs.
//
// All sizes are comptime constants derived from the graph's node shapes, so every
// array is a fixed-size stack value: no allocator, no heap traffic. This is the
// "fixed at compile time" guarantee the lowered .so is built on.
//
// The math mirrors numpy as the reference: matmul follows numpy's 1D conventions
// (2D@2D, 2D@1D as matvec, 1D@2D as vecmat); inv is Gauss-Jordan with partial
// pivoting. For the small, well-conditioned matrices in the control graphs (2x2-4x4
// innovation covariances) it agrees with numpy.linalg.inv to well inside the
// oracle's atol=1e-12, so LAPACK is unnecessary here.
//
// Inputs are slices; the VM hands out fixed-length slices of its buffer.
// Operand slices are `[]align(1) const f64`, not `[]const f64`: a node's value
// can be a baked constant living in the embedded sidecar (`@embedFile`), whose
// bytes carry no alignment guarantee, so the read path is honest unaligned
// loads rather than an `@alignCast` promise the linker does not keep. A slice
// with a stronger alignment coerces down, so workspaces and stack locals pass
// unchanged, and on x86-64/ARM64 the emitted elementwise loads are identical.
// 
//
// Two calling conventions, chosen by the size of the value being returned.
//
// The by-value form returns a fixed-size array. It is the default, and it is
// alias-safe by construction: a value that did not exist before cannot overlap
// an input. Zig lowers it with the C `sret` convention, so the *caller* reserves
// the result on the stack — free enough for the small, short-lived intermediates
// the composite kernels produce (`lstm_cell`'s `O(H)` gate vectors, or
// `matrix_power`'s intermediate, which has to be a separate value anyway because
// it passes its own result back in as an operand).
//
// The `*Into` form (`matmulInto`, `matvecInto`, `vecmatInto`, `gemmInto`) writes
// into a caller-owned slice and returns nothing. Use it when the destination
// already exists and is activation-sized — i.e. the VM arms, where `out` *is* the
// node's live-interval slot in the container-scope workspace. Returning by value
// there reserves a second copy on the stack and adds a pass over it; at roughly
// 1.2M doubles that is a whole activation, and it is what overflowed an 8 MiB
// stack on aarch64. The caller takes on the no-alias obligation, and for VM nodes
// it is discharged globally rather than per op: the live-interval allocator
// shares bytes only between disjoint intervals, and a node's inputs are live at
// the node, so its output slot can never overlap them.
//
// This mirrors the convention of the libraries whose semantics these kernels
// mirror: `np.matmul(a, b, out=None)` and `torch.matmul(a, b, *, out=None)` keep
// the value form as the default and make the destination opt-in.
//
// `attention` takes its destination as a `*[n]f64` for the same reason as the
// `*Into` family (an encoder block's output is 2 MB at 512 tokens x 8 heads x 64
// dims). Kernels that instead need memory the graph must size globally (conv's
// im2col window matrix) or a windowed geometry vocabulary (pool) live in their
// own modules; see runtime/conv.zig and runtime/pool.zig for that boundary.

const std= @import("std");


/// The target's suggested f64 vector width, in lanes: 2 on NEON (the Pi),
/// 4 on AVX, and 1 (scalar) on a target with no vector suggestion. Computed
/// once at comptime from the target; every use is the same value.
const SIMD_VL = std.simd.suggestVectorLength(f64) orelse 1;

/// Contraction length below which the vector dot product is not worth its
/// horizontal reduce. The floor of 8, independent of the target's vector
/// width, keeps every small/classical-sized contraction on the exact scalar
/// order on *every* target — so a result never depends on the build target's
/// SIMD width — while every policy-sized contraction still takes the vector
/// path.
const SIMD_MIN_K = @max(2 * SIMD_VL, 8);

// ─── weight storage encodings (quantization) ─────────────────────────────
//
// How a *weight* operand's bytes are encoded is a build-time decision, so it is
// carried in the **type**, not in a runtime tag: `Quant(spec)` returns a type
// whose `W` (storage element), `A` (accumulator), `decode` and `finish` the
// kernels read at comptime. Each encoding present in a graph therefore costs
// exactly one kernel instantiation and the rest is dead-code-eliminated.
//
// This absorbs the older `comptime TB: type` seam (f64 vs f32 weights) rather
// than adding a second mechanism beside it: passing a bare float type is still
// accepted and normalises to the matching codec ([`codecOf`]), so every
// historical call site keeps working unchanged.

/// Storage element of a weight operand.
pub const Elem = enum { f64, f32, f16, bf16, i8, u8 };

/// Accumulator (compute) type. The *boundary* is always f64 (host ports are
/// double); the accumulator is the width the contraction sums in, and the result
/// is cast once on the way out. It must be at least as wide as the activation
/// domain — see the guards in [`Quant`].
pub const AccT = enum { f64, f32 };

/// One weight encoding. Every field is comptime; the *scale rides in the type*
/// so no kernel signature needs an extra scale argument. A distinct scale value
/// therefore instantiates a distinct kernel: correct, and cheap here because a
/// graph's weights are few and its shapes already differ. The per-channel rung
/// moves the scale to a runtime slice and removes that duplication.
pub const QSpec = struct {
    elem: Elem = .f64,
    acc: AccT = .f64,
    /// Activation (contraction input) encoding. `.f64` is the ordinary path —
    /// the activation stays f64 and only the *weight* is narrow, which buys
    /// bytes and nothing else. `.i8` runs the whole contraction interior in
    /// integers: the activation row is quantized to i8 against a runtime
    /// per-row scale, the two integer operands multiply into an `i32`
    /// accumulator (exact — `127²·k` only overflows past `k ≈ 133 000`), and
    /// [`Quant.finishInt`] requantizes once into the f64 boundary. This is the
    /// only encoding that buys *compute*; see `docs/runtime-quant-codec.md`.
    act: Elem = .f64,
    /// `true` when the encoding needs `dequant = q * scale` (int8 always).
    scaled: bool = false,
    /// The per-tensor scale, applied once to each contraction result.
    scale: f64 = 1.0,
    /// Block length along the contraction axis. `0` = the whole contraction.
    /// Reserved for the block rung; block decoding is not implemented yet.
    blk: usize = 0,
    /// Affine (asymmetric) encoding: `w = scale * (q - zero)` instead of
    /// `scale * q`. Applies to integer storage only. Costs one activation sum
    /// per contraction — see [`Quant.finish`].
    affine: bool = false,
    /// The zero point, in *quantized* units: the `q` that represents 0.0.
    /// Must be integral and in the element's range. Ignored unless `affine`.
    zero: f64 = 0.0,
};

/// `Quant(spec)` — the weight-encoding type the kernels are generic over.
///
/// Declines impossible combinations at comptime instead of approximating them:
/// a scale that would be silently ignored, an unscaled integer weight, a
/// non-integral or out-of-range zero point, a block length that is not a power
/// of two, or an accumulator narrower than the storage it decodes.
pub fn Quant(comptime q: QSpec) type {
    comptime {
        if (q.blk != 0)
            @compileError("quant: block encodings are not implemented — leave .blk = 0");
        if (q.scaled and q.scale == 0.0)
            @compileError("quant: a scaled codec needs a non-zero scale");
        if (!q.scaled and q.scale != 1.0)
            @compileError("quant: .scale is ignored unless .scaled = true");
        if (q.elem == .f64 and q.scaled)
            @compileError("quant: f64 storage needs no scale");
        if (isInt(q.elem) and !q.scaled)
            @compileError("quant: an integer weight needs a scale (.scaled = true)");
        if (q.affine and !isInt(q.elem))
            @compileError("quant: affine (zero-point) applies to integer storage only — " ++
                "a float encoding has no zero point");
        if (!q.affine and q.zero != 0.0)
            @compileError("quant: .zero is ignored unless .affine = true");
        if (q.affine) {
            if (@floor(q.zero) != q.zero)
                @compileError("quant: .zero must be integral — it is the quantized code for 0.0");
            const lo: f64 = if (q.elem == .u8) 0.0 else -128.0;
            const hi: f64 = if (q.elem == .u8) 255.0 else 127.0;
            if (q.zero < lo or q.zero > hi)
                @compileError("quant: .zero is outside the storage element's range");
        }
        // The activation may compute in any domain the storage offers; the
        // accumulator is the width it sums in, and it is always at least one
        // notch wider: f16/bf16 into f32, f32 into f32 or f64, f64 only into
        // f64 (narrowing the *accumulator* below the operands loses digits in a
        // way no storage format does). `u8` is a storage tag with no widening
        // multiply, so it is not an activation domain.
        if (q.act != .f64 and q.act != .f32 and q.act != .f16 and q.act != .bf16 and q.act != .i8)
            @compileError("quant: .act must be f64, f32, f16, bf16 or i8");
        if (q.act == .f64 and q.acc != .f64)
            @compileError("quant: a f64 activation cannot accumulate in " ++ @tagName(q.acc) ++
                " — narrow the activation too (.act = .f32) if that is the intent");
        if (q.scaled and q.acc != .f64)
            @compileError("quant: a scaled (integer) codec applies its scale in f64 — " ++
                "leave .acc = .f64 on it");
        if (q.scaled and q.act != .f64 and q.act != .i8)
            @compileError("quant: a scaled (integer) codec computes on f64 or i8 activations, " ++
                "not " ++ @tagName(q.act) ++ " — the scale immediate is f64");
        if (q.act == .i8) {
            if (q.elem != .i8)
                @compileError("quant: an int8 activation needs int8 weights");
            if (q.affine)
                @compileError("quant: affine int8 activations (an activation zero " ++
                    "point) are not implemented — leave .act = .f64 on an affine codec");
        }
    }
    return struct {
        /// Storage element — what the blob is typed as.
        pub const W = elemType(q.elem);
        /// Accumulator — every element widens into this before it is summed.
        pub const A = accType(q.acc);
        pub const scaled = q.scaled;
        pub const scale = q.scale;
        pub const affine = q.affine;
        pub const zero = q.zero;
        /// `.i8`: the contraction interior runs in integers (see `QSpec.act`).
        /// A comptime flag, so every `if (comptime K.int8)` prunes the untaken
        /// side and an f64 codec's kernel compiles to exactly what it was.
        pub const int8 = q.act == .i8;
        /// The full spec, so a wrapper can rewrite one field (see [`Act`]).
        pub const spec = q;
        /// The domain the contraction multiplies in.
        pub const act = q.act;
        /// That domain's operand element (`u16` for bf16, which has no Zig type).
        pub const ActT = elemType(q.act);
        /// `true` when the contraction rounds its activation into a narrower
        /// float domain and multiplies there. `.i8` has its own interior
        /// (`int8`) and `.f64` is the ordinary path.
        pub const narrow_act = q.act != .f64 and q.act != .i8;

        /// Element → accumulator. Exact for every encoding this file supports:
        /// f16 and bf16 widen losslessly and the integer codes are exact well
        /// past any real contraction length, so a node's only error is its own
        /// quantization.
        pub inline fn decode(b: W) A {
            return switch (q.elem) {
                .f64 => narrowF64(A, b),
                .f32, .f16 => @floatCast(b),
                // Zig has no bf16: the top 16 bits of an f32, so the decode is a
                // shift (round-to-nearest-even happened at encode time) and the
                // widen to f64 is exact.
                .bf16 => @floatCast(@as(f32, @bitCast(@as(u32, b) << 16))),
                .i8, .u8 => @floatFromInt(b),
            };
        }

        /// [`decode`] over one SIMD lane group. Same arithmetic per lane, so the
        /// vector and scalar paths agree bit for bit.
        pub inline fn decodeVec(v: @Vector(SIMD_VL, W)) @Vector(SIMD_VL, A) {
            return switch (q.elem) {
                .f64 => if (comptime A == f64) v else @floatCast(v),
                .f32, .f16 => @floatCast(v),
                // The shift needs a wider lane: u16 cannot be shifted by 16, so
                // widen to u32, shift into the f32 exponent position, bitcast.
                .bf16 => @floatCast(@as(@Vector(SIMD_VL, f32),
                    @bitCast(@as(@Vector(SIMD_VL, u32), @intCast(v)) << @splat(16)))),
                .i8, .u8 => @floatFromInt(v),
            };
        }

        /// Dequantize one *contraction result* `sum(a·q)` into the real-valued
        /// result, given that contraction's activation sum `a_sum = sum(a)`.
        ///
        /// Symmetric: `scale * sum(a·q)`.
        /// Affine:     `scale * (sum(a·q) - zero * sum(a))`, because
        ///             `sum a·(q - z) = sum(a·q) - z·sum(a)`.
        ///
        /// Applying the scale once per contraction rather than once per element
        /// is the whole point of the layout; `a_sum` is read only on the affine
        /// path, so a symmetric codec pays nothing for it.
        pub inline fn finish(s: A, a_sum: A) A {
            if (!q.scaled) return s;
            if (q.affine) return q.scale * (s - q.zero * a_sum);
            return s * q.scale;
        }

        /// Requantize an integer contraction result into the f64 boundary.
        ///
        /// `sum a·w = sum (qa·a_scale)(q·scale) = (a_scale·scale)·sum qa·q`, so
        /// one multiply per *output element* finishes a whole contraction and
        /// the interior never touches a float. `a_scale` is runtime because it
        /// comes from the activation, which changes every tick.
        pub inline fn finishInt(acc: i32, a_scale: f64) f64 {
            return @as(f64, @floatFromInt(acc)) * (q.scale * a_scale);
        }
    };
}

/// Re-instantiate a codec with a different activation/compute domain.
///
/// The compute domain is one choice per graph, so the emitter names it once and
/// every codec in that graph is rewritten through here. `.f64` returns `C`
/// *unchanged* rather than an equivalent codec, so a graph that does not ask for
/// narrow compute compiles to exactly the kernel it always did.
///
/// The accumulator follows the "one notch wider" rule and is not separately
/// settable through this helper; a hand-written [`Quant`] can still say
/// `.act = .f32, .acc = .f64` when a consumer wants f32 products summed in f64.
pub fn Act(comptime C: type, comptime a: Elem) type {
    if (a == .f64) return C;
    const k = codecOf(C);
    return Quant(.{
        .elem = k.spec.elem,
        .acc = switch (a) {
            .f32, .f16, .bf16 => .f32,
            else => .f64,
        },
        .scaled = k.spec.scaled,
        .scale = k.spec.scale,
        .affine = k.spec.affine,
        .zero = k.spec.zero,
        .act = a,
    });
}

fn elemType(comptime e: Elem) type {
    return switch (e) {
        .f64 => f64,
        .f32 => f32,
        .f16 => f16,
        .bf16 => u16,
        .i8 => i8,
        .u8 => u8,
    };
}

fn isInt(comptime e: Elem) bool {
    return e == .i8 or e == .u8;
}

fn accType(comptime a: AccT) type {
    return switch (a) {
        .f64 => f64,
        .f32 => f32,
    };
}

/// The shipped weight encodings.
pub const F64 = Quant(.{});
pub const F32 = Quant(.{ .elem = .f32 });
pub const F16 = Quant(.{ .elem = .f16 });
pub const BF16 = Quant(.{ .elem = .bf16 });

/// Symmetric int8: `w = scale * q`, `q ∈ [-127, 127]`, `scale = max|W|/127`.
/// The weight encoding — near-zero-mean tensors lose nothing to a zero point.
pub fn Q8(comptime scale: f64) type {
    return Quant(.{ .elem = .i8, .scaled = true, .scale = scale });
}

/// Affine (asymmetric) int8: `w = scale * (q - zero)`, `q ∈ [-128, 127]`.
/// `zero` is the code for 0.0; the contraction subtracts `zero * sum(a)`.
pub fn Q8A(comptime scale: f64, comptime zero: f64) type {
    return Quant(.{ .elem = .i8, .scaled = true, .affine = true, .scale = scale, .zero = zero });
}
/// int8 weights **and** int8 activations: the contraction interior runs in
/// integers and requantizes once. This is the codec that buys compute; `Q8`
/// (weights only) buys bytes.
pub fn Q8x8(comptime scale: f64) type {
    return Quant(.{ .elem = .i8, .scaled = true, .scale = scale, .act = .i8 });
}

/// Affine uint8: `w = scale * (q - zero)`, `q ∈ [0, 255]`. The asymmetric form
/// activations use (`scale = (max-min)/255`, `zero = round(-min/scale)`); a
/// weight row with a large positive offset can prefer it too.
pub fn U8A(comptime scale: f64, comptime zero: f64) type {
    return Quant(.{ .elem = .u8, .scaled = true, .affine = true, .scale = scale, .zero = zero });
}

/// Normalise a kernel's comptime weight-type argument: either a codec type
/// ([`Quant`]) or a bare float element type, which is the historical
/// `comptime TB: type` spelling. Anything else is a compile error rather than a
/// silent fallback.
pub fn codecOf(comptime C: type) type {
    return switch (@typeInfo(C)) {
        .@"struct" => C,
        else => switch (C) {
            f64 => F64,
            f32 => F32,
            f16 => F16,
            else => @compileError(
                "linalg: expected a weight codec (Quant(..)) or a float weight type, found " ++ @typeName(C),
            ),
        },
    };
}

/// The storage element of a kernel's weight-type argument.
pub fn WElem(comptime C: type) type {
    return codecOf(C).W;
}

/// Two independent codecs for a recurrent cell.
///
/// A cell contracts two *different* matrices: `x·Wᵀ` (input) and `h·Rᵀ`
/// (recurrent). Their magnitudes differ, and an int8 scale is a property of one
/// matrix, so a single codec cannot serve both — sharing it was why `_weight_tags`
/// had to leave both sides on f64 for int8. `Cells(CW, CR)` splits them without
/// changing one existing call: `codecW`/`codecR` fall back to the same codec when
/// `C` is a bare float type or a single `Quant(..)`, so `rnn_cell(2, 3, f64, ..)`
/// still means "f64 for both sides".
pub fn Cells(comptime CW: type, comptime CR: type) type {
    return struct {
        pub const w_codec = CW;
        pub const r_codec = CR;
    };
}

/// The codec of a recurrent cell's input matrix `W`.
fn codecW(comptime C: type) type {
    return switch (@typeInfo(C)) {
        .@"struct" => if (@hasDecl(C, "w_codec")) codecOf(C.w_codec) else codecOf(C),
        else => codecOf(C),
    };
}

/// The codec of a recurrent cell's recurrent matrix `R`.
fn codecR(comptime C: type) type {
    return switch (@typeInfo(C)) {
        .@"struct" => if (@hasDecl(C, "r_codec")) codecOf(C.r_codec) else codecOf(C),
        else => codecOf(C),
    };
}

/// The kernels write f64 outputs and read f64 activations, so the accumulator
/// must stay f64 until that boundary is widened too. Flipping `acc` to `f32`
/// without touching the boundary would silently halve the compute precision of
/// a graph whose ports are still f64 — refuse instead.

/// One output row of a row-major product: `out[0..n] = a_row (k,) @ b (k,n)`.
///
/// Shared by `matmul` (once per output row) and `vecmat` (its single row).
/// Row-major `b` is contiguous along the output column axis `j`, so the SIMD
/// route sweeps `j`: broadcast `a_row[p]` (a scalar, free on NEON/AVX) and FMA
/// it against the `SIMD_VL`-wide slice of `b`. Each lane sums `p` in the same
/// serial order as the scalar loop, so no reassociation is introduced — only
/// the mul+add fusion differs, matching `dot`. `n < SIMD_VL` (and a target with
/// no vector width) stays scalar, so small shapes are bit-identical everywhere.
fn rowMatVec(comptime k: usize, comptime n: usize, a_row: []align(1) const f64, b: []align(1) const f64, out: []f64) void {
    if (SIMD_VL <= 1 or n < SIMD_VL) {
        for (0..n) |j| {
            var s: f64 = 0.0;
            for (0..k) |p| s += a_row[p] * b[p * n + j];
            out[j] = s;
        }
        return;
    }

    const V = @Vector(SIMD_VL, f64);
    const n_full = n - (n % SIMD_VL); // columns covered by whole vectors
    var j0: usize = 0;
    while (j0 < n_full) : (j0 += SIMD_VL) {
        var acc: V = @splat(0.0);
        for (0..k) |p| {
            const bv: V = b[p * n + j0 ..][0..SIMD_VL].*;
            acc = @mulAdd(V, @splat(a_row[p]), bv, acc);
        }
        out[j0..][0..SIMD_VL].* = acc;
    }
    // Remaining columns stay scalar.
    for (n_full..n) |j| {
        var s: f64 = 0.0;
        for (0..k) |p| s += a_row[p] * b[p * n + j];
        out[j] = s;
    }
}

/// Matrix multiply: (m, k) @ (k, n) -> (m, n), row-major, flat output.
///
/// Mirrors numpy's 2D @ 2D convention. All dimensions are comptime so the
/// output is a fixed-size stack array `[m * n]f64`. Each output row is one
/// `rowMatVec` sweep (`n` is the vectorized axis).
///
/// Args:
///     m: Rows of `a` and of the result.
///     k: Columns of `a` / rows of `b` (the contraction axis).
///     n: Columns of `b` and of the result.
///     a: Flat row-major `m*k` matrix.
///     b: Flat row-major `k*n` matrix.
///
/// Returns:
///     The flat `m*n` row-major result.
pub fn matmul(comptime m: usize, comptime k: usize, comptime n: usize, a: []align(1) const f64, b: []align(1) const f64) [m * n]f64 {
    var out: [m * n]f64 = undefined;
    matmulInto(&out, m, k, n, a, b);
    return out;
}

/// [`matmul`] writing into caller-owned `dst` instead of returning a value.
///
/// The by-value form costs the *caller* `m*n*8` bytes of stack: a fixed-size
/// array is returned through a hidden pointer (the C `sret` convention), so the
/// caller reserves the full result and then copies it wherever it actually
/// wanted it — a whole activation of stack plus a second pass over the data.
/// The VM's `.matmul` arm already owns a workspace slot (`out`, at the node's
/// live-interval offset), so it calls this and pays neither.
///
/// `dst` may not alias `a` or `b`. That holds without any per-op knowledge: the
/// live-interval allocator shares bytes only between buffers whose intervals are
/// disjoint, and a node's inputs are live *at* the node, so its output slot can
/// never overlap them.
pub fn matmulInto(dst: []f64, comptime m: usize, comptime k: usize, comptime n: usize, a: []align(1) const f64, b: []align(1) const f64) void {
    for (0..m) |i| rowMatVec(k, n, a[i * k ..][0..k], b, dst[i * n ..][0..n]);
}

/// Matrix-vector multiply: (m, k) @ (k,) -> (m,), flat output.
///
/// Mirrors numpy's 2D @ 1D convention, where the 1D operand is treated as a
/// column vector. Used when the VM's matmul node has `cols == 1` and the
/// left operand is 2D.
///
/// Args:
///     m: Rows of `a` and of the result.
///     k: Columns of `a` / length of `v` (the contraction axis).
///     a: Flat row-major `m*k` matrix.
///     v: Flat `k`-vector.
///
/// Returns:
///     The flat `m`-vector result.
///
/// Row `i` of `a` and all of `v` are contiguous along the contraction, so each
/// output element is a vector `dot`. This is the recurrent cells' hot path
/// (`x·Wᵀ` and `h·Rᵀ`), where `k` is the input/hidden width — far above
/// `SIMD_MIN_K`.
pub fn matvec(comptime m: usize, comptime k: usize, comptime C: type, a: []align(1) const WElem(C), v: []align(1) const f64) [m]f64 {
    var out: [m]f64 = undefined;
    matvecInto(&out, m, k, C, a, v);
    return out;
}

/// [`matvec`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn matvecInto(dst: []f64, comptime m: usize, comptime k: usize, comptime C: type, a: []align(1) const WElem(C), v: []align(1) const f64) void {
    const K = codecOf(C);
    if (comptime K.int8) {
        // Quantize the activation ONCE for the whole matrix. Going through `dot`
        // per row would re-quantize `v` m times, which for a recurrent cell is
        // `3H` times — it doubles the work and eats the entire speedup.
        var qv: [k]i8 = undefined;
        const v_scale = quantizeInto(&qv, v);
        for (0..m) |i| dst[i] = K.finishInt(dotInt(k, &qv, a[i * k ..][0..k]), v_scale);
        return;
    }
    if (comptime K.narrow_act) {
        var qv: [k]K.ActT = undefined;
        castInto(K, &qv, v);
        for (0..m) |i| dst[i] = @floatCast(dotNarrow(k, K, &qv, a[i * k ..][0..k]));
        return;
    }
    for (0..m) |i| dst[i] = dot(k, C, v, a[i * k ..][0..k]);
}

/// Vector-matrix multiply: (k,) @ (k, n) -> (n,), flat output.
///
/// Mirrors numpy's 1D @ 2D convention, where the 1D operand is treated as a
/// row vector. Used when the VM's matmul node has `cols == 1` and the left
/// operand is 1D.
///
/// Args:
///     k: Length of `v` / rows of `b` (the contraction axis).
///     n: Columns of `b` and of the result.
///     v: Flat `k`-vector.
///     b: Flat row-major `k*n` matrix.
///
/// Returns:
///     The flat `n`-vector result.
///
/// The single row of a row-major product, routed through the shared SIMD
/// `rowMatVec` sweep (`n` is the vectorized axis).
pub fn vecmat(comptime k: usize, comptime n: usize, v: []align(1) const f64, b: []align(1) const f64) [n]f64 {
    var out: [n]f64 = undefined;
    vecmatInto(&out, k, n, v, b);
    return out;
}

/// [`vecmat`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn vecmatInto(dst: []f64, comptime k: usize, comptime n: usize, v: []align(1) const f64, b: []align(1) const f64) void {
    rowMatVec(k, n, v, b, dst);
}

/// Gauss-Jordan inverse with partial pivoting, flat output.
///
/// Inverts the `n`×`n` row-major matrix at `a` in place on a copy, building
/// the inverse in a companion identity matrix. Partial pivoting (choosing the
/// largest-magnitude pivot in each column) keeps small well-conditioned
/// matrices — the 2×2–4×4 innovation covariances in the control graphs —
/// accurate to well inside the oracle's `atol=1e-12`, so LAPACK is
/// unnecessary here.
///
/// Args:
///     n: The matrix dimension (rows == cols).
///     a: Flat row-major `n*n` matrix.
///
/// Returns:
///     The flat `n*n` row-major inverse.
///
/// Panics:
///     If a pivot is exactly zero (singular matrix).
pub fn inv(comptime n: usize, a: []align(1) const f64) [n * n]f64 {
    var m: [n * n]f64 = undefined;
    for (0..(n * n)) |i| m[i] = a[i];
    var out: [n * n]f64 = undefined;
    for (0..n) |i| {
        for (0..n) |j| {
            out[i * n + j] = if (i == j) 1.0 else 0.0;
        }
    }

    for (0..n) |k| {
        var p = k;
        for (k + 1..n) |i| {
            if (@abs(m[i * n + k]) > @abs(m[p * n + k])) p = i;
        }
        if (p != k) {
            for (0..n) |j| {
                const t = m[k * n + j];
                m[k * n + j] = m[p * n + j];
                m[p * n + j] = t;
            }
            for (0..n) |j| {
                const t = out[k * n + j];
                out[k * n + j] = out[p * n + j];
                out[p * n + j] = t;
            }
        }
        const piv = m[k * n + k];
        if (piv == 0.0) @panic("singular matrix in inv");
        for (0..n) |j| {
            m[k * n + j] /= piv;
            out[k * n + j] /= piv;
        }
        for (0..n) |i| {
            if (i != k) {
                const f = m[i * n + k];
                if (f == 0.0) continue;
                for (0..n) |j| {
                    m[i * n + j] -= f * m[k * n + j];
                    out[i * n + j] -= f * out[k * n + j];
                }
            }
        }
    }
    return out;
}


/// Elementwise sine: `out[i] = sin(a[i])`. 1-D input, same-length flat output.
pub fn sin_vec (comptime m: usize, a:[]align(1) const f64) [m]f64{
    var out: [m]f64= undefined;
    sin_vecInto(&out, m, a);
    return out;
}

/// [`sin_vec`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn sin_vecInto (dst: []f64, comptime m: usize, a:[]align(1) const f64) void {
    for (0..m) |i| dst[i]=std.math.sin(a[i]);
}

/// Elementwise cosine: `out[i] = cos(a[i])`. 1-D input, same-length flat output.
pub fn cos_vec(comptime m: usize, a:[]align(1) const f64) [m]f64{
    var out: [m]f64 = undefined;
    cos_vecInto(&out, m, a);
    return out;
}

/// [`cos_vec`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn cos_vecInto(dst: []f64, comptime m: usize, a:[]align(1) const f64) void {
    for (0..m) |i| dst[i]=std.math.cos(a[i]);
}

/// Elementwise ReLU: `out[i] = max(a[i], 0)`. Shape-preserving.
pub fn relu(comptime m:usize, a:[]align(1) const f64) [m]f64{
    var out: [m]f64=undefined;
    reluInto(&out, m, a);
    return out;
}

/// [`relu`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn reluInto(dst: []f64, comptime m:usize, a:[]align(1) const f64) void {
    for (0..m) |i| dst[i]= @max(0.0,a[i]);
}

/// Elementwise exponential: `out[i] = exp(a[i])`. Shape-preserving.
pub fn elementwise_exponential (comptime m:usize,a:[]align(1) const f64) [m]f64{
    var out: [m]f64=undefined;
    elementwise_exponentialInto(&out, m, a);
    return out;
}

/// [`elementwise_exponential`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn elementwise_exponentialInto (dst: []f64, comptime m:usize,a:[]align(1) const f64) void {
    for (0..m) |i| dst[i]= std.math.exp(a[i]);
}

/// Integer matrix power `A^p` for an `n`x`n` row-major matrix: repeated
/// `matmul` starting from the identity (`p = 0` yields the identity).
pub fn matrix_power (comptime n:usize, a:[]align(1) const f64, comptime p: usize) [n*n]f64{
    var result: [n*n]f64 = undefined;

    // making the identuity matrix to make the matmul operations work

    for (0..n) |i| {
        for (0..n) |j| {
            if (i==j) {
                result[i*n+j]=1.0;
            } else {
                result[i*n+j]=0.0;
            }
        }
    }

    // completing the matrix power mults
    for (0..p) |_| {
        result= matmul(n, n, n, &result, a);
    }
    return result;
}

/// Elementwise hyperbolic tangent: `out[i] = tanh(a[i])`. Shape-preserving.
pub fn tanh (comptime m: usize, a: []align(1) const f64) [m]f64 {
    var result: [m]f64= undefined;
    tanhInto(&result, m, a);
    return result;
}

/// [`tanh`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn tanhInto (dst: []f64, comptime m: usize, a: []align(1) const f64) void {
    for (0..m) |i| dst[i]= std.math.tanh(a[i]);
}

/// Index of the maximum element (`np.argmax` semantics: ties resolve to the
/// first/lowest index).
pub fn argmax (comptime m: usize, a:[]align(1) const f64) usize {
    var best: usize = 0;
    for (0..m) |i| {
        if (a[i]>a[best]) {
            best=i;
        }
    }
    return best;
}

//minimum reductions--> numpy's np.min with axis=None / 0 / 1

/// Minimum over the whole flat array. numpy propagates NaN, so a NaN operand
/// wins the comparison and poisons the result — mirror that (a plain
/// `if (v < best)` would silently ignore NaNs, diverging from the oracle on
/// NaN feeds).
pub fn min_all (comptime m: usize, a: []align(1) const f64) [1]f64 {
    var best: f64 = a[0];
    for (1..m) |i| {
        const v = a[i];
        if (std.math.isNan(v) or v < best) best = v;
    }
    return .{best};
}

/// Minimum down each column: (rows, cols) -> (cols,), numpy `min(axis=0)`.
pub fn min_axis0 (comptime rows: usize, comptime cols: usize, a: []align(1) const f64) [cols]f64 {
    var out: [cols]f64 = undefined;
    for (0..cols) |j| {
        var best = a[j];
        for (1..rows) |i| {
            const v = a[i * cols + j];
            if (std.math.isNan(v) or v < best) best = v;
        }
        out[j] = best;
    }
    return out;
}

/// Minimum across each row: (rows, cols) -> (rows,), numpy `min(axis=1)`.
pub fn min_axis1 (comptime rows: usize, comptime cols: usize, a: []align(1) const f64) [rows]f64 {
    var out: [rows]f64 = undefined;
    for (0..rows) |i| {
        var best = a[i * cols];
        for (1..cols) |j| {
            const v = a[i * cols + j];
            if (std.math.isNan(v) or v < best) best = v;
        }
        out[i] = best;
    }
    return out;
}

/// One-hot vector of length `depth`: 1.0 at `idx`, 0.0 elsewhere. If
/// `idx >= depth` every entry is 0.0 (no bounds check).
pub fn onehot (comptime depth: usize, idx:usize) [depth]f64{
     var out: [depth]f64= undefined;
     onehotInto(&out, depth, idx);
     return out;
 }

/// [`onehot`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn onehotInto (dst: []f64, comptime depth: usize, idx:usize) void{
     for (0..depth) |i| dst[i] = if (i==idx) 1.0 else 0.0;
 }


/// Lane-parallel dot product of two contiguous length-`len` vectors.
///
/// The scalar form is a serial `s += a[p]*b[p]` chain: Zig's strict FP model
/// forbids reassociation, so it compiles to one scalar FMA per element on a
/// `len`-long dependency chain — and `len` is small enough (see SIMD_MIN_K)
/// that nothing else hides it. Accumulating into a `@Vector(VL, f64)` splits
/// that chain into VL independent ones and drives the FP units at full width,
/// with one horizontal reduce at the end; a scalar tail handles `len % VL`.
/// The result differs from the scalar order only in the final reduction
/// (relative ~1e-15 — well inside the oracle's 1e-12), so `len < SIMD_MIN_K`
/// deliberately stays on the scalar loop and remains bit-identical.
/// Vector dot product of `a` (always f64) with `b`, whose element type is
/// **inferred from the argument** — `f64` normally, `f32` when the weights were
/// baked into the f32 blob. One function serves both: Zig monomorphizes per
/// call site.
///
/// An f32 weight is widened to f64 **per vector lane** (one `@floatCast` per
/// `SIMD_VL` elements, not per element), so the accumulation stays f64 and the
/// result is identical to the f64 path while the weight bytes are halved.
/// Sum a contiguous f64 vector. Only the affine codec needs it — the
/// zero-point correction is `zero * sum(a)` — and it is comptime-eliminated for
/// every other encoding, so a symmetric or plain-float graph never calls it.
///
/// Same lane splitting and tail as [`dot`], so `sum(a)` and `Σ a·q` reduce in a
/// consistent order and the correction does not inherit a second, different
/// associativity than the product it corrects.
fn sumVec(comptime len: usize, a: []align(1) const f64) f64 {
    if (len < SIMD_MIN_K or SIMD_VL <= 1) {
        var s: f64 = 0.0;
        for (0..len) |p| s += a[p];
        return s;
    }
    var acc: @Vector(SIMD_VL, f64) = @splat(0.0);
    var p: usize = 0;
    while (p + SIMD_VL <= len) : (p += SIMD_VL) {
        acc += @as(@Vector(SIMD_VL, f64), a[p..][0..SIMD_VL].*);
    }
    var s: f64 = @reduce(.Add, acc);
    while (p < len) : (p += 1) s += a[p];
    return s;
}

/// The contraction itself: `Σ a·q`, undequantized. [`dot`] is the
/// self-contained form; `gemmInto` calls this directly so it can hoist one
/// activation sum across all `n` output columns of a row.
/// One lane group for the integer interior. 16 bytes is a full NEON register
/// and a full SSE register, so the same width is right on both targets the VM
/// ships to; a wider group would be split by the backend anyway.
const I8_VL = 16;

/// Quantize an activation row to i8, returning the scale used.
///
/// Symmetric and dynamic: the row's peak magnitude maps to ±127, so no value
/// can clip and no calibration data or config knob is needed. Symmetric also
/// means `sum a·w` needs no activation-zero-point correction at finish time.
/// A zero row gets scale 1.0; its codes are all zero, so the scale is moot.
fn quantizeInto(dst: []i8, a: []align(1) const f64) f64 {
    var peak: f64 = 0.0;
    for (a) |v| peak = @max(peak, @abs(v));
    const s: f64 = if (peak > 0.0 and std.math.isFinite(peak)) peak / 127.0 else 1.0;
    const inv_scale = 1.0 / s;
    for (a, 0..) |v, i| {
        const t = v * inv_scale;
        // Clamp before the float→int cast: `@intFromFloat` is UB outside the
        // destination's range, and a NaN must not reach it either.
        const c = if (!(t == t)) 0.0 else if (t > 127.0) 127.0 else if (t < -127.0) -127.0 else t;
        dst[i] = @intFromFloat(@round(c));
    }
    return s;
}

/// Integer dot product: `sum a·w` in i32, with no float anywhere in the loop.
///
/// `i32` accumulation is exact, so unlike the f64 path this result does not
/// depend on the reduction order at all.
fn dotInt(comptime len: usize, qa: []const i8, b: []align(1) const i8) i32 {
    var acc: @Vector(I8_VL, i32) = @splat(0);
    var p: usize = 0;
    while (p + I8_VL <= len) : (p += I8_VL) {
        const av: @Vector(I8_VL, i32) = @intCast(@as(@Vector(I8_VL, i8), qa[p..][0..I8_VL].*));
        const bv: @Vector(I8_VL, i32) = @intCast(@as(@Vector(I8_VL, i8), b[p..][0..I8_VL].*));
        acc += av * bv;
    }
    var s: i32 = @reduce(.Add, acc);
    while (p < len) : (p += 1) s += @as(i32, qa[p]) * @as(i32, b[p]);
    return s;
}

/// Narrow an f64 into `T`, or pass it through when `T` is already f64.
inline fn narrowF64(comptime T: type, v: f64) T {
    return if (comptime T == f64) v else @floatCast(v);
}

/// Widen one activation element from the compute domain into the accumulator.
/// Exact for f16/bf16→f32 and for f32→f64; the only loss was the rounding that
/// put it in the narrow domain in the first place.
inline fn widenAct(comptime K: type, v: K.ActT) K.A {
    return switch (K.act) {
        .f32 => if (comptime K.A == f32) v else @floatCast(v),
        .f16 => @floatCast(v),
        .bf16 => @floatCast(@as(f32, @bitCast(@as(u32, v) << 16))),
        else => @compileError("widenAct: an activation domain of f64 or i8 has its own path"),
    };
}

/// [`widenAct`] over one SIMD lane group.
inline fn widenActVec(comptime K: type, v: @Vector(SIMD_VL, K.ActT)) @Vector(SIMD_VL, K.A) {
    return switch (K.act) {
        .f32 => if (comptime K.A == f32) v else @floatCast(v),
        .f16 => @floatCast(v),
        .bf16 => @floatCast(@as(@Vector(SIMD_VL, f32),
            @bitCast(@as(@Vector(SIMD_VL, u32), @intCast(v)) << @splat(16)))),
        else => @compileError("widenActVec: an activation domain of f64 or i8 has its own path"),
    };
}

/// Round an activation row into the codec's compute domain.
///
/// This is what makes a contraction *compute* narrow rather than only read
/// narrow weights: the product is taken in `.act` and summed one notch wider.
/// Rounding the activation as well as the weight is the caller's choice, made
/// once per graph (`lower_zig(..., compute=...)`), because it trades accuracy
/// for whatever the target's widening multiply gives back.
///
/// bf16 rounds here rather than at encode time (there is no bf16 activation
/// blob): round-to-nearest-even on f32's low 16 mantissa bits, the same rule the
/// emitter uses for bf16 weights.
fn castInto(comptime K: type, dst: []K.ActT, a: []align(1) const f64) void {
    switch (comptime K.act) {
        .f32, .f16 => for (a, 0..) |v, i| {
            dst[i] = @floatCast(v);
        },
        .bf16 => for (a, 0..) |v, i| {
            const u: u32 = @bitCast(@as(f32, @floatCast(v)));
            dst[i] = @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
        },
        else => @compileError("castInto: an activation domain of f64 or i8 needs no rounding"),
    }
}

/// The contraction with a narrow activation: multiply in `.act`, sum in `.A`,
/// and cast once at the boundary.
///
/// Unlike the f64 path, a f32 accumulator makes the result depend on the
/// summation order — that is the price of the wider lanes, and the reason the
/// integer interior (exact) is the only one that stays bit-reproducible.
fn dotNarrow(comptime len: usize, comptime K: type, qa: []const K.ActT, b: []align(1) const K.W) K.A {
    if (len < SIMD_MIN_K or SIMD_VL <= 1) {
        var s: K.A = 0.0;
        for (0..len) |p| s += widenAct(K, qa[p]) * K.decode(b[p]);
        return s;
    }
    var acc: @Vector(SIMD_VL, K.A) = @splat(0.0);
    var p: usize = 0;
    while (p + SIMD_VL <= len) : (p += SIMD_VL) {
        const av = widenActVec(K, @as(@Vector(SIMD_VL, K.ActT), qa[p..][0..SIMD_VL].*));
        const bv = K.decodeVec(b[p..][0..SIMD_VL].*);
        acc = @mulAdd(@Vector(SIMD_VL, K.A), av, bv, acc);
    }
    var s: K.A = @reduce(.Add, acc);
    while (p < len) : (p += 1) s += widenAct(K, qa[p]) * K.decode(b[p]);
    return s;
}

fn dotCore(comptime len: usize, comptime K: type, a: []align(1) const f64, b: []align(1) const K.W) K.A {
    if (len < SIMD_MIN_K or SIMD_VL <= 1) {
        var s: K.A = 0.0;
        for (0..len) |p| s += narrowF64(K.A, a[p]) * K.decode(b[p]);
        return s;
    }
    var acc: @Vector(SIMD_VL, K.A) = @splat(0.0);
    var p: usize = 0;
    while (p + SIMD_VL <= len) : (p += SIMD_VL) {
        const av: @Vector(SIMD_VL, K.A) = if (comptime K.A == f64)
            a[p..][0..SIMD_VL].*
        else
            @floatCast(@as(@Vector(SIMD_VL, f64), a[p..][0..SIMD_VL].*));
        const bv: @Vector(SIMD_VL, K.A) = K.decodeVec(b[p..][0..SIMD_VL].*);
        acc = @mulAdd(@Vector(SIMD_VL, K.A), av, bv, acc);
    }
    var s: K.A = @reduce(.Add, acc);
    while (p < len) : (p += 1) s += narrowF64(K.A, a[p]) * K.decode(b[p]);
    return s;
}

/// Vector dot product of `a` (always f64) with `b`, whose **encoding** is the
/// comptime `C` — a bare float type (`f64` normally, `f32` for the f32 weight
/// blob) or a full [`Quant`] codec, normalised by [`codecOf`]. The VM picks `C`
/// from the weight's source node at comptime, so there is exactly one kernel per
/// encoding and passing a blob of the wrong element type is a compile error.
///
/// A narrow weight is widened to f64 **per vector lane** (one decode per
/// `SIMD_VL` elements, not per element), so the accumulation stays f64 and the
/// dequantization is applied once to the contraction result rather than to every
/// element — the same `scale * Σ a·q` the reference computes. An affine codec
/// additionally subtracts `zero * Σ a`, which is why this form also sums `a`.
pub fn dot(comptime len: usize, comptime C: type, a: []align(1) const f64, b: []align(1) const WElem(C)) f64 {
    const K = codecOf(C);
    if (comptime K.int8) {
        var qa: [len]i8 = undefined;
        const a_scale = quantizeInto(&qa, a);
        return K.finishInt(dotInt(len, &qa, b), a_scale);
    }
    if (comptime K.narrow_act) {
        var qa: [len]K.ActT = undefined;
        castInto(K, &qa, a);
        return @floatCast(dotNarrow(len, K, &qa, b));
    }
    const a_sum: K.A = if (K.affine) narrowF64(K.A, sumVec(len, a)) else 0.0;
    return @floatCast(K.finish(dotCore(len, K, a, b), a_sum));
}

/// Fused dense layer: `out = alpha * (A @ B') + beta * C`, flat row-major.
///
/// `A` is `(m, k)`; `B` is `(n, k)` when `transB` (torch `nn.Linear` weight
/// layout, read by striding) and `(k, n)` otherwise. `C` broadcasts like
/// numpy: `c_len == 1` a scalar, `c_len == n` a row, else a full `(m, n)`
/// bias. `alpha`, `beta`, and `transB` are comptime and constant-fold.
///
/// `transB` makes both operands contiguous along the contraction (A row `i`
/// and B row `j`), so the inner product routes through the vector `dot`; a
/// non-transB weight is read with stride `n` and stays scalar. This is where a
/// policy's matmuls are: an ONNX `nn.Linear` export is transB, and a policy
/// runs at m = 1.
pub fn gemm (
     comptime m: usize,comptime k: usize,comptime n: usize,comptime alpha:f64,comptime beta:f64,comptime transB: bool,
     comptime C: type,
     a:[]align(1) const f64,
     b:[]align(1) const WElem(C),
     c:[]align(1) const f64,
     comptime c_len:usize
 ) [m*n]f64 {
     var out: [m*n]f64 = undefined;
     gemmInto(&out, m, k, n, alpha, beta, transB, C, a, b, c, c_len);
     return out;
 }

/// [`gemm`] writing into caller-owned `dst`; see [`matmulInto`] for why.
///
/// The `transB`/non-`transB` split is untouched, and the bias still broadcasts
/// by `c_len` (1 = scalar, `n` = row, else `(m, n)`). `dst` may not alias
/// `a`/`b`/`c`; the live-interval allocator guarantees it does not (all three
/// are inputs of this node, hence live at it). Note `conv.zig`'s `apply` still
/// calls the by-value `gemm`, because its destination layout is channel-major —
/// that is the separate `forwardInto`/`applyInto` change.
pub fn gemmInto (
     dst: []f64,
     comptime m: usize,comptime k: usize,comptime n: usize,comptime alpha:f64,comptime beta:f64,comptime transB: bool,
     comptime C: type,
     a:[]align(1) const f64,
     b:[]align(1) const WElem(C),
     c:[]align(1) const f64,
     comptime c_len:usize
 ) void {
     const K = codecOf(C);
     if (comptime K.int8) {
         comptime {
             if (!transB)
                 @compileError("quant: the int8 interior needs contiguous weight rows " ++
                     "(transB=true); a strided weight row would force a gather per element");
         }
         for (0..m) |i| {
             var qa: [k]i8 = undefined;
             const a_scale = quantizeInto(&qa, a[i * k ..][0..k]);
             for (0..n) |j| {
                 const s = K.finishInt(dotInt(k, &qa, b[j * k ..][0..k]), a_scale);
                 const cj = if (c_len == 1) c[0] else if (c_len == n) c[j] else c[i * n + j];
                 dst[i * n + j] = alpha * s + beta * cj;
             }
         }
     } else if (comptime K.narrow_act) {
         for (0..m) |i| {
             const a_row = a[i * k ..][0..k];
             // Round the row once, not once per output column — the same hoist
             // the integer interior needs, for the same reason.
             var qa: [k]K.ActT = undefined;
             castInto(K, &qa, a_row);
             for (0..n) |j| {
                 const s: f64 = @floatCast(if (transB)
                     dotNarrow(k, K, &qa, b[j * k ..][0..k])
                 else blk: {
                     var t: K.A = 0.0;
                     for (0..k) |p| t += widenAct(K, qa[p]) * K.decode(b[p * n + j]);
                     break :blk t;
                 });
                 const cj = if (c_len == 1) c[0] else if (c_len == n) c[j] else c[i * n + j];
                 dst[i * n + j] = alpha * s + beta * cj;
             }
         }
     } else for (0..m) |i| {
         const a_row = a[i * k ..][0..k];
         // The affine correction is `zero * Σa` and `Σa` does not depend on the
         // output column, so it is computed once per row instead of once per
         // (row, column) — the affine codec would otherwise double the flops of
         // an m=1 policy matmul.
         const a_sum: K.A = if (K.affine) narrowF64(K.A, sumVec(k, a_row)) else 0.0;
         for (0..n) |j| {
             const s: f64 = @floatCast(if (transB)
                 K.finish(dotCore(k, K, a_row, b[j * k ..][0..k]), a_sum)
             else blk: {
                 // transB=false walks B with stride n (column-major over a
                 // row-major weight), so the contraction is not contiguous and
                 // stays scalar. The dequantization still applies once, to the
                 // contraction result.
                 var t: K.A = 0.0;
                 for (0..k) |p| t += narrowF64(K.A, a_row[p]) * K.decode(b[p * n + j]);
                 break :blk K.finish(t, a_sum);
             });
             const cj= if (c_len==1) c[0] else if (c_len==n) c[j] else c[i*n+j];
             dst[i*n+j]= alpha*s+beta*cj;
         }
     }
 }

/// Elementwise logistic sigmoid, ``f(x) = 1 / (1 + exp(-x))``.
///
/// This is the ONNX ``Sigmoid`` activation. The negation folds into the exp
/// argument, so the kernel needs no intermediate buffer and stays a
/// fixed-size stack array like every other linalg kernel.
pub fn sigmoid(comptime m: usize, a: []align(1) const f64) [m]f64 {
    var out: [m]f64 = undefined;
    sigmoidInto(&out, m, a);
    return out;
}

/// [`sigmoid`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn sigmoidInto(dst: []f64, comptime m: usize, a: []align(1) const f64) void {
    for (0..m) |i| dst[i] = 1.0 / (1.0 + std.math.exp(-a[i]));
}

/// Numerically-stable softmax over the last axis of a flat row-major matrix.
///
/// For each row ``i``: ``out[i*cols + j] = exp(a[i*cols+j] - m_i) /
/// sum_k exp(a[i*cols+k] - m_i)``, with ``m_i = max_k a[i*cols+k]``. The
/// per-row max-shift keeps every exponent <= 0 (no overflow; the denominator
/// is >= 1). Shapes are comptime and the output is the full ``[rows*cols]``
/// array, so the op is shape-preserving (numpy ``axis=-1`` semantics).
///
/// A 1-D vector is a single row: callers pass ``rows = 1, cols = n``. Inputs
/// are expected to be pre-scaled by temperature (the kernel carries none). An
/// all-(-inf) row yields NaN, matching numpy.
pub fn softmax_rows(comptime rows: usize, comptime cols: usize, a: []align(1) const f64) [rows * cols]f64 {
    var out: [rows * cols]f64 = undefined;
    softmax_rowsInto(&out, rows, cols, a);
    return out;
}

/// [`softmax_rows`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn softmax_rowsInto(dst: []f64, comptime rows: usize, comptime cols: usize, a: []align(1) const f64) void {
    for (0..rows) |i| {
        const base = i * cols;
        var m: f64 = a[base];
        for (1..cols) |j| m = @max(m, a[base + j]);

        var sum: f64 = 0.0;
        for (0..cols) |j| {
            const e = std.math.exp(a[base + j] - m);
            dst[base + j] = e;
            sum += e;
        }
        for (0..cols) |j| dst[base + j] /= sum;
    }
}

/// GELU, tanh approximation (the GPT-style ``gelu_new``):
/// ``f(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``.
///
/// The exact erf-based GELU is not implemented; this approximation deviates
/// from it by at most ~4.7e-4 absolute (worst near |x| ~ 2.7) and the same
/// formula is used by ``numpy``/``torch`` (``approximate="tanh"``), so oracle
/// parity is exact.
pub fn gelu(comptime m: usize, a: []align(1) const f64) [m]f64 {
    var out: [m]f64 = undefined;
    geluInto(&out, m, a);
    return out;
}

/// [`gelu`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn geluInto(dst: []f64, comptime m: usize, a: []align(1) const f64) void {
    const c: f64 = std.math.sqrt(2.0 / std.math.pi); // sqrt(2/pi)
    for (0..m) |i| {
        const x = a[i];
        dst[i] = 0.5 * x * (1.0 + std.math.tanh(c * (x + 0.044715 * std.math.pow(f64, x, 3.0))));
    }
}

/// Elementwise ELU: `out[i] = a[i]` if `a[i] > 0` else `alpha *
/// (exp(a[i]) - 1)`. `alpha` comes from the ONNX op's attribute (default
/// 1.0) and is comptime-baked per node by the lowerer, so it folds into the
/// node's switch arm. Shape-preserving.
pub fn elu(comptime m: usize, comptime alpha: f64, a: []align(1) const f64) [m]f64 {
    var out: [m]f64 = undefined;
    eluInto(&out, m, alpha, a);
    return out;
}

/// [`elu`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn eluInto(dst: []f64, comptime m: usize, comptime alpha: f64, a: []align(1) const f64) void {
    for (0..m) |i| {
        const x = a[i];
        dst[i] = if (x > 0.0) x else alpha * (std.math.exp(x) - 1.0);
    }
}

// ─── recurrent cells ──────────────────────────────────────────────────────
//
// One fused step of an ONNX-style recurrent cell (batch 1, one timestep).
// Each cell folds the two affine maps (`x·Wᵀ` and `h·Rᵀ`), the gate split, the
// gate activations, and the state update into a single kernel — the same
// arithmetic the ONNX `LSTM`/`GRU`/`RNN` ops define. A policy therefore costs
// one graph node per cell instead of the ~17 nodes the equivalent
// gemm/slice/sigmoid/tanh decomposition would emit.
//
// Layouts are ONNX's: `W` is `(rows, input)` (torch `nn.Linear`/RNN layout),
// read as `x·Wᵀ` by striding its rows through `matvec`; `R` is `(rows, H)`;
// `B` is `Wb ‖ Rb` with the input biases first. All dimensions are comptime,
// every buffer is a flat fixed-size stack array, and the inner loops are
// runtime `for` (never `inline for`) per the VM's code-size rule.
//
// Gate order, activation placement, and the GRU reset-gate placement follow
// the ONNX spec exactly; every formula is validated against onnxruntime
// (max|err| ~1e-7) on real HF robotics policies and synthetic per-arch nodes.

/// LSTM cell, one step. Gate order is ONNX's `i, o, f, c`, with Sigmoid on
/// `i`/`o`/`f` and Tanh on the cell candidate and the hidden output.
///
/// Args:
///     x: Flat input `(I,)`.
///     w: `(4H, I)` input weights (ONNX `W`); element type `TB` (f32 or f64).
///     r: `(4H, H)` recurrent weights (ONNX `R`); element type `TB`.
///     b: `(8H,)` biases, `Wb(4H) ‖ Rb(4H)` (ONNX `B`); both halves are added;
///         always f64 (the bias is tiny, so it stays on the f64 blob).
///     h_prev: `(H,)` previous hidden state.
///     c_prev: `(H,)` previous cell state.
///
/// Returns:
///     `(2H,)` = `h_next(0..H) ‖ c_next(H..2H)` — the whole next state in one
///     port, which is exactly the ML-Agents `recurrent_in`/`recurrent_out`
///     layout (`[h ‖ c]`, h first).
pub fn lstm_cell(
    comptime H: usize,
    comptime I: usize,
    comptime C: type,
    x: []align(1) const f64,
    w: []align(1) const WElem(codecW(C)),
    r: []align(1) const WElem(codecR(C)),
    b: []align(1) const f64,
    h_prev: []align(1) const f64,
    c_prev: []align(1) const f64,
) [2 * H]f64 {
    const KW = codecW(C);
    const KR = codecR(C);
    const gx = matvec(4 * H, I, KW, w, x); // x·Wᵀ
    const gh = matvec(4 * H, H, KR, r, h_prev); // h·Rᵀ

    var out: [2 * H]f64 = undefined;
    for (0..H) |j| {
        const i_g = sigmoid1(gx[j] + gh[j] + b[j] + b[4 * H + j]);
        const o_g = sigmoid1(gx[H + j] + gh[H + j] + b[H + j] + b[5 * H + j]);
        const f_g = sigmoid1(gx[2 * H + j] + gh[2 * H + j] + b[2 * H + j] + b[6 * H + j]);
        const g_g = std.math.tanh(gx[3 * H + j] + gh[3 * H + j] + b[3 * H + j] + b[7 * H + j]);
        const c_next = f_g * c_prev[j] + i_g * g_g;
        out[H + j] = c_next;
        out[j] = o_g * std.math.tanh(c_next);
    }
    return out;
}

/// GRU cell, one step. Gate order is ONNX's `z, r, h`, with Sigmoid on `z`/`r`
/// and Tanh on the candidate.
///
/// `lbr` (ONNX `linear_before_reset`) moves the reset gate *across* the
/// recurrent matmul, not merely the bias:
///   - `lbr = true`  → `h = g(X·Whᵀ + r ⊙ (H·Rhᵀ + Rbh) + Wbh)`
///   - `lbr = false` → `h = g(X·Whᵀ + (r ⊙ H)·Rhᵀ + Rbh + Wbh)`
/// Getting this backwards silently diverges ~1e-1 (no error, just wrong
/// numbers), so it is a comptime parameter, not a runtime branch.
///
/// Args:
///     x: Flat input `(I,)`.
///     w: `(3H, I)` input weights (ONNX `W`); element type `TB`.
///     r: `(3H, H)` recurrent weights (ONNX `R`); element type `TB`.
///     b: `(6H,)` biases, `Wbz‖Wbr‖Wbh‖Rbz‖Rbr‖Rbh` (ONNX `B`); always f64.
///     h_prev: `(H,)` previous hidden state.
///
/// Returns:
///     `(H,)` the next hidden state.
pub fn gru_cell(
    comptime H: usize,
    comptime I: usize,
    comptime lbr: bool,
    comptime C: type,
    x: []align(1) const f64,
    w: []align(1) const WElem(codecW(C)),
    r: []align(1) const WElem(codecR(C)),
    b: []align(1) const f64,
    h_prev: []align(1) const f64,
) [H]f64 {
    const KW = codecW(C);
    const KR = codecR(C);
    const gx = matvec(3 * H, I, KW, w, x); // x·Wᵀ
    const gh = matvec(3 * H, H, KR, r, h_prev); // h·Rᵀ

    var z: [H]f64 = undefined;
    var r_g: [H]f64 = undefined;
    for (0..H) |j| {
        z[j] = sigmoid1(gx[j] + gh[j] + b[j] + b[3 * H + j]);
        r_g[j] = sigmoid1(gx[H + j] + gh[H + j] + b[H + j] + b[4 * H + j]);
    }

    var out: [H]f64 = undefined;
    if (lbr) {
        for (0..H) |j| {
            const n = std.math.tanh(gx[2 * H + j] + r_g[j] * (gh[2 * H + j] + b[5 * H + j]) + b[2 * H + j]);
            out[j] = (1.0 - z[j]) * n + z[j] * h_prev[j];
        }
    } else {
        // (r ⊙ H)·Rhᵀ — the reset is applied to h BEFORE the recurrent
        // matmul, so this is not the same product the lbr=1 branch uses.
        // Rh is R's third H-row block: offset (2H)·H into the (3H, H) matrix.
        var rh: [H]f64 = undefined;
        for (0..H) |j| rh[j] = r_g[j] * h_prev[j];
        var ghr: [H]f64 = undefined;
        for (0..H) |j| {
            var s: f64 = 0.0;
            for (0..H) |p| s += KR.decode(r[(2 * H + j) * H + p]) * rh[p];
            ghr[j] = s;
        }
        for (0..H) |j| {
            const n = std.math.tanh(gx[2 * H + j] + ghr[j] + b[5 * H + j] + b[2 * H + j]);
            out[j] = (1.0 - z[j]) * n + z[j] * h_prev[j];
        }
    }
    return out;
}

/// Vanilla (Elman) RNN cell, one step: `h_next = tanh(x·Wᵀ + h·Rᵀ + Wb + Rb)`.
///
/// Args:
///     x: Flat input `(I,)`.
///     w: `(H, I)` input weights (ONNX `W`); element type `TB`.
///     r: `(H, H)` recurrent weights (ONNX `R`); element type `TB`.
///     b: `(2H,)` biases, `Wb(H) ‖ Rb(H)` (ONNX `B`); both halves are added.
///     h_prev: `(H,)` previous hidden state.
///
/// Returns:
///     `(H,)` the next hidden state.
pub fn rnn_cell(
    comptime H: usize,
    comptime I: usize,
    comptime C: type,
    x: []align(1) const f64,
    w: []align(1) const WElem(codecW(C)),
    r: []align(1) const WElem(codecR(C)),
    b: []align(1) const f64,
    h_prev: []align(1) const f64,
) [H]f64 {
    const KW = codecW(C);
    const KR = codecR(C);
    const gx = matvec(H, I, KW, w, x); // x·Wᵀ
    const gh = matvec(H, H, KR, r, h_prev); // h·Rᵀ
    var out: [H]f64 = undefined;
    for (0..H) |j| out[j] = std.math.tanh(gx[j] + gh[j] + b[j] + b[H + j]);
    return out;
}

/// Scalar logistic sigmoid `1 / (1 + exp(-x))` — the gate activation the
/// recurrent cells apply elementwise (the vector `sigmoid` above is the same
/// map over a buffer; this avoids materialising one).
fn sigmoid1(x: f64) f64 {
    return 1.0 / (1.0 + std.math.exp(-x));
}

// ─── gather (ONNX Gather: index-select along one axis) ────────────────────
//
// The index tensor is a flat f64 buffer (the VM has no integer tensor type), so
// each index is converted once per element. Negative indices count from the end,
// matching ONNX/numpy. `concat` needs no kernel here: it is a pure buffer copy
// and lives in the VM's switch, next to `stack`.

/// Index-select a 1-D vector: `out[j] = x[normalize(idx[j])]`.
///
/// Args:
///     n: Number of selected elements (the index buffer's length).
///     src: Length of `x` (comptime, for negative-index normalization).
///     x: Flat source vector.
///     idx: Flat index buffer; values are truncated toward zero.
pub fn gather_index(comptime n: usize, comptime src: usize, x: []align(1) const f64, idx: []align(1) const f64) [n]f64 {
    var out: [n]f64 = undefined;
    for (0..n) |j| out[j] = x[normalize_index(idx[j], src)];
    return out;
}

/// Row-select a row-major `(src_rows, cols)` matrix: `out[i, :] = x[idx[i], :]`.
///
/// Args:
///     n_rows: Rows in the index buffer / in the result.
///     cols: Columns per row (unchanged by the selection).
///     src_rows: Rows in `x` (comptime, for negative-index normalization).
pub fn gather_rows(comptime n_rows: usize, comptime cols: usize, comptime src_rows: usize, x: []align(1) const f64, idx: []align(1) const f64) [n_rows * cols]f64 {
    var out: [n_rows * cols]f64 = undefined;
    for (0..n_rows) |i| {
        const r = normalize_index(idx[i], src_rows);
        for (0..cols) |j| out[i * cols + j] = x[r * cols + j];
    }
    return out;
}

/// Column-select a row-major `(rows, src_cols)` matrix: `out[:, j] = x[:, idx[j]]`.
///
/// Args:
///     rows: Rows in `x` / in the result.
///     n_cols: Columns in the index buffer / in the result.
///     src_cols: Columns in `x` (comptime, for negative-index normalization).
pub fn gather_cols(comptime rows: usize, comptime n_cols: usize, comptime src_cols: usize, x: []align(1) const f64, idx: []align(1) const f64) [rows * n_cols]f64 {
    var out: [rows * n_cols]f64 = undefined;
    for (0..rows) |i| {
        for (0..n_cols) |j| {
            out[i * n_cols + j] = x[i * src_cols + normalize_index(idx[j], src_cols)];
        }
    }
    return out;
}

/// ONNX/numpy index normalization: a negative index counts from the end.
///
/// The value is sanitized *before* the f64 → int conversion, because
/// `@intFromFloat` is undefined behaviour for NaN, ±inf, and anything outside
/// `i64` range — and the index operand can be a host-fed port, not only a baked
/// constant. Clamping the float into `[-len, len-1]` first makes the conversion
/// provably in range; an out-of-range index then saturates, because defined
/// behaviour beats a panic in a deployed kernel (the importer range-checks
/// baked indices, so the saturation path is not the intended one).
fn normalize_index(raw: f64, comptime len: usize) usize {
    if (comptime len == 0) return 0; // no axis to select from
    const n: i64 = @intCast(len);
    const nf: f64 = @floatFromInt(n);
    if (std.math.isNan(raw)) return 0; // NaN has no integer part; define it as the first element
    const bounded = std.math.clamp(raw, -nf, nf - 1.0); // also maps ±inf to the ends
    const k: i64 = @intFromFloat(bounded); // now provably within [-len, len-1]
    const wrapped = if (k < 0) k + n else k;
    return @intCast(wrapped); // provably within [0, len-1]
}


/// Layer normalization over the last axis of a flat row-major matrix.
///
/// Treats the input as ``(rows, cols)`` = ``(samples, features)``: for each row
/// ``i``, ``out[i][j] = (a[i][j] - mean_i) * rstd_i * scale[j] + bias[j]`` with
/// ``mean_i = (1/cols) Σ_j a[i][j]``, ``var_i = (1/cols) Σ_j (a[i][j] - mean_i)²``
/// and ``rstd_i = 1 / sqrt(var_i + eps)``. Shapes and ``eps`` are comptime, so
/// every array is a fixed-size stack value and ``eps`` constant-folds.
///
/// This is the canonical torch ``nn.LayerNorm`` / ONNX ``LayerNormalization``
/// form: the **biased** (population) variance — divide by ``cols``, not
/// ``cols - 1`` — and ``eps`` added under the square root. ``scale``/``bias``
/// are the ONNX ``Scale``/``B`` operands, one entry per feature (``(cols,)``).
/// A 1-D vector is a single row: callers pass ``rows = 1, cols = n``.
///
/// The numpy mirror in ``shinro.codegen.ops._layernorm`` must evaluate the same
/// expression in the same order (``(x - mean) * (1/sqrt(var + eps)) * scale +
/// bias``) so the three-way oracle (numpy / interpreter / .so) agrees.
pub fn layernorm_rows(comptime rows:usize, comptime cols:usize, a:[]align(1) const f64, scale:[]align(1) const f64, bias:[]align(1) const f64, comptime eps:f64) [rows*cols]f64 {
    var out:[rows*cols]f64 = undefined;
    layernorm_rowsInto(&out, rows, cols, a, scale, bias, eps);
    return out;
}

/// [`layernorm_rows`] writing into caller-owned `dst`; see [`matmulInto`] for why.
pub fn layernorm_rowsInto(dst:[]f64, comptime rows:usize, comptime cols:usize, a:[]align(1) const f64, scale:[]align(1) const f64, bias:[]align(1) const f64, comptime eps:f64) void {
    for (0..rows) |i| {
        //stride is the same as column lengths since matrices are row major
        // finding the mean= sum(a)/n, where n is the col size
        var sum: f64=0.0;
        for (0..cols) |j| {
            sum+=a[i*cols+j];
        }
        const mean:f64= sum/@as(f64, @floatFromInt(cols));

        // finding the variance from the selected columns
        var variance: f64=0.0;
        for (0..cols) |j| {
            const dev=a[i*cols+j]-mean;
            variance+=dev*dev;
        }
        const rstd= 1/(std.math.sqrt(variance/@as(f64, @floatFromInt(cols))+eps));

        // normalize maths done, now time to account for scale and bias

        for (0..cols) |j| {
            dst[i*cols+j]=(a[i*cols+j]-mean)*rstd*scale[j]+bias[j];
        }
    }
}

/// Cholesky factorization of a symmetric positive-definite (n, n) row-major
/// matrix: returns the lower-triangular L with L @ L.T == a.
///
/// The accumulation subtracts products of the already-computed factor `out`
/// (L[i][k]*L[j][k]), never the original matrix.
pub fn cholesky(comptime n: usize, a: []align(1) const f64) [n * n]f64 {
    var out: [n * n]f64 = undefined;
    for (0..n) |i| {
        for (0..i + 1) |j| {
            var sum: f64 = a[i * n + j];
            for (0..j) |k| {
                sum -= out[i * n + k] * out[j * n + k];
            }
            if (i == j) {
                out[i * n + j] = @sqrt(sum);
            } else {
                out[i * n + j] = sum / out[j * n + j];
            }
        }
        for (i + 1..n) |j| {
            out[i * n + j] = 0.0;
        }
    }
    return out;
}

// ─── attention (bidirectional encoder block) ──────────────────────────────

/// One fused multi-head scaled-dot-product attention block, **encoder-only**.
///
/// Bidirectional: every token queries every token, so the query and key lengths
/// are the same `seq_len` and there is no mask, no kv-cache and no recurrence —
/// the op is a pure function of its three operands, exactly like `conv`.
///
/// Layout is token-major ``(seq_len, heads*head_dim)``, which is what a
/// ``gemm(transB = true)`` QKV projection already produces, so an encoder block
/// composes with no permutation node (the VM has no rank-3 transpose). Head `h`
/// owns columns ``[h*head_dim, (h+1)*head_dim)`` of every row, so the token
/// stride is ``heads*head_dim``.
///
/// Per head: ``scores = scale * Q_h K_hᵀ``, a last-axis softmax per query row
/// (the ``softmax_rows`` kernel, shared with the ``softmax`` op), then ``P V_h``.
/// The scaled scores are never materialized as a ``seq_len x seq_len`` matrix —
/// one query row lives in a ``[seq_len]`` buffer — so the extra memory is
/// O(seq_len), comptime-sized like every other local in this file: two
/// ``[seq_len]`` rows per head iteration (the scores and the row the softmax
/// construction returns), which is what an im2col window matrix is *not* — that
/// one is per-image and has to be sized by the graph (see ``conv.zig``).
///
/// ``scale_arg < 0`` selects torch's default ``1/sqrt(head_dim)``, folded at
/// comptime. ``0`` is *not* that sentinel: it means no scaling at all, which is
/// uniform attention over the keys (an exact closed form, and a useful cell).
///
/// Args:
///     heads: Attention heads (comptime) — the column-block count.
///     seq_len: Tokens in the sequence (comptime). The flat operand carries
///         ``seq_len*heads*head_dim`` values only, so the split must be
///         declared, never inferred.
///     head_dim: Features per head (comptime).
///     scale_arg: Score scale applied before the softmax shift; ``< 0`` means
///         ``1/sqrt(head_dim)``.
///     q: ``(seq_len, heads*head_dim)`` queries, row-major.
///     k: ``(seq_len, heads*head_dim)`` keys.
///     v: ``(seq_len, heads*head_dim)`` values.
///     out: ``(seq_len, heads*head_dim)`` destination, written in full.
///
/// Contract:
///     ``out`` must not alias ``q``, ``k`` or ``v`` — it is written while they
///     are read. The VM gives every node its own workspace slot, which is what
///     makes that safe; do not call this with overlapping buffers.
pub fn attention(
    comptime heads: usize,
    comptime seq_len: usize,
    comptime head_dim: usize,
    comptime scale_arg: f64,
    q: []align(1) const f64,
    k: []align(1) const f64,
    v: []align(1) const f64,
    out: *[seq_len * heads * head_dim]f64,
) void {
    const w = heads * head_dim; // token row stride
    const scale: f64 = if (scale_arg >= 0.0) scale_arg
        else 1.0 / std.math.sqrt(@as(f64, @floatFromInt(head_dim)));

    for (0..heads) |h| {
        const off = h * head_dim;
        var p: [seq_len]f64 = undefined;
        for (0..seq_len) |i| {
            // This query row's scores against every key, for this head. Each dot
            // runs over contiguous head_dim floats, so it routes through the
            // SIMD `dot` for a policy-sized head width (>= SIMD_MIN_K).
            for (0..seq_len) |j| {
                p[j] = scale * dot(head_dim, F64, q[i * w + off ..][0..head_dim], k[j * w + off ..][0..head_dim]);
            }
            // The existing softmax kernel, one row — no second implementation to
            // keep in step. The call's result location is `pr`, so the returned
            // row is constructed there rather than copied.
            const pr: [seq_len]f64 = softmax_rows(1, seq_len, &p);
            // out_row = P V_h, written straight into the destination slot.
            for (0..head_dim) |t| {
                var acc: f64 = 0.0;
                for (0..seq_len) |j| acc += pr[j] * v[j * w + off + t];
                out[i * w + off + t] = acc;
            }
        }
    }
}
