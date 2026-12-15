// Weight encodings: what a stored weight *is*, and the arithmetic that reads it.
//
// Nothing here knows about graphs, the VM, the workspace or the C ABI — every
// function takes slices and comptime parameters, so it is testable on its own
// ("given these bytes, this dot is that number") and `linalg.zig` stays about
// SIMD sweeps. A kernel consumes a codec as `comptime C: type`, which the VM
// binds from the graph's tag tables; the encoding is therefore baked in at
// generation time, one kernel instantiation per encoding present in a graph and
// dead-code elimination for the rest. See `docs/runtime-quant-codec.md`.

const std = @import("std");
const simd = @import("simd.zig");

const SIMD_VL = simd.SIMD_VL;
const SIMD_MIN_K = simd.SIMD_MIN_K;
const I8_VL = simd.I8_VL;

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
    /// One scale **per output channel** instead of one per tensor. The scale
    /// stops being a comptime constant and becomes a runtime slice the caller
    /// supplies, because a per-channel tensor has as many scales as it has rows
    /// and they are data (they ride the weight blob). [`scale`] must stay `1.0`:
    /// the caller applies `scales[ch]` to the contraction result, which is the
    /// same multiply `finish` would have done with one shared constant.
    ///
    /// This is what makes int8 viable on a conv net: one wide-dynamic-range
    /// filter no longer sets the step for every other filter in the tensor,
    /// which is exactly what a per-tensor scale costs on ResNet/MobileNet.
    per_channel: bool = false,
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
        // A scaled codec may still narrow its *activation* domain: the scale is
        // applied in the accumulator (f64), not in the activation element, so a
        // narrow activation rounds the operand exactly as it does for a float
        // codec and nothing about the scale is lost. This is what lets a
        // quantized weight live in a narrow workspace, where the contraction has
        // no f64 island to round into.
        if (q.scaled and q.act == .u8)
            @compileError("quant: .act must be f64, f32, f16, bf16 or i8 — u8 is a " ++
                "storage tag with no widening multiply");
        if (q.act == .i8) {
            if (q.elem != .i8)
                @compileError("quant: an int8 activation needs int8 weights");
            if (q.affine)
                @compileError("quant: affine int8 activations (an activation zero " ++
                    "point) are not implemented — leave .act = .f64 on an affine codec");
        }
        if (q.per_channel) {
            // The per-channel scale is runtime data, so the comptime field must not
            // also claim a value: two scales for one contraction is a silently
            // doubled or halved result, not a compile error at the call site.
            if (q.scale != 1.0)
                @compileError("quant: a per-channel codec applies its scales from the " ++
                    "weight blob — leave .scale = 1.0");
            if (q.elem != .i8)
                @compileError("quant: per-channel scales are implemented for int8 " ++
                    "storage only");
            if (!q.scaled)
                @compileError("quant: a per-channel codec must be scaled");
            if (q.affine)
                @compileError("quant: affine per-channel scales are not implemented");
            if (q.act == .i8)
                @compileError("quant: the int8 interior requantizes with one scale per " ++
                    "tensor; per-channel is implemented on the f64/narrow activation " +
                    "path only");
        }
    }
    return struct {
        /// Storage element — what the blob is typed as.
        pub const W = elemType(q.elem);
        /// Accumulator — every element widens into this before it is summed.
        pub const A = accType(q.acc);
        pub const scaled = q.scaled;
        pub const scale = q.scale;
        pub const per_channel = q.per_channel;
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
        // A scaled codec keeps its f64 accumulator whatever the activation
        // domain: the scale immediate is f64 and applying it there costs one
        // rounding for the whole contraction instead of one per element. A
        // float codec has no scale to protect and accumulates one notch wider
        // than its activation.
        .acc = if (k.spec.scaled) .f64 else switch (a) {
            .f32, .f16, .bf16 => .f32,
            else => .f64,
        },
        .scaled = k.spec.scaled,
        .scale = k.spec.scale,
        // Carried, not dropped: a per-channel codec has `scale = 1.0`, so losing
        // this flag would rebuild it as a per-tensor codec with a unit step and
        // the contraction would come out dequantized, with no error anywhere.
        .per_channel = k.spec.per_channel,
        .affine = k.spec.affine,
        .zero = k.spec.zero,
        .act = a,
    });
}

/// [`Act`] without the `.f64` short-circuit: rebuild a codec with a different
/// activation domain, *including* back to f64.
///
/// `Act(C, .f64)` answers `C` unchanged, which is what makes a graph that asks
/// for no narrow compute compile to the kernels it always had — but it also
/// means the helper cannot undo a narrowing. A kernel that decides an integer
/// contraction is too short to amortize its prologue still has int8 *weights*,
/// and has to contract them in f64. That is exactly this: `withAct(Q8x8(s), .f64)`
/// is the f64-act codec over the same storage, scale and zero point — the
/// encoding the graph would have had under `compute = "f64"`.
pub fn withAct(comptime C: type, comptime a: Elem) type {
    const k = codecOf(C);
    if (k.act == a) return C;
    return Quant(.{
        .elem = k.spec.elem,
        .acc = switch (a) {
            .f32, .f16, .bf16 => .f32,
            else => .f64,
        },
        .scaled = k.spec.scaled,
        .scale = k.spec.scale,
        // Carried, not dropped: a per-channel codec has `scale = 1.0`, so losing
        // this flag would rebuild it as a per-tensor codec with a unit step and
        // the contraction would come out dequantized, with no error anywhere.
        .per_channel = k.spec.per_channel,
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

/// Symmetric int8 with **one scale per output channel**.
///
/// The step is `max|w[ch]|/127` for a single filter instead of the tensor peak,
/// so a loud channel no longer coarsens every quiet one — the failure mode that
/// makes per-tensor int8 unusable on a conv net. The scales are not comptime:
/// they ride the weight blob and the kernel reads them as an `align(1)` f64
/// slice, so `.scale` stays 1.0 and the caller multiplies the contraction
/// result by `scales[ch]`.
///
/// Costs `4 * cout` bytes of blob over [`Q8`] and one multiply per output
/// element — the multiply `finish` already did, moved out one level.
pub const Q8C = Quant(.{ .elem = .i8, .scaled = true, .per_channel = true });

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
pub fn codecW(comptime C: type) type {
    return switch (@typeInfo(C)) {
        .@"struct" => if (@hasDecl(C, "w_codec")) codecOf(C.w_codec) else codecOf(C),
        else => codecOf(C),
    };
}

/// The codec of a recurrent cell's recurrent matrix `R`.
pub fn codecR(comptime C: type) type {
    return switch (@typeInfo(C)) {
        .@"struct" => if (@hasDecl(C, "r_codec")) codecOf(C.r_codec) else codecOf(C),
        else => codecOf(C),
    };
}

/// Quantize an activation row to i8, returning the scale used.
///
/// Symmetric and dynamic: the row's peak magnitude maps to ±127, so no value
/// can clip and no calibration data or config knob is needed. Symmetric also
/// means `sum a·w` needs no activation-zero-point correction at finish time.
/// A zero row gets scale 1.0; its codes are all zero, so the scale is moot.
pub fn quantizeInto(comptime T: type, dst: []i8, a: []align(1) const T) f64 {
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
pub fn dotInt(comptime len: usize, qa: []const i8, b: []align(1) const i8) i32 {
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
pub inline fn narrowF64(comptime T: type, v: f64) T {
    return if (comptime T == f64) v else @floatCast(v);
}

/// Widen one activation element from the compute domain into the accumulator.
/// Exact for f16/bf16→f32 and for f32→f64; the only loss was the rounding that
/// put it in the narrow domain in the first place.
pub inline fn widenAct(comptime K: type, v: K.ActT) K.A {
    return switch (K.act) {
        .f32 => if (comptime K.A == f32) v else @floatCast(v),
        .f16 => @floatCast(v),
        .bf16 => @floatCast(@as(f32, @bitCast(@as(u32, v) << 16))),
        else => @compileError("widenAct: an activation domain of f64 or i8 has its own path"),
    };
}

/// [`widenAct`] over one SIMD lane group.
pub inline fn widenActVec(comptime K: type, v: @Vector(SIMD_VL, K.ActT)) @Vector(SIMD_VL, K.A) {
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
pub fn castInto(comptime T: type, comptime K: type, dst: []K.ActT, a: []align(1) const T) void {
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
/// and dequantize once for the whole row.
///
/// The dequantization matters when the weight codec is scaled: [`Quant.decode`]
/// yields the raw *code* for an integer element, so the sum above is still in
/// code units. The wide path finishes that with `K.finish` after `dotCore`; this
/// function has to do the same, or a quantized weight silently contracts
/// unscaled — which is why a narrow compute domain was refused on a scaled codec
/// until this existed. For a float codec `decode` is already the true value and
/// `finish` is the identity, so nothing changes there.
///
/// Unlike the f64 path, a f32 accumulator makes the result depend on the
/// summation order — that is the price of the wider lanes, and the reason the
/// integer interior (exact) is the only one that stays bit-reproducible.
pub fn dotNarrow(comptime len: usize, comptime K: type, qa: []align(1) const K.ActT, b: []align(1) const K.W) K.A {
    const s = if (len < SIMD_MIN_K or SIMD_VL <= 1) blk: {
        var acc: K.A = 0.0;
        for (0..len) |p| acc += widenAct(K, qa[p]) * K.decode(b[p]);
        break :blk acc;
    } else blk: {
        var acc: @Vector(SIMD_VL, K.A) = @splat(0.0);
        var p: usize = 0;
        while (p + SIMD_VL <= len) : (p += SIMD_VL) {
            const av = widenActVec(K, @as(@Vector(SIMD_VL, K.ActT), qa[p..][0..SIMD_VL].*));
            const bv = K.decodeVec(b[p..][0..SIMD_VL].*);
            acc = @mulAdd(@Vector(SIMD_VL, K.A), av, bv, acc);
        }
        var tail: K.A = @reduce(.Add, acc);
        while (p < len) : (p += 1) tail += widenAct(K, qa[p]) * K.decode(b[p]);
        break :blk tail;
    };
    if (comptime !K.scaled) return s;
    return finishNarrow(K, s, qa);
}

/// Apply a codec's dequantization to a narrow-activation contraction result.
///
/// `qa` is the activation row the contraction consumed: the affine zero-point
/// term needs `sum(activation)`, and a symmetric codec ignores it. Every caller
/// that accumulates `widenAct * decode` by hand (the strided gemm row) has to
/// finish through here too, or it drops the scale exactly as [`dotNarrow`] used
/// to.
pub inline fn finishNarrow(comptime K: type, s: K.A, qa: []align(1) const K.ActT) K.A {
    if (comptime !K.scaled) return s;
    const a_sum: K.A = if (comptime K.affine) blk: {
        var acc: K.A = 0.0;
        for (qa) |v| acc += widenAct(K, v);
        break :blk acc;
    } else 0.0;
    return K.finish(s, a_sum);
}

