// Zig unit tests for the *generic* dimensions of the kernels: the workspace
// element `T`, and the weight codecs.
//
// The other test files cover kernels as the shipped graph uses them — every
// fixture declares `act = .f64` and `ws = .f64`, so `zig build test` typechecks
// only that one instantiation. This file sweeps the dimensions those fixtures
// leave at their defaults:
//
//   1. **workspace element** — `T` is now the first parameter of every kernel
//      (f64/f32/f16), and nothing proved a narrow `T` works at all;
//   2. **float storage codecs** — f16 was covered elsewhere, bf16 was covered
//      nowhere in Zig (it has no Zig type: it is `u16` + a shift);
//   3. **integer codecs** — `Q8` (symmetric), `Q8A` (affine) and `Q8x8` (int8
//      interior) were Python-only, so the Zig side of the same arithmetic had
//      no counterexample to drift against.
//
// Every bound here is derived from the encoding's rounding rule rather than
// tuned against measured output, and every "exact" assertion uses dyadic data
// that is representable in the narrow element — so a failure means the kernel
// changed, not that the fixture got unlucky.
//
// The `linalg` module re-exports the codec constructors, so this file needs no
// second import (`runtime/build.zig` wires `linalg` as the module's only named
// import, the same convention as tests/linalg.zig).

const std = @import("std");
const la = @import("linalg");

/// Unit roundoff (half an ulp) of a float element: f32 has a 24-bit significand,
/// f16 an 11-bit one, bf16 an 8-bit one, f64 a 53-bit one. `eps/2`, so the
/// relative error of one correctly-rounded operation is bounded by it.
fn unitRoundoff(comptime T: type) f64 {
    return switch (T) {
        f64 => 0x1p-53,
        f32 => 0x1p-24,
        f16 => 0x1p-11,
        else => @compileError("unitRoundoff: no model for " ++ @typeName(T)),
    };
}

/// Forward error bound for a length-`k` dot product evaluated in element `T`.
///
/// Two contributions, both from the rounding rule: the operands round into `T`
/// on the way in (one `u` each), and `k` products plus `k-1` additions each
/// round once. `(k + 2) * u` covers the count with a term to spare, scaled by
/// `sum |a_i b_i|` — the standard absolute-error form, which also holds when
/// the terms cancel.
fn dotBound(comptime T: type, k: usize, sum_abs: f64) f64 {
    return @as(f64, @floatFromInt(k + 2)) * unitRoundoff(T) * sum_abs;
}

// ─── 1. the workspace element ────────────────────────────────────────────────
//
// `T` is what every value in the VM's buffer is stored as, so these are the
// kernels' innermost loops, swept. Dyadic data (powers of two, small integers)
// is exact in all three elements, so the narrow instantiations must agree with
// the f64 one *bit for bit* — a cheap, unambiguous assertion that the arithmetic
// did not change with the type.

test "workspace element: matvec at f32 and f16 is exact on dyadic data" {
    // out[j] = sum_k W[j,k] * v[k]; every partial sum and product is a dyadic
    // rational well inside f16's normal range, so nothing rounds.
    const w = [_]f64{ 1.0, 0.5, -0.25, 2.0 };
    const want = [2]f64{ 4.0, 7.5 };

    inline for (.{ f32, f16 }) |T| {
        const v = [2]T{ 2.0, 4.0 };
        const out = la.matvec(T, 2, 2, f64, &w, &v);
        for (want, out) |expect, got| {
            try std.testing.expectEqual(expect, @as(f64, got));
        }
    }
}

test "workspace element: relu clips identically at f32 and f16" {
    inline for (.{ f64, f32, f16 }) |T| {
        const a = [4]T{ -1.5, 0.0, 2.25, -0.5 };
        var dst: [4]T = undefined;
        la.reluInto(T, &dst, 4, &a);
        try std.testing.expectEqual(@as(T, 0.0), dst[0]);
        try std.testing.expectEqual(@as(T, 0.0), dst[1]);
        try std.testing.expectEqual(@as(T, 2.25), dst[2]);
        try std.testing.expectEqual(@as(T, 0.0), dst[3]);
    }
}

test "workspace element: a non-dyadic dot stays inside the forward error bound" {
    // Decimal literals are not representable in any of the three elements, so
    // this measures real rounding rather than exact arithmetic. The bound is
    // per element, so it tightens as T widens — the assertion that fails if a
    // narrow kernel silently accumulates in the wrong type.
    const w = [_]f64{ 0.1, 0.2, 0.3 };
    const exact = 0.1 * 0.7 + 0.2 * 0.11 + 0.3 * 0.9;
    const sum_abs = 0.1 * 0.7 + 0.2 * 0.11 + 0.3 * 0.9;

    inline for (.{ f32, f16 }) |T| {
        const v = [3]T{ 0.7, 0.11, 0.9 };
        const got = la.dot(T, 3, f64, &v, &w);
        try std.testing.expectApproxEqAbs(exact, got, dotBound(T, 3, sum_abs));
    }
    // Control: at f64 the same expression is at worst a couple of ulp.
    const v64 = [3]f64{ 0.7, 0.11, 0.9 };
    try std.testing.expectApproxEqAbs(exact, la.dot(f64, 3, f64, &v64, &w), 1e-15);
}

// ─── 2. float storage codecs ─────────────────────────────────────────────────

test "bf16 storage: the top half of an f32 is a lossless round trip on dyadic values" {
    // bf16 is f32 with the low 16 mantissa bits dropped, so for a value with at
    // most 8 significand bits the truncation is exact and decode must return it
    // unchanged. `Quant.decode` shifts back up by 16 into an f32 bit pattern.
    inline for (.{ 1.0, 2.0, 0.5, -0.25, 3.5 }) |v| {
        const bits: u16 = @truncate(@as(u32, @bitCast(@as(f32, v))) >> 16);
        const back = la.BF16.decode(bits);
        try std.testing.expectEqual(@as(f64, v), @as(f64, back));
    }
}

test "bf16 storage: a dot with bf16 weights stays inside the bf16 bound" {
    // Only the *storage* is narrow here: the BF16 codec's accumulator is f64
    // (`QSpec.acc` defaults to `.f64` and nothing rewrites it), so the weight
    // rounding at 2^-8 is the entire error budget and the accumulation
    // contributes nothing measurable. That is the difference from
    // `compute = bf16`, where the activation rounds too and the accumulator is
    // an f32.
    const w_exact = [_]f64{ 0.1, -0.2, 0.3, 0.4 };
    const v = [_]f64{ 1.5, -2.0, 0.75, 3.0 };

    var w_bf16: [4]u16 = undefined;
    var sum_abs: f64 = 0.0;
    for (w_exact, 0..) |w, i| {
        // Round-to-nearest via the f32 cast: bf16's 8 significand bits are a
        // truncation of the f32 pattern, so take the top half of the rounded f32.
        w_bf16[i] = @truncate(@as(u32, @bitCast(@as(f32, @floatCast(w)))) >> 16);
        sum_abs += @abs(w * v[i]);
    }

    const want = 0.1 * 1.5 + (-0.2) * (-2.0) + 0.3 * 0.75 + 0.4 * 3.0;
    const got = la.dot(f64, 4, la.BF16, &v, &w_bf16);
    // u_bf16 = 2^-8, one `u` per operand rounding plus the (f64, negligible)
    // accumulation count. Asserting it also fails for the *wider* elements is
    // the point: f32's 2^-24 would be four orders too tight.
    try std.testing.expectApproxEqAbs(want, got, dotBound(f32, 4, sum_abs) * 0x1p16);
    try std.testing.expectApproxEqAbs(want, got, 6.0 * 0x1p-8 * sum_abs);
}

test "bf16 storage: f16 and bf16 are distinct encodings of the same value" {
    // Guards against a codec mix-up: 0.100000001490116... has different bits in
    // the two formats, so decoding one as the other must not agree.
    const v: f32 = 0.1;
    const as_bf16: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
    const as_f16: f16 = @floatCast(v);
    try std.testing.expect(@as(f64, la.BF16.decode(as_bf16)) != @as(f64, la.F16.decode(as_f16)));
}

// ─── 3. integer codecs ───────────────────────────────────────────────────────
//
// All dyadic scales below are powers of two or integers, so the dequantization
// is exact and the assertions are equalities rather than bounds — a failure is
// a change in the arithmetic, not a tolerance that moved.

test "Q8 symmetric: the scale is applied once per contraction" {
    const Q8 = la.Q8(0.5);
    const codes = [_]i8{ 5, -2, 10 };
    const a = [_]f64{ 1.0, 2.0, 0.5 };
    // sum a*q = 5 - 4 + 5 = 6, times s = 0.5.
    try std.testing.expectEqual(@as(f64, 3.0), la.dot(f64, 3, Q8, &a, &codes));
}

test "Q8A affine: finish subtracts zero * a_sum" {
    const Q8A = la.Q8A(0.5, 3);
    const codes = [_]i8{ 5, -2, 10 };
    const a = [_]f64{ 1.0, 2.0, 0.5 };
    // sum a*(q - 3) = 1*2 + 2*(-5) + 0.5*7 = 2 - 10 + 3.5 = -4.5, times 0.5.
    try std.testing.expectEqual(@as(f64, -2.25), la.dot(f64, 3, Q8A, &a, &codes));

    // The identity the kernel relies on, checked directly: the affine result
    // equals the symmetric one minus zero * sum(a), all scaling aside.
    const sym = la.dot(f64, 3, la.Q8(0.5), &a, &codes);
    const sum_a: f64 = a[0] + a[1] + a[2];
    try std.testing.expectEqual(-2.25, 0.5 * (sym / 0.5 - 3.0 * sum_a));
}

test "a scaled codec under a narrow activation still dequantizes" {
    // The regression guard for the pair `weight_encoding = q8` +
    // `compute = f16`: `decode()` returns the raw *code* for an integer element
    // and the scale is applied once per contraction by `finish`, so the narrow
    // path (`dotNarrow`) has to finish the row itself. Without that it returns
    // the contraction in code units — a factor of `1/scale`, not a rounding —
    // and every q8 weight goes dequantized-but-unscaled. The scale here is a
    // power of two so the expected value is exact and a missing finish shows up
    // as a doubled result rather than as an arguable error bar.
    const Q8n = la.Act(la.Q8(0.5), .f32);
    const codes = [_]i8{ 4, -6, 10, 2 };
    const a = [_]f64{ 1.0, 0.5, -0.25, 2.0 };
    // sum a*code = 4 - 3 - 2.5 + 4 = 2.5, times the 0.5 scale = 1.25.
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), la.dot(f64, 4, Q8n, &a, &codes), 1e-6);

    // The fused 8-bit codec reaches the same arithmetic through the integer
    // interior's `finishInt`, so the two spellings must agree.
    const Q8x8n = la.Act(la.Q8x8(0.5), .f32);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), la.dot(f64, 4, Q8x8n, &a, &codes), 1e-6);
}

test "an affine codec under a narrow activation subtracts the zero point" {
    // The affine twin of the test above: `finish` is `scale * (s - zero*a_sum)`,
    // so the narrow path needs `sum(activation)` as well as the scale. Treating
    // an affine codec as symmetric would answer 0.5*10 = 5.0 instead of 3.0.
    const Q8An = la.Act(la.Q8A(0.5, 2), .f16);
    const codes = [_]i8{ 4, 6 };
    const a = [_]f64{ 1.0, 1.0 };
    // s = 4 + 6 = 10, a_sum = 2, zero = 2: 0.5 * (10 - 2*2) = 3.0.
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), la.dot(f64, 2, Q8An, &a, &codes), 1e-6);
}

test "Q8x8 below the interior floor: a short contraction decodes instead" {
    // `dot` runs the integer interior only at `len >= I8_MIN_K` (32): the
    // two-pass activation prologue cannot pay for itself below that, so a short
    // contraction sweeps the *decoded* weights in f64 instead. The two
    // encodings must therefore agree exactly here — this pins the cutover, so a
    // changed floor shows up as a failure rather than as a quietly different
    // (but still reasonable-looking) result.
    const codes = [_]i8{ 5, -2, 10 };
    const a = [_]f64{ 1.0, 2.0, 0.5 };
    try std.testing.expectEqual(
        la.dot(f64, 3, la.Q8(0.5), &a, &codes),
        la.dot(f64, 3, la.Q8x8(0.5), &a, &codes),
    );
}

test "Q8x8 integer interior: requantizes once, inside the int8 bound" {
    // Above the floor the activation IS quantized: peak-scaled to i8, both
    // operands multiplied into an exact i32 accumulator, one requantization to
    // the f64 boundary. The values are chosen so the activation step does not
    // divide evenly — `a_i / a_s` is non-integral for every element — which is
    // what makes the interior's error observable at all.
    const Q8x8 = la.Q8x8(0.5);

    var codes: [32]i8 = undefined;
    var a: [32]f64 = undefined;
    var sum_a: f64 = 0.0;
    for (0..32) |i| {
        codes[i] = 3;
        a[i] = 1.0 + 0.5 * @as(f64, @floatFromInt(i));
        sum_a += a[i];
    }

    const want = 0.5 * 3.0 * sum_a; // the exact product
    const got = la.dot(f64, 32, Q8x8, &a, &codes);

    // Same form as the Python fidelity suite's q8x8 bound — the point of
    // testing it on this side is that two independent statements of one bound
    // have to agree: |x|·dW + |W|·dA + k·dW·dA, both roundings half a step.
    const s = 0.5;
    const a_s = a[31] / 127.0; // peak |a| / 127
    const sum_abs_w = s * 3.0 * 32.0; // the decoded weight magnitudes
    const bound = 0.5 * s * sum_a + 0.5 * a_s * sum_abs_w + 32.0 * 0.25 * s * a_s;

    try std.testing.expectApproxEqAbs(want, got, bound);
    // The activation step is real money, not a footnote: if the interior
    // returned the exact product then the rounding path was never exercised and
    // the bound above proves nothing.
    try std.testing.expect(@abs(got - want) > 0.0);
}

test "Q8x8 is rejected as a non-int8 pairing and accepted as one" {
    // The comptime guards in `Quant` are the contract: an int8 activation needs
    // int8 weights, and an affine codec has no activation zero point. The
    // Python suite pins the second rule end to end (it is a build failure);
    // here we pin the type-level facts the build failure rests on.
    try std.testing.expect(la.Q8x8(0.5).int8);
    try std.testing.expect(!la.Q8(0.5).int8);
    try std.testing.expectEqual(la.Elem.i8, la.Q8x8(0.5).act);
    try std.testing.expectEqual(la.Elem.f64, la.Q8(0.5).act);
}

// ─── 4. the domain rewrite that keeps f64 graphs unchanged ───────────────────

test "Act is the identity at f64 and rewrites every other domain" {
    // `Act(C, .f64)` returns `C` itself rather than an equivalent codec — that
    // identity is what lets a graph that asks for no narrow compute compile to
    // exactly the kernel it always did, so it is asserted as a type equality.
    try std.testing.expect(la.Act(la.F64, .f64) == la.F64);
    try std.testing.expect(la.Act(la.BF16, .f64) == la.BF16);

    // A narrow domain rewrites the activation element and leaves the storage
    // encoding alone: bf16 weights under f16 compute are still u16 storage.
    const Narrow = la.Act(la.BF16, .f16);
    try std.testing.expectEqual(la.Elem.bf16, Narrow.spec.elem);
    try std.testing.expectEqual(la.Elem.f16, Narrow.act);
    try std.testing.expectEqual(u16, Narrow.W);
    try std.testing.expectEqual(f16, Narrow.ActT);

    // The accumulator follows the "one notch wider" rule.
    try std.testing.expectEqual(la.AccT.f32, Narrow.spec.acc);
}
