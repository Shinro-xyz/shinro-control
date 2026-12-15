// Zig unit tests for runtime/linalg.zig.
//
// Coverage: matmul / matvec / vecmat against hand-computed numpy-verified
// cases, and inv round-trips (inv(A) @ A == I) matching the tolerance the
// linalg.zig header promises (atol 1e-12).
//
// The `linalg` module is exposed by runtime/build.zig via the test module's
// `imports`; we don't @import("../linalg.zig") because Zig forbids imports
// outside a module's root path.

const std = @import("std");
const la = @import("linalg");

test "matmul 2x2" {
    const a = [_]f64{ 1, 2, 3, 4 };
    const b = [_]f64{ 5, 6, 7, 8 };
    const r = la.matmul(f64, 2, 2, 2, &a, &b);
    try std.testing.expectEqual([_]f64{ 19, 22, 43, 50 }, r);
}

test "matmul 3x3" {
    const a = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 10 };
    const b = [_]f64{ 2, 0, 1, 1, 3, 0, 0, 1, 4 };
    const r = la.matmul(f64, 3, 3, 3, &a, &b);
    try std.testing.expectEqual([_]f64{ 4, 9, 13, 13, 21, 28, 22, 34, 47 }, r);
}

test "matmul (m,k)@(k,n) with a wide n: SIMD columns + scalar tail" {
    // n = 19 >= any suggested f64 width here: it exercises the vectorized
    // column sweep (n_full) AND the `n % SIMD_VL` scalar tail. All operands are
    // small integers, exact in f64, so the fused (@mulAdd) vector path and the
    // plain scalar reference must agree bit-for-bit.
    const m = 3;
    const k = 5;
    const n = 19;
    var a: [m * k]f64 = undefined;
    var b: [k * n]f64 = undefined;
    for (&a, 0..) |*x, i| x.* = @floatFromInt(@as(isize, @intCast((i * 7) % 11)) - 5);
    for (&b, 0..) |*x, i| x.* = @floatFromInt(@as(isize, @intCast((i * 3) % 7)) - 3);
    var want: [m * n]f64 = undefined;
    for (0..m) |i| {
        for (0..n) |j| {
            var s: f64 = 0.0;
            for (0..k) |p| s += a[i * k + p] * b[p * n + j];
            want[i * n + j] = s;
        }
    }
    const got = la.matmul(f64, m, k, n, &a, &b);
    try std.testing.expectEqualSlices(f64, &want, &got);
}

test "matvec: (m,k) @ (k,) -> (m,)" {
    const m = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const v = [_]f64{ 2, 1, 3 };
    const r = la.matvec(f64, 2, 3, f64, &m, &v);
    try std.testing.expectEqual([_]f64{ 13, 31 }, r);
}

test "vecmat: (k,) @ (k,n) -> (n,)" {
    const v = [_]f64{ 1, 2, 3 };
    const m = [_]f64{ 1, 2, 3, 4, 2, 3, 1, 0, 1, 0, 2, 1 };
    const r = la.vecmat(f64, 3, 4, &v, &m);
    try std.testing.expectEqual([_]f64{ 8, 8, 11, 7 }, r);
}

test "vecmat wide n: SIMD columns + scalar tail" {
    // Same blind spot as matmul: the 3x4 case above has n < SIMD_VL. n = 19
    // drives the vectorized column sweep plus the `n % SIMD_VL` scalar tail.
    const k = 5;
    const n = 19;
    var v: [k]f64 = undefined;
    var b: [k * n]f64 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt(@as(isize, @intCast((i * 5) % 9)) - 4);
    for (&b, 0..) |*x, i| x.* = @floatFromInt(@as(isize, @intCast((i * 3) % 7)) - 3);
    var want: [n]f64 = undefined;
    for (0..n) |j| {
        var s: f64 = 0.0;
        for (0..k) |p| s += v[p] * b[p * n + j];
        want[j] = s;
    }
    const got = la.vecmat(f64, k, n, &v, &b);
    try std.testing.expectEqualSlices(f64, &want, &got);
}

test "inv round-trips 2x2: inv(A) @ A == I" {
    const a = [_]f64{ 4, 7, 2, 6 };
    const ai = la.inv(2, &a);
    const r = la.matmul(f64, 2, 2, 2, &ai, &a);
    for (0..2) |i| {
        for (0..2) |j| {
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, r[i * 2 + j], 1e-12);
        }
    }
}

test "inv round-trips 3x3: inv(A) @ A == I" {
    const a = [_]f64{ 2, 1, 0, 1, 3, 1, 0, 1, 2 };
    const ai = la.inv(3, &a);
    const r = la.matmul(f64, 3, 3, 3, &ai, &a);
    for (0..3) |i| {
        for (0..3) |j| {
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, r[i * 3 + j], 1e-12);
        }
    }
}

test "cholesky 2x2: lower-triangular L with L @ L.T == A" {
    const a = [_]f64{ 4, 2, 2, 3 };
    const l = la.cholesky(2, &a);
    // hand-computed: [[2, 0], [1, sqrt(2)]]
    try std.testing.expectEqual(@as(f64, 2.0), l[0]);
    try std.testing.expectEqual(@as(f64, 0.0), l[1]);
    try std.testing.expectEqual(@as(f64, 1.0), l[2]);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 2.0)), l[3], 1e-12);
    // L @ L.T reconstructs A (L.T of a flat lower-triangular L is [l0, l2, l1, l3]).
    const lt = [_]f64{ l[0], l[2], l[1], l[3] };
    const r = la.matmul(f64, 2, 2, 2, &l, &lt);
    for (0..4) |i| try std.testing.expectApproxEqAbs(a[i], r[i], 1e-12);
}

test "cholesky 3x3: exact integer factor" {
    const a = [_]f64{ 25, 15, -5, 15, 18, 0, -5, 0, 11 };
    const l = la.cholesky(3, &a);
    try std.testing.expectEqual([_]f64{ 5, 0, 0, 3, 3, 0, -1, 1, 3 }, l);
}

test "cholesky 2x2 with an off-diagonal reconstructs A" {
    const a = [_]f64{ 2.0, 0.8, 0.8, 1.5 };
    const l = la.cholesky(2, &a);
    // lower-triangular
    try std.testing.expectEqual(@as(f64, 0.0), l[1]);
    const lt = [_]f64{ l[0], l[2], l[1], l[3] };
    const r = la.matmul(f64, 2, 2, 2, &l, &lt);
    for (0..4) |i| try std.testing.expectApproxEqAbs(a[i], r[i], 1e-12);
}

test "relu clips negatives to 0" {
    const a = [_]f64{ -1, 0, 0.5, 2 };
    const r = la.relu(f64, 4, &a);
    try std.testing.expectEqual([_]f64{ 0, 0, 0.5, 2 }, r);
}

test "exp matches e^x on 0, 1, -1" {
    const a = [_]f64{ 0, 1, -1 };
    const r = la.elementwise_exponential(f64, 3, &a);
    try std.testing.expectApproxEqAbs(1.0, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(2.718281828459045, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.36787944117144233, r[2], 1e-12);
}

test "tanh saturates at +-1" {
    const a = [_]f64{ 0, 1, -1 };
    const r = la.tanh(f64, 3, &a);
    try std.testing.expectApproxEqAbs(0.0, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.7615941559557649, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(-0.7615941559557649, r[2], 1e-12);
}

test "sigmoid matches the logistic function" {
    const a = [_]f64{ 0, 1, -1 };
    const r = la.sigmoid(f64, 3, &a);
    try std.testing.expectApproxEqAbs(0.5, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.7310585786300049, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.2689414213699951, r[2], 1e-12);
}

test "softmax_rows normalizes each row over the last axis" {
    // Row 0: [0, ln3] -> [1/4, 3/4]; row 1: [0, 0] -> [1/2, 1/2].
    const a = [_]f64{ 0, @log(3.0), 0, 0 };
    const r = la.softmax_rows(f64, 2, 2, &a);
    try std.testing.expectApproxEqAbs(0.25, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.75, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.5, r[2], 1e-12);
    try std.testing.expectApproxEqAbs(0.5, r[3], 1e-12);
}

test "softmax_rows is stable on large values" {
    // [1000, 999] shifts to [0, -1]; the ratio is that of [1, e^-1].
    const a = [_]f64{ 1000, 999 };
    const r = la.softmax_rows(f64, 1, 2, &a);
    try std.testing.expectApproxEqAbs(0.7310585786300049, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.2689414213699951, r[1], 1e-12);
}

test "gelu tanh approximation matches known values" {
    // 0.5x(1+tanh(sqrt(2/pi)(x + 0.044715 x^3))).
    const a = [_]f64{ 0, 1, -1, 4, 8 };
    const r = la.gelu(f64, 5, &a);
    try std.testing.expectApproxEqAbs(0.0, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.8411919906082768, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(-0.1588080093917233, r[2], 1e-12);
    try std.testing.expectApproxEqAbs(3.9999297540518075, r[3], 1e-12);
    // Large positive input saturates to identity.
    try std.testing.expectApproxEqAbs(8.0, r[4], 1e-12);
}

test "elu matches the definition" {
    const a = [_]f64{ -2, -1, 0, 1, 2 };
    const r = la.elu(f64, 5, 1.0, &a);
    try std.testing.expectApproxEqAbs(-0.8646647167633873, r[0], 1e-12); // e^-2 - 1
    try std.testing.expectApproxEqAbs(-0.6321205588285577, r[1], 1e-12); // e^-1 - 1
    try std.testing.expectApproxEqAbs(0.0, r[2], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, r[3], 1e-12);
    try std.testing.expectApproxEqAbs(2.0, r[4], 1e-12);
}

test "elu honors alpha on the negative branch" {
    const a = [_]f64{ -1, 1 };
    const r = la.elu(f64, 2, 0.5, &a);
    try std.testing.expectApproxEqAbs(0.5 * (std.math.exp(-1.0) - 1.0), r[0], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, r[1], 1e-12);
}

test "argmax returns index of max" {
    const a = [_]f64{ 0.2, 0.7, 0.1 };
    try std.testing.expectEqual(@as(usize, 1), la.argmax(f64, 3, &a));
}

test "argmax breaks ties to first occurrence" {
    const a = [_]f64{ 1.5, 1.5, 0.3 };
    try std.testing.expectEqual(@as(usize, 0), la.argmax(f64, 3, &a));
}

test "onehot places 1.0 at idx" {
    const r = la.onehot(f64, 5, 2);
    try std.testing.expectEqual([_]f64{ 0, 0, 1, 0, 0 }, r);
}

test "sin_vec matches sin of known angles" {
    const a = [_]f64{ 0, 1.5707963267948966, 3.141592653589793 };
    const r = la.sin_vec(f64, 3, &a);
    try std.testing.expectApproxEqAbs(0.0, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, r[2], 1e-12);
}

test "cos_vec matches cos of known angles" {
    const a = [_]f64{ 0, 1.5707963267948966, 3.141592653589793 };
    const r = la.cos_vec(f64, 3, &a);
    try std.testing.expectApproxEqAbs(1.0, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(-1.0, r[2], 1e-12);
}

// gemm: Y = alpha*(A@B') + beta*C. A is (m,k); B is (k,n), or (n,k) with
// transB (torch nn.Linear layout, read by striding). C broadcasts per c_len:
// 1 = scalar, n = (n,) row, otherwise full (m,n). Values below are exact in
// f64, so expectEqual is safe.

test "gemm transB=1 with (n,) bias" {
    const a = [_]f64{ 1, 2, 3 }; // (m=1, k=3)
    const w = [_]f64{ 1, 2, 3, 4, 5, 6 }; // (n=2, k=3)
    const c = [_]f64{ 0.5, -0.5 };
    const r = la.gemm(f64, 1, 3, 2, 1.0, 1.0, true, f64, &a, &w, &c, 2);
    try std.testing.expectEqual([_]f64{ 14.5, 31.5 }, r);
}

test "gemm transB=0 with scalar (zero) bias" {
    const a = [_]f64{ 1, 2, 3 };
    const w = [_]f64{ 1, 2, 3, 4, 5, 6 }; // (k=3, n=2)
    const c = [_]f64{0.0};
    const r = la.gemm(f64, 1, 3, 2, 1.0, 1.0, false, f64, &a, &w, &c, 1);
    try std.testing.expectEqual([_]f64{ 22, 28 }, r);
}

test "gemm applies alpha and beta" {
    const a = [_]f64{ 1, 2, 3 };
    const w = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const c = [_]f64{ 0.5, -0.5 };
    const r = la.gemm(f64, 1, 3, 2, 0.5, 2.0, true, f64, &a, &w, &c, 2);
    try std.testing.expectEqual([_]f64{ 8, 15 }, r);
}

test "gemm 2-D activation (m,k) @ (n,k)'.T" {
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // (m=2, k=3)
    const w = [_]f64{ 1, 2, 3, 4, 5, 6 }; // (n=2, k=3)
    const c = [_]f64{0.0};
    const r = la.gemm(f64, 2, 3, 2, 1.0, 1.0, true, f64, &a, &w, &c, 1);
    try std.testing.expectEqual([_]f64{ 14, 32, 32, 77 }, r);
}

test "gemm broadcasts a full (m,n) bias" {
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // (m=2, k=3)
    const w = [_]f64{ 1, 2, 3, 4, 5, 6 }; // (n=2, k=3)
    const c = [_]f64{ 1, 1, 2, 2 }; // (m=2, n=2)
    const r = la.gemm(f64, 2, 3, 2, 1.0, 1.0, true, f64, &a, &w, &c, 4);
    try std.testing.expectEqual([_]f64{ 15, 33, 34, 79 }, r);
}

test "gemm vector path is exact for a power-of-two contraction" {
    // k = 16 is >= SIMD_MIN_K on every target, so this drives the @Vector dot.
    // Powers of two sum exactly in any order, so the vector path's reduction
    // reordering cannot show up here — it pins the path's correctness without
    // a tolerance (the policy oracle covers the ~1e-15 reordering).
    const p2 = [_]f64{ 1, 2, 4, 8 };
    var a: [16]f64 = undefined;
    var b: [16]f64 = undefined;
    for (0..16) |i| {
        a[i] = 1.0;
        b[i] = p2[i % 4];
    }
    const c = [_]f64{0.0};
    const r = la.gemm(f64, 1, 16, 1, 1.0, 1.0, true, f64, &a, &b, &c, 1);
    // sum_{i=0..15} 2^(i%4) = 4 * (1+2+4+8) = 60
    try std.testing.expectEqual(@as(f64, 60.0), r[0]);
}

test "matvec vector path is exact for a power-of-two contraction" {
    // k = 16 >= SIMD_MIN_K drives the @Vector dot inside matvec — the recurrent
    // cells' contraction (x·Wᵀ / h·Rᵀ). Powers of two sum exactly in any order.
    const p2 = [_]f64{ 1, 2, 4, 8 };
    var a: [32]f64 = undefined; // (m=2, k=16)
    var v: [16]f64 = undefined;
    for (0..16) |i| {
        v[i] = p2[i % 4];
        a[i] = 1.0; // row 0
        a[16 + i] = 2.0; // row 1
    }
    const r = la.matvec(f64, 2, 16, f64, &a, &v);
    try std.testing.expectEqual([_]f64{ 60.0, 120.0 }, r);
}

test "gemm with f32 weights matches the f64 path" {
    // The weight element type is inferred; f32 weights are widened per lane, so
    // both the scalar (k=3) and vector (k=16) paths must reproduce the f64
    // result exactly.
    const a = [_]f64{ 1, 2, 3 };
    const w64 = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const w32 = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const c = [_]f64{ 0.5, -0.5 };
    try std.testing.expectEqual(
        la.gemm(f64, 1, 3, 2, 1.0, 1.0, true, f64, &a, &w64, &c, 2),
        la.gemm(f64, 1, 3, 2, 1.0, 1.0, true, f32, &a, &w32, &c, 2),
    );
    // Powers of two sum exactly in any order, so the k=16 vector path is exact.
    const p2 = [_]f64{ 1, 2, 4, 8 };
    var a16: [16]f64 = undefined;
    var w64_16: [16]f64 = undefined;
    var w32_16: [16]f32 = undefined;
    for (0..16) |i| {
        a16[i] = 1.0;
        w64_16[i] = p2[i % 4];
        w32_16[i] = @floatCast(p2[i % 4]);
    }
    const one = [_]f64{0.0};
    try std.testing.expectEqual(
        la.gemm(f64, 1, 16, 1, 1.0, 1.0, true, f64, &a16, &w64_16, &one, 1),
        la.gemm(f64, 1, 16, 1, 1.0, 1.0, true, f32, &a16, &w32_16, &one, 1),
    );
}

// layernorm_rows: last-axis normalization over (rows, cols) = (samples,
// features). Biased variance, rstd = 1/sqrt(var + eps).

test "layernorm_rows normalizes each row over the last axis" {
    // Rows [1,2,3] and [4,5,6] share the same spread, so both rows map to
    // [-rstd, 0, rstd] with rstd = 1/sqrt(2/3 + eps). The second row is the
    // regression guard for the old in-loop `return out;`, which left every
    // row after the first undefined.
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const scale = [_]f64{ 1, 1, 1 };
    const bias = [_]f64{ 0, 0, 0 };
    const r = la.layernorm_rows(f64, 2, 3, &a, &scale, &bias, 1e-5);
    const rstd = 1.0 / std.math.sqrt(2.0 / 3.0 + 1e-5);
    try std.testing.expectApproxEqAbs(-rstd, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(rstd, r[2], 1e-12);
    try std.testing.expectApproxEqAbs(-rstd, r[3], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, r[4], 1e-12);
    try std.testing.expectApproxEqAbs(rstd, r[5], 1e-12);
}

test "layernorm_rows applies scale and bias to a single row" {
    // A 1-D vector is one row: rows=1, cols=n. out = (x - mean) * rstd * scale + bias.
    const a = [_]f64{ 1, 2, 3 };
    const scale = [_]f64{ 2, 3, 4 };
    const bias = [_]f64{ 0.5, -0.5, 1.0 };
    const r = la.layernorm_rows(f64, 1, 3, &a, &scale, &bias, 1e-5);
    const rstd = 1.0 / std.math.sqrt(2.0 / 3.0 + 1e-5);
    try std.testing.expectApproxEqAbs(-1.0 * rstd * 2.0 + 0.5, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0 * rstd * 3.0 - 0.5, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(1.0 * rstd * 4.0 + 1.0, r[2], 1e-12);
}

test "layernorm_rows of a constant row is exactly the bias (eps floor)" {
    // var = 0, so (x - mean) = 0 annihilates the rstd term and eps keeps rstd
    // finite: the normalized value is exactly the bias.
    const a = [_]f64{ 5, 5, 5 };
    const scale = [_]f64{ 2, 3, 4 };
    const bias = [_]f64{ 0.5, -0.5, 1.0 };
    const r = la.layernorm_rows(f64, 1, 3, &a, &scale, &bias, 1e-5);
    try std.testing.expectEqual([_]f64{ 0.5, -0.5, 1.0 }, r);
}

// ─── recurrent cells ──────────────────────────────────────────────────────
// Reference vectors are the ONNX formulas evaluated in f64 (and validated
// against onnxruntime to ~1e-7 on real HF policies + synthetic nodes):
// H=2, I=3, random weights from seed 5. Values are irrational (sigmoid/tanh),
// so expectApproxEqAbs at 1e-12.

const rc_x = [_]f64{ -0.4009657126267237, -0.66217949781407248, -0.12418081104762427 };
const rc_h = [_]f64{ 0.21022261903276074, 0.56802326624482136 };
const rc_c = [_]f64{ 0.054853199660904094, -0.27632366026811622 };

const rc_Wl = [_]f64{
    -0.39239017767213918, 0.37437288536729557,  0.81739152147928873,
    0.13638438792236088,  -0.61666433201538584, -0.47913260271804436,
    0.80000954449955575,  0.1014412202543042,   -0.86606742121979241,
    -0.041848096408512905, -0.58161298672237427, -0.31464404703077725,
    -0.24400291163842872, -0.35665668581612181, 0.27668923517664473,
    -0.031542985962644578, -0.29471562901630238, 0.20481891327855847,
    0.41492765353066197,  -0.8215116857028385,  -0.12836506318274701,
    -0.49037367802200627, -0.086577612431016027, -0.64470937337692935,
};
const rc_Rl = [_]f64{
    0.010345197018795599,  -0.018942870522034114, -0.15216887547924449, -0.52396325256012311,
    -0.19809516523654636,  -0.54566445084785453, -0.67760437310236976, 0.11239286622994657,
    -0.55467496894568302,  0.58514805058914665,  0.35829382793691805,  -0.99890834622486058,
    0.13606443470624399,   -0.55085831379052241, 0.016528610079134597, 0.021815996284710804,
};
const rc_Bl = [_]f64{
    -0.99421489411556041,  -0.11671126188288501,  -0.1278950156996955,  0.48100026592154721,
    -0.59072340397810785,  0.36902094892284204,   -0.54948638151820317, -0.16564544634995837,
    -0.42023658421110555,  0.72436564446083596,   0.28410654989414663,  1.2158662514226062,
    0.32095818954116023,   0.42249636685958769,   0.42034143813267005,  -0.30330576795477582,
};

const rc_Wg = [_]f64{
    -0.035014223319191039, 0.67519443387231304,  -0.1982753825864858,
    0.094399765645549333,  -0.010611730208644898, 0.30460824641637035,
    -0.1824543709736863,   -0.07618094437842414,  0.12119071433607521,
    0.051511569243403846,  -0.43248637314091004,  0.4478915215947219,
    -0.64924060412345597,  -0.60055777440176328,  -0.64124589737023097,
    0.4834861394666074,    -0.180304184449635,    -0.48551818926053275,
};
const rc_Rg = [_]f64{
    -0.56801069709482332,  0.21056556873120308,   -0.52742033128891752, -0.63603910504882111,
    0.30699653123443044,   -0.59835386359628528,  -0.16121907537569863, -0.0033807701732608926,
    -0.22266768346490615,  -0.027046980797724138, 0.66938674952738575,  -0.25844707629463748,
};
const rc_Bg = [_]f64{
    -0.62965357943911382, -0.91837285259683976, -0.10238305841693353, -0.17612850520561524,
    0.13254545346516175,  -0.2321222958187408,  -0.23931923152636225, -0.36065787392430232,
    -0.25987988618508939, 0.080113353158712153, -0.1901763636075694,  0.050220926416253253,
};

const rc_Wr = [_]f64{ 0.9505936000166284, 0.23955907539847174, -0.78804492271761306, 0.86676479280655339, 0.17390518499426771, -0.47070664322549233 };
const rc_Rr = [_]f64{ 0.45352447884290509, 0.0088278054549194851, -0.30760926651753456, -0.31675446271680818 };
const rc_Br = [_]f64{ -0.49671589512592867, 0.024059491994919288, 0.53440834687478289, -0.16252604940318935 };

test "rnn_cell matches the ONNX Elman recurrence" {
    const r = la.rnn_cell(f64, 2, 3, f64, &rc_x, &rc_Wr, &rc_Rr, &rc_Br, &rc_h);
    try std.testing.expectApproxEqAbs(-0.29485798096491211, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(-0.65687879956822692, r[1], 1e-12);
}

test "lstm_cell matches the ONNX cell, emitting [h ; c]" {
    const r = la.lstm_cell(f64, 2, 3, f64, &rc_x, &rc_Wl, &rc_Rl, &rc_Bl, &rc_h, &rc_c);
    // h_next in the first H slots, c_next in the second H.
    try std.testing.expectApproxEqAbs(0.010529203082467157, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(-0.21702325008521592, r[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.027480478533079628, r[2], 1e-12);
    try std.testing.expectApproxEqAbs(-0.24977230441630663, r[3], 1e-12);
}

test "gru_cell lbr=1 resets after the recurrent matmul" {
    const r = la.gru_cell(f64, 2, 3, true, f64, &rc_x, &rc_Wg, &rc_Rg, &rc_Bg, &rc_h);
    try std.testing.expectApproxEqAbs(0.55471399880159933, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(-0.10987029168348694, r[1], 1e-12);
}

test "gru_cell lbr=0 resets before the recurrent matmul" {
    const r = la.gru_cell(f64, 2, 3, false, f64, &rc_x, &rc_Wg, &rc_Rg, &rc_Bg, &rc_h);
    try std.testing.expectApproxEqAbs(0.49531383719362443, r[0], 1e-12);
    try std.testing.expectApproxEqAbs(-0.10725928371552693, r[1], 1e-12);
}

test "gru_cell lbr is not a no-op (the two variants differ)" {
    // Guards against the classic silent bug: implementing lbr as only a bias
    // placement makes both branches identical. They must differ.
    const a = la.gru_cell(f64, 2, 3, true, f64, &rc_x, &rc_Wg, &rc_Rg, &rc_Bg, &rc_h);
    const b = la.gru_cell(f64, 2, 3, false, f64, &rc_x, &rc_Wg, &rc_Rg, &rc_Bg, &rc_h);
    try std.testing.expect(@abs(a[0] - b[0]) > 1e-3);
}

test "rnn_cell accepts f32 weights and matches the f64 path" {
    // The cell weights are baked as f32 when their source const is f32-exact;
    // the kernel widens each per lane, so the f64 accumulation is unchanged and
    // the two dtypes must agree exactly.
    const x = [_]f64{ 0.5, -0.25, 1.0 };
    const w64 = [_]f64{ 0.5, -0.25, 1.0, 0.75, -0.5, 0.25 };
    const w32 = [_]f32{ 0.5, -0.25, 1.0, 0.75, -0.5, 0.25 };
    const rr64 = [_]f64{ 0.25, -0.75, 0.5, 1.0 };
    const rr32 = [_]f32{ 0.25, -0.75, 0.5, 1.0 };
    const b = [_]f64{ 0.125, -0.125, 0.25, -0.25 };
    const h = [_]f64{ 0.5, -0.5 };
    const a = la.rnn_cell(f64, 2, 3, f64, &x, &w64, &rr64, &b, &h);
    const c = la.rnn_cell(f64, 2, 3, f32, &x, &w32, &rr32, &b, &h);
    try std.testing.expectEqual(a, c);
}

test "gru_cell accepts f32 weights in both lbr branches and matches f64" {
    // H=2, I=3: W is (3H, I) = 18, R is (3H, H) = 12, B is (6H,) = 12. The
    // lbr=0 branch has its own explicit per-element widening, so cover both.
    var w64: [18]f64 = undefined;
    var w32: [18]f32 = undefined;
    var rr64: [12]f64 = undefined;
    var rr32: [12]f32 = undefined;
    var b: [12]f64 = undefined;
    for (0..18) |i| {
        const v: f32 = @floatCast(@as(f64, @floatFromInt(i + 1)) / 16.0);
        w64[i] = @floatCast(v);
        w32[i] = v;
    }
    for (0..12) |i| {
        const v: f32 = @floatCast(@as(f64, @floatFromInt(i + 1)) / 32.0);
        rr64[i] = @floatCast(v);
        rr32[i] = v;
        b[i] = @as(f64, @floatFromInt(i % 3)) / 8.0;
    }
    const x = [_]f64{ 0.5, -0.25, 1.0 };
    const h = [_]f64{ 0.5, -0.5 };
    inline for (.{ true, false }) |lbr| {
        const a = la.gru_cell(f64, 2, 3, lbr, f64, &x, &w64, &rr64, &b, &h);
        const c = la.gru_cell(f64, 2, 3, lbr, f32, &x, &w32, &rr32, &b, &h);
        try std.testing.expectEqual(a, c);
    }
}

// ─── gather ───────────────────────────────────────────────────────────────
// ONNX Gather: index-select along one axis. Indices are f64 buffers (the VM
// has no integer tensor type); negatives count from the end, and an
// out-of-range index clamps rather than panicking in a deployed kernel.

test "gather_index selects in order, including negative indices" {
    const x = [_]f64{ 10, 20, 30, 40 };
    const idx = [_]f64{ 0, 2, -1, -2 };
    const r = la.gather_index(f64, 4, 4, &x, &idx);
    try std.testing.expectEqual([_]f64{ 10, 30, 40, 30 }, r);
}

test "gather_index clamps an out-of-range index" {
    const x = [_]f64{ 10, 20, 30, 40 };
    try std.testing.expectEqual([_]f64{40}, la.gather_index(f64, 1, 4, &x, &[_]f64{99}));
    try std.testing.expectEqual([_]f64{10}, la.gather_index(f64, 1, 4, &x, &[_]f64{-99}));
}

test "gather_rows picks whole rows of a row-major matrix" {
    // x = [[1, 2], [3, 4], [5, 6]] -> rows [2, 0]
    const x = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const idx = [_]f64{ 2, 0 };
    try std.testing.expectEqual([_]f64{ 5, 6, 1, 2 }, la.gather_rows(f64, 2, 2, 3, &x, &idx));
}

test "gather_cols picks whole columns of a row-major matrix" {
    // x = [[1, 2, 3], [4, 5, 6]] -> columns [2, 0]
    const x = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const idx = [_]f64{ 2, 0 };
    try std.testing.expectEqual([_]f64{ 3, 1, 6, 4 }, la.gather_cols(f64, 2, 2, 3, &x, &idx));
}

test "gather_cols with a negative index" {
    const x = [_]f64{ 1, 2, 3, 4, 5, 6 };
    try std.testing.expectEqual([_]f64{ 3, 6 }, la.gather_cols(f64, 2, 1, 3, &x, &[_]f64{-1}));
}

test "gather_index sanitizes non-finite and huge indices before converting" {
    // `@intFromFloat` is UB for these; the kernel must stay defined because the
    // index operand can be a host-fed port rather than a baked constant.
    const x = [_]f64{ 10, 20, 30, 40 };
    try std.testing.expectEqual([_]f64{10}, la.gather_index(f64, 1, 4, &x, &[_]f64{std.math.nan(f64)}));
    try std.testing.expectEqual([_]f64{40}, la.gather_index(f64, 1, 4, &x, &[_]f64{std.math.inf(f64)}));
    try std.testing.expectEqual([_]f64{10}, la.gather_index(f64, 1, 4, &x, &[_]f64{-std.math.inf(f64)}));
    try std.testing.expectEqual([_]f64{40}, la.gather_index(f64, 1, 4, &x, &[_]f64{1e300}));
    try std.testing.expectEqual([_]f64{10}, la.gather_index(f64, 1, 4, &x, &[_]f64{-1e300}));
}

test "gather_index keeps the valid negative wrap boundary" {
    // -len is a legal index (the first element); only below that does it saturate.
    const x = [_]f64{ 10, 20, 30, 40 };
    try std.testing.expectEqual([_]f64{10}, la.gather_index(f64, 1, 4, &x, &[_]f64{-4}));
    try std.testing.expectEqual([_]f64{10}, la.gather_index(f64, 1, 4, &x, &[_]f64{-5}));
}

test "gather_index on a length-1 axis is total" {
    const x = [_]f64{7};
    try std.testing.expectEqual([_]f64{7}, la.gather_index(f64, 1, 1, &x, &[_]f64{-1}));
    try std.testing.expectEqual([_]f64{7}, la.gather_index(f64, 1, 1, &x, &[_]f64{5}));
}

// ─── attention (bidirectional encoder block) ─────────────────────────────
//
// The paths a graph can actually reach: the single-token case (a softmax over
// one score is 1, so the output must be `v` exactly), head-block isolation (a
// token-major stride bug makes head 1 read head 0's columns), the exact-uniform
// case (zero keys -> 0.5/0.5, so the output is the mean of `v` with no rounding
// at all), both dot widths (scalar below SIMD_MIN_K, vector lanes above it), and
// the scale sentinel/saturation. Attention is exact wherever the reference
// arithmetic is, so `expectEqual` is used deliberately rather than a tolerance.

test "attention: one token attends to itself, so the output is v exactly" {
    const q = [_]f64{ 1, 2, 3 };
    const k = [_]f64{ 4, 5, 6 };
    const v = [_]f64{ 7, 8, 9 };
    var out: [3]f64 = undefined;
    la.attention(f64, 1, 1, 3, -1.0, &q, &k, &v, &out);
    try std.testing.expectEqual([_]f64{ 7, 8, 9 }, out);
}

test "attention: heads read their own column blocks (token-major stride)" {
    // One token, two heads of width 2. Head 0 sees q=[1,0] k=[1,0], head 1 sees
    // q=[5,5] k=[1,-1]; each is a single score, so each output half is its own v
    // block. A stride bug would make head 1 read head 0's columns instead.
    const q = [_]f64{ 1, 0, 5, 5 };
    const k = [_]f64{ 1, 0, 1, -1 };
    const v = [_]f64{ 10, 20, 30, 40 };
    var out: [4]f64 = undefined;
    la.attention(f64, 2, 1, 2, -1.0, &q, &k, &v, &out);
    try std.testing.expectEqual([_]f64{ 10, 20, 30, 40 }, out);
}

test "attention: zero keys give the exact mean of v" {
    // Both score rows are 0, so the softmax is exactly 0.5/0.5 and each output
    // element is the mean of the two value rows — exact in f64, which pins the
    // token axis and the query order rather than a tolerance.
    const q = [_]f64{ 3, 4, 5, 6 };
    const k = [_]f64{ 0, 0, 0, 0 };
    const v = [_]f64{ 10, 20, 30, 40 };
    var out: [4]f64 = undefined;
    la.attention(f64, 1, 2, 2, -1.0, &q, &k, &v, &out); // scale < 0 -> 1/sqrt(2)
    try std.testing.expectEqual([_]f64{ 20, 30, 20, 30 }, out);
}

test "attention: scale 0 is no scaling, not the default" {
    // A zero scale makes every score 0 whatever q and k are, so the weights are
    // uniform and the output is the mean of v — the literal reading of `scale`,
    // distinct from the negative sentinel. This is the cell that would silently
    // absorb a `<= 0` sentinel bug, so it uses non-zero keys and a non-zero q.
    const q = [_]f64{ 3, 4, 5, 6 };
    const k = [_]f64{ 7, -2, 0.5, 9 };
    const v = [_]f64{ 10, 20, 30, 40 };
    var out: [4]f64 = undefined;
    la.attention(f64, 1, 2, 2, 0.0, &q, &k, &v, &out);
    try std.testing.expectEqual([_]f64{ 20, 30, 20, 30 }, out);
}

test "attention: two heads over two tokens stay independent" {
    // w = heads*head_dim = 2, so this is the stride/head interaction in one cell:
    // head 0 averages its column block, head 1 its own, on every token.
    const q = [_]f64{ 1, 2, 3, 4 }; // tokens [1|2], [3|4]
    const k = [_]f64{ 0, 0, 0, 0 };
    const v = [_]f64{ 10, 30, 20, 40 }; // tokens [10|30], [20|40]
    var out: [4]f64 = undefined;
    la.attention(f64, 2, 2, 1, -1.0, &q, &k, &v, &out);
    try std.testing.expectEqual([_]f64{ 15, 35, 15, 35 }, out);
}

test "attention: scalar and SIMD dot widths agree on the exact case" {
    // head_dim 3 is below SIMD_MIN_K (the scalar loop), 64 is above it (vector
    // lanes plus a scalar tail). Zero keys keep both exact, so the two widths must
    // agree bit-for-bit with the mean of v — a lane/tail bug shows up as a
    // non-mean element rather than a small drift.
    inline for (.{ 3, 64 }) |d| {
        var q: [2 * d]f64 = undefined;
        var k: [2 * d]f64 = undefined;
        var v: [2 * d]f64 = undefined;
        var want: [2 * d]f64 = undefined;
        for (0..d) |j| {
            const a: f64 = @floatFromInt(j + 1);
            const b: f64 = @floatFromInt(2 * (j + 1));
            q[j] = a;
            q[d + j] = b;
            v[j] = a;
            v[d + j] = b;
            const mean = (a + b) / 2.0;
            want[j] = mean;
            want[d + j] = mean;
        }
        @memset(&k, 0.0);
        var out: [2 * d]f64 = undefined;
        la.attention(f64, 1, 2, d, -1.0, &q, &k, &v, &out);
        try std.testing.expectEqual(want, out);
    }
}

test "attention: the scale sentinel and a sharp scale land where they should" {
    // d = 1 keeps 1/sqrt(d) == 1.0 exact, so the negative sentinel and an explicit
    // 1.0 must agree bit-for-bit.
    const q = [_]f64{ 1, 2 };
    const k = [_]f64{ 1, 0 };
    const v = [_]f64{ 10, 20 };
    var sentinel: [2]f64 = undefined;
    var explicit: [2]f64 = undefined;
    la.attention(f64, 1, 2, 1, -1.0, &q, &k, &v, &sentinel);
    la.attention(f64, 1, 2, 1, 1.0, &q, &k, &v, &explicit);
    try std.testing.expectEqual(explicit, sentinel);

    // A very sharp scale saturates each row onto its arg-max key: token 0 scores
    // [1, 0] and token 1 scores [2, 0], so both rows pick key 0 (v = 10).
    var sharp: [2]f64 = undefined;
    la.attention(f64, 1, 2, 1, 1.0e6, &q, &k, &v, &sharp);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), sharp[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), sharp[1], 1e-9);
}

// ─── activation domains (narrow *compute*, not just narrow storage) ──────────
//
// `la.Act(C, .x)` re-instantiates a weight codec with a compute domain: the
// contraction rounds its activation into `.x`, multiplies there and accumulates
// one notch wider. These tests pin three properties: `.f64` is the identity
// codec, exact data survives f16/f32 compute bit for bit, and rounding data
// stays inside the width's own precision rather than blowing up.

test "act: .f64 re-instantiates nothing — a graph that does not ask is unchanged" {
    comptime std.debug.assert(la.Act(la.F16, .f64) == la.F16);
    comptime std.debug.assert(la.Act(la.F64, .f64) == la.F64);
    comptime std.debug.assert(la.Act(la.F32, .f64) == la.F32);
}

test "act = f16: exact on f16-exact data, through the vector path" {
    // k = 64 keeps the SIMD route (SIMD_MIN_K is the floor), and every operand is
    // a multiple of 1/8 inside [-1, 1]: f16 holds them exactly, each product is
    // exact in f32, and 64 of them sum exactly in a 24-bit mantissa — so any
    // difference is the arithmetic, not the representation.
    const k = 64;
    const C = la.Act(la.F16, .f16);
    var a: [k]f64 = undefined;
    var w: [k]la.WElem(C) = undefined;
    for (0..k) |i| {
        a[i] = @as(f64, @floatFromInt(i % 5)) * 0.5 - 1.0;
        w[i] = @floatCast(@as(f64, @floatFromInt(i % 7)) * 0.25 - 0.5);
    }
    var want: f64 = 0.0;
    for (0..k) |i| want += a[i] * @as(f64, @floatCast(w[i]));
    try std.testing.expectEqual(want, la.dot(f64, k, C, &a, &w));
}

test "act = f32 over f64 storage: the compute domain is separable from storage" {
    // The pair the guards used to refuse. f64 weights, f32 products and a f32
    // accumulator; exact here for the same reason as above.
    const k = 48;
    const C = la.Act(la.F64, .f32);
    comptime std.debug.assert(C.W == f64);
    comptime std.debug.assert(C.A == f32);
    var a: [k]f64 = undefined;
    var w: [k]f64 = undefined;
    for (0..k) |i| {
        a[i] = @as(f64, @floatFromInt(i % 3)) * 0.5 - 0.5;
        w[i] = @as(f64, @floatFromInt(i % 7)) * 0.25 - 0.75;
    }
    var want: f64 = 0.0;
    for (0..k) |i| want += a[i] * w[i];
    try std.testing.expectEqual(want, la.dot(f64, k, C, &a, &w));
}

test "act = f16: a row that f16 cannot hold stays inside f16's own precision" {
    const k = 64;
    const C = la.Act(la.F16, .f16);
    var a: [k]f64 = undefined;
    var w: [k]la.WElem(C) = undefined;
    for (0..k) |i| {
        a[i] = @as(f64, @floatFromInt(i)) * 0.1 + 0.3; // not f16-representable
        w[i] = @floatCast(@as(f64, @floatFromInt(i % 7)) * 0.25 - 0.5);
    }
    var want: f64 = 0.0;
    for (0..k) |i| want += a[i] * @as(f64, @floatCast(w[i]));
    const got = la.dot(f64, k, C, &a, &w);
    // f16 carries 11 mantissa bits, so ~5e-4 relative per element; a sum over k
    // averages rather than accumulates that, and 5e-3 leaves room without
    // accepting a broken decode.
    try std.testing.expect(@abs(got - want) <= 5e-3 * @abs(want));
}

test "act: matvec and gemm hoist the rounding and agree with dot" {
    // The two hoisted call sites: matvecInto rounds the vector once per matrix,
    // gemmInto once per row. Each row's result must equal the per-row `dot`.
    const k = 32;
    const m = 3;
    const C = la.Act(la.F16, .f16);
    var a: [m * k]la.WElem(C) = undefined;
    var v: [k]f64 = undefined;
    for (0..k) |i| v[i] = @as(f64, @floatFromInt(i % 5)) * 0.25 - 0.5;
    for (0..m * k) |i| a[i] = @floatCast(@as(f64, @floatFromInt(i % 9)) * 0.25 - 1.0);

    var dst: [m]f64 = undefined;
    la.matvecInto(f64, &dst, m, k, C, &a, &v);
    for (0..m) |i| {
        try std.testing.expectEqual(la.dot(f64, k, C, &v, a[i * k ..][0..k]), dst[i]);
    }

    // gemm is the same contraction seen as (1,k) @ (k,n): one activation row
    // against the weight rows, so each output column is one `dot`.
    const n = 3;
    var g: [n]f64 = undefined;
    var ones = [_]f64{1.0};
    la.gemmInto(f64, &g, 1, k, n, 1.0, 0.0, true, C, &v, &a, &ones, 1, &[_]f64{});
    for (0..n) |j| {
        try std.testing.expectEqual(la.dot(f64, k, C, &v, a[j * k ..][0..k]), g[j]);
    }
}
