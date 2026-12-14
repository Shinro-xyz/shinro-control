// Vector widths shared by the kernels and the weight encodings.
//
// `quant.zig` needs the lane group the kernels sweep with (a decode is one
// instruction per group), and `linalg.zig` needs it for the sweeps themselves, so
// it lives here rather than in either file — the alternative is a circular import.

const std = @import("std");

/// The target's suggested f64 vector width, in lanes: 2 on NEON (the Pi),
/// 4 on AVX, and 1 (scalar) on a target with no vector suggestion. Computed
/// once at comptime from the target; every use is the same value.
pub const SIMD_VL = std.simd.suggestVectorLength(f64) orelse 1;

/// Contraction length below which the vector dot product is not worth its
/// horizontal reduce. The floor of 8, independent of the target's vector
/// width, keeps every small/classical-sized contraction on the exact scalar
/// order on *every* target — so a result never depends on the build target's
/// SIMD width — while every policy-sized contraction still takes the vector
/// path.
pub const SIMD_MIN_K = @max(2 * SIMD_VL, 8);

/// One lane group for the integer interior. 16 bytes is a full NEON register
/// and a full SSE register, so the same width is right on both targets the VM
/// ships to; a wider group would be split by the backend anyway.
pub const I8_VL = 16;
