// runtime/tests/pool.zig — unit tests for runtime/pool.zig.
//
// Values are hand-computed so a failure names the exact semantics that drifted:
// the derived extent (including ceil-mode rounding and its correction), the
// max-over-padding answer (-inf, never a pad value), both average divisors, the
// dilated tap walk, and the channel-major write order.
//
// Most cases are 1-D, written as `Pool1d`, which is pool2d on a unit height axis
// — so these cells also pin the collapse (h_out == 1, spatial_out == w_out).

const std = @import("std");
const pool = @import("pool");

const plain_max = pool.Pool1d(.{ .channel_in = 1, .kernel = 2, .l_in = 4 });
const plain_avg = pool.Pool1d(.{ .channel_in = 1, .kernel = 2, .l_in = 4, .average = true });

test "spatial_out: derived, not passed" {
    // (L + 2*pad - dil*(K-1) - 1)/stride + 1
    try std.testing.expectEqual(@as(usize, 3), plain_max.spatial_out);
    // padded + strided: (6 + 2 - 3)/2 + 1 = 3
    const ps = pool.Pool1d(.{ .channel_in = 1, .kernel = 3, .l_in = 6, .stride = 2, .pad = 1 });
    try std.testing.expectEqual(@as(usize, 3), ps.spatial_out);
    // ceil_mode rounds up: same geometry gives 4 instead of 3
    const ce = pool.Pool1d(.{
        .channel_in = 1,
        .kernel = 3,
        .l_in = 6,
        .stride = 2,
        .pad = 1,
        .ceil_mode = true,
    });
    try std.testing.expectEqual(@as(usize, 4), ce.spatial_out);
}

test "ceil_mode: torch's correction drops a window that starts in the padding" {
    // L=8, K=2, stride=4 -> ceil gives 3 windows, but the third starts at 8,
    // i.e. entirely past the image, so torch drops it: 2.
    const ce = pool.Pool1d(.{ .channel_in = 1, .kernel = 2, .l_in = 8, .stride = 4, .ceil_mode = true });
    try std.testing.expectEqual(@as(usize, 2), ce.spatial_out);
    // The floor answer is 2 as well; the difference is the window starting at 4.
    const fl = pool.Pool1d(.{ .channel_in = 1, .kernel = 2, .l_in = 8, .stride = 4 });
    try std.testing.expectEqual(@as(usize, 2), fl.spatial_out);
}

test "geometry: the 1-D collapse is exact, not approximate" {
    try std.testing.expectEqual(@as(usize, 1), plain_max.h_out);
    try std.testing.expectEqual(@as(usize, 3), plain_max.w_out);
    try std.testing.expectEqual(@as(usize, 4), plain_max.spatial_in);
    try std.testing.expectEqual(@as(usize, 3), plain_max.out_len);
}

test "max: plain sliding window" {
    const x = [_]f64{ 1, 3, 2, 4 };
    var out: [plain_max.out_len]f64 = undefined;
    plain_max.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{ 3, 3, 4 }, out);
}

test "average: plain sliding window" {
    const x = [_]f64{ 1, 3, 2, 4 };
    var out: [plain_avg.out_len]f64 = undefined;
    plain_avg.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{ 2, 2.5, 3 }, out);
}

test "max: padding contributes -inf, so it never wins" {
    const p = pool.Pool1d(.{ .channel_in = 1, .kernel = 3, .l_in = 4, .pad = 1 });
    try std.testing.expectEqual(@as(usize, 4), p.spatial_out);
    const x = [_]f64{ 1, 3, 2, 4 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    // windows: [-inf,1,3] [1,3,2] [3,2,4] [2,4,-inf]
    try std.testing.expectEqual([_]f64{ 3, 3, 4, 4 }, out);
}

test "average: the divisor excludes padding by default" {
    const p = pool.Pool1d(.{ .channel_in = 1, .kernel = 3, .l_in = 4, .pad = 1, .average = true });
    const x = [_]f64{ 1, 3, 2, 4 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    // 4/2, 6/3, 9/3, 6/2 — the edge windows divide by 2, not by 3
    try std.testing.expectEqual([_]f64{ 2, 2, 3, 3 }, out);
}

test "average: count_include_pad divides by the padded window" {
    const p = pool.Pool1d(.{
        .channel_in = 1,
        .kernel = 3,
        .l_in = 4,
        .pad = 1,
        .average = true,
        .count_include_pad = true,
    });
    const x = [_]f64{ 1, 3, 2, 4 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    // 4/3, 6/3, 9/3, 6/3 — the padded taps are counted but contribute nothing
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 3.0), out[0], 1e-15);
    try std.testing.expectEqual(@as(f64, 2), out[1]);
    try std.testing.expectEqual(@as(f64, 3), out[2]);
    try std.testing.expectEqual(@as(f64, 2), out[3]);
}

test "stride: positions skip taps, not windows" {
    const p = pool.Pool1d(.{ .channel_in = 1, .kernel = 2, .l_in = 5, .stride = 2 });
    try std.testing.expectEqual(@as(usize, 2), p.spatial_out);
    const x = [_]f64{ 1, 3, 2, 4, 5 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{ 3, 4 }, out);
}

test "dilation: reads every d-th tap inside the window span" {
    const p = pool.Pool1d(.{ .channel_in = 1, .kernel = 2, .l_in = 7, .dilation = 2 });
    try std.testing.expectEqual(@as(usize, 5), p.spatial_out);
    const x = [_]f64{ 1, 9, 2, 9, 3, 9, 4 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    // (x[0],x[2]) (x[1],x[3]) (x[2],x[4]) (x[3],x[5]) (x[4],x[6])
    try std.testing.expectEqual([_]f64{ 2, 9, 3, 9, 4 }, out);
}

test "2-D: the window walks h outer, w inner" {
    // one 4x4 channel, 2x2 window, stride 2 -> 2x2 positions
    const p = pool.Pool2d(.{
        .channel_in = 1,
        .kernel = .{ 2, 2 },
        .in_shape = .{ 4, 4 },
        .stride = .{ 2, 2 },
    });
    try std.testing.expectEqual(@as(usize, 4), p.spatial_out);
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{ 6, 8, 14, 16 }, out);
}

test "2-D: ceil_mode reads the partial window at the edge" {
    // 3x3, 2x2 window, stride 2 -> 2x2, whose last windows are single samples
    const p = pool.Pool2d(.{
        .channel_in = 1,
        .kernel = .{ 2, 2 },
        .in_shape = .{ 3, 3 },
        .stride = .{ 2, 2 },
        .ceil_mode = true,
    });
    try std.testing.expectEqual(@as(usize, 4), p.spatial_out);
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{ 5, 6, 8, 9 }, out);
}

test "global: kernel == in_shape is one window per channel" {
    const p = pool.Pool2d(.{
        .channel_in = 1,
        .kernel = .{ 4, 4 },
        .in_shape = .{ 4, 4 },
        .average = true,
    });
    try std.testing.expectEqual(@as(usize, 1), p.spatial_out);
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{8.5}, out);
}

test "multi-channel: channel-major write order" {
    const p = pool.Pool2d(.{
        .channel_in = 2,
        .kernel = .{ 2, 2 },
        .in_shape = .{ 2, 2 },
    });
    try std.testing.expectEqual(@as(usize, 1), p.spatial_out);
    try std.testing.expectEqual(@as(usize, 2), p.out_len);
    // ch0 = 1..4, ch1 = 10,20,30,40
    const x = [_]f64{ 1, 2, 3, 4, 10, 20, 30, 40 };
    var out: [p.out_len]f64 = undefined;
    p.forward(f64, &x, &out);
    try std.testing.expectEqual([_]f64{ 4, 40 }, out);
}
