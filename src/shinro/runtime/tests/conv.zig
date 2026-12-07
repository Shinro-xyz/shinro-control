// runtime/tests/conv.zig — unit tests for runtime/conv.zig.
//
// Values are hand-computed so a failure names the exact semantics that drifted:
// the window layout (im2col is position-major), zero padding, the channel-major
// copy-out, per-group independence, and the f32→f64 weight widening.

const std = @import("std");
const conv = @import("conv");

const plain = conv.Conv1d(.{ .channel_in = 1, .kernel = 2, .channel_out = 1, .l_in = 5 });

test "l_out: derived, not passed" {
    // (L + 2*pad - dil*(K-1) - 1)/stride + 1
    try std.testing.expectEqual(@as(usize, 4), plain.l_out);
    // padded + strided: (6 + 2 - 2 - 1)/2 + 1 = 3
    const ps = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 6, .stride = 2, .pad = 1 });
    try std.testing.expectEqual(@as(usize, 3), ps.l_out);
    // dilated: (8 - 2*2 - 1)/1 + 1 = 4
    const dl = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 8, .dilation = 2 });
    try std.testing.expectEqual(@as(usize, 4), dl.l_out);
}

test "im2col: contiguous window matrix, position-major" {
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    // row p holds (x[p], x[p+1]) for p in 0..3
    try std.testing.expectEqual([_]f64{ 1, 2, 2, 3, 3, 4, 4, 5 }, plain.im2col(&x));
}

test "im2col: zero padding on both edges" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 4, .pad = 1 });
    const x = [_]f64{ 1, 2, 3, 4 };
    // p=0 sees (0,1,2); p=3 sees (3,4,0)
    try std.testing.expectEqual(
        [_]f64{ 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 0 },
        c.im2col(&x),
    );
}

test "apply: cross-correlation (no kernel flip)" {
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    const w = [_]f64{ 1, 1 };
    const b = [_]f64{0.0};
    // out[p] = x[p]*1 + x[p+1]*1 — a true convolution would reverse w
    try std.testing.expectEqual([_]f64{ 3, 5, 7, 9 }, plain.apply(f64, &x, &w, &b, 1));
}

test "apply: pad + stride" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 6, .stride = 2, .pad = 1 });
    const x = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const w = [_]f64{ 1, 1, 1 };
    const b = [_]f64{0.0};
    // windows (0,1,2), (2,3,4), (4,5,6)
    try std.testing.expectEqual([_]f64{ 3, 9, 15 }, c.apply(f64, &x, &w, &b, 1));
}

test "apply: dilation" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 8, .dilation = 2 });
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const w = [_]f64{ 1, 0, 1 };
    const b = [_]f64{0.0};
    // taps at p, p+2, p+4
    try std.testing.expectEqual([_]f64{ 6, 8, 10, 12 }, c.apply(f64, &x, &w, &b, 1));
}

test "apply: multi-channel contracts over channels" {
    const c = conv.Conv1d(.{ .channel_in = 2, .kernel = 2, .channel_out = 1, .l_in = 4 });
    // (2, 4) row-major: two channels of a 4-sample signal
    const x = [_]f64{ 1, 2, 3, 4, 10, 20, 30, 40 };
    const w = [_]f64{ 1, 1, 1, 1 }; // (cout_g=1, cin_g*kernel=4)
    const b = [_]f64{0.0};
    try std.testing.expectEqual([_]f64{ 33, 55, 77 }, c.apply(f64, &x, &w, &b, 1));
}

test "apply: channel-major output with a per-channel bias" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 2, .channel_out = 2, .l_in = 4 });
    const x = [_]f64{ 1, 2, 3, 4 };
    // (cout_g=2, cin_g*kernel=2): row 0 sums the pair, row 1 differences it
    const w = [_]f64{ 1, 1, 1, -1 };
    const b = [_]f64{ 0.5, -0.5 };
    // row-major (channel_out, l_out) = (2, 3), NOT interleaved by position
    try std.testing.expectEqual(
        [_]f64{ 3.5, 5.5, 7.5, -1.5, -1.5, -1.5 },
        c.apply(f64, &x, &w, &b, 2),
    );
}

test "forward: samples stay independent" {
    // 2 samples x 1 channel in, 1 channel out, one filter shared by both samples
    const c = conv.Conv1d(.{
        .channel_in = 2,
        .kernel = 2,
        .channel_out = 2,
        .l_in = 5,
        .samples = 2,
    });
    try std.testing.expectEqual(@as(usize, 1), c.cin_s);
    try std.testing.expectEqual(@as(usize, 1), c.cout_s);
    const x = [_]f64{ 1, 2, 3, 4, 5, 10, 20, 30, 40, 50 };
    const w = [_]f64{ 1, 1 }; // (cout_s=1, cin_s*kernel=2), shared
    const b = [_]f64{0.0};
    // sample 1 must not read sample 0's channels
    try std.testing.expectEqual(
        [_]f64{ 3, 5, 7, 9, 30, 50, 70, 90 },
        c.forward(f64, &x, &w, &b, 1),
    );
}

test "forward: every sample uses the same filter" {
    // The point of the `samples` axis, and what separates it from ONNX's
    // per-group filters: identical signals through the one weight give
    // identical outputs.
    const c = conv.Conv1d(.{
        .channel_in = 2,
        .kernel = 2,
        .channel_out = 2,
        .l_in = 4,
        .samples = 2,
    });
    const x = [_]f64{ 1, 2, 3, 4, 1, 2, 3, 4 };
    const w = [_]f64{ 1, -1 };
    const b = [_]f64{0.0};
    try std.testing.expectEqual(
        [_]f64{ -1, -1, -1, -1, -1, -1 },
        c.forward(f64, &x, &w, &b, 1),
    );
}

test "apply: f32 weight is widened lane-exactly" {
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    const w64 = [_]f64{ 0.5, -2.0 };
    const w32 = [_]f32{ 0.5, -2.0 };
    const b = [_]f64{0.0};
    // both weights are exactly representable in f32, so the paths must agree exactly
    try std.testing.expectEqual(
        plain.apply(f64, &x, &w64, &b, 1),
        plain.apply(f32, &x, &w32, &b, 1),
    );
}
