// runtime/tests/conv.zig — unit tests for runtime/conv.zig.
//
// Values are hand-computed so a failure names the exact semantics that drifted:
// the window layout (im2col is position-major), zero padding, the channel-major
// copy-out, per-group independence, and the f32→f64 weight widening.
//
// Every case is a 1-D convolution written as `Conv1d`, which is conv2d on a unit
// height axis. The expected values are the old 1-D kernel's, unchanged, so these
// cells also pin the collapse: spatial_out must equal the old l_out and patch_len
// the old taps, or a number here moves.

const std = @import("std");
const conv = @import("conv");

const plain = conv.Conv1d(.{ .channel_in = 1, .kernel = 2, .channel_out = 1, .l_in = 5 });

test "spatial_out: derived, not passed" {
    // (L + 2*pad - dil*(K-1) - 1)/stride + 1
    try std.testing.expectEqual(@as(usize, 4), plain.spatial_out);
    // padded + strided: (6 + 2 - 2 - 1)/2 + 1 = 3
    const ps = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 6, .stride = 2, .pad = 1 });
    try std.testing.expectEqual(@as(usize, 3), ps.spatial_out);
    // dilated: (8 - 2*2 - 1)/1 + 1 = 4
    const dl = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 8, .dilation = 2 });
    try std.testing.expectEqual(@as(usize, 4), dl.spatial_out);
}

test "geometry: the 1-D collapse is exact, not approximate" {
    // A 1-D conv is the 2-D one with a unit height axis, so these must agree
    // length for length: (positions, taps, input) — the old (l_out, taps, l_in).
    try std.testing.expectEqual(@as(usize, 4), plain.spatial_out);
    try std.testing.expectEqual(@as(usize, 2), plain.patch_len);
    try std.testing.expectEqual(@as(usize, 5), plain.spatial_in);
    try std.testing.expectEqual(@as(usize, 1), plain.h_out);
    try std.testing.expectEqual(@as(usize, 8), plain.cols_len);
}

test "im2col: contiguous window matrix, position-major" {
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    // row p holds (x[p], x[p+1]) for p in 0..3
    var cols: [plain.cols_len]f64 = undefined;
    plain.im2col(f64, &x, &cols);
    try std.testing.expectEqual([_]f64{ 1, 2, 2, 3, 3, 4, 4, 5 }, cols);
}

test "im2col: zero padding on both edges" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 4, .pad = 1 });
    const x = [_]f64{ 1, 2, 3, 4 };
    // p=0 sees (0,1,2); p=3 sees (3,4,0)
    var cols: [c.cols_len]f64 = undefined;
    c.im2col(f64, &x, &cols);
    try std.testing.expectEqual(
        [_]f64{ 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 0 },
        cols,
    );
}

test "apply: cross-correlation (no kernel flip)" {
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    const w = [_]f64{ 1, 1 };
    const b = [_]f64{0.0};
    // out[p] = x[p]*1 + x[p+1]*1 — a true convolution would reverse w
    var cols: [plain.cols_len]f64 = undefined;
    try std.testing.expectEqual([_]f64{ 3, 5, 7, 9 }, plain.apply(f64, f64, &x, &w, &b, 1, &cols));
}

test "apply: pad + stride" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 6, .stride = 2, .pad = 1 });
    const x = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const w = [_]f64{ 1, 1, 1 };
    const b = [_]f64{0.0};
    // windows (0,1,2), (2,3,4), (4,5,6)
    var cols: [c.cols_len]f64 = undefined;
    try std.testing.expectEqual([_]f64{ 3, 9, 15 }, c.apply(f64, f64, &x, &w, &b, 1, &cols));
}

test "apply: dilation" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 3, .channel_out = 1, .l_in = 8, .dilation = 2 });
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const w = [_]f64{ 1, 0, 1 };
    const b = [_]f64{0.0};
    // taps at p, p+2, p+4
    var cols: [c.cols_len]f64 = undefined;
    try std.testing.expectEqual([_]f64{ 6, 8, 10, 12 }, c.apply(f64, f64, &x, &w, &b, 1, &cols));
}

test "apply: multi-channel contracts over channels" {
    const c = conv.Conv1d(.{ .channel_in = 2, .kernel = 2, .channel_out = 1, .l_in = 4 });
    // (2, 4) row-major: two channels of a 4-sample signal
    const x = [_]f64{ 1, 2, 3, 4, 10, 20, 30, 40 };
    const w = [_]f64{ 1, 1, 1, 1 }; // (cout_g=1, cin_g*kernel=4)
    const b = [_]f64{0.0};
    var cols: [c.cols_len]f64 = undefined;
    try std.testing.expectEqual([_]f64{ 33, 55, 77 }, c.apply(f64, f64, &x, &w, &b, 1, &cols));
}

test "apply: channel-major output with a per-channel bias" {
    const c = conv.Conv1d(.{ .channel_in = 1, .kernel = 2, .channel_out = 2, .l_in = 4 });
    const x = [_]f64{ 1, 2, 3, 4 };
    // (cout_g=2, cin_g*kernel=2): row 0 sums the pair, row 1 differences it
    const w = [_]f64{ 1, 1, 1, -1 };
    const b = [_]f64{ 0.5, -0.5 };
    // row-major (channel_out, spatial_out) = (2, 3), NOT interleaved by position
    var cols: [c.cols_len]f64 = undefined;
    try std.testing.expectEqual(
        [_]f64{ 3.5, 5.5, 7.5, -1.5, -1.5, -1.5 },
        c.apply(f64, f64, &x, &w, &b, 2, &cols),
    );
}

test "forward: groups stay independent" {
    // 2 groups x 1 channel in, 1 channel out, one filter shared by both groups
    const c = conv.Conv1d(.{
        .channel_in = 2,
        .kernel = 2,
        .channel_out = 2,
        .l_in = 5,
        .groups = 2,
        .shared = true,
    });
    try std.testing.expectEqual(@as(usize, 1), c.cin_s);
    try std.testing.expectEqual(@as(usize, 1), c.cout_s);
    const x = [_]f64{ 1, 2, 3, 4, 5, 10, 20, 30, 40, 50 };
    const w = [_]f64{ 1, 1 }; // (cout_s=1, cin_s*kernel=2), shared
    const b = [_]f64{0.0};
    // sample 1 must not read sample 0's channels
    var cols: [c.cols_len]f64 = undefined;
    try std.testing.expectEqual(
        [_]f64{ 3, 5, 7, 9, 30, 50, 70, 90 },
        c.forward(f64, f64, &x, &w, &b, 1, &cols),
    );
}

test "forward: every group uses the same filter when shared" {
    // The point of `shared`, and what separates it from a grouped conv: identical
    // signals through the one weight give identical outputs.
    const c = conv.Conv1d(.{
        .channel_in = 2,
        .kernel = 2,
        .channel_out = 2,
        .l_in = 4,
        .groups = 2,
        .shared = true,
    });
    const x = [_]f64{ 1, 2, 3, 4, 1, 2, 3, 4 };
    const w = [_]f64{ 1, -1 };
    const b = [_]f64{0.0};
    var cols: [c.cols_len]f64 = undefined;
    try std.testing.expectEqual(
        [_]f64{ -1, -1, -1, -1, -1, -1 },
        c.forward(f64, f64, &x, &w, &b, 1, &cols),
    );
}

test "forward: a grouped weight gives every group its own filter" {
    // The torch/ONNX `groups` convention: 2 groups and 2 output channels in
    // total, so the weight carries channel_out = 2 rows — one row block per group,
    // and `weight_rows` reports that (not cout_g) because the row count is what
    // tells the two conventions apart.
    const c = conv.Conv2d(.{
        .channel_in = 2,
        .channel_out = 2,
        .kernel = .{ 1, 2 },
        .in_shape = .{ 1, 4 },
        .groups = 2,
    });
    try std.testing.expectEqual(@as(usize, 1), c.cin_s);
    try std.testing.expectEqual(@as(usize, 1), c.cout_s);
    try std.testing.expectEqual(@as(usize, 2), c.weight_rows);
    const x = [_]f64{ 1, 2, 3, 4, 10, 20, 30, 40 };
    const w = [_]f64{
        1, -1, // group 0: the difference along the first channel
        2, 2, //  group 1: twice the sum along the second
    };
    const b = [_]f64{ 0, 0 };
    var cols: [c.cols_len]f64 = undefined;
    // channel 0: x[p] - x[p+1] = [-1, -1, -1]; channel 1: 2*[30, 50, 70]
    try std.testing.expectEqual(
        [_]f64{ -1, -1, -1, 60, 100, 140 },
        c.forward(f64, f64, &x, &w, &b, 2, &cols),
    );
}

test "groups: groups == channel_in == channel_out is depthwise" {
    // Each channel filtered on its own — the `groups = C` case, weight
    // (C, 1, kH, kW) — so no channel mixes into another. A 3x3 image with a 2x2
    // kernel, per-channel filters, four positions per channel.
    const c = conv.Conv2d(.{
        .channel_in = 2,
        .channel_out = 2,
        .kernel = .{ 2, 2 },
        .in_shape = .{ 3, 3 },
        .groups = 2,
    });
    try std.testing.expectEqual(@as(usize, 1), c.cin_s);
    try std.testing.expectEqual(@as(usize, 2), c.weight_rows);
    try std.testing.expectEqual(@as(usize, 4), c.spatial_out);
    const x = [_]f64{
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        1, 1, 1,
        1, 1, 1,
        1, 1, 1,
    };
    const w = [_]f64{
        1, 0,
        0, 1, // channel 0: the diagonal of each window
        1, 1,
        1, 1, // channel 1: the window sum
    };
    const b = [_]f64{ 0, 0 };
    var cols: [c.cols_len]f64 = undefined;
    // channel 0 diagonal: 1+5, 2+6, 4+8, 5+9; channel 1 sums four ones.
    try std.testing.expectEqual(
        [_]f64{ 6, 8, 12, 14, 4, 4, 4, 4 },
        c.forward(f64, f64, &x, &w, &b, 2, &cols),
    );
}

test "apply: f32 weight is widened lane-exactly" {
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    const w64 = [_]f64{ 0.5, -2.0 };
    const w32 = [_]f32{ 0.5, -2.0 };
    const b = [_]f64{0.0};
    // both weights are exactly representable in f32, so the paths must agree exactly
    var cols: [plain.cols_len]f64 = undefined;
    try std.testing.expectEqual(
        plain.apply(f64, f64, &x, &w64, &b, 1, &cols),
        plain.apply(f64, f32, &x, &w32, &b, 1, &cols),
    );
}

test "2d: a unit height axis reproduces the 1-D result exactly" {
    // The collapse stated as an assertion rather than a comment: the same signal
    // through Conv1d and through Conv2d with in_shape = {1, l_in} must be equal
    // bit for bit — one window walk, one contraction.
    const c1 = conv.Conv1d(.{ .channel_in = 2, .kernel = 3, .channel_out = 2, .l_in = 6, .pad = 1 });
    const c2 = conv.Conv2d(.{
        .channel_in = 2,
        .channel_out = 2,
        .kernel = .{ 1, 3 },
        .in_shape = .{ 1, 6 },
        .pad = .{ 0, 1 },
    });
    try std.testing.expectEqual(c1.spatial_out, c2.spatial_out);
    try std.testing.expectEqual(c1.patch_len, c2.patch_len);

    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60 };
    // (cout_s=2, patch_len=6): two output channels over two input channels x 3 taps
    const w = [_]f64{ 1, 0.5, -1, 0.25, 2, -0.5, 0.5, -0.5, 1, -1, 0.25, 2 };
    const b = [_]f64{ 0.5, -0.5 };
    var cols1: [c1.cols_len]f64 = undefined;
    var cols2: [c2.cols_len]f64 = undefined;
    try std.testing.expectEqual(
        c1.forward(f64, f64, &x, &w, &b, 2, &cols1),
        c2.forward(f64, f64, &x, &w, &b, 2, &cols2),
    );
}

test "2d: the window walk is per axis (h outer, w inner)" {
    // A 3x4 image, a 2x2 kernel: 6 output positions, each reading a 2x2 patch.
    const c = conv.Conv2d(.{
        .channel_in = 1,
        .channel_out = 1,
        .kernel = .{ 2, 2 },
        .in_shape = .{ 3, 4 },
    });
    try std.testing.expectEqual(@as(usize, 2), c.h_out);
    try std.testing.expectEqual(@as(usize, 3), c.w_out);
    try std.testing.expectEqual(@as(usize, 6), c.spatial_out);
    try std.testing.expectEqual(@as(usize, 4), c.patch_len);

    // 1..12 row-major over (h, w)
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var cols: [c.cols_len]f64 = undefined;
    c.im2col(f64, &x, &cols);
    // p=0 is the top-left 2x2 patch: (1,2,5,6); p=1 shifts one column: (2,3,6,7)
    try std.testing.expectEqual([_]f64{ 1, 2, 5, 6 }, cols[0..4].*);
    try std.testing.expectEqual([_]f64{ 2, 3, 6, 7 }, cols[4..8].*);
    // p=3 is the first patch of the second output row: (5,6,9,10)
    try std.testing.expectEqual([_]f64{ 5, 6, 9, 10 }, cols[12..16].*);

    // an all-ones kernel sums its patch: 1+2+5+6 = 14, then 18, 22 per row
    const w = [_]f64{ 1, 1, 1, 1 };
    const b = [_]f64{0.0};
    try std.testing.expectEqual([_]f64{ 14, 18, 22, 30, 34, 38 }, c.apply(f64, f64, &x, &w, &b, 1, &cols));
}

test "2d: padding zeroes the border patches" {
    const c = conv.Conv2d(.{
        .channel_in = 1,
        .channel_out = 1,
        .kernel = .{ 3, 3 },
        .in_shape = .{ 3, 3 },
        .pad = .{ 1, 1 },
    });
    // same-size output, all-ones kernel: each output is the 3x3 neighbourhood sum
    try std.testing.expectEqual(@as(usize, 9), c.spatial_out);
    const x = [_]f64{ 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    const w = [_]f64{ 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    const b = [_]f64{0.0};
    var cols: [c.cols_len]f64 = undefined;
    // corner sees 4, edge sees 6, centre sees 9
    try std.testing.expectEqual(
        [_]f64{ 4, 6, 4, 6, 9, 6, 4, 6, 4 },
        c.apply(f64, f64, &x, &w, &b, 1, &cols),
    );
}

test "2d: stride and dilation act per axis" {
    // 4x4 image, 2x2 kernel, stride 2 on both axes -> 2x2 output
    const strided = conv.Conv2d(.{
        .channel_in = 1,
        .channel_out = 1,
        .kernel = .{ 2, 2 },
        .in_shape = .{ 4, 4 },
        .stride = .{ 2, 2 },
    });
    try std.testing.expectEqual(@as(usize, 2), strided.h_out);
    try std.testing.expectEqual(@as(usize, 2), strided.w_out);

    // dilated on the width axis only: a 1x3 kernel taking taps 0 and 2
    const dilated = conv.Conv2d(.{
        .channel_in = 1,
        .channel_out = 1,
        .kernel = .{ 1, 2 },
        .in_shape = .{ 1, 5 },
        .dilation = .{ 1, 2 },
    });
    try std.testing.expectEqual(@as(usize, 3), dilated.w_out);
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    const w = [_]f64{ 1, 10 };
    const b = [_]f64{0.0};
    var cols: [dilated.cols_len]f64 = undefined;
    // taps at (p, p+2): 1+30, 2+40, 3+50
    try std.testing.expectEqual([_]f64{ 31, 42, 53 }, dilated.apply(f64, f64, &x, &w, &b, 1, &cols));
}

test "per-channel int8 keeps a quiet filter the per-tensor step erases" {
    // The regression guard for `weight_encoding = q8c`. Two filters 1024x apart
    // in magnitude, both stored as the same codes (all 127), so the *only*
    // difference between the two encodings is which step is applied:
    //
    //   per-tensor : one step for the tensor (the loud filter's), so the quiet
    //                filter's codes are rint(0.124 / 1.0) = 0 — it vanishes;
    //   per-channel: each filter keeps its own step, so both are exact.
    //
    // Power-of-two steps and integer inputs make every product dyadic, so the
    // per-channel result must match the f64 convolution *exactly*; anything else
    // is a real defect rather than an error bar.
    const linalg = conv.linalg;
    const w2 = conv.Conv1d(.{ .channel_in = 1, .kernel = 2, .channel_out = 2, .l_in = 5 });
    const x = [_]f64{ 1, 2, 3, 4, 5 };
    const quiet: f64 = 1.0 / 1024.0; // 127 codes -> 0.124
    const loud: f64 = 1.0; //            127 codes -> 127
    var cols: [w2.cols_len]f64 = undefined;
    const b = [_]f64{0.0};

    // Reference: the same weights as f64, no codec in the way.
    const w_f64 = [_]f64{ 127.0 * quiet, 127.0 * quiet, 127.0 * loud, 127.0 * loud };
    var ref: [2 * w2.spatial_out]f64 = undefined;
    w2.forwardInto(f64, linalg.F64, &x, &w_f64, &b, 1, &cols, &ref, &[_]f64{});

    // Per-channel: identical codes, one step per filter.
    const codes = [_]i8{ 127, 127, 127, 127 };
    const scales = [_]f64{ quiet, loud };
    var got: [2 * w2.spatial_out]f64 = undefined;
    w2.forwardInto(f64, linalg.Q8C, &x, &codes, &b, 1, &cols, &got, &scales);
    try std.testing.expectEqualSlices(f64, &ref, &got);

    // Per-tensor: the loud step applied to both, which is what the codes would
    // have been — the quiet filter is gone, and that is the whole loss.
    const flat = [_]i8{ 0, 0, 127, 127 };
    var lost: [2 * w2.spatial_out]f64 = undefined;
    w2.forwardInto(f64, linalg.Q8(1.0), &x, &flat, &b, 1, &cols, &lost, &[_]f64{});
    try std.testing.expectEqualSlices(f64, &[_]f64{ 0, 0, 0, 0 }, lost[0..4]);
}
