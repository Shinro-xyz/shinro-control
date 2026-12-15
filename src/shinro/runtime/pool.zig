// runtime/pool.zig — 2-D max/average pooling over the flat (channel_in,
// h_in*w_in) image layout, with 1-D as the unit-height case.
//
// Unlike conv there is no weight, no contraction and no scratch: each output
// value is one window reduction read straight out of the input, so `forward`
// writes into the caller's buffer and the VM needs no container-scope buffer.
// The two reductions share one walk — `average` selects the reducer, exactly as
// `kernel_h == 1` selects the 1-D case in conv.zig — because the geometry
// (window, stride, padding, dilation) is identical and splitting them would put
// two copies of the bounds arithmetic in step with each other by hand.
//
// Pooling is per-channel: a window never crosses a channel plane, so `groups`
// has no meaning here and the config has no such field.
//
// Two ONNX/PyTorch knobs are geometric rather than cosmetic and are therefore
// part of the derived output extent, not a post-hoc correction:
//
// - `ceil_mode` rounds the output extent up, which lets the last window begin
//   inside the padding and run past the padded edge. Its formula is torch's
//   `pooling_output_shape_pad_lr`, correction included, because without the
//   correction an all-padding output row can appear.
// - `count_include_pad` decides the *average* divisor: the window clipped to the
//   padded image (padding counted as elements) versus the window clipped to the
//   real image. The numerator is the same real-image sum either way, since a
//   padded tap contributes zero. A max over a window has no divisor, so the flag
//   is refused on a max pool rather than silently ignored.
//
// `dilation` is ONNX `MaxPool.dilations` (AveragePool does not define it): the
// window spans `dil*(k-1)+1` samples per axis and reads every `dil`-th tap. With
// `dilation == 1` this is the plain sliding window.

const std = @import("std");

/// PyTorch's `pooling_output_shape_pad_lr`, which is also what an ONNX-exported
/// model encodes: `floor((in + 2p - d(k-1) - 1 + (ceil ? stride-1 : 0))/stride) + 1`,
/// then "the last window must start inside the padded image" — an output row
/// whose window starts at or past `in + p` is dropped.
///
/// The fit gate in `Pool2d` keeps `in + 2p >= d(k-1) + 1`, so the numerator
/// cannot underflow. `pad` is the symmetric per-axis pad.
fn outExtent(in: usize, kernel: usize, pad: usize, stride: usize, dilation: usize, ceil_mode: bool) usize {
    const span = dilation * (kernel - 1) + 1;
    // A window that cannot fit the padded extent makes `in + 2p - span` underflow in
    // usize, and the derived length would then be a huge number that fails some
    // unrelated shape gate. Saturing to 0 keeps the arithmetic well-defined so the
    // config gate's "kernel_h does not fit" sentence is the one that gets reported.
    if (in + 2 * pad < span) return 0;
    const num = in + 2 * pad - span + (if (ceil_mode) stride - 1 else 0);
    var out = num / stride + 1;
    if (ceil_mode and (out - 1) * stride >= in + pad) out -= 1;
    return out;
}

/// Geometry for `Pool1d` — the 1-D spelling of `Pool2dConfig`, translated by
/// `Pool1d` at the bottom of this file. `channel_in` is the total channel count;
/// pooling never partitions channels.
pub const Pool1dConfig = struct {
    channel_in: usize,
    kernel: usize,
    l_in: usize,
    stride: usize = 1,
    pad: usize = 0,
    dilation: usize = 1,
    /// Average over the window instead of taking its max.
    average: bool = false,
    /// Divide by the padded window instead of the real-image window (average only).
    count_include_pad: bool = false,
    /// Round the output extent up (torch/ONNX `ceil_mode`).
    ceil_mode: bool = false,
};

/// Geometry for `Pool2d`. Per-axis fields are `[2]usize` with the outer axis (h)
/// first, matching the flat image layout `(channel_in, h_in*w_in)` and the numpy
/// oracle's `(C, H, W)` window order.
pub const Pool2dConfig = struct {
    channel_in: usize,
    /// Taps per axis: `.{ kernel_h, kernel_w }`.
    kernel: [2]usize,
    /// Input extent per axis: `.{ h_in, w_in }`.
    in_shape: [2]usize,
    stride: [2]usize = .{ 1, 1 },
    /// Symmetric padding per axis. The padded value is `-inf` for a max pool (so
    /// padding never wins) and zero for an average pool (so it adds nothing).
    pad: [2]usize = .{ 0, 0 },
    dilation: [2]usize = .{ 1, 1 },
    /// Average over the window instead of taking its max.
    average: bool = false,
    /// Divide by the padded window instead of the real-image window (average only).
    count_include_pad: bool = false,
    /// Round the output extent up (torch/ONNX `ceil_mode`).
    ceil_mode: bool = false,
};

pub fn Pool2d(comptime cfg: Pool2dConfig) type {
    const axis_names = [2][]const u8{ "h", "w" };
    comptime {
        if (cfg.channel_in == 0) @compileError("pool: channel count must be >= 1");
        // A max has no divisor, so a set flag would be a no-op that reads as intent.
        if (cfg.count_include_pad and !cfg.average) @compileError(
            "pool: count_include_pad only applies to average pooling — a max over a window has no divisor",
        );
        for (0..2) |a| {
            if (cfg.kernel[a] == 0)
                @compileError(std.fmt.comptimePrint("pool: kernel_{s} must be >= 1", .{axis_names[a]}));
            if (cfg.stride[a] == 0)
                @compileError(std.fmt.comptimePrint("pool: stride_{s} must be >= 1", .{axis_names[a]}));
            if (cfg.dilation[a] == 0)
                @compileError(std.fmt.comptimePrint("pool: dilation_{s} must be >= 1", .{axis_names[a]}));
            if (cfg.in_shape[a] == 0)
                @compileError(std.fmt.comptimePrint(
                    "pool: {s}_in must be >= 1 — the flat operand carries h_in*w_in only, so the " ++
                        "node must declare both extents (a 1-D signal says h_in = 1)",
                    .{axis_names[a]},
                ));
            if (cfg.in_shape[a] + 2 * cfg.pad[a] < cfg.dilation[a] * (cfg.kernel[a] - 1) + 1)
                @compileError(std.fmt.comptimePrint(
                    "pool: kernel_{s} {d} does not fit the padded extent {d}",
                    .{ axis_names[a], cfg.kernel[a], cfg.in_shape[a] + 2 * cfg.pad[a] },
                ));
        }
    }

    return struct {
        pub const average = cfg.average;
        pub const count_include_pad = cfg.count_include_pad;
        pub const ceil_mode = cfg.ceil_mode;
        pub const channel_in = cfg.channel_in;
        pub const kernel = cfg.kernel;
        pub const in_shape = cfg.in_shape;
        pub const stride = cfg.stride;
        pub const pad = cfg.pad;
        pub const dilation = cfg.dilation;

        pub const h_in = in_shape[0];
        pub const w_in = in_shape[1];

        /// Output extents — the one place they are computed, so the ceil-mode
        /// rounding and its correction cannot drift between the kernel and a
        /// caller that pre-sizes a buffer.
        pub const h_out: usize = outExtent(h_in, kernel[0], pad[0], stride[0], dilation[0], cfg.ceil_mode);
        pub const w_out: usize = outExtent(w_in, kernel[1], pad[1], stride[1], dilation[1], cfg.ceil_mode);

        /// Output positions per channel, and the flat length of one channel. A 1-D
        /// output is the h_out == 1 case, not a differently-named quantity.
        pub const spatial_out = h_out * w_out;

        /// Input values per channel — the flat extent of the `(channel_in, ...)`
        /// operand.
        pub const spatial_in = h_in * w_in;

        /// Total output values, i.e. the length `forward` writes.
        pub const out_len = channel_in * spatial_out;

        /// Reduce the window anchored at output position `(py, px)` of one channel
        /// plane.
        ///
        /// The average divisor is separable — a rectangle's in-image element count
        /// is `(rows in image) * (cols in image)` — so the two counts are tallied
        /// per axis and multiplied, which is the same number torch's
        /// `(hend-hstart)*(wend-wstart)` computes. Both counts track *taps*, so a
        /// dilated window counts only the samples it actually reads.
        ///
        /// A max starts at `-inf`, which is what padding contributes: a window that
        /// lands entirely in the pad answers `-inf` rather than an arbitrary real
        /// value. An average whose divisor is zero (only reachable when the pad
        /// exceeds the window, which the fit gate does not forbid) contributes
        /// nothing rather than a NaN.
        fn reduce(comptime T: type, x: []align(1) const T, plane: usize, y0: isize, x0: isize) f64 {
            const h_in_i: isize = @intCast(h_in);
            const w_in_i: isize = @intCast(w_in);
            const pad_h_i: isize = @intCast(pad[0]);
            const pad_w_i: isize = @intCast(pad[1]);
            var acc: f64 = if (average) 0.0 else -std.math.inf(f64);
            var rows_in_image: usize = 0;
            var cols_in_image: usize = 0;
            var rows_in_pad: usize = 0;
            var cols_in_pad: usize = 0;

            for (0..kernel[0]) |ky| {
                const iy = y0 + @as(isize, @intCast(ky * dilation[0]));
                const in_image = iy >= 0 and iy < h_in_i;
                if (in_image) rows_in_image += 1;
                if (iy >= -pad_h_i and iy < h_in_i + pad_h_i) rows_in_pad += 1;
                for (0..kernel[1]) |kx| {
                    const ix = x0 + @as(isize, @intCast(kx * dilation[1]));
                    if (ky == 0) {
                        if (ix >= 0 and ix < w_in_i) cols_in_image += 1;
                        if (ix >= -pad_w_i and ix < w_in_i + pad_w_i) cols_in_pad += 1;
                    }
                    if (!in_image or ix < 0 or ix >= w_in_i) continue;
                    const v: f64 = x[plane + @as(usize, @intCast(iy)) * w_in + @as(usize, @intCast(ix))];
                    if (average) acc += v else acc = @max(acc, v);
                }
            }
            if (!average) return acc;
            const n = if (count_include_pad) rows_in_pad * cols_in_pad else rows_in_image * cols_in_image;
            return if (n == 0) 0.0 else acc / @as(f64, @floatFromInt(n));
        }

        /// Pool every channel, writing `out_len` values channel-major:
        ///
        ///     out[c*spatial_out + py*w_out + px] = reduce(channel c, window at (py, px))
        ///
        /// `out.len` must be `out_len`; the caller pins that at comptime (see
        /// `PoolType` in lower.zig), because a slice carries no length to check
        /// against a comptime constant.
        pub fn forward(comptime T: type, x: []align(1) const T, out: []T) void {
            for (0..channel_in) |c| {
                const plane = c * spatial_in;
                for (0..h_out) |py| {
                    const y0 = @as(isize, @intCast(py * stride[0])) - @as(isize, @intCast(pad[0]));
                    for (0..w_out) |px| {
                        const x0 = @as(isize, @intCast(px * stride[1])) - @as(isize, @intCast(pad[1]));
                        out[c * spatial_out + py * w_out + px] = @floatCast(reduce(T, x, plane, y0, x0));
                    }
                }
            }
        }
    };
}

/// 1-D pooling is pool2d on a unit height axis, so the implementation is reused
/// rather than restated: this translates the scalar geometry into the per-axis
/// one and returns the same type. Nothing here computes.
pub fn Pool1d(comptime cfg: Pool1dConfig) type {
    return Pool2d(.{
        .channel_in = cfg.channel_in,
        .in_shape = .{ 1, cfg.l_in },
        .kernel = .{ 1, cfg.kernel },
        .stride = .{ 1, cfg.stride },
        .pad = .{ 0, cfg.pad },
        .dilation = .{ 1, cfg.dilation },
        .average = cfg.average,
        .count_include_pad = cfg.count_include_pad,
        .ceil_mode = cfg.ceil_mode,
    });
}
