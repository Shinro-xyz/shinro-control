// runtime/conv.zig — 2-D convolution as a comptime namespace over the shared
// linalg kernels. One composition: im2col (the window matrix) → la.gemm (the
// contraction) → channel-major copy-out. No state, no allocation; every geometry
// parameter is comptime and every derived length is stated once.
//
// A 1-D convolution is the same computation with a unit height axis. `Conv1d`
// below is a config translation into `Conv2d` — not a second implementation —
// and the collapse is exact rather than approximate: with h_in = kernel_h = 1 and
// a trivial height stride/pad/dilation, h_out = 1, so spatial_out = w_out (the old
// l_out), patch_len = cin_s*K (the old taps) and spatial_in = l_in. The existing
// 1-D cells are therefore the regression net for the collapse itself.
//
// Layout contract, which is why im2col is position-major: gemm's `a` operand is
// fixed f64 and its `b` operand carries the weight dtype, so the signal matrix has
// to be `A` (m = spatial_out) and the weight stays in gemm's codec slot — that is
// what lets an f32 weight blob skip an f64 copy.
//
// Flatness: the lowered VM is a 1-D/2-D machine (lower_zig refuses rank-3+ node
// shapes), so a tensor is (channel_in, h_in*w_in) row-major with the h axis
// outermost — ONNX's NCHW order with the batch axis dropped. The flattening loses
// which axis is which (a 4x6 and a 6x4 image are both 24 f64, and with a square
// kernel and stride they even produce the same output length while computing
// different sums), so both extents are declared by the node and pinned by the
// caller against traced shapes.
//
// `groups` is ONNX/PyTorch's `groups`: it partitions the channels and gives every
// group its own filter (groups == C_in == C_out is depthwise conv). `shared` then
// says those groups run ONE filter between them — N independent signals through
// the same kernel, which is what an MPPI rollout batch needs and what keeps the
// weight blob from growing with N. The two conventions compute different
// functions and take different weight matrices: shared is (cout_g, cin_g*K),
// grouped is (channel_out, cin_g*K). The row count is the only thing that tells
// them apart, so `forward` slices rows per group unless they are shared and the
// VM's arm refuses a weight that is neither shape.
//
// The im2col scratch is caller-provided rather than a local: a 224x224 stem with
// cin_s = 3 and a 3x3 kernel is 1.33M f64 (10.6 MB), and 113 MB at cin_s = 32,
// neither of which fits a stack frame. The VM owns one container-scope buffer
// sized to the largest conv node in the graph.

const std = @import("std");
const la = @import("linalg.zig");
// Re-exported so `tests/conv.zig` can name a codec (`conv.linalg.Q8C`) without
// importing `linalg` as a second module root — Zig refuses one file as the root
// of two modules in a single compilation.
pub const linalg = la;

/// Output channels one patch's quantization must be shared across before the
/// integer interior repays its two-pass prologue. `quantizeInto` scans for the
/// peak and then emits the codes — two passes — while the interior multiplies
/// roughly 3.47x faster than the f64 sweep, so the break-even is
/// `2 + n/3.47 < n`, i.e. 3 columns; 4 carries the margin. A depthwise conv has
/// `cout_s == 1` by construction and can never reach it.
const I8_MIN_COUT: usize = 4;

/// Geometry for `Conv1d` — the 1-D spelling of `Conv2dConfig`, translated by
/// `Conv1d` at the bottom of this file. `channel_in`/`channel_out` are totals; the
/// kernel works one group at a time (`cin_s`/`cout_s`).
pub const Conv1dConfig = struct {
    channel_in: usize,
    kernel: usize,
    channel_out: usize,
    l_in: usize,
    stride: usize = 1,
    pad: usize = 0,
    dilation: usize = 1,
    /// Channel partitions (ONNX/PyTorch `groups`). `1` is a plain convolution.
    groups: usize = 1,
    /// Run ONE filter across every group instead of one per group — the MPPI
    /// sample-batch convention. The weight is (cout_g, cin_g*kernel) when shared
    /// and (channel_out, cin_g*kernel) otherwise.
    shared: bool = false,
};

/// Geometry for `Conv2d`. Per-axis fields are `[2]usize` with the outer axis (h)
/// first, matching both the flat image layout `(channel_in, h_in*w_in)` and the
/// numpy oracle's `(C, H, W)` window order.
pub const Conv2dConfig = struct {
    channel_in: usize,
    channel_out: usize,
    /// Taps per axis: `.{ kernel_h, kernel_w }`.
    kernel: [2]usize,
    /// Input extent per axis: `.{ h_in, w_in }`. Deliberately not `l_in`: in
    /// `Conv1dConfig` that name is a scalar signal length, and the two shapes must
    /// not share a spelling.
    in_shape: [2]usize,
    stride: [2]usize = .{ 1, 1 },
    /// Symmetric zero padding per axis.
    pad: [2]usize = .{ 0, 0 },
    dilation: [2]usize = .{ 1, 1 },
    /// Channel partitions (ONNX/PyTorch `groups`). `1` is a plain convolution.
    groups: usize = 1,
    /// Run ONE filter across every group instead of one per group — the MPPI
    /// sample-batch convention. The weight is (cout_g, *patch_len) when shared and
    /// (channel_out, *patch_len) otherwise.
    shared: bool = false,
};

pub fn Conv2d(comptime cfg: Conv2dConfig) type {
    const axis_names = [2][]const u8{ "h", "w" };
    comptime {
        if (cfg.channel_in == 0 or cfg.channel_out == 0)
            @compileError("conv: channel counts must be >= 1");
        if (cfg.groups == 0 or cfg.channel_in % cfg.groups != 0 or cfg.channel_out % cfg.groups != 0)
            @compileError("conv: channel_in and channel_out must be divisible by groups");
        for (0..2) |a| {
            // Kernel first: `kernel - 1` underflows in usize when it is 0, which
            // would surface as "operation caused overflow" instead of a sentence.
            if (cfg.kernel[a] == 0)
                @compileError(std.fmt.comptimePrint("conv: kernel_{s} must be >= 1", .{axis_names[a]}));
            if (cfg.stride[a] == 0)
                @compileError(std.fmt.comptimePrint("conv: stride_{s} must be >= 1", .{axis_names[a]}));
            if (cfg.dilation[a] == 0)
                @compileError(std.fmt.comptimePrint("conv: dilation_{s} must be >= 1", .{axis_names[a]}));
            if (cfg.in_shape[a] == 0)
                @compileError(std.fmt.comptimePrint(
                    "conv: {s}_in must be >= 1 — the flat operand carries h_in*w_in only, so the " ++
                        "node must declare both extents (a 1-D signal says h_in = 1)",
                    .{axis_names[a]},
                ));
            if (cfg.in_shape[a] + 2 * cfg.pad[a] < cfg.dilation[a] * (cfg.kernel[a] - 1) + 1)
                @compileError(std.fmt.comptimePrint(
                    "conv: kernel_{s} {d} does not fit the padded extent {d}",
                    .{ axis_names[a], cfg.kernel[a], cfg.in_shape[a] + 2 * cfg.pad[a] },
                ));
        }
    }

    return struct {
        pub const groups = cfg.groups;
        pub const shared = cfg.shared;
        pub const channel_in = cfg.channel_in;
        pub const channel_out = cfg.channel_out;
        pub const kernel = cfg.kernel;
        pub const in_shape = cfg.in_shape;
        pub const stride = cfg.stride;
        pub const pad = cfg.pad;
        pub const dilation = cfg.dilation;

        pub const h_in = in_shape[0];
        pub const w_in = in_shape[1];

        /// Output extents — the one place they are computed. A window that does not
        /// fit the padded extent is rejected by the comptime gate above, so neither
        /// can underflow.
        pub const h_out: usize = ((h_in + 2 * pad[0] - dilation[0] * (kernel[0] - 1) - 1) / stride[0]) + 1;
        pub const w_out: usize = ((w_in + 2 * pad[1] - dilation[1] * (kernel[1] - 1) - 1) / stride[1]) + 1;

        /// Output positions per partition: gemm's `m`, and the flat length of one
        /// output channel. This is the single name for that length — a 1-D output
        /// is the h_out == 1 case, not a differently-named quantity.
        pub const spatial_out = h_out * w_out;

        /// Channels per group; the kernel works one group at a time.
        pub const cin_s = channel_in / groups;
        pub const cout_s = channel_out / groups;

        /// Weight rows: one block per group when every group has its own filter,
        /// a single block when they share one. This is the count a caller must pin
        /// the weight's row count to — both layouts are valid matrices, so nothing
        /// else about the shapes tells them apart.
        pub const weight_rows = if (shared) cout_s else channel_out;

        /// Input values per channel — the flat extent of the `(channel_in, ...)`
        /// operand.
        pub const spatial_in = h_in * w_in;

        /// Taps contracted per output position: gemm's `k`. This is also the
        /// row length of the folded weight, `(cout_s, patch_len)`.
        pub const patch_len = kernel[0] * kernel[1] * cin_s;

        /// Elements of the window matrix for one partition — the size the VM's
        /// container-scope scratch must hold.
        pub const cols_len = spatial_out * patch_len;

        /// Materialize the im2col window matrix for **one partition** into `cols`:
        ///
        ///     cols[py*w_out + px][c*patch_len + ky*kernel_w + kx]
        ///         = x[c][py*stride_h - pad_h + ky*dilation_h][px*stride_w - pad_w + kx*dilation_w]
        ///
        /// with 0.0 wherever either coordinate falls outside the image, and taps
        /// enumerated `ky*kernel_w + kx` — row-major over (h, w), which is what makes
        /// the weight fold `(C_out, C_in, kH, kW) → (cout_s, patch_len)` line up with
        /// the columns. `x` is one partition's image, `(cin_s, spatial_in)`
        /// row-major.
        ///
        /// The output is deliberately **position-major**: that is gemm's `A` operand
        /// (m = spatial_out), which keeps a possibly-f32 weight in gemm's codec slot
        /// instead of forcing an f64 copy of it.
        ///
        /// The row bounds check is hoisted out of the inner loop: a tap row landing
        /// in the padding zeroes its whole `kernel_w` run, so the inner loop carries
        /// one comparison per tap rather than two. At `kernel_h == 1` (a 1-D
        /// convolution) both loops are trip-count 1 and the whole walk folds to the
        /// one-dimensional one.
        pub fn im2col(comptime T: type, x: []align(1) const T, cols: *[cols_len]T) void {
            const h_in_i: isize = @intCast(h_in);
            const w_in_i: isize = @intCast(w_in);
            for (0..h_out) |py| {
                const y0: isize = @as(isize, @intCast(py * stride[0])) - @as(isize, @intCast(pad[0]));
                for (0..w_out) |px| {
                    const x0: isize = @as(isize, @intCast(px * stride[1])) - @as(isize, @intCast(pad[1]));
                    const base = (py * w_out + px) * patch_len;
                    for (0..cin_s) |c| {
                        const plane = c * spatial_in;
                        for (0..kernel[0]) |ky| {
                            const ky_row = y0 + @as(isize, @intCast(ky * dilation[0]));
                            const krow = base + c * kernel[0] * kernel[1] + ky * kernel[1];
                            if (ky_row < 0 or ky_row >= h_in_i) {
                                for (0..kernel[1]) |kx| cols[krow + kx] = 0.0;
                            } else {
                                const row = plane + @as(usize, @intCast(ky_row)) * w_in;
                                for (0..kernel[1]) |kx| {
                                    const kx_col = x0 + @as(isize, @intCast(kx * dilation[1]));
                                    cols[krow + kx] = if (kx_col < 0 or kx_col >= w_in_i)
                                        0.0
                                    else
                                        x[row + @as(usize, @intCast(kx_col))];
                                }
                            }
                        }
                    }
                }
            }
        }

        /// One partition: im2col → the channel-major contraction, written into
        /// `dst`.
        ///
        /// The graph's contract for this node is `(cout_s, spatial_out)`
        /// channel-major, while one position's contraction naturally yields a
        /// `(cout_s,)` column. So the loop order is channel-outer,
        /// position-inner: every output channel's row is a contiguous run of
        /// `dst`, and the contract is written directly instead of being produced
        /// position-major and transposed afterwards. (Getting that transpose
        /// wrong is the bug that once silently wrote every output channel onto
        /// row 0.)
        ///
        /// `la.dot` is the same contraction `la.gemm` performs, called with the
        /// same operands in the same order (the f64 `cols` row first, the codec
        /// weight row second), so the arithmetic is unchanged — only where the
        /// result lands. `gemm`'s `alpha`/`beta` were both 1.0 here, and the bias
        /// rode its `c_len == n` per-column case, i.e. one value per output
        /// channel.
        ///
        /// The integer interior takes the opposite loop order. A patch depends
        /// only on its position, but it sits inside the channel loop, and
        /// `la.dot`'s int8 arm quantizes its activation operand on every call —
        /// so a patch was quantized `cout_s` times (resnet18's first layer: 64
        /// x 3136 patches x 576 elements = 115.6M element-ops, the same count as
        /// its MACs). Moving the position loop outside quantizes each patch once
        /// and calls `dotInt` directly. The layout contract does not move with
        /// it: `dst[o*spatial_out + j]` is still channel-major, and the writes
        /// were always disjoint and unaccumulated, so only the order of
        /// independent stores changes.
        ///
        /// `w` is one group's row block: the shared block when `shared`, otherwise
        /// this group's own. The caller decides, because only the row count says
        /// which convention the weight was baked for.
        /// `scales` is this group's slice of the per-output-channel step, or `[]`
        /// for every encoding that carries one scale per tensor. It is applied to
        /// the contraction result, the multiply `finish` would have made with a
        /// shared constant.
        fn applyIntoScales(
            comptime T: type,
            comptime C: type,
            x: []align(1) const T,
            w: []align(1) const la.WElem(C),
            b: []align(1) const T,
            comptime bias_len: usize,
            cols: *[cols_len]T,
            dst: []T,
            scales: []align(1) const f64,
        ) void {
            comptime {
                if (bias_len != 1 and bias_len != cout_s)
                    @compileError("conv: per-sample bias must be (cout_s,) or a scalar");
            }
            std.debug.assert(!la.codecOf(C).per_channel or scales.len == cout_s);
            im2col(T, x, cols);
            const K = la.codecOf(C);
            // An integer interior repays a two-pass prologue over the patch only
            // when the channel loop is there to share it and the patch can fill
            // a lane group. Both conditions are comptime, so a conv that fails
            // either one compiles to the f64 sweep and nothing else.
            const int8_pays = K.int8 and patch_len >= la.I8_MIN_K and cout_s >= I8_MIN_COUT;
            if (int8_pays) {
                // Position outer, channel inner: one quantization per patch. The
                // f64/narrow paths below are untouched, so a graph that does not
                // compute in integers compiles to the kernels it always did.
                var qa: [patch_len]i8 = undefined;
                for (0..spatial_out) |j| {
                    const a_scale = la.quantizeInto(f64, &qa, cols[j * patch_len ..][0..patch_len]);
                    for (0..cout_s) |o| {
                        const wrow = w[o * patch_len ..][0..patch_len];
                        const bias: f64 = if (bias_len == 1) b[0] else b[o];
                        dst[o * spatial_out + j] = @floatCast(K.finishInt(la.dotInt(patch_len, &qa, wrow), a_scale) + bias);
                    }
                }
                return;
            }
            // A codec whose integer interior cannot pay still has integer
            // weights, and must contract them in f64 rather than requantize a
            // patch that has no channel loop to share it (the depthwise case).
            const CF = if (K.int8) la.withAct(C, .f64) else C;
            for (0..cout_s) |o| {
                const wrow = w[o * patch_len ..][0..patch_len];
                const bias: f64 = if (bias_len == 1) b[0] else b[o];
                // One scale per filter, not one per tensor: this is the multiply a
                // per-tensor codec gets from `finish` with its comptime constant.
                const sc: f64 = if (comptime K.per_channel) scales[o] else 1.0;
                for (0..spatial_out) |j| {
                    dst[o * spatial_out + j] = @floatCast(sc * la.dot(
                        T,
                        patch_len,
                        CF,
                        cols[j * patch_len ..][0..patch_len],
                        wrow,
                    ) + bias);
                }
            }
        }

        /// One group's block, for the encodings that carry a single scale per
        /// tensor. A per-channel codec has no way to receive its scales here, so
        /// it is refused by name rather than contracting unscaled.
        pub fn applyInto(
            comptime T: type,
            comptime C: type,
            x: []align(1) const T,
            w: []align(1) const la.WElem(C),
            b: []align(1) const T,
            comptime bias_len: usize,
            cols: *[cols_len]T,
            dst: []T,
        ) void {
            comptime {
                if (la.codecOf(C).per_channel)
                    @compileError("conv: a per-channel codec needs its scales — call " ++
                        "forwardInto (the VM's .conv arm does)");
            }
            applyIntoScales(T, C, x, w, b, bias_len, cols, dst, &[_]f64{});
        }

        /// [`applyInto`]'s block returned by value; see the module doc in
        /// linalg.zig for when to use which convention.
        pub fn apply(
            comptime T: type,
            comptime C: type,
            x: []align(1) const T,
            w: []align(1) const la.WElem(C),
            b: []align(1) const T,
            comptime bias_len: usize,
            cols: *[cols_len]T,
        ) [cout_s * spatial_out]T {
            var out: [cout_s * spatial_out]T = undefined;
            applyInto(T, C, x, w, b, bias_len, cols, &out);
            return out;
        }

        /// Whole layer: one `applyInto` per group, written straight into `dst`.
        /// Group `si` reads input channels `[si*cin_s, (si+1)*cin_s)`, writes
        /// output channels `[si*cout_s, (si+1)*cout_s)`, and contracts the `si`-th
        /// weight row block — or the one shared block when `shared`, which is the
        /// whole difference between the two conventions. With `groups == 1` this is
        /// a plain convolution.
        ///
        /// Each group's block is written in place at its own offset in `dst`, so
        /// the per-group result is never materialised and copied: the old shape
        /// reserved a `cout_s*spatial_out` stack array per group and then copied it
        /// into `out[si*cout_s*spatial_out..]`.
        /// `scales` carries the per-output-channel dequantization step for a
        /// `.q8c` weight (`[]` for every other encoding). It multiplies the
        /// contraction result, which is where `finish` would have applied a
        /// single per-tensor constant.
        pub fn forwardInto(
            comptime T: type,
            comptime C: type,
            x: []align(1) const T,
            w: []align(1) const la.WElem(C),
            b: []align(1) const T,
            comptime bias_len: usize,
            cols: *[cols_len]T,
            dst: []T,
            scales: []align(1) const f64,
        ) void {
            comptime {
                if (bias_len != 1 and bias_len != channel_out)
                    @compileError("conv: bias must be (channel_out,) or a scalar");
            }
            std.debug.assert(!la.codecOf(C).per_channel or scales.len == weight_rows);
            for (0..groups) |si| {
                const xs: []align(1) const T = x[si * cin_s * spatial_in ..][0 .. cin_s * spatial_in];
                const bs: []align(1) const T = if (bias_len == 1) b else b[si * cout_s ..][0..cout_s];
                // Shared: the same rows for every group. Grouped: this group's own
                // block, so the blob is (channel_out, patch_len) and grows with the
                // group count the way torch's weight does.
                const ws: []align(1) const la.WElem(C) = if (shared)
                    w[0 .. cout_s * patch_len]
                else
                    w[si * cout_s * patch_len ..][0 .. cout_s * patch_len];
                const ss: []align(1) const f64 = if (comptime la.codecOf(C).per_channel)
                    (if (shared) scales else scales[si * cout_s ..][0..cout_s])
                else
                    scales;
                applyIntoScales(
                    T,
                    C,
                    xs,
                    ws,
                    bs,
                    if (bias_len == 1) 1 else cout_s,
                    cols,
                    dst[si * cout_s * spatial_out ..],
                    ss,
                );
            }
        }

        /// [`forwardInto`]'s layer returned by value; see the module doc in
        /// linalg.zig for when to use which convention. The VM's `.conv` arm uses
        /// `forwardInto`, because a layer's output is activation-sized.
        pub fn forward(
            comptime T: type,
            comptime C: type,
            x: []align(1) const T,
            w: []align(1) const la.WElem(C),
            b: []align(1) const T,
            comptime bias_len: usize,
            cols: *[cols_len]T,
        ) [channel_out * spatial_out]T {
            var out: [channel_out * spatial_out]T = undefined;
            forwardInto(T, C, x, w, b, bias_len, cols, &out, &[_]f64{});
            return out;
        }
    };
}

/// 1-D convolution is conv2d on a unit height axis, so the implementation is
/// reused rather than restated: this translates the scalar geometry into the
/// per-axis one and returns the same type. Nothing here computes.
pub fn Conv1d(comptime cfg: Conv1dConfig) type {
    return Conv2d(.{
        .channel_in = cfg.channel_in,
        .channel_out = cfg.channel_out,
        .in_shape = .{ 1, cfg.l_in },
        .kernel = .{ 1, cfg.kernel },
        .stride = .{ 1, cfg.stride },
        .pad = .{ 0, cfg.pad },
        .dilation = .{ 1, cfg.dilation },
        .groups = cfg.groups,
        .shared = cfg.shared,
    });
}
