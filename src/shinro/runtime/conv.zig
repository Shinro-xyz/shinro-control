// runtime/conv.zig — 1-D convolution as a comptime namespace over the shared
// linalg kernels. One composition: im2col (the window matrix) → la.gemm (the
// contraction) → channel-major copy-out. No state, no allocation; every geometry
// parameter is comptime and every derived length is stated once.
//
// Layout contract, which is why im2col is position-major: gemm's `a` operand is
// fixed f64 and its `b` operand carries the weight dtype, so the signal matrix
// has to be `A` (m = l_out) and the weight stays in gemm's `TB` slot — that is
// what lets an f32 weight blob skip an f64 copy.
//
// `samples` is NOT ONNX/PyTorch's `groups`. There, `groups` partitions channels
// and gives every group its own filter (groups == C_in == C_out is depthwise
// conv). Here `samples` partitions channels and runs ONE filter over every
// partition: N independent signals through the same kernel, which is what an
// MPPI rollout batch needs and what keeps the weight blob from growing with N.
// The two conventions are not interchangeable, so the name deliberately differs.

const std = @import("std");
const la = @import("linalg.zig");

/// Geometry for `Conv1d`. `channel_in`/`channel_out` are totals; the kernel works
/// one sample at a time (`cin_s`/`cout_s`), and the single weight of shape
/// `(cout_s, cin_s*kernel)` is shared by every sample, so the weight blob does
/// not grow with `samples`.
pub const ConvConfig = struct {
    channel_in: usize,
    kernel: usize,
    channel_out: usize,
    l_in: usize,
    stride: usize = 1,
    pad: usize = 0,
    dilation: usize = 1,
    /// Independent channel groups sharing one filter — a sample/batch axis, not
    /// ONNX's per-group-filter axis. `1` is a plain convolution.
    samples: usize = 1,
};

pub fn Conv1d(comptime cfg: ConvConfig) type {
    comptime {
        if (cfg.stride == 0 or cfg.dilation == 0)
            @compileError("conv1d: stride/dilation must be >= 1");
        if (cfg.samples == 0 or cfg.channel_in % cfg.samples != 0 or cfg.channel_out % cfg.samples != 0)
            @compileError("conv1d: cin and cout must be divisible by samples");
        // Before the geometry check below: `kernel - 1` underflows in usize when
        // kernel is 0, which would surface as "operation caused overflow" instead
        // of a sentence.
        if (cfg.kernel == 0) @compileError("conv1d: kernel must be >= 1");
        if (cfg.channel_in == 0 or cfg.channel_out == 0)
            @compileError("conv1d: channel counts must be >= 1");
        if (cfg.l_in + 2 * cfg.pad < cfg.dilation * (cfg.kernel - 1) + 1)
            @compileError("conv1d: kernel wider than the padded signal");
    }

    return struct {
        pub const samples = cfg.samples;
        pub const kernel = cfg.kernel;
        pub const channel_out = cfg.channel_out;
        pub const channel_in = cfg.channel_in;
        pub const pad = cfg.pad;
        pub const dilation = cfg.dilation;
        pub const l_in = cfg.l_in;
        pub const stride = cfg.stride;

        /// The one place the output length is computed. A window that does not fit
        /// the padded signal is rejected by the comptime gate above, so this cannot
        /// underflow.
        pub const l_out: usize = (l_in + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1;

        /// Channels per sample; the kernel works one sample at a time.
        pub const cin_s = channel_in / samples;
        pub const cout_s = channel_out / samples;

        /// Materialize the im2col window matrix for **one sample**:
        ///
        ///     cols[p][c*kernel + j] = x[c][p*stride - pad + j*dilation]   (0.0 outside [0, l_in))
        ///
        /// `x` is one sample's signal, `(cin_s, l_in)` row-major. The output is
        /// `(l_out, cin_s*kernel)` and deliberately **position-major**: that is
        /// gemm's `A` operand (m = l_out), which keeps a possibly-f32 weight in
        /// gemm's `TB` slot instead of forcing an f64 copy of it.
        pub fn im2col(x: []const f64) [l_out * cin_s * kernel]f64 {
            var cols: [l_out * cin_s * kernel]f64 = undefined;
            for (0..l_out) |p| {
                const lo: isize = @as(isize, @intCast(p * stride)) - @as(isize, @intCast(pad));
                const base = p * (cin_s * kernel);
                for (0..cin_s) |c| {
                    for (0..kernel) |k| {
                        const t = lo + @as(isize, @intCast(k * dilation));
                        cols[base + c * kernel + k] = if (t < 0 or t >= @as(isize, @intCast(l_in))) 0.0 else x[c * l_in + @as(usize, @intCast(t))];
                    }
                }
            }
            return cols;
        }

        /// One sample: im2col → gemm → channel-major copy-out.
        ///
        /// gemm gives `out[p][o] = Σ_cols cols[p][·]·w[o][·] + bias[o]` via
        /// `m = l_out, n = cout_s, transB = true`; the bias rides gemm's
        /// `c_len == n` row case, i.e. exactly one value per output channel. The
        /// result is position-major, so the copy-out transposes it back to the
        /// graph's `(cout_s, l_out)` contract.
        ///
        /// `w` is the *shared* weight: the caller passes the same slice for every
        /// sample, which is the whole point of the `samples` axis.
        pub fn apply(
            comptime TB: type,
            x: []const f64,
            w: []const TB,
            b: []const f64,
            comptime bias_len: usize,
        ) [cout_s * l_out]f64 {
            comptime {
                if (bias_len != 1 and bias_len != cout_s)
                    @compileError("conv1d: per-sample bias must be (cout_s,) or a scalar");
            }
            const cols = im2col(x);
            const r = la.gemm(
                l_out,
                cin_s * kernel,
                cout_s,
                1.0,
                1.0,
                true,
                TB,
                &cols,
                w,
                b,
                if (bias_len == 1) 1 else cout_s,
            );

            var out: [cout_s * l_out]f64 = undefined;
            for (0..l_out) |j| {
                for (0..cout_s) |o| {
                    out[o * l_out + j] = r[j * cout_s + o];
                }
            }
            return out;
        }

        /// Whole layer: one `apply` per sample, all sharing `w`. Sample `si` reads
        /// input channels `[si*cin_s, (si+1)*cin_s)` and writes output channels
        /// `[si*cout_s, (si+1)*cout_s)`, so with `samples == 1` this is a plain
        /// convolution and with `samples == channel_in == channel_out` it is N
        /// independent signals through one filter.
        pub fn forward(
            comptime TB: type,
            x: []const f64,
            w: []const TB,
            b: []const f64,
            comptime bias_len: usize,
        ) [channel_out * l_out]f64 {
            comptime {
                if (bias_len != 1 and bias_len != channel_out)
                    @compileError("conv1d: bias must be (channel_out,) or a scalar");
            }
            var out: [channel_out * l_out]f64 = undefined;
            for (0..samples) |si| {
                const xs: []const f64 = x[si * cin_s * l_in ..][0 .. cin_s * l_in];
                const bs: []const f64 = if (bias_len == 1) b else b[si * cout_s ..][0..cout_s];
                const r = apply(TB, xs, w, bs, if (bias_len == 1) 1 else cout_s);
                for (0..cout_s * l_out) |i| out[si * cout_s * l_out + i] = r[i];
            }
            return out;
        }
    };
}
