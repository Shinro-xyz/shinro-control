"""Op-handler registry for the graph interpreter.

This is the data-driven "switch" over op kinds. The interpreter
(:mod:`shinro.codegen.interpreter`) is a 5-line loop that dispatches each
node through ``OP_HANDLERS[node.op]``. Adding support for a new op is a
one-decorator affair — no interpreter edit, no if/elif ladder.

Each handler has the signature::

    handler(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray])
        -> np.ndarray

where ``values`` maps node ids to already-computed numpy arrays and
``inputs`` maps the graph's named input ports to their fed values. The
handler returns the numpy array for its node, which the interpreter stores
back into ``values``.

The initial op set covers what ``KalmanFilter.estimate`` and
``LQR.compute`` use (matmul, add, sub, mul, transpose, inv, const, input,
output) plus the glue ops the composition pass inserts (reshape, clip, neg).
PID's ``where`` and ``copy`` are included to support the swap test. The
deterministic-policy ops (tanh, relu, div, exp, argmax, one_hot, slice)
cover NN controllers run in deterministic mode (no sampling), so a learned
policy's forward pass traces and lowers like any classical controller.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import osqp
from scipy import sparse

from shinro.codegen.tracing import Node
from shinro.codegen.vm_schema import AttrSpec, VmOp, register_vm_op

OpHandler = Callable[[Node, dict[int, np.ndarray], dict[str, np.ndarray]], np.ndarray]

OP_HANDLERS: dict[str, OpHandler] = {}


@dataclass(frozen=True)
class TraceSpec:
    """Trace-time metadata for an op — the third facet of its registration.

    The handler is the computation and the :class:`VmOp` is the lowering; this
    declares how the op is *traced*. For most ops it is unnecessary: the
    operands are derived as the signature params that are not attributes (the
    attribute set already comes from ``VmOp``), and the output shape defaults to
    running the handler on ``zeros(input_shape)``. A field is needed only when
    that default is wrong.

    Args:
        params: A throwaway function whose signature is the op's public call
            signature, e.g. ``lambda a, b, *, alpha=1.0: None``. Only needed when
            ``ArrayBackend`` does not declare the op (the trace/lower-only ops).
        attrs: Signature params that are emit attrs but are **not** in the
            ``VmOp`` (e.g. ``one_hot``'s ``depth``, ``slice``'s ``stop``).
        variadic: The name of a param holding a *list* of tracers — spliced into
            N node inputs (:func:`stack`/:func:`concat`).
        shape: ``(operand_shapes, attrs) -> out_shape``, replacing the default
            dummy-exec shape (needed where the handler can't run on zeros, e.g.
            :func:`inv` of a singular zero matrix, or an attr-driven shape).
    """

    params: Callable[..., Any] | None = None
    attrs: tuple[str, ...] = ()
    variadic: str | None = None
    shape: Callable[[tuple[tuple[int, ...], ...], dict[str, Any]], tuple[int, ...]] | None = None
    validate: Callable[[tuple[tuple[int, ...], ...], dict[str, Any]], None] | None = None


#: op name -> trace spec, populated by ``register_op`` (default: empty).
TRACE_SPECS: dict[str, TraceSpec] = {}


def register_op(name: str, *, vm: VmOp, trace: TraceSpec | None = None) -> Callable[[OpHandler], OpHandler]:
    """Register a handler for an op name. The data-driven switch.

    ``vm`` is **mandatory**: it declares the op's Zig lowering schema (see
    :mod:`shinro.codegen.vm_schema`). This is the *only* place a VM op's
    serialization is declared — the lowerer derives the enum, the baked attr
    tables, the packed ``aux`` word, and the manifest from it. An op with no
    scalar attributes and no rename still declares ``vm=VmOp()`` explicitly, so
    no op can lower by silent default and the schema set can never drift from
    the handler set.

    ``trace`` is optional: it declares the trace-time behaviour only where the
    defaults (operands = non-attr params; shape = handler on zeros) don't fit.
    The tracer is generated from it, so adding an op is one decorator, not a
    method in :mod:`shinro.codegen.trace_backend`.
    """

    def decorator(fn: OpHandler) -> OpHandler:
        OP_HANDLERS[name] = fn
        register_vm_op(name, vm)
        TRACE_SPECS[name] = trace or TraceSpec()
        return fn

    return decorator


# ─── trace-time guards (declared here, not as tracer methods) ──────────────


def _require_nonempty_stack(shapes: tuple, attrs: dict) -> None:
    if not shapes:
        raise NotImplementedError("TraceBackend.stack of empty list")


def _validate_concat(shapes: tuple, attrs: dict) -> None:
    if not shapes:
        raise NotImplementedError("TraceBackend.concat of empty list")
    axis = attrs.get("axis", 0)
    if axis not in (0, 1):
        raise NotImplementedError(f"TraceBackend.concat axis={axis} (only 0 and 1 are representable)")
    if axis == 1 and any(s[0] != shapes[0][0] for s in shapes):
        raise ValueError("TraceBackend.concat axis=1 needs equal row counts")


def _validate_gather(shapes: tuple, attrs: dict) -> None:
    axis = attrs.get("axis", 0)
    if axis not in (0, 1):
        raise NotImplementedError(f"TraceBackend.gather axis={axis} (only 0 and 1 are representable)")
    if axis == 1 and len(shapes[0]) < 2:
        raise NotImplementedError("TraceBackend.gather axis=1 needs a 2-D operand")


# ─── graph-structure ops ──────────────────────────────────────────────────


@register_op("const", vm=VmOp(vm_name="cst"))
def _const(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return node.attrs["value"]


@register_op("input", vm=VmOp(vm_name="inp"))
def _input(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    name = node.attrs["name"]
    if name not in inputs:
        raise KeyError(f"graph input '{name}' not provided")
    return inputs[name]


@register_op("output", vm=VmOp(vm_name="out"))
def _output(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    # output is a marker; the interpreter collects these by name separately.
    return values[node.inputs[0]]


# ─── linear-algebra ops ───────────────────────────────────────────────────


@register_op("matmul", vm=VmOp())
def _matmul(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]] @ values[node.inputs[1]]


@register_op(
    "gemm",
    vm=VmOp(attrs=(AttrSpec("alpha", 1.0), AttrSpec("beta", 1.0)), flags=("transB",)),
    trace=TraceSpec(params=lambda a, b, c, *, alpha=1.0, beta=1.0, transB=False: None),
)
def _gemm(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Fused dense layer ``Y = alpha * (A @ B') + beta * C``.

    ``alpha``/``beta`` scale the product and the bias; ``transB`` reads the
    weight ``B`` as stored ``(n, k)`` (torch ``nn.Linear`` layout) and
    contracts its rows, i.e. the same values a lazy ``B.T`` would produce with
    no data movement. This is the numpy oracle for the Zig ``linalg.gemm``
    kernel — the broadcast on ``C`` (scalar / ``(n,)`` / full) comes free from
    numpy and is mirrored by the kernel's ``c_len`` dispatch.
    """
    a = values[node.inputs[0]]
    b = values[node.inputs[1]]
    c = values[node.inputs[2]]
    if node.attrs.get("transB", False):
        b = b.T
    return node.attrs.get("alpha", 1.0) * (a @ b) + node.attrs.get("beta", 1.0) * c


@register_op(
    "conv",
    vm=VmOp(
        attrs=(
            AttrSpec("kernel_h", 1),
            AttrSpec("kernel_w", 0),
            AttrSpec("spatial_h", 1),
            AttrSpec("spatial_w", 0),
            AttrSpec("stride_h", 1),
            AttrSpec("stride_w", 1),
            AttrSpec("pad_h", 0),
            AttrSpec("pad_w", 0),
            AttrSpec("dilation_h", 1),
            AttrSpec("dilation_w", 1),
            AttrSpec("groups", 1),
        ),
        # `shared` is a bool, so it rides an aux bit (the gemm transB pattern)
        # rather than a table of 0.0/1.0.
        flags=("shared",),
    ),
    trace=TraceSpec(
        params=lambda x,
        w,
        b,
        *,
        kernel_h=1,
        kernel_w=0,
        spatial_h=1,
        spatial_w=0,
        stride_h=1,
        stride_w=1,
        pad_h=0,
        pad_w=0,
        dilation_h=1,
        dilation_w=1,
        groups=1,
        shared=False: None
    ),
)
def _conv(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """2-D convolution: cross-correlation over ``groups`` channel partitions.

    ``x`` is ``(channel_in, spatial_h*spatial_w)`` row-major with the h axis
    outermost — an image is ONNX's NCHW with the batch axis dropped, and a 1-D
    signal declares ``spatial_h = 1``. ``w`` is ``(weight_rows, cin_g*kH*kW)``,
    channel-major then tap (``ky*kW + kx``). ``b`` is ``(channel_out,)`` or a
    single shared bias.

    Geometry is **declared**, never inferred: ``kernel_h/kernel_w`` name the
    window, ``spatial_h/spatial_w`` name the input extents and are pinned against
    the operand's length, and the weight's column count is pinned against
    ``cin_g*kH*kW``. A flat operand has forgotten which axis is which — a 4x6 and
    a 6x4 image are both 24 values — so the declaration is the only thing that
    says so, and every disagreement is an error rather than an inference.

    ``groups`` is ONNX/PyTorch's ``groups``: it partitions the channels and gives
    every group its own filter, so ``groups == C_in == C_out`` is depthwise conv
    and the weight is ``(C_out, C_in/groups, kH*kW)``. Group ``s`` reads input
    channels ``[s*cin_g, (s+1)*cin_g)`` and writes output channels
    ``[s*cout_g, (s+1)*cout_g)``; taps outside the image are zero padding. With
    ``groups == 1`` this is a plain convolution.

    ``shared`` selects the other convention: **one** filter across every group,
    weight ``(cout_g, cin_g*kH*kW)``, so the blob does not grow with the group
    count. That is the MPPI sample batch — N rollouts of the same policy through
    one kernel — and with ``groups == channel_in == channel_out`` it is N
    independent signals. Both conventions are valid matrices, so the row count is
    what tells them apart: ``cout_g`` rows are shared, ``channel_out`` rows are
    grouped, and anything else is refused rather than guessed.

    The Zig mirror (``runtime/conv.zig``) composes the same two steps the numpy
    body spells out — ``im2col`` for the window matrix, then ``la.gemm`` with
    ``m = spatial_out, n = cout_s, transB = true`` per group — so the two engines
    agree to the oracle tolerance rather than merely mathematically. The sum order
    differs (numpy contracts every tap at once through one ``einsum``, the kernel
    reduces a column at a time), which is why the ``.so`` comparison is tolerant
    rather than exact.

    A 1-D input whose output has a single channel stays 1-D; everything else is
    ``(channel_out, spatial_out)``. That keeps the VM's ``rows=n, cols=1, vec=true``
    convention unambiguous — ``vec`` implies ``channel_out == 1``.
    """
    x = values[node.inputs[0]]
    w = values[node.inputs[1]]
    b = values[node.inputs[2]]

    def attr(name: str, default: int) -> int:
        return int(node.attrs.get(name, default))

    kernel_h, kernel_w = attr("kernel_h", 1), attr("kernel_w", 0)
    spatial_h, spatial_w = attr("spatial_h", 1), attr("spatial_w", 0)
    stride_h, stride_w = attr("stride_h", 1), attr("stride_w", 1)
    pad_h, pad_w = attr("pad_h", 0), attr("pad_w", 0)
    dil_h, dil_w = attr("dilation_h", 1), attr("dilation_w", 1)
    groups = attr("groups", 1)
    shared = bool(node.attrs.get("shared", False))
    if kernel_w < 1 or spatial_w < 1:
        raise ValueError(
            f"conv: kernel_w={kernel_w} / spatial_w={spatial_w} must be declared (>= 1) — the window and "
            "the input extents are geometry the node states, not something read off the operand"
        )
    if min(kernel_h, spatial_h, stride_h, stride_w, dil_h, dil_w) < 1 or groups < 1 or min(pad_h, pad_w) < 0:
        raise ValueError(
            f"conv: kernel/stride/dilation/groups must be >= 1 and pads >= 0, got "
            f"kernel={kernel_h}x{kernel_w} spatial={spatial_h}x{spatial_w} stride={stride_h}x{stride_w} "
            f"pad={pad_h}x{pad_w} dilation={dil_h}x{dil_w} groups={groups}"
        )

    vec = x.ndim == 1
    channel_in = 1 if vec else x.shape[0]
    if channel_in * spatial_h * spatial_w != x.size:
        raise ValueError(
            f"conv: operand of shape {x.shape} is not (channel_in={channel_in},"
            f" spatial_h={spatial_h}, spatial_w={spatial_w}) = {channel_in * spatial_h * spatial_w} values"
        )
    if channel_in % groups != 0:
        raise ValueError(f"conv: {channel_in} input channels do not divide across groups={groups}")
    cin_g = channel_in // groups

    if w.ndim != 2 or w.shape[1] % cin_g != 0:
        raise ValueError(
            f"conv: weight shape {w.shape} is not (weight_rows, cin_g*kH*kW) for channel_in={channel_in}, "
            f"groups={groups}, kernel={kernel_h}x{kernel_w}"
        )
    patch_len = int(w.shape[1])
    if patch_len != cin_g * kernel_h * kernel_w:
        raise ValueError(
            f"conv: weight has {patch_len} taps per row but cin_g*kH*kW = {cin_g}*{kernel_h}*{kernel_w} = "
            f"{cin_g * kernel_h * kernel_w} — kernel_h/kernel_w must name the window the weight was built for"
        )
    rows = int(w.shape[0])
    if shared:
        cout_g = rows
    else:
        if rows % groups != 0:
            raise ValueError(f"conv: grouped weight has {rows} rows, not a multiple of groups={groups}")
        cout_g = rows // groups
    channel_out = groups * cout_g

    # The declared shape is the second witness for the weight layout: a shared and
    # a grouped weight disagree on the row count whenever groups > 1, and a graph
    # whose declared shape came from ONNX intent is refused here instead of
    # silently returning a differently grouped tensor. `shape` is empty for the
    # tracer's shape probe, which has no declared shape yet.
    if node.shape:
        declared = node.shape[0] if len(node.shape) == 2 else 1
        if declared != channel_out:
            raise ValueError(
                f"conv: declared output {tuple(node.shape)} implies {declared} channel(s), but "
                f"{tuple(w.shape)} with groups={groups}, shared={shared} gives {channel_out}"
            )

    x3 = np.asarray(x, dtype=np.float64).reshape(channel_in, spatial_h, spatial_w)
    if spatial_h + 2 * pad_h < dil_h * (kernel_h - 1) + 1:
        raise ValueError(f"conv: kernel_h {kernel_h} taller than the padded height (H={spatial_h}, pad={pad_h})")
    if spatial_w + 2 * pad_w < dil_w * (kernel_w - 1) + 1:
        raise ValueError(f"conv: kernel_w {kernel_w} wider than the padded width (W={spatial_w}, pad={pad_w})")
    if pad_h or pad_w:
        x3 = np.pad(x3, ((0, 0), (pad_h, pad_h), (pad_w, pad_w)))

    # (channel_in, h_out, w_out, kH, kW): every output position's patch, as a
    # view. A dilated kernel spans `dil*(k-1)+1` raw samples per axis and takes
    # every `dil`-th tap inside that span — striding the *window* axis by dilation
    # instead would skip whole windows, which is stride, not dilation.
    span_h = dil_h * (kernel_h - 1) + 1
    span_w = dil_w * (kernel_w - 1) + 1
    win = np.lib.stride_tricks.sliding_window_view(x3, (span_h, span_w), axis=(1, 2))
    win = win[:, ::stride_h, ::stride_w, ::dil_h, ::dil_w]
    h_out, w_out = win.shape[1], win.shape[2]
    win = win.reshape(groups, cin_g, h_out, w_out, kernel_h, kernel_w)

    wk = np.asarray(w, dtype=np.float64).reshape(
        (cout_g, cin_g, kernel_h, kernel_w)
        if shared
        else (groups, cout_g, cin_g, kernel_h, kernel_w)
    )
    # Shared: one filter block contracts against every group. Grouped: each group
    # contracts its own block, which is why the group axis appears in both
    # operands of the second subscript.
    y = np.einsum("scxyuv,ocuv->soxy" if shared else "scxyuv,socuv->soxy", win, wk)
    y = np.ascontiguousarray(y).reshape(channel_out, h_out * w_out)

    bias = np.asarray(b, dtype=np.float64).reshape(-1)
    if bias.size not in (1, channel_out):
        raise ValueError(f"conv: bias must be a scalar or ({channel_out},), got shape {bias.shape}")
    y = y + (bias[0] if bias.size == 1 else bias.reshape(-1, 1))
    return y.reshape(-1) if (vec and channel_out == 1) else y


def _pool_out_extent(
    extent: int, kernel: int, pad: int, stride: int, dilation: int, ceil_mode: bool
) -> int:
    """Output extent per axis — the numpy mirror of ``runtime/pool.zig``'s ``outExtent``.

    PyTorch's ``pooling_output_shape_pad_lr``: round the output up under
    ``ceil_mode``, then drop a last window whose start lies at or past the padded
    image (without that correction an all-padding output row can appear). Kept in
    one place so the importer's recorded extents and the kernel's derived ones are
    the same arithmetic; ``_pool`` cross-checks the result against the traced
    operand, so a drift between the two is a test failure rather than a wrong
    image.
    """
    span = dilation * (kernel - 1) + 1
    num = extent + 2 * pad - span + (stride - 1 if ceil_mode else 0)
    out = num // stride + 1
    if ceil_mode and (out - 1) * stride >= extent + pad:
        out -= 1
    return out


@register_op(
    "pool",
    vm=VmOp(
        attrs=(
            AttrSpec("kernel_h", 1),
            AttrSpec("kernel_w", 0),
            AttrSpec("spatial_h", 1),
            AttrSpec("spatial_w", 0),
            AttrSpec("stride_h", 1),
            AttrSpec("stride_w", 1),
            AttrSpec("pad_h", 0),
            AttrSpec("pad_w", 0),
            AttrSpec("dilation_h", 1),
            AttrSpec("dilation_w", 1),
        ),
        # Three bools: which reducer, the average divisor, and the ceil rounding.
        flags=("average", "count_include_pad", "ceil_mode"),
    ),
    trace=TraceSpec(
        params=lambda x,
        *,
        kernel_h=1,
        kernel_w=0,
        spatial_h=1,
        spatial_w=0,
        stride_h=1,
        stride_w=1,
        pad_h=0,
        pad_w=0,
        dilation_h=1,
        dilation_w=1,
        average=False,
        count_include_pad=False,
        ceil_mode=False: None
    ),
)
def _pool(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """2-D max/average pooling over the flat image layout, 1-D as the ``h = 1`` case.

    One window walk serves both reducers, mirroring ``runtime/pool.zig``: the
    geometry (window, stride, padding, dilation) is shared, so splitting the two
    reductions would put two copies of the bounds arithmetic in step by hand.
    Pooling is per-channel — a window never crosses a channel plane — so this op
    has no ``groups``.

    Padding is a *value* per reducer: ``-inf`` for a max (a padded tap can never
    win) and ``0`` for an average (a padded tap adds nothing to the sum). The
    average divisor is then the one knob left, and ``count_include_pad`` picks it:
    the window clipped to the padded image (padding counted as elements) versus the
    window clipped to the real image. A max has no divisor, so the flag on a max
    pool is refused rather than ignored.

    Under ``ceil_mode`` the last window may run past the padded edge. The output
    extent is rounded up exactly as torch rounds it (:func:`_pool_out_extent`,
    correction included) and the array is padded by the difference so the vectorized
    window read has the elements the kernel's bounds check would have skipped.

    A 1-D input stays 1-D; everything else is ``(channel_in, spatial_out)``. That
    keeps the VM's ``vec`` convention unambiguous.
    """
    x = values[node.inputs[0]]

    def attr(name: str, default: int) -> int:
        return int(node.attrs.get(name, default))

    def flag(name: str) -> bool:
        return bool(node.attrs.get(name, False))

    kernel_h, kernel_w = attr("kernel_h", 1), attr("kernel_w", 0)
    spatial_h, spatial_w = attr("spatial_h", 1), attr("spatial_w", 0)
    stride_h, stride_w = attr("stride_h", 1), attr("stride_w", 1)
    pad_h, pad_w = attr("pad_h", 0), attr("pad_w", 0)
    dil_h, dil_w = attr("dilation_h", 1), attr("dilation_w", 1)
    average = flag("average")
    count_include_pad = flag("count_include_pad")
    ceil_mode = flag("ceil_mode")
    if kernel_w < 1 or spatial_w < 1:
        raise ValueError(
            f"pool: kernel_w={kernel_w} / spatial_w={spatial_w} must be declared (>= 1) — the window and "
            "the input extents are geometry the node states, not something read off the operand"
        )
    if min(kernel_h, spatial_h, stride_h, stride_w, dil_h, dil_w) < 1 or min(pad_h, pad_w) < 0:
        raise ValueError(
            f"pool: kernel/stride/dilation must be >= 1 and pads >= 0, got "
            f"kernel={kernel_h}x{kernel_w} spatial={spatial_h}x{spatial_w} "
            f"stride={stride_h}x{stride_w} pad={pad_h}x{pad_w} dilation={dil_h}x{dil_w}"
        )
    if count_include_pad and not average:
        raise ValueError("pool: count_include_pad only applies to average pooling — a max has no divisor")

    vec = x.ndim == 1
    channel_in = 1 if vec else x.shape[0]
    if channel_in * spatial_h * spatial_w != x.size:
        raise ValueError(
            f"pool: operand of shape {x.shape} is not (channel_in={channel_in},"
            f" spatial_h={spatial_h}, spatial_w={spatial_w}) = {channel_in * spatial_h * spatial_w} values"
        )

    span_h = dil_h * (kernel_h - 1) + 1
    span_w = dil_w * (kernel_w - 1) + 1
    if spatial_h + 2 * pad_h < span_h:
        raise ValueError(f"pool: kernel_h {kernel_h} does not fit the padded height (H={spatial_h}, pad={pad_h})")
    if spatial_w + 2 * pad_w < span_w:
        raise ValueError(f"pool: kernel_w {kernel_w} does not fit the padded width (W={spatial_w}, pad={pad_w})")
    h_out = _pool_out_extent(spatial_h, kernel_h, pad_h, stride_h, dil_h, ceil_mode)
    w_out = _pool_out_extent(spatial_w, kernel_w, pad_w, stride_w, dil_w, ceil_mode)

    # The declared shape is the second witness: the traced output must be
    # (channel_in, h_out*w_out), so a geometry that disagrees with what the graph
    # declared is refused here instead of returning a differently sized image.
    if node.shape:
        declared = node.shape[1] if len(node.shape) == 2 else node.shape[0]
        if declared != h_out * w_out:
            raise ValueError(
                f"pool: declared output {tuple(node.shape)} has {declared} position(s) per channel, but "
                f"kernel={kernel_h}x{kernel_w} stride={stride_h}x{stride_w} pad={pad_h}x{pad_w} "
                f"dilation={dil_h}x{dil_w} ceil_mode={ceil_mode} on {spatial_h}x{spatial_w} gives "
                f"{h_out}x{w_out} = {h_out * w_out}"
            )

    # Pad so the ceil-mode windows are reachable: the last window's far edge sits
    # at (out-1)*stride + span, which can exceed the padded extent by up to
    # stride-1. `extra` is that difference, and the values there are the same as
    # the symmetric pad (they are outside the image either way).
    pad_shape = (
        (0, 0),
        (pad_h, pad_h + max(0, (h_out - 1) * stride_h + span_h - (spatial_h + 2 * pad_h))),
        (pad_w, pad_w + max(0, (w_out - 1) * stride_w + span_w - (spatial_w + 2 * pad_w))),
    )
    x3 = np.asarray(x, dtype=np.float64).reshape(channel_in, spatial_h, spatial_w)
    xp = np.pad(x3, pad_shape, constant_values=np.float64(-np.inf) if not average else np.float64(0.0))

    def windows(a: np.ndarray) -> np.ndarray:
        """The window view: strided over positions, dilated over taps, per channel."""
        w = np.lib.stride_tricks.sliding_window_view(a, (span_h, span_w), axis=(1, 2))
        return w[:, ::stride_h, ::stride_w, ::dil_h, ::dil_w]

    win = windows(xp)
    if win.shape[1] != h_out or win.shape[2] != w_out:  # pragma: no cover — pad_shape guarantees it
        raise ValueError(f"pool: window view is {win.shape[1:3]}, expected ({h_out}, {w_out})")
    if not average:
        y = win.max(axis=(3, 4))
    else:
        # Count the taps each window really has, by windowing a mask. Separable (a
        # rectangle's count is rows*cols), and the tap slicing matches the data
        # window so a dilated pool counts only what it reads.
        ph, pw = xp.shape[1], xp.shape[2]
        real = np.zeros((1, ph, pw), dtype=np.float64)
        real[0, pad_h : pad_h + spatial_h, pad_w : pad_w + spatial_w] = 1.0
        padded = np.zeros((1, ph, pw), dtype=np.float64)
        padded[0, : spatial_h + 2 * pad_h, : spatial_w + 2 * pad_w] = 1.0
        counts = windows(real).sum(axis=(3, 4)) if not count_include_pad else windows(padded).sum(axis=(3, 4))
        totals = win.sum(axis=(3, 4))
        y = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    y = np.ascontiguousarray(y).reshape(channel_in, h_out * w_out)
    return y.reshape(-1) if vec else y


@register_op("add", vm=VmOp())
def _add(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]] + values[node.inputs[1]]


@register_op("sub", vm=VmOp())
def _sub(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]] - values[node.inputs[1]]


@register_op("mul", vm=VmOp())
def _mul(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]] * values[node.inputs[1]]


@register_op("ne", vm=VmOp())
def _ne(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Elementwise inequality as 1.0/0.0 floats — the graph's boolean repr."""
    return (values[node.inputs[0]] != values[node.inputs[1]]).astype(np.float64)


@register_op("lt", vm=VmOp())
def _lt(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Elementwise ``a < b`` as 1.0/0.0 floats — the ordered sibling of ``ne``.

    ``ne`` is the graph's only other boolean; it cannot express an ordering, so
    threshold/guard conditions (e.g. SMC's near-zero ``c^T g`` guard) need this
    op. Consumed by ``where``/``any`` exactly like ``ne``.
    """
    return (values[node.inputs[0]] < values[node.inputs[1]]).astype(np.float64)


@register_op("neg", vm=VmOp())
def _neg(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return -values[node.inputs[0]]


@register_op("transpose", vm=VmOp())
def _transpose(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]].T


@register_op("inv", vm=VmOp(), trace=TraceSpec(shape=lambda shapes, attrs: shapes[0]))
def _inv(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.linalg.inv(values[node.inputs[0]])


@register_op("cholesky", vm=VmOp(), trace=TraceSpec(shape=lambda shapes, attrs: shapes[0]))
def _cholesky(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Lower-triangular Cholesky factor ``L`` with ``L @ L.T == a``.

    The numpy oracle for the Zig ``linalg.cholesky`` kernel: ``interpret()``,
    the ONNX importer's eager evaluation, and the compiled ``.so`` are all
    checked against this. Raises ``LinAlgError`` on a non-PD input, so the
    oracle and the kernel agree on the failure case too.
    """
    return np.linalg.cholesky(values[node.inputs[0]])


@register_op("solve_qp", vm=VmOp(), trace=TraceSpec(attrs=("H", "A", "lb", "ub"), shape=lambda shapes, attrs: shapes[0]))
def _solve_qp(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Solve ``min ½ uᵀ H u + qᵀ u`` s.t. ``lb ≤ A u ≤ ub``.

    ``q`` is the node's sole input (``q = Fᵀ x₀`` for MPC); H/A/lb/ub are
    baked into the node's attrs at trace time (the Zig VM instead uses the
    codegen static ``solver`` global, so this handler must match its
    eps=1e-6). Returns the full solution; MPC slices ``u[:m]`` downstream.
    """
    q = np.asarray(values[node.inputs[0]]).ravel()
    lb = np.asarray(node.attrs["lb"]).ravel()
    ub = np.asarray(node.attrs["ub"]).ravel()
    prob = osqp.OSQP()
    prob.setup(
        sparse.csc_matrix(np.asarray(node.attrs["H"], dtype=np.float64)),
        q,
        node.attrs["A"],
        lb,
        ub,
        warm_starting=True,
        verbose=False,
    )
    prob.update_settings(eps_abs=1e-6, eps_rel=1e-6)
    return prob.solve().x


# ─── shape / selection glue ops (used by compose.py and PID) ──────────────


@register_op("reshape", vm=VmOp())
def _reshape(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    target = node.attrs.get("target_shape")
    if target is None:
        target = node.attrs.get("shape")
    return values[node.inputs[0]].reshape(target)


@register_op("clip", vm=VmOp(array_attrs=("lo", "hi")))
def _clip(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.clip(values[node.inputs[0]], node.attrs["lo"], node.attrs["hi"])


@register_op("where", vm=VmOp(vm_name="where_op"))
def _where(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    cond = values[node.inputs[0]]
    a = values[node.inputs[1]]
    b = values[node.inputs[2]]
    return np.where(cond, a, b)


@register_op("copy", vm=VmOp())
def _copy(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]].copy()


@register_op("any", vm=VmOp())
def _any(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(np.any(values[node.inputs[0]]))


@register_op("stack", vm=VmOp(), trace=TraceSpec(variadic="arrays", validate=_require_nonempty_stack))
def _stack(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    # stack([a, b, ...]) along a new leading axis (numpy's default axis=0).
    # All inputs share the same shape; output is (len(inputs),) + that shape.
    return np.stack([values[n] for n in node.inputs])


# ─── deterministic-policy ops (NN controllers in deterministic mode) ──────


@register_op("tanh", vm=VmOp())
def _tanh(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.tanh(values[node.inputs[0]])


@register_op("sigmoid", vm=VmOp())
def _sigmoid(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Logistic sigmoid, matching ONNX ``Sigmoid``: 1 / (1 + exp(-x))."""
    x = values[node.inputs[0]]
    return 1.0 / (1.0 + np.exp(-x))


@register_op("softmax", vm=VmOp())
def _softmax(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Softmax over the last axis (numpy ``axis=-1``), shape-preserving.

    Numerically stable: ``e = exp(x - x.max(axis=-1, keepdims=True));
    e / e.sum(axis=-1, keepdims=True)``. A 1-D input is a single row, which
    mirrors the VM's ``rows=n, cols=1, vec=true`` -> ``softmax_rows(1, n)``
    normalization. The Zig mirror is ``linalg.softmax_rows``.
    """
    x = values[node.inputs[0]]
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


@register_op("gelu", vm=VmOp())
def _gelu(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """GELU, tanh approximation: 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3))).

    The exact erf form is deliberately not implemented — this is the tanh
    approximation (GPT ``gelu_new``), which deviates from exact GELU by at most
    ~4.7e-4 absolute. The Zig mirror is ``linalg.gelu`` and must use the same
    expression so kernel/oracle agree bit-for-bit.
    """
    x = values[node.inputs[0]]
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))


@register_op("elu", vm=VmOp(attrs=(AttrSpec("alpha", 1.0),)))
def _elu(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """ELU: ``x if x > 0 else alpha * (exp(x) - 1)``; ``alpha`` defaults to 1.0."""
    x = values[node.inputs[0]]
    alpha = float(node.attrs.get("alpha", 1.0))
    return np.where(x > 0.0, x, alpha * (np.exp(x) - 1.0))


@register_op("leaky_relu", vm=VmOp(attrs=(AttrSpec("alpha", 0.01),)), trace=TraceSpec(params=lambda x, *, alpha=0.01: None))
def _leaky_relu(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """LeakyReLU: ``x if x >= 0 else alpha * x``; ``alpha`` defaults to 0.01.

    The linear sibling of ``elu`` — no exp, so the VM computes it inline with a
    select (there is no ``linalg`` kernel). At ``x == 0`` both branches give 0,
    so the ``>=`` / ``>`` boundary cannot diverge.
    """
    x = values[node.inputs[0]]
    alpha = float(node.attrs.get("alpha", 0.01))
    return np.where(x >= 0.0, x, alpha * x)


@register_op("layernorm", vm=VmOp(attrs=(AttrSpec("eps", 1e-5),)), trace=TraceSpec(params=lambda x, scale, bias, *, eps=1e-5: None))
def _layernorm(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Layer normalization over the last axis, the torch/ONNX canonical form.

    ``y = (x - mean) * (1 / sqrt(var + eps)) * scale + bias`` with the
    **biased** variance (``mean`` and ``var`` reduce the last axis, so a 1-D
    input is a single normalized row). ``scale``/``bias`` are the ONNX
    ``Scale``/``B`` operands, one entry per feature; ``eps`` is baked per node
    (default ONNX's 1e-5) and rides the same f64 table as elu's ``alpha``.

    The Zig mirror is ``linalg.layernorm_rows`` and evaluates the identical
    expression in the identical order (reciprocal-then-multiply), so the three
    engines agree to the oracle tolerance rather than merely mathematically.
    """
    x = values[node.inputs[0]]
    scale = values[node.inputs[1]]
    bias = values[node.inputs[2]]
    eps = float(node.attrs.get("eps", 1e-5))
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) * (1.0 / np.sqrt(var + eps)) * scale + bias


@register_op(
    "attn",
    vm=VmOp(attrs=(AttrSpec("heads", 0), AttrSpec("seq_len", 0), AttrSpec("scale", -1.0))),
    trace=TraceSpec(params=lambda q, k, v, *, heads, seq_len, scale=-1.0: None),
)
def _attn(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Bidirectional multi-head attention, encoder-only (the numpy oracle).

    Operands are token-major ``(seq_len, heads*head_dim)`` — the layout a
    ``gemm(transB=True)`` QKV projection produces — and the result has that
    shape, so an encoder block needs no permutation node (the VM has no rank-3
    transpose). Head ``h`` owns the **last-axis** column block
    ``[h*head_dim, (h+1)*head_dim)`` of every row.

    ``heads`` and ``seq_len`` are **declared**, never inferred — and they carry no
    schema default on purpose, so an emit that forgets one refuses instead of
    silently computing a valid 1-head block. A flat ``seq_len*heads*head_dim`` is
    ambiguous (a 16-token 2-head block and a 4-token 8-head block are both 32
    values), so every disagreement with the operands is an error rather than a
    reshape. ``head_dim`` is the pinned quotient. ``scale < 0`` selects torch's
    default ``1/sqrt(head_dim)``; ``0`` is the literal no-scaling case (which is
    uniform attention over the keys, an exact closed form, not a sentinel).

    A 1-D operand is legal and is split by the declared ``seq_len`` — the role
    conv's ``spatial_w`` plays — and the result then mirrors that rank, the vec
    contract pooling follows. All three operands must agree on rank: a flat key
    tensor next to 2-D queries has no defined token axis.

    Encoder-only is a real restriction, not a default: there is no mask, no
    kv-cache and no recurrence, so the op is a pure function of its three
    operands. The Zig mirror is ``linalg.attention``.
    """
    q = np.asarray(values[node.inputs[0]], dtype=np.float64)
    k = np.asarray(values[node.inputs[1]], dtype=np.float64)
    v = np.asarray(values[node.inputs[2]], dtype=np.float64)
    heads = int(node.attrs.get("heads", 0))
    seq_len = int(node.attrs.get("seq_len", 0))
    scale = float(node.attrs.get("scale", -1.0))

    if heads < 1 or seq_len < 1:
        raise ValueError(f"attn: heads={heads} / seq_len={seq_len} must be >= 1")
    if q.ndim not in (1, 2) or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError(
            f"attn: q/k/v must all be 1-D or all 2-D; got q{q.shape}, k{k.shape}, v{v.shape}"
        )
    # 1-D operands: `seq_len` splits the flat buffer, like conv's spatial_w.
    vec = q.ndim == 1
    if vec:
        if q.size % seq_len != 0:
            raise ValueError(
                f"attn: a flat q of {q.size} values does not divide by seq_len={seq_len} — the token "
                "count is declared, never inferred from the flat length"
            )
        q, k, v = (t.reshape(seq_len, -1) for t in (q, k, v))
    if q.shape[0] != seq_len:
        raise ValueError(
            f"attn: q of shape {q.shape} does not name seq_len={seq_len} as its token axis — the "
            "token count is declared, never inferred from the element count"
        )
    if q.shape[1] % heads != 0:
        raise ValueError(f"attn: {q.shape[1]} feature column(s) do not divide by heads={heads}")
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            f"attn: q/k/v must share shape (seq_len, heads*head_dim); got q={q.shape}, "
            f"k={k.shape}, v={v.shape}"
        )
    head_dim = q.shape[1] // heads

    if scale < 0.0:
        scale = 1.0 / np.sqrt(head_dim)
    # (heads, seq_len, head_dim): the head split is the LAST axis, because the
    # operand is token-major. Transposing it here is what the Zig kernel does by
    # striding (token stride == heads*head_dim) instead of materializing.
    q3, k3, v3 = (t.reshape(seq_len, heads, head_dim).transpose(1, 0, 2) for t in (q, k, v))
    scores = scale * np.einsum("hqd,hkd->hqk", q3, k3)
    e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    p = e / np.sum(e, axis=-1, keepdims=True)
    out = np.einsum("hqk,hkd->hqd", p, v3).transpose(1, 0, 2).reshape(seq_len, heads * head_dim)
    if vec:
        out = out.reshape(-1)
    # `node.shape` is empty on the trace-time shape probe (trace_backend._handler_shape
    # and the importer both build one), which asks only "what shape comes out" — so
    # the declaration is compared only when there is one to compare.
    if node.shape and tuple(node.shape) != out.shape:
        raise ValueError(
            f"attn: declared output {tuple(node.shape)} is not the operand shape {out.shape} — "
            "attention is shape-preserving (the rank follows the operand's)"
        )
    return out


# ─── recurrent cells (one fused step; ONNX LSTM/GRU/RNN semantics) ────────
#
# Each handler is the numpy mirror of one runtime/linalg.zig kernel, so the
# interpreter, the ONNX importer's eager evaluation, and the compiled VM all
# agree by construction. Shapes are the ONNX contract: W is (ngates*H, I) and
# R is (ngates*H, H), both read as ``·ᵀ``; B is ``Wb ‖ Rb`` with the input
# biases first. Only the current timestep is computed — time is the host
# feeding h_next/c_next back next tick.


def _logistic(x: np.ndarray) -> np.ndarray:
    """Elementwise logistic sigmoid (a local helper — the ``sigmoid`` op's
    handler is a node-taking callable, not this map)."""
    return 1.0 / (1.0 + np.exp(-x))


@register_op(
    "lstm",
    vm=VmOp(),
    trace=TraceSpec(params=lambda x, w, r, b, h_prev, c_prev: None, shape=lambda shapes, attrs: (2 * shapes[4][0],)),
)
def _lstm(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Fused LSTM cell: returns ``[h_next(H) ‖ c_next(H)]``.

    ONNX gate order is ``i, o, f, c`` with Sigmoid on i/o/f and Tanh on the
    cell candidate and the hidden output. The concatenated return is the
    ML-Agents ``recurrent_in``/``recurrent_out`` layout (h first). The Zig
    mirror is ``linalg.lstm_cell``.
    """
    x = values[node.inputs[0]].ravel()
    w = values[node.inputs[1]]
    r = values[node.inputs[2]]
    b = values[node.inputs[3]].ravel()
    h = values[node.inputs[4]].ravel()
    c = values[node.inputs[5]].ravel()
    H = w.shape[0] // 4
    z = x @ w.T + h @ r.T + b[: 4 * H] + b[4 * H :]
    i_g = _logistic(z[:H])
    o_g = _logistic(z[H : 2 * H])
    f_g = _logistic(z[2 * H : 3 * H])
    g_g = np.tanh(z[3 * H : 4 * H])
    c_next = f_g * c + i_g * g_g
    h_next = o_g * np.tanh(c_next)
    return np.concatenate([h_next, c_next])


@register_op(
    "gru",
    vm=VmOp(flags=("linear_before_reset",)),
    trace=TraceSpec(
        params=lambda x, w, r, b, h_prev, *, linear_before_reset=False: None,
        shape=lambda shapes, attrs: (shapes[4][0],),
    ),
)
def _gru(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Fused GRU cell: returns ``h_next(H)``.

    ONNX gate order is ``z, r, h`` with Sigmoid on z/r and Tanh on the
    candidate. ``linear_before_reset`` moves the reset gate *across* the
    recurrent matmul:

    - ``lbr`` true  → ``g(X·Whᵀ + r ⊙ (H·Rhᵀ + Rbh) + Wbh)``
    - ``lbr`` false → ``g(X·Whᵀ + (r ⊙ H)·Rhᵀ + Rbh + Wbh)``

    Getting this backwards silently diverges ~1e-1, so it is an explicit node
    attribute (baked into the VM node's ``aux``). The Zig mirror is
    ``linalg.gru_cell``.
    """
    x = values[node.inputs[0]].ravel()
    w = values[node.inputs[1]]
    r = values[node.inputs[2]]
    b = values[node.inputs[3]].ravel()
    h = values[node.inputs[4]].ravel()
    H = w.shape[0] // 3
    gx = x @ w.T
    gh = h @ r.T
    z = _logistic(gx[:H] + gh[:H] + b[:H] + b[3 * H : 4 * H])
    r_g = _logistic(gx[H : 2 * H] + gh[H : 2 * H] + b[H : 2 * H] + b[4 * H : 5 * H])
    if node.attrs.get("linear_before_reset", False):
        n = np.tanh(gx[2 * H : 3 * H] + r_g * (gh[2 * H : 3 * H] + b[5 * H : 6 * H]) + b[2 * H : 3 * H])
    else:
        n = np.tanh(gx[2 * H : 3 * H] + (r_g * h) @ r[2 * H :].T + b[5 * H : 6 * H] + b[2 * H : 3 * H])
    return (1.0 - z) * n + z * h


@register_op("rnn", vm=VmOp(), trace=TraceSpec(params=lambda x, w, r, b, h_prev: None, shape=lambda shapes, attrs: (shapes[4][0],)))
def _rnn(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Vanilla Elman RNN cell: ``h_next = tanh(x·Wᵀ + h·Rᵀ + Wb + Rb)``.

    The Zig mirror is ``linalg.rnn_cell``.
    """
    x = values[node.inputs[0]].ravel()
    w = values[node.inputs[1]]
    r = values[node.inputs[2]]
    b = values[node.inputs[3]].ravel()
    h = values[node.inputs[4]].ravel()
    H = w.shape[0]
    return np.tanh(x @ w.T + h @ r.T + b[:H] + b[H:])


@register_op("concat", vm=VmOp(slot="attr:axis"), trace=TraceSpec(variadic="arrays", validate=_validate_concat))
def _concat(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate along an existing axis (ONNX ``Concat``).

    Negative axes are resolved against the assembled rank, matching numpy, so a
    ``-1`` axis on 1-D/2-D operands normalizes to 0/1 — the only two the VM can
    represent.
    """
    axis = int(node.attrs.get("axis", 0))
    return np.concatenate([values[i] for i in node.inputs], axis=axis)


@register_op("gather", vm=VmOp(slot="attr:axis"), trace=TraceSpec(params=lambda x, idx, *, axis=0: None, validate=_validate_gather))
def _gather(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Index-select along one axis (ONNX ``Gather``).

    ``idx`` is a flat index vector; negatives count from the end (numpy/ONNX
    semantics), which is why the drone policies' ``[-1]`` last-step selection
    works. The index axis is replaced by the index length.
    """
    axis = int(node.attrs.get("axis", 0))
    idx = np.asarray(values[node.inputs[1]]).astype(np.int64)
    return np.take(values[node.inputs[0]], idx, axis=axis)


@register_op("sin", vm=VmOp())
def _sin(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.sin(values[node.inputs[0]])


@register_op("cos", vm=VmOp())
def _cos(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.cos(values[node.inputs[0]])


@register_op("relu", vm=VmOp())
def _relu(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.maximum(values[node.inputs[0]], 0.0)


@register_op("div", vm=VmOp())
def _div(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return values[node.inputs[0]] / values[node.inputs[1]]


@register_op("exp", vm=VmOp())
def _exp(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.exp(values[node.inputs[0]])


@register_op("sqrt", vm=VmOp())
def _sqrt(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Elementwise square root (ONNX ``Sqrt``); a negative operand is NaN."""
    return np.sqrt(values[node.inputs[0]])


@register_op("log", vm=VmOp(), trace=TraceSpec(params=lambda x: None))
def _log(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Elementwise natural logarithm (ONNX ``Log``, the C ``log``)."""
    return np.log(values[node.inputs[0]])


@register_op("mod", vm=VmOp(flags=("fmod",)), trace=TraceSpec(params=lambda a, b, *, fmod=False: None))
def _mod(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Elementwise modulo (ONNX ``Mod``), numpy semantics.

    ``fmod=False`` (ONNX default, integer-modulo semantics) is ``np.mod`` — the
    result takes the sign of the divisor; ``fmod=True`` is ``np.fmod`` — the
    sign of the dividend (C ``fmod``). The VM's ``mod`` arm selects ``@mod`` /
    ``@rem`` on the same bit. Note ONNX constrains ``fmod=0`` to integer types;
    onnxruntime rejects a float ``fmod=0``, while this f64 machine extends
    Python's ``%`` to floats and the ONNX Python reference instead falls back to
    ``np.fmod`` (+ ``nan_to_num``) — matched here to onnxruntime, not the
    reference, since onnxruntime is the deployment target.
    """
    a = values[node.inputs[0]]
    b = values[node.inputs[1]]
    return np.fmod(a, b) if node.attrs.get("fmod", False) else np.mod(a, b)


@register_op("abs", vm=VmOp())
def _abs(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.abs(values[node.inputs[0]])


@register_op("sign", vm=VmOp())
def _sign(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Sign function matching ``np.sign``: -1 / 0 / +1 (0 maps to 0)."""
    return np.sign(values[node.inputs[0]])


@register_op("pow", vm=VmOp())
def _pow(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.power(values[node.inputs[0]], values[node.inputs[1]])


@register_op("argmax", vm=VmOp())
def _argmax(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(np.argmax(values[node.inputs[0]]))


@register_op("min", vm=VmOp(slot="axis_code"))
def _min(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Minimum reduction, numpy ``min`` semantics.

    ``axis`` is a node attr: ``None`` collapses to a 0-d scalar, ``0``/``1``
    reduce that axis of a 2-D input. Introduced for MPPI's softmax shift
    (``beta = min(costs)``, the overflow guard); the axis support keeps the op
    a complete reduction rather than a one-off. The Zig mirror is
    ``linalg.min_all`` / ``min_axis0`` / ``min_axis1``, dispatched on the
    node's ``aux`` (0 = None, 1 = axis 0, 2 = axis 1).
    """
    return np.min(values[node.inputs[0]], axis=node.attrs.get("axis"))


@register_op("one_hot", vm=VmOp(), trace=TraceSpec(attrs=("depth",), shape=lambda shapes, attrs: (attrs["depth"],)))
def _one_hot(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    # one_hot(x, depth): x is a scalar index → one-hot row vector.
    depth = node.attrs["depth"]
    idx = int(values[node.inputs[0]].item())
    out = np.zeros(depth, dtype=np.float64)
    out[idx] = 1.0
    return out


@register_op(
    "slice",
    vm=VmOp(slot="attr:start"),
    trace=TraceSpec(
        params=lambda x, start, stop: None,
        attrs=("stop",),
        shape=lambda shapes, attrs: (attrs["stop"] - attrs["start"],) + tuple(shapes[0][1:]),
    ),
)
def _slice(node: Node, values: dict[int, np.ndarray], inputs: dict[str, np.ndarray]) -> np.ndarray:
    # slice(x, start, stop): x[start:stop] along the first axis.
    start = node.attrs["start"]
    stop = node.attrs["stop"]
    return values[node.inputs[0]][start:stop]


# ─── helpers exported for trace_backend.py ────────────────────────────────


def available_ops() -> list[str]:
    """Return the sorted list of registered op names. Useful for diagnostics."""
    return sorted(OP_HANDLERS.keys())


def has_op(name: str) -> bool:
    """Return True if an op handler is registered for ``name``."""
    return name in OP_HANDLERS


def missing_op_error(name: str) -> NotImplementedError:
    """Build the standard error for an unimplemented op.

    The message tells the caller exactly which op to register, so adding a
    new component that uses a new backend method produces an actionable
    signal rather than a silent failure.
    """
    return NotImplementedError(
        f"op '{name}' is not registered. Add a handler in shinro.codegen.ops via @register_op('{name}'). Available ops: {available_ops()}"
    )


def __all__() -> list[str]:  # pragma: no cover - introspection helper
    return ["OP_HANDLERS", "register_op", "available_ops", "has_op", "missing_op_error"]


# silence unused-import linters for the Any re-export path
_ = Any
