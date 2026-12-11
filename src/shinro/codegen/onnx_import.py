"""Import an ONNX-exported policy as a shinro graph.

Unlike every other component in the framework, this does **not** go through the
tracer. ONNX is already a dataflow graph — ``onnx.load(path).graph`` is a
topologically-sorted list of ``(op_type, inputs, outputs, attributes)`` records
with the weights inlined as initializers — so the importer translates it
directly into :class:`~shinro.codegen.tracing.Graph` nodes. The result is a
memoryless :class:`~shinro.codegen.compose.ComposedGraph` that runs through the
same two execution paths as every other compiled graph:

- :func:`shinro.codegen.interpreter.interpret` — the pure-numpy f64 reference,
  and also the eager controller path when no ``.so`` has been built, and
- :func:`shinro.codegen.lower_zig.lower_zig` + ``zig build`` — the deployable
  C-ABI ``.so``.

The policy's observation encoder (integer index selection, mean/std
normalization, clipping) is folded into the graph as arithmetic on baked
constants, so the compiled artifact's only input port is the raw plant state
(``state``). ``onnxruntime`` is not involved anywhere: ``onnx`` is a
compile-time-only dependency (the graph reader), and the deployed artifact has
no runtime dependency at all.

Supported ONNX surface — everything else raises ``NotImplementedError``:

- ``Gemm`` (``alpha`` / ``beta`` / ``transB``; ``transA=1`` is rejected) —
  lowered to the fused ``gemm`` op: one node does the contraction, the
  alpha/beta scales, the transposed-weight read, and the bias add
- ``Conv`` (1-D or 2-D: a ``(N, C_in, *spatial)`` activation with a
  ``(C_out, C_in/group, *kernel)`` weight, any ``group``, symmetric padding
  per axis, ``auto_pad="NOTSET"``) — lowered to the fused ``conv`` op, one
  node doing the windowing, the cross-correlation and the bias add
- ``MatMul``
- ``Add`` / ``Mul`` / ``Sub`` / ``Div`` / ``Pow`` and the unary ``Neg`` /
  ``Abs`` / ``Exp`` — elementwise, routed to the matching VM op
- ``Clip``, ``Constant``, ``Identity``, ``Flatten``, ``Reshape``, ``Transpose``
  — mapped onto the existing ``clip``/``const``/``copy``/``reshape``/``transpose``
  VM ops
- ``Relu``, ``Tanh``, ``Sigmoid`` — lowered to the fused ``relu`` / ``tanh`` /
  ``sigmoid`` VM ops (no composition needed)
- ``Elu`` — lowered to the fused ``elu`` op (``alpha`` baked per node)
- ``Softmax`` — lowered to the fused ``softmax`` op (last-axis only; any other
  ``axis`` is rejected loudly)
- ``LayerNormalization`` — lowered to the fused ``layernorm`` op (last-axis
  only; ``epsilon`` baked per node, a missing ``B`` emitted as an explicit zero
  feature-vector). Any other ``axis`` or a ``stash_type`` other than 1 is
  rejected loudly.
- ``BatchNormalization`` — in inference mode it is a per-channel affine
  (``a * x + b``) and lowers to a ``mul`` + ``add`` against a constant of the
  channel-axis shape, so it needs no kernel. ``training_mode=1`` (batch
  statistics, running-statistic outputs) and ``spatial=0`` are rejected loudly,
  as is a parameter that is not a baked constant.
- ``Attention`` — lowered to the fused encoder ``attn`` op, one node onto one:
  the op's operands are already the projected Q/K/V, ``q_num_heads`` is the
  kernel's ``heads``, and an absent ``scale`` is the kernel's
  ``1/sqrt(head_dim)`` sentinel. Encoder self-attention only: ``is_causal``,
  ``attn_mask``, ``past_key``/``past_value``, the sliding windows, ``softcap``
  and GQA/MQA are all rejected loudly rather than approximated.
- ``Gelu`` — lowered to the fused tanh-approx ``gelu`` op; ``approximate``
  must be ``"tanh"`` (the exact erf default is rejected loudly)
- ``LSTM`` / ``GRU`` / ``RNN`` — lowered to one fused cell each, replacing the
  ~17-node gemm/slice/sigmoid decomposition of the same arithmetic. The cell's
  initial state is bound to a graph input port and its new state published as a
  graph state output, so the host feeds the recurrence back each tick; the
  ONNX graph's own ``initial_h``/``initial_c`` chain is intercepted. Only
  single-layer, forward, single-step, batch-1 cells with the default
  activations are supported — anything else is rejected loudly.

Nodes that do not contribute to the declared output are ignored, so an
exporter's stray logging/cast node does not fail the import.

The batch axis is interpreted as a single sample: the policy's declared input
shape ``(None, n_obs)`` becomes the 1-D ``state`` port, and the emitted graph
stays 1-D (or 2-D where an initializer forces it) exactly like the classical
controllers. ``observation.add_batch_dim`` is consequently a no-op in the
compiled path — it only mattered for feeding ``onnxruntime``.

The action space is baked too (``action_cfg``): ``continuous`` applies
scale/bias, ``discrete`` emits an argmax one-hot, and ``stochastic`` splits
``[mean; log_std]``. A non-deterministic ``discrete`` / ``stochastic`` policy
gains an ``epsilon`` input port — the host supplies the noise (Gumbel for
discrete, standard normal for stochastic) and the kernel does only the
arithmetic, exactly like MPPI's port. Deterministic policies have no
``epsilon`` port at all.

Usage::

    from shinro.codegen.interpreter import interpret
    from shinro.codegen.onnx_import import import_onnx_policy

    cg = import_onnx_policy("policy.onnx", n_x=6, obs_cfg={"state_keys": [0, 1, 2]})
    u = interpret(cg.graph, {"state": state})["u"]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from shinro.codegen.compose import ComposedGraph
from shinro.codegen.ops import OP_HANDLERS, _pool_out_extent, has_op, missing_op_error
from shinro.codegen.tracing import Graph, Node

#: C-ABI input port carrying the raw plant state (mirrors ``Controller.compute(state, ...)``).
STATE_PORT = "state"
#: C-ABI output port carrying the policy's action.
OUTPUT_PORT = "u"
#: C-ABI input port carrying host noise for a non-deterministic action space.
EPSILON_PORT = "epsilon"

#: Action-space names the importer understands.
_ACTION_SPACES = frozenset({"continuous", "discrete", "stochastic"})
#: Observation-config keys the importer reads. Unknown keys are rejected so a
#: typo (``obs_means``) cannot silently drop normalization or clipping.
_OBS_KEYS = frozenset({"input_name", "state_keys", "normalize", "obs_mean", "obs_std", "clip", "add_batch_dim"})
#: ONNX ops the importer can translate. Everything else is rejected loudly.
_SUPPORTED_OPS = frozenset(
    {
        "Gemm", "Conv", "MatMul", "Add", "Mul", "Sub", "Div", "Pow",
        "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
        "Relu", "Tanh", "Sigmoid", "Elu", "LeakyRelu", "Gelu", "Softmax", "LayerNormalization",
        "BatchNormalization",
        "Attention",
        "Neg", "Abs", "Exp", "Sqrt", "Log", "Mod",
        "Clip", "Constant", "Identity", "Flatten", "Reshape", "Transpose",
        "Squeeze", "Unsqueeze", "Cast", "Shape", "ConstantOfShape", "Gather", "Concat", "Slice",
        "ArgMax",
        "RandomNormalLike", "RandomNormal",
        "LSTM", "GRU", "RNN",
    }
)
#: In-network RNG ops. The design doctrine keeps randomness on the host — the
#: compiled kernel is a pure function of its ports — so these become additional
#: *noise input ports* rather than a random op. They are named ``noise_<k>`` and
#: always take standard-normal draws; the action-space ``epsilon`` port is
#: separate because its kind (Gumbel vs normal) depends on the action space.
_NOISE_OPS = frozenset({"RandomNormalLike", "RandomNormal"})
#: Shape/metadata ops. The VM is an f64 arithmetic machine with a flat 1-D/2-D
#: layout, so ONNX's integer-tensor shape algebra has no runtime representation;
#: these are folded to a constant or rewritten as a reshape at import time.
#: Port-contract keys, and the modes that select one.
_PORTS_KEYS = frozenset({"mode", "outputs"})
_PORT_MODES = frozenset({"policy", "graph"})

_SHAPE_GLUE_OPS = frozenset({"Shape", "ConstantOfShape", "Squeeze", "Unsqueeze", "Cast", "Gather", "Concat", "Slice"})
#: ONNX TensorProto element types → numpy dtypes (for the metadata `Cast`).
_ONNX_DTYPES = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    6: np.int32,
    7: np.int64,
    9: np.bool_,
    10: np.float16,
    11: np.float64,
    12: np.uint32,
    13: np.uint64,
}
#: Recurrent ONNX ops lowered to the fused ``lstm``/``gru``/``rnn`` VM ops.
_RECURRENT_OPS = frozenset({"LSTM", "GRU", "RNN"})
#: Attributes the recurrent translator understands; anything else is rejected.
_RECURRENT_ATTRS = frozenset(
    {
        "hidden_size",
        "direction",
        "layout",
        "linear_before_reset",
        "clip",
        "activations",
        "activation_alpha",
        "activation_beta",
        "input_forget",
    }
)
#: ONNX's default activation list per recurrent op — the fused kernels hardcode
#: exactly these, so a policy overriding them is rejected rather than silently
#: computed with the wrong nonlinearity.
_RECURRENT_DEFAULT_ACTS = {
    "LSTM": ("Sigmoid", "Tanh", "Tanh"),
    "GRU": ("Sigmoid", "Tanh"),
    "RNN": ("Tanh",),
}
#: ONNX gate-stack width per recurrent op (rows of W/R are ngates*H).
_RECURRENT_GATES = {"LSTM": 4, "GRU": 3, "RNN": 1}
#: Binary elementwise ONNX ops translated to a same-named shinro op.
_BINARY_OPS = {"Add": "add", "Mul": "mul", "Sub": "sub", "Div": "div", "Pow": "pow"}
#: Unary ONNX ops translated straight to a same-named shinro op.
_UNARY_OPS = {"Relu": "relu", "Tanh": "tanh", "Sigmoid": "sigmoid", "Neg": "neg", "Abs": "abs", "Exp": "exp", "Sqrt": "sqrt", "Log": "log"}
#: Attributes Gemm may carry; any other attribute is rejected.
_GEMM_ATTRS = frozenset({"alpha", "beta", "transA", "transB"})
#: Attributes the 1-D Conv importer understands (ONNX conv always carries a
#: 4-D tensor, so the spatial lists always carry a height entry — trivial for a
#: 1-D conv and real for a 2-D one.
_CONV_ATTRS = frozenset({"auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"})

#: ONNX pooling ops the importer maps onto the fused ``pool`` node.
_POOL_OPS = frozenset({"MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool"})
#: Pooling ops whose reducer is the mean (the rest take the max).
_AVERAGE_POOL_OPS = frozenset({"AveragePool", "GlobalAveragePool"})
#: Pooling ops that reduce the whole spatial extent, i.e. take their window from the
#: input rather than from ``kernel_shape``.
_GLOBAL_POOL_OPS = frozenset({"GlobalAveragePool", "GlobalMaxPool"})
#: Attributes ``Attention`` may carry, across the opsets that define it (23 and
#: 25). Each is either honoured or refused by name — none is silently ignored,
#: because the fused kernel is a pure function of q, k and v with no mask, no
#: cache and one head count.
_ATTN_ATTRS = frozenset(
    {
        "q_num_heads",
        "kv_num_heads",
        "scale",
        "is_causal",
        "softcap",
        "softmax_precision",
        "left_window_size",
        "right_window_size",
        "qk_matmul_output_mode",
    }
)

#: Attributes ``BatchNormalization`` may carry. In inference mode only
#: ``epsilon`` (default 1e-5) still means anything — ``momentum`` is dead here
#: because the running statistics are baked constants and never updated.
#: ``training_mode`` must be 0 and the pre-opset-9 ``spatial`` flag must be 1;
#: both are refused rather than reinterpreted, because training mode normalizes
#: by the batch statistics and additionally emits running-statistic outputs,
#: neither of which a pure function of its ports can represent.
_BN_ATTRS = frozenset({"epsilon", "momentum", "spatial", "training_mode"})

#: Attributes any pooling op may carry. Each op is checked against this superset and
#: an attribute outside it is refused rather than ignored.
_POOL_ATTRS = frozenset(
    {"auto_pad", "ceil_mode", "count_include_pad", "dilations", "kernel_shape", "pads", "strides", "storage_order"}
)

#: Ops that leave a rank-2 activation's (h, w) split intact: elementwise, unary and
#: broadcast ops cannot permute positions, so their output carries the operand's
#: extents. A permuting or reshaping op is deliberately not here — it states its
#: own split, and an op missing from this set only costs a refused conv, never a
#: wrong one.
_SPATIAL_PRESERVING = frozenset(
    {
        "abs",
        "add",
        "clip",
        "copy",
        "cos",
        "div",
        "elu",
        "exp",
        "gelu",
        "layernorm",
        "leaky_relu",
        "log",
        "min",
        "mod",
        "mul",
        "ne",
        "neg",
        "pow",
        "relu",
        "sigmoid",
        "sign",
        "sin",
        "sqrt",
        "sub",
        "tanh",
        "where",
    }
)
#: ONNX Slice attributes (the opset-1 form; opset 10+ passes the same values
#: as input tensors instead, so this set only gates the attribute spelling).
_SLICE_ATTRS = frozenset({"starts", "ends", "axes", "steps"})
#: Attributes ArgMax may carry; any other attribute is rejected.
_ARGMAX_ATTRS = frozenset({"axis", "keepdims", "select_last_index"})
#: Attributes Mod may carry (``fmod``); any other attribute is rejected.
_MOD_ATTRS = frozenset({"fmod"})


class _OnnxImporter:
    """Translate one ONNX policy into a memoryless shinro graph.

    One object owns the whole translation state — the graph under construction,
    the eagerly-computed value of every node (the shape oracle), the ONNX
    tensor-name → node-id map, the baked initializers, and the resolved
    observation config — so the op translators are methods referring to a
    single graph rather than free functions threading a builder through every
    call.

    Each emitted node is immediately evaluated with its registered numpy
    handler from :mod:`shinro.codegen.ops`, and the resulting array's shape
    becomes the node's declared shape. The ops registry is therefore the single
    source of truth for interpreter *and* lowering semantics — there is no
    parallel hand-written shape table to drift — and an unregistered op fails
    here, at import time, with the registry's actionable message.

    Initializers are emitted lazily (first :meth:`tensor` reference), so weights
    the graph never reads do not land in the compiled constant blob.
    """

    def __init__(
        self,
        model_path: str,
        *,
        n_x: int | None = None,
        obs_cfg: dict | None = None,
        action_cfg: dict | None = None,
        output_name: str | None = None,
        ports_cfg: dict | None = None,
    ) -> None:
        """Store the import request; parsing and emission happen in :meth:`build`.

        Args:
            model_path: Path to the ``.onnx`` policy file.
            n_x: Plant state dimension — the length of the ``state`` port.
                Defaults to ``max(state_keys) + 1`` (or the model's observation
                dimension when no ``state_keys`` are given).
            obs_cfg: Observation-encoder config, mirroring the old adapter's
                ``[observation]`` TOML table.
            action_cfg: Action-space config, mirroring the old adapter's
                top-level TOML fields.
            output_name: ONNX tensor to import as the action. Defaults to the
                model's first declared output.
            ports_cfg: Port-contract config (``mode``, ``outputs``); see
                :func:`import_onnx_policy`.
        """
        self.model_path = model_path
        self.requested_n_x = n_x
        self.obs_cfg = dict(obs_cfg or {})
        self.action_cfg = dict(action_cfg or {})
        self.output_name = output_name
        self.ports_cfg = dict(ports_cfg or {})
        #: Whether the ONNX graph *is* the port contract (no policy seam).
        self.graph_mode = False

        self.g = Graph()
        self.values: dict[int, np.ndarray] = {}
        self.tensors: dict[str, int] = {}
        self.inputs: dict[str, np.ndarray] = {}
        self.initializers: dict[str, np.ndarray] = {}
        # ONNX-declared shape per tensor name, filled in build() from each
        # value_info plus shape inference over the intermediates. The bound
        # value (``self.values``) is normalized — batch axis collapsed — so an
        # op whose spec numbers axes against the DECLARED tensor (Flatten)
        # resolves against this map, never against the bound shape.
        self.declared_shapes: dict[str, tuple[int | None, ...]] = {}
        # Why shape inference failed in build(), kept for the refusal messages
        # so "no declared shape" can say whether inference gave up or raised.
        self._shape_inference_error: str | None = None
        # ONNX tensor name -> the indices of the nodes reading it, and the index
        # of the node producing it. A rewrite that replaces a whole chain needs
        # both: the consumers name the sibling splits, the producer walks back.
        self.consumers: dict[str, list[int]] = {}
        self.producers: dict[str, int] = {}
        # Node indices already handled by a rewrite, so the emit loop skips them.
        self._skip: set[int] = set()
        # Packed-QKV replacements, keyed by the first index of the chain they
        # consume: the plan is recognised up front, emitted where its input is
        # already bound.
        self._pending_qkv: dict[int, tuple[str, list[tuple[str, np.ndarray, np.ndarray]]]] = {}
        # Name aliases scheduled for a node index: a chain that only restates a
        # layout is dropped, and its output bound to the tensor it restates.
        self._pending_alias: dict[int, list[tuple[str, str]]] = {}
        # Fused attn nodes whose value is stored token-major (seq_len, heads*dim)
        # while ONNX declares their output head-major (batch, heads, seq, dim).
        # The graph's own transposition between the two layouts is then a no-op
        # on our representation rather than a real-axis perm.
        self._attn_token_major: set[int] = set()

        # Recurrent-cell bookkeeping. Each cell binds its initial state to
        # fresh graph input ports (``state_h_<k>`` / ``state_c_<k>``) and
        # publishes its new state as a graph state output. The ONNX graph's own
        # initial_h/initial_c chain is intercepted, because the deployed
        # recurrence is ours — the host feeds the state back each tick — not a
        # trace-time constant that would silently freeze it.
        self.cell_count = 0
        self.state_port_names: list[str] = []
        self.state_output_names: list[str] = []
        # In-network noise ports (``noise_<k>``), one per RandomNormalLike.
        self.noise_ports: list[str] = []
        # Tensor names consumed by the nodes the action depends on. A recurrent
        # cell only materialises an output slice for the halves in here.
        self.consumed: set[str] = set()

        # (h, w) of a rank-2 activation whose flat length has forgotten them. A
        # conv node must declare spatial_h/spatial_w, and this is where they come
        # from: a reshape to (C, H, W) records them and every shape-preserving op
        # carries them forward. A missing entry is the honest "unknown" — nothing
        # here is inferred from a length that cannot state it.
        self.spatial: dict[int, tuple[int, int]] = {}
        # (h, w) of the observation when the model declares it as an image
        # ((N, C, H, W)); None for a flat observation vector.
        self.obs_spatial: tuple[int, int] | None = None

        # Overwritten by _resolve_action_cfg(); the defaults keep the object
        # introspectable before build() runs.
        self.action_space = "continuous"
        self.deterministic = True
        self.action_scale = np.asarray(1.0, dtype=np.float64)
        self.action_bias = np.asarray(0.0, dtype=np.float64)
        self.action_clip: tuple[float, float] | None = None

    # ── orchestration ─────────────────────────────────────────────────────

    def build(self) -> ComposedGraph:
        """Parse the model, emit the graph, and return the composed result.

        Returns:
            A :class:`ComposedGraph` with a ``state`` input port (plus
            ``epsilon`` when the action space samples), a ``u`` output port,
            and no recurrent state.

        Raises:
            ValueError: On a malformed model/config, a multi-input policy, an
                unresolvable tensor, a batched (leading dim ≠ 1) output, or an
                inconsistent action config.
            NotImplementedError: On an unsupported ONNX op or attribute.
        """
        self._resolve_ports_cfg()
        self._resolve_action_cfg()
        onnx, numpy_helper = _onnx_modules()
        model = onnx.load(self.model_path)
        # Fill the declarations for the intermediates: the file itself carries
        # value_info only for inputs/outputs, and ops like Flatten compute their
        # split positionally against exactly that declaration. Inference runs
        # with strict_mode=False, so a model it rejects still imports (the error
        # is remembered for the refusal messages), and a model it merely stops
        # early on — a FLOAT-typed Reshape shape tensor, say — comes back
        # unfilled WITHOUT raising: either way, consumers refuse when their own
        # tensor is missing rather than guess.
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except Exception as exc:
            self._shape_inference_error = f"{type(exc).__name__}: {exc}"
        graph_proto = model.graph
        self.initializers = {t.name: np.asarray(numpy_helper.to_array(t), dtype=np.float64) for t in graph_proto.initializer}
        # One home for "what is this tensor's declared shape": an initializer's
        # own stored shape underneath the file's value_info, which wins (a valid
        # file states the same size either way, and value_info is what ONNX ops
        # reason over). Reads go through this map, never the raw graph proto.
        self.declared_shapes = {
            **{name: tuple(arr.shape) for name, arr in self.initializers.items()},
            **{vi.name: _declared_dims(vi) for vi in (*graph_proto.input, *graph_proto.value_info, *graph_proto.output)},
        }

        resolved_output = self.output_name or graph_proto.output[0].name
        nodes = list(graph_proto.node)
        for i, n in enumerate(nodes):
            for name in n.input:
                if name:
                    self.consumers.setdefault(name, []).append(i)
            for name in n.output:
                if name:
                    self.producers[name] = i
        # Only non-initializer graph inputs are real ports. A recurrent export
        # usually adds one per cell state (torch's h_in/c_in, ML-Agents'
        # recurrent_in); the reachability walk stops at the cells' initial-state
        # slots, so those tensors never look like extra policy inputs.
        real_inputs = [i.name for i in graph_proto.input if i.name not in self.initializers]
        graph_outputs: list[str] = []
        if self.graph_mode:
            graph_outputs = self._resolve_graph_outputs(graph_proto)
            needed: set[int] = set()
            for name in graph_outputs:
                needed |= _needed_node_indices(nodes, name, self.initializers, set(real_inputs))
        else:
            needed = _needed_node_indices(nodes, resolved_output, self.initializers, set(real_inputs))
        # A chain that has to be replaced wholesale — torch's packed-QKV split, the
        # head-major operands of a fused Attention — is planned here: its middle
        # node refuses on its own, so waiting for the node that ends it would never
        # be reached. The passes rewrite the ONNX graph, not the policy seam, so
        # both modes need them.
        self._plan_packed_qkv(nodes, needed)
        self._plan_attn_operand_aliases(nodes, needed)
        if self.graph_mode:
            return self._build_graph(graph_proto, nodes, real_inputs, graph_outputs, needed)
        # Only the traversed upstream inputs count as "consumed": a recurrent
        # cell's initial-state slots are intercepted, so the tensors feeding
        # them must not be mistaken for observation inputs, and Y_h/Y_c are only
        # sliced when something the action needs reads them.
        self.consumed = {t for idx in needed for t in _upstream_inputs(nodes[idx]) if t}

        input_name, state_keys, n_x = self._resolve_ports(graph_proto, real_inputs)

        self.inputs = {STATE_PORT: np.ones(n_x, dtype=np.float64)}
        state_id = self.emit("input", [], name=STATE_PORT)
        # The encoder output takes the place of the ONNX input, so the network
        # reads the encoded observation while the graph's only port stays the
        # raw state.
        self.bind(input_name, self.fold_encoder(state_id, n_x=n_x, state_keys=state_keys))
        if self.obs_spatial is not None:
            # The encoder's output is the frame, flattened: this is the only place
            # that knows it is a (C, H, W) image and not an arbitrary vector.
            self.spatial[self.tensors[input_name]] = self.obs_spatial

        self._emit_all(nodes, needed)

        if resolved_output not in self.tensors:
            raise ValueError(f"ONNX output {resolved_output!r} was not produced by any reachable node")

        action_id = self.flatten_output(self.tensors[resolved_output])
        ports = [STATE_PORT]
        epsilon_id = self._emit_epsilon(action_id, ports) if self.samples_actions else None
        u = self.apply_action(action_id, epsilon_id)
        self.emit("output", [u], name=OUTPUT_PORT)
        # Recurrent state ports are appended last, so a memoryless policy's port
        # layout (and its golden manifest) is unchanged.
        ports += self.state_port_names
        ports += self.noise_ports
        return ComposedGraph(
            graph=self.g,
            inputs=ports,
            outputs=[OUTPUT_PORT],
            state_inputs=list(self.state_port_names),
            state_outputs=list(self.state_output_names),
        )

    def _resolve_ports_cfg(self) -> None:
        """Validate the port contract and select the mode.

        Only ``mode = "graph"`` changes the shape of the contract; everything
        else is the policy seam, which is byte-identical to before. The graph
        mode's two refusals are deliberate: an observation encoder or an action
        space in front of a graph that *is* its own interface would be silently
        dropped, and a lowerer that quietly ignores config is exactly what the
        no-silent-fallback rule forbids.

        Raises:
            ValueError: On an unknown mode or key, an ``outputs`` selection that
                is not a list of strings, or policy-only config in graph mode.
        """
        unknown = set(self.ports_cfg) - _PORTS_KEYS
        if unknown:
            raise ValueError(f"ports has unknown key(s): {sorted(unknown)} — valid keys: {sorted(_PORTS_KEYS)}")
        mode = self.ports_cfg.get("mode", "policy")
        if mode not in _PORT_MODES:
            raise ValueError(f"ports.mode must be one of {sorted(_PORT_MODES)}, got {mode!r}")
        self.graph_mode = mode == "graph"
        outputs = self.ports_cfg.get("outputs")
        if outputs is not None:
            if isinstance(outputs, str) or not all(isinstance(name, str) for name in outputs):
                raise ValueError("ports.outputs must be a list of ONNX output tensor names")
            if not self.graph_mode:
                raise ValueError(
                    "ports.outputs selects the exposed outputs, which only the graph mode has; "
                    "a policy exposes one action port"
                )
        if self.graph_mode:
            if self.output_name is not None:
                raise ValueError(
                    "output_name selects the one tensor imported as the action; ports.mode='graph' selects "
                    "what to expose with ports.outputs"
                )
            if self.obs_cfg:
                raise NotImplementedError(
                    "the observation encoder has no meaning in ports.mode='graph': the graph's own inputs are "
                    "the ports, so there is nothing to select or normalize in front of them"
                )
            if self.action_cfg:
                raise NotImplementedError(
                    "the action space has no meaning in ports.mode='graph': the graph's own outputs are the ports, "
                    "so there is no action to scale, clip or sample"
                )

    def _resolve_graph_outputs(self, graph_proto: Any) -> list[str]:
        """Return the output tensor names the graph mode exposes, in order.

        Raises:
            ValueError: If ``ports.outputs`` names a tensor the model does not
                declare.
        """
        outputs = self.ports_cfg.get("outputs") or [out.name for out in graph_proto.output]
        declared = {out.name for out in graph_proto.output}
        missing = [name for name in outputs if name not in declared]
        if missing:
            raise ValueError(
                f"ports.outputs names {missing}, which the model does not declare; it declares {sorted(declared)}"
            )
        return list(outputs)

    def _build_graph(
        self,
        graph_proto: Any,
        nodes: list[Any],
        real_inputs: list[str],
        outputs: list[str],
        needed: set[int],
    ) -> ComposedGraph:
        """Import the ONNX graph as the port contract itself.

        Every non-initializer graph input becomes an input port named after its
        ONNX tensor, and every declared output (or the ``ports.outputs`` subset)
        an output port of the same name. Ports are flat f64 vectors: a rank-2
        value is flattened row-major, which is the order the host has to know
        anyway, and a rank-3+ value refuses because the VM cannot hold it.

        This is the seam for a module that is not a policy — a transformer block,
        a world model, an encoder/decoder pair — where inventing a ``state`` and
        a ``u`` would be fiction. The policy seam keeps its exact old behaviour.
        """
        ports: list[str] = []
        for name in real_inputs:
            size = self._port_size(name)
            self.inputs[name] = np.ones(size, dtype=np.float64)
            ports.append(name)
            node_id = self.emit("input", [], name=name)
            self.bind(name, node_id)
            # A port is flat, and a flat frame has forgotten which axis is which:
            # (1, C, 4, 6) and (1, C, 6, 4) are both C*24 values. The declaration
            # is the only place that still says (C, H, W), and a conv over the
            # port cannot be emitted without it — so it is recorded here exactly
            # as the policy path records the observation's extents.
            _, extents = _declared_obs(next(i for i in graph_proto.input if i.name == name))
            if extents is not None:
                self.spatial[node_id] = extents

        self._emit_all(nodes, needed)

        for name in outputs:
            if name not in self.tensors:
                raise ValueError(f"ONNX output {name!r} was not produced by any reachable node")
            self.emit("output", [self._flatten_port(self.tensors[name], name)], name=name)
        return ComposedGraph(graph=self.g, inputs=ports, outputs=list(outputs), state_inputs=[], state_outputs=[])

    def _port_size(self, name: str) -> int:
        """Return the element count a graph input port must carry.

        Raises:
            ValueError: If the model does not declare the input's shape, or
                declares it with a symbolic dimension.
        """
        declared = self.declared_shapes.get(name)
        if not declared or any(d is None for d in declared):
            raise ValueError(
                f"graph input {name!r} declares no concrete shape ({declared}); a port is a flat vector, so "
                "its length has to be known at import time — export the model with a fixed input shape"
            )
        return int(np.prod(declared))

    def _flatten_port(self, node_id: int, name: str) -> int:
        """Flatten one exposed tensor to the 1-D form a port carries.

        Raises:
            ValueError: On a rank-3+ value. Every VM value is 1-D or 2-D, so this
                is a guard against a future op that breaks that invariant rather
                than a case the import can reach — flattening it would reorder
                the axes silently.
        """
        value = self.value_of(node_id)
        if value.ndim <= 1:
            return node_id
        if value.ndim == 2:
            return self.emit("reshape", [node_id], target_shape=(int(np.prod(value.shape)),))
        raise ValueError(
            f"graph output {name!r} is rank-{value.ndim} {value.shape}; a port is a flat vector, and the VM "
            "holds 1-D and 2-D values only — squeeze or reduce the output inside the model"
        )

    def _emit_all(self, nodes: list[Any], needed: set[int]) -> None:
        """Translate every reachable ONNX node in topological order."""
        for idx in sorted(needed):
            pending = self._pending_qkv.pop(idx, None)
            if pending is not None:
                self._emit_qkv_parts(*pending)
            for alias, source in self._pending_alias.pop(idx, []):
                self.bind(alias, self.tensor(source))
            if idx in self._skip:
                continue
            node = nodes[idx]
            self.emit_node(node, _onnx_attrs(node), idx)

    def _resolve_ports(self, graph_proto: Any, real_inputs: list[str]) -> tuple[str, list[int], int]:
        """Resolve the observation input name, its indices, and ``n_x``.

        A recurrent export declares more than one graph input (one per cell
        state). Only the input the *action* actually consumes is the
        observation: the reachability walk already skipped the cells'
        initial-state slots, so anything still consumed is the observation.
        Exactly one such input is required.

        Args:
            graph_proto: The model's ``GraphProto``.
            real_inputs: Names of the graph's non-initializer inputs.

        Returns:
            ``(input_name, state_keys, n_x)``.

        Raises:
            ValueError: On zero or multiple observation inputs, an
                ``input_name`` override that does not match, an unknown
                observation key, an un-inferable observation dimension, or
                out-of-range ``state_keys``.
        """
        unknown = set(self.obs_cfg) - _OBS_KEYS
        if unknown:
            raise ValueError(f"observation has unknown key(s): {sorted(unknown)} — valid keys: {sorted(_OBS_KEYS)}")
        obs_candidates = [name for name in real_inputs if name in self.consumed]
        if len(obs_candidates) != 1:
            raise ValueError(
                f"ONNX policy must expose exactly one observation input that the action "
                f"depends on (got {obs_candidates} of {real_inputs}); multi-input policies "
                f"are not supported (recurrent initial states are bound as separate ports)"
            )
        input_name = self.obs_cfg.get("input_name") or obs_candidates[0]
        if input_name != obs_candidates[0]:
            raise ValueError(f"observation.input_name {input_name!r} is not the model's observation input {obs_candidates[0]!r}")
        input_value_info = next(i for i in graph_proto.input if i.name == input_name)

        state_keys = self.obs_cfg.get("state_keys")
        declared_obs, obs_extents = _declared_obs(input_value_info)
        if state_keys is None:
            if declared_obs is None:
                raise ValueError("cannot infer the observation dimension from the ONNX input shape — set observation.state_keys")
            state_keys = list(range(declared_obs))
        state_keys = [int(k) for k in state_keys]
        if declared_obs is not None and declared_obs != len(state_keys):
            raise ValueError(f"observation.state_keys selects {len(state_keys)} entries but the ONNX input declares {declared_obs}")

        n_x = self.requested_n_x
        if n_x is None:
            n_x = max(state_keys) + 1 if state_keys else 0
        if n_x <= 0 or any(k < 0 or k >= n_x for k in state_keys):
            raise ValueError(f"observation.state_keys {state_keys} out of range for n_x={n_x}")
        # An image declaration says which axis is the height, which a flat port
        # cannot; kept here so a conv over the port can declare spatial_h/spatial_w.
        self.obs_spatial = obs_extents
        return input_name, state_keys, n_x

    # ── graph emission ────────────────────────────────────────────────────

    def emit(self, op: str, inputs: list[int], **attrs: Any) -> int:
        """Evaluate ``op`` eagerly, then append it with the resulting shape.

        Args:
            op: Registered shinro op name.
            inputs: Node ids of the operands.
            **attrs: Op-specific attributes (baked ``value``, ``target_shape``,
                ``name``, ...).

        Returns:
            The new node's id.

        Raises:
            NotImplementedError: If ``op`` is not in the registry.
            ValueError: If the op would leave a rank-3+ tensor in the graph
                (the lowered VM is 1-D/2-D only). A ``reshape`` to a rank-3
                target is collapsed instead — ONNX recurrent exports routinely
                reshape an activation to ``(1, 1, I)``, and collapsing the
                leading singletons is exactly the 1-D form the VM wants.
        """
        if not has_op(op):
            raise missing_op_error(op)
        spatial: tuple[int, int] | None = None
        if op == "reshape" and "target_shape" in attrs:
            dims = tuple(int(d) for d in attrs["target_shape"])
            while len(dims) > 3 and dims[0] == 1:
                dims = dims[1:]
            # A size-1 axis carries no data, so an INTERIOR one can be dropped —
            # but only while the shape is still rank 4+, i.e. only when it is
            # what stands between this target and the 2-D form. Dropping one
            # earlier would eat a 1-channel image's channel axis and hand the
            # conv the height as its channel count (which it then refused, at
            # the wrong end of the graph).
            while len(dims) > 3:
                idx = next((i for i, d in enumerate(dims) if d == 1), None)
                if idx is None:
                    break
                dims = dims[:idx] + dims[idx + 1 :]
            # The same singleton at rank 3: (seq, 1, dim) is a 2-D (seq, dim).
            # Both neighbours have to be real, so an image's channel axis —
            # (1, H, W) or (C, H, 1) — is never what gets dropped here.
            if len(dims) == 3 and dims[1] == 1 and dims[0] > 1 and dims[2] > 1:
                dims = (dims[0], dims[2])
            # A rank-3 target whose trailing axes are both non-trivial is an image
            # being reshaped out of an encoder: (C, H, W). The VM has no 3-D
            # tensors, so the h axis folds into the flat width — (C, H*W) — and the
            # two extents are remembered for the conv that consumes them. A
            # recurrent export's (1, 1, I) target has trivial trailing axes and is
            # left to the singleton collapse below.
            if len(dims) == 3 and min(dims[1:]) > 1:
                spatial = (dims[1], dims[2])
                dims = (dims[0], dims[1] * dims[2])
            attrs["target_shape"] = _collapse_leading_singletons(dims)
        probe = Node(op=op, inputs=list(inputs), shape=(), attrs=dict(attrs))
        value = np.asarray(OP_HANDLERS[op](probe, self.values, self.inputs), dtype=np.float64)
        if value.ndim > 2:
            raise ValueError(
                f"ONNX op {op!r} produced a rank-{value.ndim} tensor {value.shape}; the "
                f"lowered VM supports 1-D and 2-D tensors only — a leading batch axis of 1 is the "
                f"usual cause, and it has to be dropped (by a Reshape, or by exporting with that axis "
                f"squeezed) rather than carried through the graph"
            )
        node_id = self.g.emit(op, inputs, value.shape, **attrs)
        self.values[node_id] = value
        if spatial is not None:
            self.spatial[node_id] = spatial
        elif op in _SPATIAL_PRESERVING:
            for i in inputs:
                if i in self.spatial and self.values[i].shape == value.shape:
                    self.spatial[node_id] = self.spatial[i]
                    break
        return node_id

    def const(self, value: Any) -> int:
        """Emit a ``const`` node carrying ``value`` as an f64 array."""
        return self.emit("const", [], value=np.asarray(value, dtype=np.float64))

    def tensor(self, name: str) -> int:
        """Resolve an ONNX tensor name to its node id, baking initializers lazily.

        Raises:
            ValueError: If ``name`` is neither already produced nor an initializer.
        """
        node_id = self.tensors.get(name)
        if node_id is None:
            value = self.initializers.get(name)
            if value is None:
                raise ValueError(f"ONNX tensor {name!r} is neither a produced value nor an initializer")
            node_id = self.const(value)
            self.tensors[name] = node_id
        return node_id

    def bind(self, name: str, node_id: int) -> None:
        """Record that ONNX tensor ``name`` is now produced by ``node_id``."""
        self.tensors[name] = node_id

    def value_of(self, node_id: int) -> np.ndarray:
        """Return the eagerly-computed value of ``node_id`` (the shape oracle)."""
        return self.values[node_id]

    # ── observation encoder ───────────────────────────────────────────────

    def fold_encoder(self, state_id: int, *, n_x: int, state_keys: list[int]) -> int:
        """Fold the observation encoder into the graph as arithmetic nodes.

        Mirrors the old runtime encoder exactly, in order: integer index
        selection (a baked 0/1 selection matrix, i.e. a matmul), mean/std
        normalization (``sub`` / ``div`` with baked constants), then clipping
        (``clip``). When the selection is the identity the matmul is skipped and
        the state feeds straight through.

        Args:
            state_id: Node id of the raw ``state`` input port.
            n_x: Plant state dimension.
            state_keys: Integer indices of the state used as observations.

        Returns:
            Node id of the encoded observation vector.

        Raises:
            ValueError: On a normalization request without mean/std, or a
                constant whose length does not match the observation dimension.
        """
        n_obs = len(state_keys)
        obs = state_id
        if state_keys != list(range(n_obs)) or n_x != n_obs:
            selection = np.zeros((n_x, n_obs), dtype=np.float64)
            selection[state_keys, np.arange(n_obs)] = 1.0
            obs = self.emit("matmul", [obs, self.const(selection)])

        if self.obs_cfg.get("normalize", False):
            mean = self.obs_cfg.get("obs_mean")
            std = self.obs_cfg.get("obs_std")
            if mean is None or std is None:
                raise ValueError("observation.normalize requires both obs_mean and obs_std")
            obs = self.emit("sub", [obs, self.const(_obs_vector(mean, n_obs, "obs_mean"))])
            obs = self.emit("div", [obs, self.const(_obs_vector(std, n_obs, "obs_std"))])

        if "clip" in self.obs_cfg:
            lo, hi = self.obs_cfg["clip"]
            obs = self.emit("clip", [obs], lo=float(lo), hi=float(hi))
        return obs

    # ── ONNX op translation ───────────────────────────────────────────────

    def emit_node(self, node: Any, attrs: dict[str, Any], idx: int | None = None) -> None:
        """Translate one ONNX node into shinro node(s) and bind its output tensor.

        Args:
            node: The ``onnx.NodeProto`` to translate.
            attrs: Pre-extracted node attributes.
            idx: The node's index in the graph, which a rewrite needs in order to
                skip the rest of the chain it consumed.

        Raises:
            NotImplementedError: On an unsupported op, attribute, or arity.
        """
        op_type = node.op_type
        inputs = [n for n in node.input if n]
        outputs = [n for n in node.output if n]
        if op_type not in _SUPPORTED_OPS:
            raise NotImplementedError(
                f"ONNX op {op_type!r} is not supported by the policy importer. Supported ops: "
                f"{sorted(_SUPPORTED_OPS)}. Decompose the policy to Gemm/MatMul/Add + Relu/Tanh/Sigmoid/Softmax/Gelu, "
                f"or extend shinro.codegen.onnx_import."
            )
        if len(outputs) != 1 and op_type not in _RECURRENT_OPS:
            raise NotImplementedError(f"ONNX op {op_type!r} must have exactly one output (got {outputs})")

        if op_type in _RECURRENT_OPS:
            # Recurrent ops have several optional outputs (Y, Y_h[, Y_c]) and
            # bind them themselves, so the single-output contract above does
            # not apply.
            for name, node_id in self.emit_recurrent(node, attrs).items():
                self.bind(name, node_id)
            return

        if op_type in _SHAPE_GLUE_OPS:
            result = self.emit_shape_glue(node, attrs)
            self.bind(outputs[0], result)
            return

        if op_type in _NOISE_OPS:
            # randomness is the host's job: this becomes an input port
            self.bind(outputs[0], self.emit_noise(node, attrs))
            return

        if op_type == "Gemm":
            result = self.emit_gemm(inputs, attrs)
        elif op_type == "Conv":
            result = self.emit_conv(inputs, attrs)
        elif op_type in _POOL_OPS:
            result = self.emit_pool(inputs, attrs, op_type)
        elif op_type == "MatMul":
            _require_no_attrs(op_type, attrs)
            result = self.emit("matmul", [self.tensor(inputs[0]), self.tensor(inputs[1])])
        elif op_type in _BINARY_OPS:
            _require_no_attrs(op_type, attrs)
            result = self.emit(_BINARY_OPS[op_type], [self.tensor(inputs[0]), self.tensor(inputs[1])])
        elif op_type in _UNARY_OPS:
            _require_no_attrs(op_type, attrs)
            result = self.emit(_UNARY_OPS[op_type], [self.tensor(inputs[0])])
        elif op_type == "Softmax":
            result = self.emit_softmax(self.tensor(inputs[0]), attrs)
        elif op_type == "LayerNormalization":
            result = self.emit_layernorm(inputs, attrs)
        elif op_type == "BatchNormalization":
            result = self.emit_batchnorm(inputs, attrs)
        elif op_type == "Attention":
            result = self.emit_attention(inputs, attrs)
        elif op_type == "Gelu":
            result = self.emit_gelu(self.tensor(inputs[0]), attrs)
        elif op_type == "Elu":
            result = self.emit_elu(self.tensor(inputs[0]), attrs)
        elif op_type == "Clip":
            result = self.emit_clip(inputs, attrs)
        elif op_type == "ArgMax":
            result = self.emit_argmax(self.tensor(inputs[0]), attrs)
        elif op_type == "Mod":
            result = self.emit_mod(inputs, attrs)
        elif op_type == "LeakyRelu":
            result = self.emit_leaky_relu(self.tensor(inputs[0]), attrs)
        elif op_type == "Constant":
            result = self.emit_constant(attrs)
        elif op_type == "Identity":
            _require_no_attrs(op_type, attrs)
            result = self.emit("copy", [self.tensor(inputs[0])])
        elif op_type == "Flatten":
            result = self.emit_flatten(self.tensor(inputs[0]), attrs, inputs[0])
        elif op_type == "Reshape":
            result = self.emit_reshape(inputs, attrs)
        elif op_type == "Transpose":
            result = self.emit_transpose(self.tensor(inputs[0]), attrs, inputs[0])
        else:  # pragma: no cover — _SUPPORTED_OPS is disjoint from the above
            raise NotImplementedError(f"ONNX op {op_type!r} has no importer branch")

        self.bind(outputs[0], result)

    def emit_gemm(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit one fused ``gemm`` node for ``Y = alpha * A' * B' + beta * C``.

        The fused kernel (``linalg.gemm``) does the contraction, the
        ``alpha``/``beta`` scales, the ``transB`` read, and the bias add in a
        single pass, so a torch-style Gemm costs one node and one output-sized
        buffer slot instead of the old transpose + matmul + mul (+ mul + add)
        chain — ``transB`` is realized by striding the baked weight, never by
        moving data. The attributes ride on the node; the lowerer bakes
        ``alpha``/``beta`` into ``gemm_alpha``/``gemm_beta`` and packs the
        table index plus the ``transB`` flag into the node's ``aux``.

        A missing bias (2 inputs) is emitted as an explicit ``const(0.0)``
        scalar so the kernel's three-operand contract stays uniform; the zero
        broadcasts and annihilates the ``beta * C`` term.

        Raises:
            NotImplementedError: On unknown attributes, wrong arity, or ``transA=1``.
        """
        unknown = set(attrs) - _GEMM_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX Gemm carries unsupported attribute(s): {sorted(unknown)}")
        if len(inputs) not in (2, 3):
            raise NotImplementedError(f"ONNX Gemm must have 2 or 3 inputs (got {len(inputs)})")
        if int(attrs.get("transA", 0)):
            raise NotImplementedError("ONNX Gemm transA=1 is not supported (transpose the activation upstream)")

        a = self.tensor(inputs[0])
        b = self.tensor(inputs[1])
        c = self.tensor(inputs[2]) if len(inputs) == 3 else self.const(0.0)
        return self.emit(
            "gemm",
            [a, b, c],
            alpha=float(attrs.get("alpha", 1.0)),
            beta=float(attrs.get("beta", 1.0)),
            transB=bool(int(attrs.get("transB", 0))),
        )

    def emit_conv(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit one fused ``conv`` node for a 1-D or 2-D ONNX ``Conv``.

        The fused kernel (``runtime/conv.zig``) owns the whole windowed
        contraction — im2col, the cross-correlation, the bias add — so a torch
        ``nn.Conv2d``/``nn.Conv1d`` costs one node and one output-sized slot
        instead of the ``~2HW`` slice/mul/sum nodes the same arithmetic would
        otherwise need. A 1-D conv is the ``h = 1`` case of the same kernel, so
        both ranks land on one op and one im2col walk.

        Two layouts collapse here: ONNX stores the weight as
        ``(C_out, C_in/group, *kernel)``, and the kernel wants
        ``(C_out, C_in/group * kH * kW)`` (channel-major, then tap). Both are the
        same numbers in the same order, so this is a reshape of a baked constant,
        not a graph op.

        ``group`` maps straight onto the kernel's ``groups``: each group owns a
        filter block, so the weight keeps all ``C_out`` rows. ``shared`` stays
        false — it is the MPPI sample batch (ONE filter across the groups), a
        different function that no ONNX attribute asks for.

        Boundaries refused rather than approximated:

        - a kernel that is not 1-D or 2-D — the VM is flat 1-D/2-D, so a 3-D conv
          would need a third axis in the im2col walk;
        - ``auto_pad`` other than ``NOTSET`` — ``SAME_*`` derives the padding from
          the input extent, while the kernel bakes ``pad`` into the node;
        - a weight that is not an initializer, or padding that is asymmetric on an
          axis (the kernel takes one pad per axis);
        - a 2-D conv whose activation extents are unknown: a flat ``(C, H*W)``
          operand has forgotten which axis is which, so ``H`` and ``W`` must
          arrive from the reshape that produced it (:meth:`emit`'s rank-3
          collapse). Nothing is inferred from a length that cannot state it.

        A missing bias becomes an explicit ``const(0.0)`` scalar, exactly as in
        :meth:`emit_gemm`, so the kernel's three-operand contract stays uniform.

        Returns:
            The id of the emitted ``conv`` node.

        Raises:
            NotImplementedError: On unknown attributes, a non-``NOTSET``
                ``auto_pad``, a rank-3 kernel, a non-initializer weight, or a 2-D
                conv whose activation extents are unknown.
            ValueError: On a channel mismatch between the activation and the
                weight, a ``kernel_shape`` that disagrees with the weight,
                asymmetric padding, a kernel that overruns its axis, or a produced
                shape that disagrees with the declared geometry.
        """
        unknown = set(attrs) - _CONV_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX Conv carries unsupported attribute(s): {sorted(unknown)}")
        if len(inputs) not in (2, 3):
            raise NotImplementedError(f"ONNX Conv must have 2 or 3 inputs (got {len(inputs)})")
        if _auto_pad(attrs) != "NOTSET":
            raise NotImplementedError(
                f"ONNX Conv auto_pad={_auto_pad(attrs)!r} is not supported: the kernel bakes a fixed "
                "symmetric pad, while SAME_* derives it from the input extent"
            )
        weight = self.initializers.get(inputs[1])
        if weight is None:
            raise NotImplementedError("ONNX Conv weight must be an initializer (a baked constant)")
        rank = int(weight.ndim) - 2
        if rank != 2:
            raise NotImplementedError(
                f"ONNX Conv kernel {tuple(weight.shape)} is rank-{max(rank, 1)}; only Conv1d and Conv2d "
                "map here — a 3-D conv would need a third axis in the im2col walk"
            )
        cout, cin_g = int(weight.shape[0]), int(weight.shape[1])
        # ONNX always stores the kernel as 2-D (C_out, C_in/group, kH, kW), so a 1-D
        # conv is kH = 1 with an untouched height axis — not a rank-1 weight. Reading
        # it that way keeps the height a real axis that happens to be unit-length,
        # which is exactly the collapse the kernel itself performs.
        k_h, k_w = (int(d) for d in weight.shape[2:])
        kernels = (k_h, k_w)
        declared = attrs.get("kernel_shape")
        if declared is not None and tuple(int(d) for d in declared) != kernels:
            raise ValueError(f"ONNX Conv kernel_shape {tuple(declared)} disagrees with the weight {weight.shape}")
        group = int(attrs.get("group", 1))
        if group < 1:
            raise ValueError(f"ONNX Conv group={group} must be >= 1")
        if cout % group != 0:
            raise ValueError(f"ONNX Conv has {cout} output channels, not a multiple of group={group}")
        channel_in = cin_g * group

        def two(name: str, default: tuple[int, int]) -> tuple[int, int]:
            vals = tuple(int(d) for d in attrs.get(name, default))
            if len(vals) != 2:
                raise ValueError(f"ONNX Conv {name}={vals} needs one entry per spatial axis (2), not {len(vals)}")
            return vals[0], vals[1]

        s_h, s_w = two("strides", (1, 1))
        d_h, d_w = two("dilations", (1, 1))
        pads = tuple(int(d) for d in attrs.get("pads", (0, 0, 0, 0)))
        if len(pads) != 4:
            raise ValueError(f"ONNX Conv pads {pads} needs 4 entries (begin h, begin w, end h, end w)")
        # ONNX pads are [begin_h, begin_w, end_h, end_w]; the kernel takes one
        # symmetric pad per axis, so an asymmetric axis is refused rather than
        # averaged into a different convolution.
        if (pads[0], pads[1]) != (pads[2], pads[3]):
            raise ValueError(f"ONNX Conv pads {pads} are asymmetric per axis; the kernel takes one pad per axis")
        p_h, p_w = pads[0], pads[1]

        x = self.tensor(inputs[0])
        x_value = self.value_of(x)
        # Extents recorded on the operand *before* the (C, H*W) reshape below: a
        # flat port's split is known from the model's declaration, not from the
        # reshape this method introduces to read it.
        ext = self.spatial.get(x)
        if x_value.ndim == 1:
            if x_value.size % channel_in != 0:
                raise ValueError(
                    f"ONNX Conv activation has {x_value.size} values, not a whole multiple of "
                    f"{channel_in} channels"
                )
            # A flat (C*H*W,) port: split it into the (C, H*W) form the kernel reads.
            x = self.emit("reshape", [x], target_shape=(channel_in, x_value.size // channel_in))
            x_value = self.value_of(x)
        if ext is None:
            ext = self.spatial.get(x)
        if x_value.shape[0] != channel_in:
            raise ValueError(
                f"ONNX Conv activation has {x_value.shape[0]} channels but the weight expects {channel_in} "
                f"(C_in/group={cin_g} x group={group})"
            )
        span = int(x_value.shape[1])

        if ext is not None:
            # The model declared the split (an (N, C, H, W) input or a Reshape to
            # it), and it is authoritative: a kH = 1 conv over a 3x4 image walks
            # each row, not one long row of 12.
            spatial_h, spatial_w = ext
            if spatial_h * spatial_w != span:
                raise ValueError(
                    f"ONNX Conv activation {tuple(x_value.shape)} does not hold a {spatial_h}x{spatial_w} "
                    "image; the extents recorded for it disagree with its length"
                )
        elif k_h == 1 and s_h == 1 and p_h == 0 and d_h == 1:
            # The height axis is unit-length and untouched: the 1-D collapse. The
            # operand is one row, so there is nothing to infer.
            spatial_h, spatial_w = 1, span
        else:
            raise NotImplementedError(
                f"ONNX Conv2d kernel {kernels} needs the activation's height and width, and "
                f"{tuple(x_value.shape)} carries only their product: the flat form has forgotten "
                "which axis is which. Supply them with a Reshape to (C, H, W) — the import collapses "
                "that target to (C, H*W) and remembers the two extents — or keep the kernel 1-D"
            )

        def out_extent(size: int, kernel: int, stride: int, pad: int, dil: int) -> int:
            reach = dil * (kernel - 1) + 1
            if size + 2 * pad < reach:
                raise ValueError(
                    f"ONNX Conv kernel {kernel} (dilation {dil}) reaches {reach} samples but the axis is "
                    f"{size} long with pad {pad}"
                )
            return (size + 2 * pad - reach) // stride + 1

        h_out = out_extent(spatial_h, k_h, s_h, p_h, d_h)
        w_out = out_extent(spatial_w, k_w, s_w, p_w, d_w)

        b = self.tensor(inputs[2]) if len(inputs) == 3 else self.const(0.0)
        if self.value_of(b).size not in (1, cout):
            raise ValueError(f"ONNX Conv bias must be a scalar or ({cout},), got {self.value_of(b).shape}")

        # `group` maps straight onto the kernel's `groups`: every group owns a
        # filter block, so the weight keeps all C_out rows.
        w = self.const(np.asarray(weight, dtype=np.float64).reshape(cout, cin_g * k_h * k_w))
        node = self.emit(
            "conv",
            [x, w, b],
            kernel_h=k_h,
            kernel_w=k_w,
            spatial_h=spatial_h,
            spatial_w=spatial_w,
            stride_h=s_h,
            stride_w=s_w,
            pad_h=p_h,
            pad_w=p_w,
            dilation_h=d_h,
            dilation_w=d_w,
            groups=group,
            shared=False,
        )
        # The oracle owns the output shape; this cross-check pins the extents it was
        # given. A disagreement means the declared geometry and the arithmetic have
        # drifted apart, which the next conv in the chain would inherit silently.
        got = tuple(self.value_of(node).shape)
        if got not in ((cout, h_out * w_out), (h_out * w_out,)):
            raise ValueError(f"ONNX Conv produced shape {got}, not the ({cout}, {h_out * w_out}) its geometry declares")
        # A following conv needs this output's own split, which its flat form cannot
        # state. Recorded here, where the arithmetic that produced it is in view.
        self.spatial[node] = (h_out, w_out)
        return node

    def emit_pool(self, inputs: list[str], attrs: dict[str, Any], op_type: str) -> int:
        """Emit one fused ``pool`` node for an ONNX pooling op.

        The fused kernel (``runtime/pool.zig``) owns the whole windowed
        reduction, so a torch ``nn.MaxPool2d``/``nn.AvgPool2d``/``nn.AdaptiveAvgPool2d``
        costs one node instead of a slice/reshape chain. ``GlobalAveragePool`` and
        ``GlobalMaxPool`` are the same node with the window taken from the input
        extent — they carry no attributes at all, so nothing about them is a
        special case in the kernel.

        ``AveragePool.count_include_pad`` and ``ceil_mode`` are geometry, not
        cosmetics: the first picks the divisor (the padded window or the real-image
        window) and the second changes the derived output extent, including
        torch's "the last window must start inside the image" correction. Both are
        passed through rather than approximated.

        Boundaries refused rather than approximated:

        - ``auto_pad`` other than ``NOTSET`` — ``SAME_*``/``VALID`` derive the padding
          from the extent, while the kernel bakes ``pad`` into the node;
        - ``storage_order=1`` — col-major only renumbers the ``Indices`` output,
          which this importer never produces (the dispatch's single-output rule
          already refuses a two-output ``MaxPool``);
        - ``count_include_pad`` on a max pool — a max has no divisor, so the flag
          would be a no-op that reads as intent;
        - asymmetric padding on an axis, or a kernel rank above 2 (the VM is flat
          1-D/2-D);
        - a 2-D pool whose activation extents are unknown: a flat ``(C, H*W)``
          operand has forgotten which axis is which, so the split must arrive from
          a Reshape to ``(C, H, W)`` or from the model's declared input shape.

        Returns:
            The id of the emitted ``pool`` node.

        Raises:
            NotImplementedError: On unknown attributes, a non-``NOTSET``
                ``auto_pad``, ``storage_order=1``, a 3-D kernel, or a 2-D pool whose
                activation extents are unknown.
            ValueError: On a ``kernel_shape`` that does not fit the padded axis,
                asymmetric padding, or ``count_include_pad`` on a max pool.
        """
        unknown = set(attrs) - _POOL_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX {op_type} carries unsupported attribute(s): {sorted(unknown)}")
        if len(inputs) != 1:
            raise NotImplementedError(f"ONNX {op_type} must have 1 input (got {len(inputs)})")
        if _auto_pad(attrs) != "NOTSET":
            raise NotImplementedError(
                f"ONNX {op_type} auto_pad={_auto_pad(attrs)!r} is not supported: the kernel bakes a fixed "
                "symmetric pad, while SAME_*/VALID derive it from the input extent"
            )
        if int(attrs.get("storage_order", 0)) != 0:
            raise NotImplementedError(
                f"ONNX {op_type} storage_order=1 (column-major indices) is not supported: it only renumbers "
                "the Indices output, which this importer does not produce"
            )
        average = op_type in _AVERAGE_POOL_OPS
        global_pool = op_type in _GLOBAL_POOL_OPS

        x = self.tensor(inputs[0])
        x_value = self.value_of(x)
        # Extents recorded on the operand (a declared (N, C, H, W) input or a Reshape
        # to (C, H, W)), if any. Pooling *shrinks* the image, so nothing about it can
        # be read off the flat operand either — the split is the same requirement conv
        # has, for the same reason.
        ext = self.spatial.get(x)
        # Pooling has no weight, so the channel count has no other witness: with the
        # split recorded, it comes from the extent (a flat (C*H*W,) port holding an
        # HxW image has C = len/(H*W) channels); without one, a flat operand is one
        # channel and a 2-D operand states its own rows.
        flat = x_value.ndim == 1
        if ext is not None:
            channel_in = int(x_value.size) // (ext[0] * ext[1])
        else:
            channel_in = 1 if flat else int(x_value.shape[0])
        span = int(x_value.size) // channel_in if channel_in else 0

        rank1 = False
        # Bound here rather than in the branch below: a global pool takes its window from
        # the extent and has no kernel_shape, so the refusal messages further down must
        # not reference a name that only exists on the other path.
        kernels: tuple[int, ...] = ()
        if global_pool:
            if ext is None:
                raise NotImplementedError(
                    f"ONNX {op_type} needs the activation's height and width, and {tuple(x_value.shape)} "
                    "carries only their product. Supply them with a Reshape to (C, H, W) or declare the input "
                    "as (N, C, H, W)"
                )
            spatial_h, spatial_w = ext
            k_h, k_w = spatial_h, spatial_w
            s_h = s_w = 1
            p_h = p_w = 0
            d_h = d_w = 1
            ceil_mode = False
            count_include_pad = False
        else:
            kernels = tuple(int(d) for d in attrs.get("kernel_shape") or ())
            if len(kernels) not in (1, 2):
                raise NotImplementedError(
                    f"ONNX {op_type} kernel_shape={kernels} is rank-{len(kernels)}; only 1-D and 2-D pooling "
                    "map here — a 3-D pool would need a third axis in the window walk"
                )
            rank1 = len(kernels) == 1
            k_h, k_w = (1, kernels[0]) if rank1 else kernels

            def spatial_pair(name: str, default: int) -> tuple[int, int]:
                """Per-axis (h, w) from an ONNX attribute listing one entry per axis."""
                raw = attrs.get(name)
                if raw is None:
                    # A 1-D pool has a unit height axis, so its height value is fixed
                    # at 1 rather than repeated from the width default.
                    return (1, default) if rank1 else (default, default)
                vals = tuple(int(d) for d in raw)
                want = 1 if rank1 else 2
                if len(vals) != want:
                    raise ValueError(f"ONNX {op_type} {name}={vals} needs {want} entr{'y' if want == 1 else 'ies'} (h, w)")
                return (1, vals[0]) if rank1 else (vals[0], vals[1])

            s_h, s_w = spatial_pair("strides", 1)
            d_h, d_w = spatial_pair("dilations", 1)
            pads = tuple(int(d) for d in attrs.get("pads") or (0,) * (2 if rank1 else 4))
            if len(pads) != (2 if rank1 else 4):
                raise ValueError(
                    f"ONNX {op_type} pads={pads} needs {2 if rank1 else 4} entries "
                    f"(begin{' h, begin w, end h, end w' if not rank1 else ', end'})"
                )
            half = len(pads) // 2
            # ONNX pads are [begin..., end...]; the kernel takes one symmetric pad per
            # axis, so an asymmetric axis is refused rather than averaged into a
            # different pool.
            if pads[:half] != pads[half:]:
                raise ValueError(
                    f"ONNX {op_type} pads {pads} are asymmetric per axis; the kernel takes one pad per axis"
                )
            p_h, p_w = (0, pads[0]) if rank1 else (pads[0], pads[1])
            ceil_mode = bool(int(attrs.get("ceil_mode", 0)))
            count_include_pad = bool(int(attrs.get("count_include_pad", 0)))
            if count_include_pad and not average:
                raise ValueError(
                    f"ONNX {op_type} sets count_include_pad, which only applies to average pooling — a max "
                    "over a window has no divisor"
                )

        if ext is not None:
            spatial_h, spatial_w = ext
            if spatial_h * spatial_w != span:
                raise ValueError(
                    f"ONNX {op_type} activation {tuple(x_value.shape)} does not hold a {spatial_h}x{spatial_w} "
                    "image; the extents recorded for it disagree with its length"
                )
            if flat and channel_in > 1:
                # A flat (C*H*W,) port: split it into the (C, H*W) form the kernel
                # reads. The split comes from the model's declaration, not from this
                # reshape, which is why `ext` was read above.
                x = self.emit("reshape", [x], target_shape=(channel_in, span))
                x_value = self.value_of(x)
        elif rank1 and k_h == 1 and s_h == 1 and p_h == 0 and d_h == 1:
            # The height axis is unit-length and untouched: the 1-D collapse. The
            # operand is one row, so there is nothing to infer.
            spatial_h, spatial_w = 1, span
        else:
            raise NotImplementedError(
                f"ONNX {op_type} kernel {kernels} needs the activation's height and width, and "
                f"{tuple(x_value.shape)} carries only their product: the flat form has forgotten which "
                "axis is which. Supply them with a Reshape to (C, H, W) — the import collapses that "
                "target to (C, H*W) and remembers the two extents — or keep the pool 1-D"
            )

        for axis, size, kernel, pad, dil in (
            ("height", spatial_h, k_h, p_h, d_h),
            ("width", spatial_w, k_w, p_w, d_w),
        ):
            reach = dil * (kernel - 1) + 1
            if size + 2 * pad < reach:
                raise ValueError(
                    f"ONNX {op_type} kernel {kernel} (dilation {dil}) reaches {reach} samples but the {axis} "
                    f"is {size} long with pad {pad}"
                )
        h_out = _pool_out_extent(spatial_h, k_h, p_h, s_h, d_h, ceil_mode)
        w_out = _pool_out_extent(spatial_w, k_w, p_w, s_w, d_w, ceil_mode)

        node = self.emit(
            "pool",
            [x],
            kernel_h=k_h,
            kernel_w=k_w,
            spatial_h=spatial_h,
            spatial_w=spatial_w,
            stride_h=s_h,
            stride_w=s_w,
            pad_h=p_h,
            pad_w=p_w,
            dilation_h=d_h,
            dilation_w=d_w,
            average=average,
            count_include_pad=count_include_pad,
            ceil_mode=ceil_mode,
        )
        # The oracle owns the output shape; this cross-check pins the extents handed
        # to it, so a geometry that disagrees with the arithmetic is caught here
        # rather than inherited by the next node in the chain.
        got = tuple(self.value_of(node).shape)
        if got not in ((channel_in, h_out * w_out), (h_out * w_out,)):
            raise ValueError(f"ONNX {op_type} produced shape {got}, not the ({channel_in}, {h_out * w_out}) its geometry declares")
        # A following conv or pool needs this output's own split, which its flat form
        # cannot state. Recorded here, where the arithmetic that produced it is in view.
        self.spatial[node] = (h_out, w_out)
        return node

    # ── host-supplied randomness ──────────────────────────────────────────

    def emit_noise(self, node: Any, attrs: dict[str, Any]) -> int:
        """Map an in-network RNG op to a host-filled noise input port.

        The compiled kernel must stay a pure function of its ports (the design
        doctrine), so ``RandomNormalLike`` does not run a generator: it becomes
        an input the host fills with standard-normal draws each tick. The port is
        named ``noise_<k>`` and named distinctly from the action-space
        ``epsilon`` port, whose kind is Gumbel for discrete policies.

        Returns:
            The new ``input`` node's id.

        Raises:
            NotImplementedError: On a rank-3+ noise shape.
            ValueError: On a non-default ``mean``/``scale`` (the host owns the
                distribution; silently sampling N(0,1) for N(mu, sigma) would
                be wrong) or a non-constant ``RandomNormal`` shape.
        """
        if node.op_type == "RandomNormalLike":
            shape = tuple(self.value_of(self.tensor(node.input[0])).shape)
        else:
            for key, default in (("mean", 0.0), ("scale", 1.0)):
                if float(attrs.get(key, default)) != default:
                    raise ValueError(
                        f"ONNX RandomNormal {key}={attrs[key]} is not supported: the host supplies "
                        f"standard-normal noise, so the distribution must be N(0, 1) here"
                    )
            shape_input = self.tensor(node.input[0])
            if self.g.nodes[shape_input].op != "const":
                raise NotImplementedError(f"ONNX RandomNormal needs a constant shape (got {node.input[0]!r})")
            shape = tuple(int(v) for v in self.value_of(shape_input).ravel())
        if len(shape) > 2:
            raise NotImplementedError(f"ONNX {node.op_type} shape {shape} is rank-{len(shape)}; the VM is 1-D/2-D")
        name = f"noise_{len(self.noise_ports)}"
        self.noise_ports.append(name)
        self.inputs[name] = np.zeros(shape, dtype=np.float64)
        return self.emit("input", [], name=name)

    # ── shape / metadata glue ─────────────────────────────────────────────

    def emit_shape_glue(self, node: Any, attrs: dict[str, Any]) -> int:
        """Translate one ONNX shape/metadata op into a const or a reshape.

        The VM has no integer-tensor type and no rank above 2, so ONNX's shape
        algebra (``Shape`` → ``Gather`` → ``Unsqueeze`` → ``Concat`` → ``Reshape``,
        and the sequence-length-1 "take the last step" dance) cannot run at
        runtime. Every operand's value *is* known at import time, so:

        - ``Shape`` folds to a constant of the input's declared dims when the VM
          collapsed real axes to get there (see :meth:`_shape_dims`);
        - a fully-constant subtree folds to one ``const`` — the whole idiom
          collapses to the value the downstream ``Reshape`` consumes;
        - a shape-only op (``Squeeze``/``Unsqueeze``/``Cast``) becomes a
          ``reshape``: only size-1 axes move, so the flat order is unchanged;
        - a ``Transpose``/``Gather``/single-input ``Concat`` that only moves
          size-1 axes becomes a ``reshape`` for the same reason;
        - a ``Slice`` of constant data folds to one ``const`` (any axes/steps);
          a single-axis step-1 slice of runtime data becomes the VM's
          ``slice`` (axis 0) or ``gather`` (axis 1);
        - anything else is rejected loudly (until a real runtime op exists).

        Raises:
            NotImplementedError: On an op that would need runtime integer
                indexing (e.g. a genuine multi-element ``Gather`` selection).
        """
        from onnx import numpy_helper

        op_type = node.op_type
        inputs = [n for n in node.input if n]
        if op_type == "Slice":
            return self.emit_slice(node, attrs)
        ids = [self.tensor(n) for n in inputs]

        # Shape depends only on its input's shape, which is static — fold it
        # even when the op's own input is a data tensor. Opset 15's ``start``/
        # ``end`` window is honored rather than ignored: a model that asks for
        # ``Shape(obs, start=1, end=3)`` on a declared ``(1, 2, 6)`` means
        # ``[2, 6]``, and folding the whole vector there mis-resizes the very
        # ``Reshape`` the downstream const arithmetic feeds.
        if op_type == "Shape":
            dims = self._shape_dims(inputs[0])
            declared = self.declared_shapes.get(inputs[0])
            rank = len(declared) if declared else len(dims)
            windowed = _shape_window(dims, rank, attrs.get("start"), attrs.get("end"))
            return self.const(np.asarray(windowed, dtype=np.float64))

        # A fully-constant subtree is pure metadata: evaluate it here and bake
        # one const, so no runtime op is needed for integer arithmetic.
        if all(self.g.nodes[i].op == "const" for i in ids):
            value = np.asarray(_onnx_glue_eval(op_type, [self.values[i] for i in ids], attrs, numpy_helper), dtype=np.float64)
            if value.ndim > 2:
                value = value.reshape(_collapse_leading_singletons(value.shape))
            return self.const(value)

        if op_type in ("Squeeze", "Unsqueeze", "Cast"):
            out = _onnx_glue_eval(op_type, [self.value_of(i) for i in ids], attrs, numpy_helper)
            return self._reshape_to(ids[0], out.shape)

        if op_type == "Gather":
            return self._emit_gather(node, ids, attrs)

        if op_type == "Concat":
            if len(ids) == 1:
                return self._reshape_to(ids[0], self.value_of(ids[0]).shape)
            return self.emit_concat(ids, attrs)

        raise NotImplementedError(f"ONNX shape op {op_type!r} is not supported")

    def emit_concat(self, ids: list[int], attrs: dict[str, Any]) -> int:
        """Emit a runtime ``concat`` for a genuine multi-operand join.

        The VM is 1-D/2-D, so axis 0 (a flat/row-block append) and axis 1 (a
        row-wise column join) are the only representable joins. ONNX's negative
        axis is resolved against the assembled rank.

        Raises:
            NotImplementedError: On rank-3+ operands or an unrepresentable axis.
        """
        rank = max(self.value_of(i).ndim for i in ids)
        axis = int(attrs.get("axis", 0))
        if axis < 0:
            axis += rank
        if rank > 2:
            raise NotImplementedError(f"ONNX Concat over rank-{rank} operands is not supported (the VM is 1-D/2-D)")
        if rank == 1 and axis != 0:
            raise NotImplementedError(f"ONNX Concat axis={axis} on 1-D operands is not representable")
        if axis not in (0, 1):
            raise NotImplementedError(f"ONNX Concat axis={axis} on rank-{rank} operands is not representable")
        return self.emit("concat", ids, axis=axis)

    def _emit_gather(self, node: Any, ids: list[int], attrs: dict[str, Any]) -> int:
        """Handle ``Gather``, reducing it to a reshape or a runtime ``gather``.

        Selecting the single element of a length-1 axis — or the identity
        selection of a whole axis — leaves the flat order untouched, so it is a
        reshape (the drone policies' last-step idiom). Anything else is a real
        data selection and becomes a ``gather`` node, which needs a 1-D index
        vector: a scalar index drops the axis in ONNX, a shape the flat VM does
        not carry.

        Raises:
            NotImplementedError: On a rank-3+ operand or a scalar index.
        """
        axis = int(attrs.get("axis", 0))
        x = self.value_of(ids[0])
        idx = self.value_of(ids[1]).astype(np.int64)
        if axis < 0:
            axis += x.ndim
        if axis >= x.ndim:
            # A collapsed leading singleton axis (batch/seq): selecting along it
            # is a no-op in the VM's 1-D/2-D layout.
            return self._reshape_to(ids[0], x.shape)
        if x.shape[axis] != 1 and not np.array_equal(idx.ravel(), np.arange(x.shape[axis])):
            if x.ndim > 2:
                raise NotImplementedError(f"ONNX Gather on a rank-{x.ndim} operand is not supported (the VM is 1-D/2-D)")
            if idx.ndim != 1:
                raise NotImplementedError(
                    "ONNX Gather with a scalar index drops the axis, which the flat VM cannot represent; "
                    "use a 1-element index vector instead"
                )
            # A baked index is checkable here: reject an out-of-range one rather
            # than letting the kernel's clamp silently disagree with the model.
            if self.g.nodes[ids[1]].op == "const":
                lo, hi = -x.shape[axis], x.shape[axis]
                if np.any(idx.ravel() < lo) or np.any(idx.ravel() >= hi):
                    raise ValueError(f"ONNX Gather index {idx.ravel().tolist()} out of range for axis length {x.shape[axis]}")
            return self.emit("gather", [ids[0], ids[1]], axis=axis)
        out_shape = list(x.shape)
        out_shape[axis : axis + 1] = list(idx.shape)
        return self._reshape_to(ids[0], tuple(out_shape))

    def emit_slice(self, node: Any, attrs: dict[str, Any]) -> int:
        """Translate one ONNX ``Slice`` into a const fold, a ``slice``, or a ``gather``.

        The lowered VM has no general slicing kernel, so a Slice is resolved in
        two tiers, most-specific first:

        - a slice of **constant** data is pure import-time arithmetic and folds
          to one ``const`` — any axes, steps, and negative bounds (this is how a
          torch ``nn.GRU`` export's reordered gate weights import);
        - a slice of **runtime** data must be a single step-1 axis range on a
          rank <= 2 operand: axis 0 becomes the VM's ``slice`` (a contiguous
          flat/row offset) and axis 1 becomes a ``gather`` with a baked index.

        Anything else is rejected loudly: silently mis-slicing a weight would
        corrupt the policy with no error.

        Args:
            node: The ``onnx.NodeProto`` to translate.
            attrs: Pre-extracted node attributes (the opset-1 spelling).

        Returns:
            Node id of the sliced result.

        Raises:
            NotImplementedError: On a scalar operand, a runtime slice over more
                than one axis (or a stepped/rank-3 one), or a non-constant
                ``starts``/``ends``/``axes``/``steps`` operand.
            ValueError: On malformed or out-of-range slice parameters.
        """
        inputs = [n for n in node.input if n]
        if not inputs:
            raise NotImplementedError("ONNX Slice needs a data input")
        data_id = self.tensor(inputs[0])
        x = self.value_of(data_id)
        if x.ndim == 0:
            raise NotImplementedError("ONNX Slice on a scalar operand is not supported")
        starts, ends, axes, steps = self._slice_params(inputs, attrs, x.ndim)

        if self.g.nodes[data_id].op == "const":
            # Match the ONNX reference exactly: raw bounds into numpy indexing
            # (negative wrap, out-of-range clamp, negative-step reversal — the
            # reference is literally ``data[tuple(slices)]``).
            index: list[slice] = [slice(None)] * x.ndim
            for axis, s, e, st in zip(axes, starts, ends, steps):
                index[axis] = slice(s, e, st)
            folded = np.asarray(x[tuple(index)], dtype=np.float64)
            if folded.ndim > 2:
                folded = folded.reshape(_collapse_leading_singletons(folded.shape))
            return self.const(folded)

        # Runtime data: normalize the bounds, then keep only the axes that
        # actually move. Only a positive step-1 range is representable.
        moved = []
        for axis, s, e, st in zip(axes, starts, ends, steps):
            n_start, n_stop, n_step = slice(s, e, st).indices(x.shape[axis])
            if (n_start, n_stop, n_step) != (0, x.shape[axis], 1):
                moved.append((axis, n_start, n_stop, n_step))
        if not moved:
            # A full slice leaves the flat order untouched.
            return data_id
        if len(moved) > 1:
            raise NotImplementedError(
                f"ONNX Slice of a runtime rank-{x.ndim} tensor over axes {[a for a, *_ in moved]} "
                f"is not representable: the VM slices one axis at a time"
            )
        axis, n_start, n_stop, n_step = moved[0]
        if n_step != 1:
            raise NotImplementedError(f"ONNX Slice step={n_step} on runtime data is not supported (step 1 only)")
        if n_start >= n_stop:
            raise NotImplementedError("ONNX Slice produced an empty runtime tensor, which the VM cannot represent")
        if x.ndim > 2:
            raise NotImplementedError(
                f"ONNX Slice of a runtime rank-{x.ndim} tensor is not supported (the VM is 1-D/2-D)"
            )
        if axis == 0 or x.ndim == 1:
            return self.emit("slice", [data_id], start=n_start, stop=n_stop)
        idx = self.const(np.arange(n_start, n_stop, dtype=np.float64))
        return self.emit("gather", [data_id, idx], axis=1)

    def _slice_params(
        self, inputs: list[str], attrs: dict[str, Any], rank: int
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Resolve ONNX Slice's ``starts``/``ends``/``axes``/``steps`` to int lists.

        Accepts both spellings: the opset-1 attributes and the opset-10+ input
        tensors. Every bound must be import-time constant (the VM has no runtime
        shape algebra), and negative axes are resolved against ``rank``.

        Raises:
            NotImplementedError: On an unsupported attribute or a non-constant
                bound tensor.
            ValueError: On mismatched lengths, a repeated/out-of-range axis, or
                a zero step.
        """
        unknown = set(attrs) - _SLICE_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX Slice carries unsupported attribute(s): {sorted(unknown)}")
        if "starts" in attrs or "ends" in attrs:
            if "starts" not in attrs or "ends" not in attrs:
                raise ValueError("ONNX Slice attribute form needs both starts and ends")
            starts = [int(v) for v in attrs["starts"]]
            ends = [int(v) for v in attrs["ends"]]
            axes = [int(v) for v in attrs.get("axes", range(len(starts)))]
            steps = [int(v) for v in attrs.get("steps", [1] * len(starts))]
        else:
            if len(inputs) < 3:
                raise NotImplementedError("ONNX Slice needs starts and ends")
            starts = self._static_int_vector(inputs[1], "starts")
            ends = self._static_int_vector(inputs[2], "ends")
            axes = self._static_int_vector(inputs[3], "axes") if len(inputs) > 3 else list(range(len(starts)))
            steps = self._static_int_vector(inputs[4], "steps") if len(inputs) > 4 else [1] * len(starts)
        if not (len(starts) == len(ends) == len(axes) == len(steps)):
            raise ValueError(
                f"ONNX Slice has mismatched starts/ends/axes/steps lengths: "
                f"{len(starts)}/{len(ends)}/{len(axes)}/{len(steps)}"
            )
        if any(st == 0 for st in steps):
            raise ValueError("ONNX Slice step must be non-zero")
        axes = [a + rank if a < 0 else a for a in axes]
        if any(a < 0 or a >= rank for a in axes):
            raise ValueError(f"ONNX Slice axes {axes} out of range for a rank-{rank} operand")
        if len(set(axes)) != len(axes):
            raise ValueError(f"ONNX Slice repeats an axis: {axes}")
        return starts, ends, axes, steps

    def _static_int_vector(self, name: str, label: str) -> list[int]:
        """Read a Slice parameter tensor, requiring it to be import-time constant.

        Raises:
            NotImplementedError: If the tensor is not a baked constant.
        """
        node_id = self.tensor(name)
        if self.g.nodes[node_id].op != "const":
            raise NotImplementedError(
                f"ONNX Slice {label} tensor {name!r} is not a constant; the VM requires import-time slice bounds"
            )
        return [int(v) for v in np.asarray(self.value_of(node_id)).ravel()]

    def _reshape_to(self, src_id: int, shape: Any) -> int:
        """Alias a shape-only op as a ``reshape`` (skipped when it is a no-op).

        The VM stores a 1-D tensor as ``rows = n, cols = 1``, so rank-3 shapes
        collapse to their 2-D form. When the source already has that shape the
        node is returned unchanged — a pure-metadata op costs no graph node.
        """
        target = _collapse_leading_singletons(shape)
        if _collapse_leading_singletons(self.value_of(src_id).shape) == target:
            return src_id
        return self.emit("reshape", [src_id], target_shape=target)

    # ── recurrent cells ───────────────────────────────────────────────────

    def emit_recurrent(self, node: Any, attrs: dict[str, Any]) -> dict[str, int]:
        """Lower one ONNX ``LSTM``/``GRU``/``RNN`` to a single fused VM cell.

        The cell's initial state is bound to fresh graph ports rather than
        following the ONNX graph's ``initial_h``/``initial_c`` producers, so
        the deployed recurrence is live (the host feeds the state back) and a
        policy exported with a baked zero state does not silently become
        memoryless. Its new state is published as a graph state output — for
        LSTM the kernel emits ``[h ‖ c]`` in one tensor, which is exactly the
        ML-Agents ``recurrent_in``/``recurrent_out`` layout.

        Only single-layer, single-direction, single-step, batch-1 cells are
        supported; everything else (unrolled sequences, bidirectional, gate
        clipping, custom activations, peepholes) is rejected loudly rather than
        silently mis-computed.

        Returns:
            ONNX output tensor name → shinro node id, for the outputs the
            action actually consumes.
        """
        op = {"LSTM": "lstm", "GRU": "gru", "RNN": "rnn"}[node.op_type]
        self._validate_recurrent_attrs(node.op_type, attrs)
        raw = list(node.input)
        if len(raw) > 4 and raw[4]:
            raise NotImplementedError(f"ONNX {node.op_type} sequence_lens is not supported (single-step policies only)")
        if op == "lstm" and len(raw) > 7 and raw[7]:
            raise NotImplementedError("ONNX LSTM peepholes (P) are not supported")

        H = int(attrs["hidden_size"])
        ng = _RECURRENT_GATES[node.op_type]
        w = self._cell_weight(raw[1], f"ONNX {node.op_type} W", target_ndim=2)
        if w.shape[0] != ng * H:
            raise ValueError(f"ONNX {node.op_type} W must be ({ng * H}, I) for hidden_size={H}, got {w.shape}")
        input_size = int(w.shape[1])
        r = self._cell_weight(raw[2], f"ONNX {node.op_type} R", target_ndim=2)
        if r.shape != (ng * H, H):
            raise ValueError(f"ONNX {node.op_type} R must be ({ng * H}, {H}), got {r.shape}")
        if raw[3]:
            b = self._cell_weight(raw[3], f"ONNX {node.op_type} B", target_ndim=1)
            if b.shape != (2 * ng * H,):
                raise ValueError(f"ONNX {node.op_type} B must be ({2 * ng * H},), got {b.shape}")
        else:
            b = np.zeros(2 * ng * H, dtype=np.float64)

        x_id = self._cell_activation(raw[0], input_size, node.op_type)

        k = self.cell_count
        self.cell_count += 1
        h_port = f"state_h_{k}"
        h_id = self._state_input(h_port, (H,))
        self.state_port_names.append(h_port)
        operands = [x_id, self.const(w), self.const(r), self.const(b), h_id]
        if op == "lstm":
            c_port = f"state_c_{k}"
            operands.append(self._state_input(c_port, (H,)))
            self.state_port_names.append(c_port)
            out_id = self.emit("lstm", operands)
            bound = self._bind_cell_outputs(node, out_id, H, split=True)
        else:
            kwargs: dict[str, Any] = {}
            if op == "gru":
                kwargs["linear_before_reset"] = bool(int(attrs.get("linear_before_reset", 0)))
            out_id = self.emit(op, operands, **kwargs)
            bound = self._bind_cell_outputs(node, out_id, H, split=False)

        state_name = f"state_hc_{k}" if op == "lstm" else f"state_h_{k}"
        self.emit("output", [out_id], name=state_name)
        self.state_output_names.append(state_name)
        return bound

    def _validate_recurrent_attrs(self, op_type: str, attrs: dict[str, Any]) -> None:
        """Reject recurrent attributes the fused kernels do not implement.

        Raises:
            ValueError: If ``hidden_size`` is missing.
            NotImplementedError: On any unsupported attribute or value
                (direction, layout, gate clip, custom activations, ...).
        """
        unknown = set(attrs) - _RECURRENT_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX {op_type} carries unsupported attribute(s): {sorted(unknown)}")
        if "hidden_size" not in attrs:
            raise ValueError(f"ONNX {op_type} is missing the required hidden_size attribute")
        direction = attrs.get("direction", "forward")
        direction = direction.decode() if isinstance(direction, bytes) else direction
        if direction != "forward":
            raise NotImplementedError(f"ONNX {op_type} direction={direction!r} is not supported (forward only)")
        if int(attrs.get("layout", 0)):
            raise NotImplementedError(f"ONNX {op_type} layout=1 (batch-major) is not supported")
        if int(attrs.get("input_forget", 0)):
            raise NotImplementedError("ONNX LSTM input_forget=1 is not supported")
        if "clip" in attrs:
            raise NotImplementedError(f"ONNX {op_type} clip is not supported (the fused kernel has no gate clip)")
        acts = attrs.get("activations")
        if acts is not None:
            names = tuple(a.decode() if isinstance(a, bytes) else a for a in acts)
            if names != _RECURRENT_DEFAULT_ACTS[op_type]:
                raise NotImplementedError(f"ONNX {op_type} activations={names} are not supported (ONNX defaults only)")
        # activation_alpha / activation_beta are deliberately ignored: they only
        # parameterize *non-default* activations, which are rejected above, so a
        # harmless default-valued pair must not fail the import.

    def _cell_weight(self, name: str, label: str, *, target_ndim: int) -> np.ndarray:
        """Fetch a recurrent weight, dropping ONNX's leading ``num_directions`` axis.

        ONNX stores W/R as ``[num_dir, ngates*H, I]`` and B as
        ``[num_dir, 2*ngates*H]``; only a single forward layer is supported, so
        the leading axis must be 1 when present.

        The weight may be a baked initializer or a **constant the importer has
        already produced** — a torch ``nn.GRU`` export slices and re-concatenates
        its gate blocks (a Slice/Concat subtree the shape-glue fold turns into a
        ``const``), so the recurrent op's W/R are not always initializer names.

        Raises:
            ValueError: If the tensor is neither an initializer nor a
                constant, or its rank/shape is wrong.
        """
        produced = self.tensors.get(name)
        if produced is not None:
            value = self.value_of(produced)
            if self.g.nodes[produced].op != "const":
                raise ValueError(f"{label} must be a constant (got runtime tensor {name!r})")
        else:
            value = self.initializers.get(name)
            if value is None:
                raise ValueError(f"{label} must be an initializer or a produced constant (got tensor {name!r})")
        if value.ndim == target_ndim + 1:
            if value.shape[0] != 1:
                raise NotImplementedError(f"{label}: num_layers/num_directions must be 1 (got shape {value.shape})")
            value = value[0]
        if value.ndim != target_ndim:
            raise ValueError(f"{label}: expected rank {target_ndim} after dropping num_directions, got shape {value.shape}")
        return np.asarray(value, dtype=np.float64)

    def _cell_activation(self, name: str, input_size: int, op_type: str) -> int:
        """Resolve a cell's X operand and collapse ``(seq, batch, I)`` to 1-D.

        Raises:
            NotImplementedError: On a batched or multi-step input.
            ValueError: If the input's width disagrees with ``W``.
        """
        node_id = self.tensor(name)
        shape = self.value_of(node_id).shape
        if len(shape) == 3:
            if shape[0] != 1 or shape[1] != 1:
                raise NotImplementedError(
                    f"ONNX {op_type} only supports seq=batch=1 (got X shape {shape}); "
                    f"unrolled sequences and batched policies are not supported"
                )
            node_id = self.emit("reshape", [node_id], target_shape=(shape[2],))
        elif len(shape) == 2:
            if shape[0] != 1:
                raise NotImplementedError(f"ONNX {op_type} only supports batch=1 (got X shape {shape})")
            node_id = self.emit("reshape", [node_id], target_shape=(shape[1],))
        elif len(shape) != 1:
            raise NotImplementedError(f"ONNX {op_type} X must be rank 1-3, got shape {shape}")
        if int(np.prod(self.value_of(node_id).shape)) != input_size:
            raise ValueError(
                f"ONNX {op_type} X width {self.value_of(node_id).shape} does not match W's input width {input_size}"
            )
        return node_id

    def _state_input(self, name: str, shape: tuple[int, ...]) -> int:
        """Declare a recurrent-state input port and return its node id.

        The initial state is always a port, never a baked constant: a constant
        would silently disable the recurrence in the deployed graph. The host
        seeds zeros (or any chosen state) at tick 0 and feeds the previous
        tick's state output thereafter.
        """
        self.inputs[name] = np.zeros(shape, dtype=np.float64)
        return self.emit("input", [], name=name)

    def _bind_cell_outputs(self, node: Any, out_id: int, H: int, *, split: bool) -> dict[str, int]:
        """Bind the ONNX cell's output tensors to the fused node's slot.

        For LSTM the kernel emits ``[h ‖ c]``; each half is sliced only when the
        action actually consumes it, so an unused ``Y_c`` costs no node.

        The sequence output ``Y`` is bound to the same value as ``Y_h``: with
        seq == 1 the sequence *is* the single step, so the two are identical
        (this is what lets the drone policies' "take the last step" idiom —
        Squeeze/Transpose/Gather over ``Y`` — collapse to a no-op). Any consumer
        that reordered ``Y`` for real would be rejected by the shape-glue layer,
        because none of those ops are order-preserving in that case.
        """
        raw = list(node.output)
        y = raw[0] if raw else None
        y_h = raw[1] if len(raw) > 1 else None
        y_c = raw[2] if len(raw) > 2 else None
        bound: dict[str, int] = {}
        if y and y in self.consumed:
            bound[y] = self.emit("slice", [out_id], start=0, stop=H) if split else out_id
        if y_h and y_h in self.consumed:
            bound[y_h] = self.emit("slice", [out_id], start=0, stop=H) if split else out_id
        if split and y_c and y_c in self.consumed:
            bound[y_c] = self.emit("slice", [out_id], start=H, stop=2 * H)
        return bound

    def emit_softmax(self, x_id: int, attrs: dict[str, Any]) -> int:
        """Emit a last-axis softmax for ONNX ``Softmax``.

        The VM op is softmax over the last axis (numpy ``axis=-1``), so the only
        accepted axis is the rank-1 one: ``axis=-1`` or ``axis=rank-1``. ONNX
        opset < 13 defaults ``axis`` to 1 (which for the rank-1/2 tensors the
        importer supports is also the last axis); opset >= 13 defaults to -1.
        Any other axis (e.g. per-column softmax on a 2-D input) is rejected
        loudly rather than silently reinterpreted.

        Raises:
            NotImplementedError: On unknown attributes, a rank-0 input, or an
                axis that is not the last axis.
        """
        unknown = set(attrs) - {"axis"}
        if unknown:
            raise NotImplementedError(f"ONNX Softmax carries unsupported attribute(s): {sorted(unknown)}")
        rank = self.value_of(x_id).ndim
        axis = int(attrs.get("axis", -1))
        # The accepted axis is the last one. For a rank-1 vector the softmax axis
        # is the only axis, so opset<13's coerced default (axis=1), opset>=13's
        # -1, and 0 all name it. For rank-2 the last axis is 1/-1; a per-column
        # softmax (axis=0) is rejected rather than silently reinterpreted.
        ok = axis in (-1, 0, 1) if rank <= 1 else axis in (-1, rank - 1)
        if not ok:
            raise NotImplementedError(
                f"ONNX Softmax axis={axis} on a rank-{rank} input is not the last axis; "
                "only last-axis softmax is supported"
            )
        return self.emit("softmax", [x_id])

    def emit_argmax(self, x_id: int, attrs: dict[str, Any]) -> int:
        """Translate ONNX ``ArgMax`` onto the VM's whole-tensor ``argmax``.

        The VM reduction collapses the whole flattened operand, so the ONNX
        reduction axis must be the only non-singleton dimension — a 1-D logits
        vector, or the batch-1 ``(1, n)`` logits of an ML-Agents policy. The
        result is a scalar index, reshaped to the ONNX output shape so
        ``keepdims`` is honored. ``select_last_index=1`` (ties resolve to the
        highest index) is rejected because the kernel resolves ties to the
        first index, like numpy.

        Raises:
            NotImplementedError: On a scalar operand, a non-collapsible axis, or
                ``select_last_index=1``.
            ValueError: On an out-of-range axis.
        """
        unknown = set(attrs) - _ARGMAX_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX ArgMax carries unsupported attribute(s): {sorted(unknown)}")
        if int(attrs.get("select_last_index", 0)):
            raise NotImplementedError(
                "ONNX ArgMax select_last_index=1 is not supported (the VM resolves ties to the first index)"
            )
        x = self.value_of(x_id)
        if x.ndim == 0:
            raise NotImplementedError("ONNX ArgMax on a scalar operand is not supported")
        axis = int(attrs.get("axis", 0))
        if axis < 0:
            axis += x.ndim
        if not 0 <= axis < x.ndim:
            raise ValueError(f"ONNX ArgMax axis={attrs.get('axis', 0)} out of range for a rank-{x.ndim} operand")
        if any(d != 1 for a, d in enumerate(x.shape) if a != axis):
            raise NotImplementedError(
                f"ONNX ArgMax over axis {axis} of shape {x.shape} is not representable: the VM argmax "
                f"collapses the whole tensor, so every other axis must be 1"
            )
        out_shape = list(x.shape)
        if int(attrs.get("keepdims", 1)):
            out_shape[axis] = 1
        else:
            del out_shape[axis]
        result = self.emit("argmax", [x_id])
        if not out_shape:
            return result
        return self._reshape_to(result, tuple(out_shape))

    def emit_mod(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Translate ONNX ``Mod`` (elementwise modulo).

        The ``fmod`` attribute selects the flavour: ``0`` (default) is Python's
        ``%`` (sign of the divisor) and ``1`` is C ``fmod`` (sign of the
        dividend). A constant-only ``Mod`` — the Decision-Transformer attention
        indexing idiom ``2 % 3`` — folds to a ``const`` at import; otherwise it
        becomes the VM's ``mod`` op with the bit baked into its ``aux``.

        Note ONNX constrains ``fmod=0`` to integer types, and onnxruntime
        rejects a float ``fmod=0``; this f64 machine extends Python's ``%`` to
        floats. The ONNX Python reference instead uses ``np.fmod`` for floats
        (+ ``nan_to_num``) — deliberately not replicated, since onnxruntime is
        the deployment target and the corpus' only ``Mod`` is integer-valued.

        Raises:
            NotImplementedError: On an unknown attribute or wrong arity.
        """
        unknown = set(attrs) - _MOD_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX Mod carries unsupported attribute(s): {sorted(unknown)}")
        if len(inputs) != 2:
            raise NotImplementedError(f"ONNX Mod must have two inputs (got {len(inputs)})")
        a = self.tensor(inputs[0])
        b = self.tensor(inputs[1])
        fmod = bool(int(attrs.get("fmod", 0)))
        if self.g.nodes[a].op == "const" and self.g.nodes[b].op == "const":
            va, vb = self.value_of(a), self.value_of(b)
            return self.const(np.fmod(va, vb) if fmod else np.mod(va, vb))
        return self.emit("mod", [a, b], fmod=fmod)

    def emit_attention(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit the fused encoder ``attn`` op for ONNX ``Attention``.

        The standard op's operands *are* the projected Q/K/V, so the mapping is
        one node onto one: ``heads`` is the declared ``q_num_heads``,
        ``seq_len`` the query token count, and ``scale`` the op's own value —
        absent means ``1/sqrt(head_size)``, which is exactly the kernel's
        ``scale = -1`` sentinel, so the two agree without a special case.

        Only the encoder (bidirectional) self-attention form the kernel can
        express is accepted. The rest is refused by name rather than
        approximated, because each one changes the arithmetic and not the shape:
        ``is_causal=1``, an ``attn_mask`` operand (the op has no mask port),
        ``past_key``/``past_value``/``nonpad_kv_seqlen`` (no cache — state is the
        host's job), the sliding windows, ``softcap``, and GQA/MQA
        (``kv_num_heads != q_num_heads``).

        Raises:
            NotImplementedError: On any form above, or an unknown attribute.
            ValueError: On a ``q_num_heads`` the spec requires but the graph
                omits, a negative ``scale``, or a Q whose token axis is not
                identifiable.
        """
        unknown = set(attrs) - _ATTN_ATTRS
        if unknown:
            raise NotImplementedError(f"ONNX Attention carries unsupported attribute(s): {sorted(unknown)}")
        if len(inputs) != 3:
            raise NotImplementedError(
                f"ONNX Attention with {len(inputs)} input(s) is not supported: only encoder self-attention "
                "(q, k, v) maps onto the fused op — attn_mask, past_key/past_value and nonpad_kv_seqlen "
                "have no representation"
            )
        if int(attrs.get("is_causal", 0)) != 0:
            raise NotImplementedError(
                "ONNX Attention is_causal=1 is not supported: the fused op has no mask operand, and a causal "
                "mask is decoder attention (host state), not arithmetic on ports"
            )
        for name, label in (
            ("softcap", "softcap"),
            ("left_window_size", "sliding-window attention (left_window_size)"),
            ("right_window_size", "sliding-window attention (right_window_size)"),
        ):
            if float(attrs.get(name, 0.0)) != 0.0:
                raise NotImplementedError(f"ONNX Attention {label} is not supported by the fused op")
        if "q_num_heads" in attrs:
            heads = int(attrs["q_num_heads"])
        else:
            # The attribute only exists for the 3-D operand form: the spec says it
            # "must be used with 3D inputs", and a 4-D head-major operand
            # (batch, heads, seq, head_size) names the count on axis 1. torch's
            # exporter relies on exactly that, so requiring the attribute refused
            # a valid model.
            declared = self.declared_shapes.get(inputs[0]) or ()
            if len(declared) != 4 or not all(isinstance(d, int) and d > 0 for d in declared):
                raise ValueError(
                    "ONNX Attention declares no q_num_heads and its Q is not a 4-D head-major "
                    f"(batch, heads, seq, head_size) tensor (declared {declared}); the fused op takes the "
                    "head count as a declaration, never an inference from a flat operand"
                )
            heads = int(declared[1])
        kv_heads = int(attrs.get("kv_num_heads", heads))
        if kv_heads != heads:
            raise NotImplementedError(
                f"ONNX Attention with kv_num_heads={kv_heads} and q_num_heads={heads} is GQA/MQA; the fused "
                "op uses one head count for q, k and v"
            )
        if "scale" in attrs:
            scale = float(attrs["scale"])
            if scale < 0.0:
                raise ValueError(
                    f"ONNX Attention scale={scale} is negative; the fused op reserves a negative scale for "
                    "its torch-default sentinel (1/sqrt(head_dim))"
                )
        else:
            # An absent ONNX scale means 1/sqrt(head_size), which is exactly the
            # kernel's negative sentinel — the two agree with no special case.
            scale = -1.0
        q_id, k_id, v_id = (self.tensor(name) for name in inputs)
        seq_len = self._attn_seq_len(inputs[0], q_id)
        node_id = self.emit("attn", [q_id, k_id, v_id], heads=heads, seq_len=seq_len, scale=scale)
        # ONNX declares Attention's output head-major (batch, heads, seq, dim);
        # the fused op stores token-major (seq_len, heads*dim). Remember it so
        # the transposition the graph does between those two layouts reads as
        # the no-op it is on our representation, not as a real-axis perm.
        self._attn_token_major.add(node_id)
        return node_id

    def _initializer_ints(self, name: str | None) -> list[int] | None:
        """Read a constant integer vector, or None when the tensor is not baked."""
        arr = self.initializers.get(name) if name else None
        return None if arr is None else [int(v) for v in np.asarray(arr).ravel()]

    def _plan_attn_operand_aliases(self, nodes: list[Any], needed: set[int]) -> None:
        """Drop the head-major operand chain in front of an ONNX ``Attention``.

        opset 23 takes Q/K/V head-major — ``(batch, heads, seq, head_size)`` — so
        the exporter splits the heads with ``Reshape -> Transpose[1,0,2] ->
        Reshape`` right before the op. The fused ``attn`` takes its operands
        token-major and does that split itself, so the chain restates a layout
        rather than moving values: it is aliased away and the op reads the
        token-major tensor the chain started from.

        An operand that does not match is left alone, so a partially recognised
        block refuses loudly at the op instead of mixing two layouts.
        """
        for idx in sorted(needed):
            if nodes[idx].op_type != "Attention" or idx in self._skip:
                continue
            for operand in [n for n in nodes[idx].input[:3] if n]:
                match = self._head_major_source(nodes, operand, idx)
                if match is None:
                    continue
                source, chain = match
                self._skip.update(chain)
                self._pending_alias.setdefault(min(chain), []).append((operand, source))

    def _head_major_source(
        self, nodes: list[Any], name: str, attn_idx: int
    ) -> tuple[str, set[int]] | None:
        """Resolve ``name`` through a head-major restatement to its token-major source.

        Returns:
            ``(source tensor name, indices to skip)``, or None when ``name`` is
            not exactly ``Reshape <- Transpose[1,0,2] <- Reshape`` over a
            ``(seq, heads*head_size)`` tensor.
        """
        outer_idx = self.producers.get(name)
        if outer_idx is None or nodes[outer_idx].op_type != "Reshape" or len(nodes[outer_idx].input) < 2:
            return None
        outer = self._initializer_ints(nodes[outer_idx].input[1])
        inner_name = nodes[outer_idx].input[0]
        transpose_idx = self.producers.get(inner_name)
        if transpose_idx is None or nodes[transpose_idx].op_type != "Transpose":
            return None
        if _onnx_attrs(nodes[transpose_idx]).get("perm") != [1, 0, 2]:
            return None
        inner_idx = self.producers.get(nodes[transpose_idx].input[0])
        if inner_idx is None or nodes[inner_idx].op_type != "Reshape" or len(nodes[inner_idx].input) < 2:
            return None
        inner = self._initializer_ints(nodes[inner_idx].input[1])
        source = nodes[inner_idx].input[0]
        if outer is None or inner is None or len(inner) != 3 or len(outer) not in (3, 4):
            return None
        if list(outer) if len(outer) == 3 else list(outer[1:]) not in ([],):
            pass
        head_major = list(outer) if len(outer) == 3 else list(outer[1:])
        seq, heads, dim = (int(v) for v in inner)
        if head_major != [heads, seq, dim] or min(seq, heads, dim) < 1:
            return None
        # The chain must be the only reader at every step, or skipping it would
        # leave another node reading a tensor nobody produces.
        # The same tensor may legitimately feed Q, K and V of one Attention op,
        # so this is a set of readers, not a single read.
        if set(self.consumers.get(name, [])) != {attn_idx}:
            return None
        if self.consumers.get(inner_name) != [outer_idx]:
            return None
        if self.consumers.get(nodes[transpose_idx].input[0]) != [transpose_idx]:
            return None
        declared = self.declared_shapes.get(source)
        if not declared or any(d is None or d < 1 for d in declared):
            return None
        real = [int(d) for d in declared if d != 1]
        if real != [seq, heads * dim]:
            return None
        return source, {outer_idx, transpose_idx, inner_idx}

    def _plan_packed_qkv(self, nodes: list[Any], needed: set[int]) -> None:
        """Find every packed-QKV split and schedule its replacement.

        The chain has to be replaced before it is *emitted* — the Transpose in
        the middle refuses on its own — so this runs as a pre-pass over the
        reachable nodes and leaves a plan keyed by the first index of the chain.
        Emission happens there, where the projection's input is already bound.
        """
        for idx in sorted(needed):
            if idx in self._skip or nodes[idx].op_type != "Gather":
                continue
            plan = self._qkv_split_plan(nodes, idx)
            if plan is None:
                continue
            skip, x_name, parts = plan
            self._skip.update(skip)
            self._pending_qkv[min(skip)] = (x_name, parts)

    def _emit_qkv_parts(self, x_name: str, parts: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
        """Emit one sliced projection per packed-QKV part and bind its output."""
        x_id = self.tensor(x_name)
        for out_name, w_part, b_part in parts:
            product = self.emit("matmul", [x_id, self.const(w_part)])
            self.bind(out_name, self.emit("add", [product, self.const(b_part)]))

    def _qkv_split_plan(
        self, nodes: list[Any], idx: int
    ) -> tuple[set[int], str, list[tuple[str, np.ndarray, np.ndarray]]] | None:
        """Rewrite torch's packed-QKV split into one sliced projection per part.

        ``nn.MultiheadAttention`` keeps Q, K and V in a single ``in_proj_weight``,
        so the exporter yields one ``(seq, 3*dim)`` product whose rows interleave
        ``q|k|v`` and splits it with
        ``Reshape -> Unsqueeze -> Transpose[split,...] -> Squeeze -> Gather(axis=0)``.
        That transpose really does move data, so no layout rule can make it a
        no-op — but the split itself is three column blocks of the same product,
        which a matmul against a column-sliced weight (plus the matching bias
        slice) reproduces exactly: no new op, and the three contractions the
        model would have done anyway.

        The whole chain is replaced at once. A partial rewrite would leave a
        ``Gather`` reading a value nobody produces, so every consumer of the
        shared ``Squeeze`` output has to be a constant-index ``Gather(axis=0)``
        or nothing happens.

        Returns:
            ``(indices to skip, projection input name, [(output, weight slice,
            bias slice), ...])``, or None when the shapes are not this idiom —
            leaving the ordinary ``Gather`` path (and its refusals) untouched.
        """
        node = nodes[idx]
        attrs = _onnx_attrs(node)

        def const_ints(name: str | None) -> list[int] | None:
            arr = self.initializers.get(name) if name else None
            return None if arr is None else [int(v) for v in np.asarray(arr).ravel()]

        if int(attrs.get("axis", 0)) != 0:
            return None
        packed = node.input[0]
        picks: dict[int, str] = {}
        siblings: list[int] = []
        for i in self.consumers.get(packed, []):
            sib = nodes[i]
            sib_index = const_ints(sib.input[1]) if sib.op_type == "Gather" and len(sib.input) > 1 else None
            if sib_index is None or len(sib_index) != 1 or int(_onnx_attrs(nodes[i]).get("axis", 0)) != 0:
                return None
            if sib_index[0] in picks or len(sib.output) != 1:
                return None
            picks[sib_index[0]] = sib.output[0]
            siblings.append(i)
        n_split = len(picks)
        if n_split < 2 or idx not in siblings:
            return None

        # Walk back the shape-only chain to the projection: Squeeze <- Transpose
        # <- Unsqueeze <- Reshape <- Add <- MatMul.
        chain: list[int] = []
        cursor = packed
        for op_type in ("Squeeze", "Transpose", "Unsqueeze", "Reshape"):
            producer = self.producers.get(cursor)
            if producer is None or nodes[producer].op_type != op_type:
                return None
            chain.append(producer)
            if op_type == "Transpose":
                perm = _onnx_attrs(nodes[producer]).get("perm")
                if not perm:
                    return None
                # The split axis has to come to the front, be the one whose
                # extent equals the number of parts, and leave the axes that
                # carry data in their relative order; the size-1 axes may sit
                # anywhere, since moving one moves nothing. torch's own perm is
                # [3,1,2,0,4] on (1,seq,1,3,dim) — not the tidy "front plus
                # identity" form, but the same split. Note it is written in the
                # UNSQUEEZED rank, so its index does not carry over to the
                # rank-4 reshape target; the extent does.
                declared = self.declared_shapes.get(nodes[producer].input[0])
                if declared and len(declared) == len(perm) and all(d is not None and d > 0 for d in declared):
                    if declared[int(perm[0])] != n_split:
                        return None
                    moving = [p for p in perm[1:] if declared[p] > 1]
                    if moving != sorted(moving):
                        return None
                elif perm[1:] != [a for a in range(len(perm)) if a != perm[0]]:
                    return None
            cursor = nodes[producer].input[0]
        reshape_idx = chain[-1]
        target = const_ints(nodes[reshape_idx].input[1]) if len(nodes[reshape_idx].input) > 1 else None
        if target is None or len(target) != 4 or n_split not in target:
            return None
        add_idx = self.producers.get(cursor)
        if add_idx is None or nodes[add_idx].op_type != "Add":
            return None
        add_inputs = nodes[add_idx].input
        bias_name = next((n for n in add_inputs if n in self.initializers), None)
        proj_name = next((n for n in add_inputs if n not in self.initializers), None)
        mm_idx = self.producers.get(proj_name) if proj_name else None
        if bias_name is None or mm_idx is None or nodes[mm_idx].op_type != "MatMul":
            return None
        if len(nodes[mm_idx].input) != 2:
            return None
        x_name, w_name = nodes[mm_idx].input
        weight = self.initializers.get(w_name)
        bias = self.initializers.get(bias_name)
        if weight is None or weight.ndim != 2 or bias is None:
            return None
        total = weight.shape[1]
        if total % n_split or total // n_split != target[-1] or bias.size != total:
            return None
        dim = total // n_split
        chain += [add_idx, mm_idx]

        parts = []
        for part, out_name in picks.items():
            lo = part * dim
            parts.append(
                (
                    out_name,
                    weight[:, lo : lo + dim],
                    np.asarray(bias).reshape(-1)[lo : lo + dim].reshape(1, dim),
                )
            )
        # The projection and its bias are dead once nothing else reads them; the
        # matmul only goes when the add it feeds goes too.
        skip = set(chain) | set(siblings)
        if self.consumers.get(nodes[add_idx].output[0]) == [reshape_idx]:
            skip.add(add_idx)
            if self.consumers.get(nodes[mm_idx].output[0]) == [add_idx]:
                skip.add(mm_idx)
        return skip, x_name, parts

    def _attn_seq_len(self, q_name: str, q_id: int) -> int:
        """Resolve the query token count that ``attn`` declares and pins.

        A 2-D ``(seq_len, heads*head_dim)`` operand names it in its rows. A flat
        operand has no token axis to read, so it comes from the declaration. A
        rank-3/4 operand cannot reach here — the op that produced it is already
        refused by :meth:`emit`, since the VM is 1-D/2-D.

        Raises:
            ValueError: If the token count cannot be pinned to the operand.
        """
        shape = tuple(self.value_of(q_id).shape)
        if len(shape) == 2:
            return shape[0]
        if len(shape) == 1:
            declared = self.declared_shapes.get(q_name) or ()
            # 3-D (batch, seq, hidden) and 4-D (batch, heads, seq, head_size)
            # both carry the token axis at -2.
            seq = declared[-2] if len(declared) >= 2 else None
            if seq is None:
                raise ValueError(
                    f"ONNX Attention on a flat Q of {shape[0]} values cannot name its token count: declare "
                    "the q_sequence_length axis, or pass Q as (seq_len, heads*head_dim)"
                )
            return int(seq)
        raise ValueError(
            f"ONNX Attention on a rank-{len(shape)} Q {shape} is not supported (the VM is 1-D/2-D): the "
            "producer of Q has to drop the batch axis — export at batch_size=1 so that axis is squeezed, "
            "or expect the rank refusal at whichever op produced it"
        )

    def emit_batchnorm(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit ONNX ``BatchNormalization`` as a per-channel affine.

        Inference-mode BN is ``(x - mean) / sqrt(var + eps) * scale + bias``,
        which is exactly ``a * x + b`` with ``a = scale / sqrt(var + eps)`` and
        ``b = bias - a * mean`` per channel — so it needs neither a kernel nor
        fusion into the preceding conv. The VM's ``mul``/``add`` already
        broadcast the three shapes a channel axis takes here (``bcast_flat`` in
        ``lower.zig``): a ``(C, 1)`` column over a channel-major ``(C, L)``
        activation, a ``(1, C)`` row over the batch-1 ``(1, C)`` form, and a
        matching vector over a ``(C,)`` port.

        Folding the coefficients into a preceding conv's weights would save one
        node and one pass, but it only applies when the producer is a conv whose
        weight is an initializer; this form applies wherever the channel axis is
        identifiable, and it keeps the graph readable in the manifest.

        Raises:
            NotImplementedError: On unknown attributes, ``training_mode != 0``
                (batch statistics and running-statistic outputs have no compiled
                representation), the pre-opset-9 ``spatial=0`` form, or a
                parameter that is not a baked constant.
            ValueError: On an input arity other than 5, per-channel parameter
                lengths that disagree, a variance that makes
                ``sqrt(var + eps)`` undefined, or an activation with no
                identifiable channel axis.
        """
        unknown = set(attrs) - _BN_ATTRS
        if unknown:
            raise NotImplementedError(
                f"ONNX BatchNormalization carries unsupported attribute(s): {sorted(unknown)}"
            )
        if int(attrs.get("training_mode", 0)) != 0:
            raise NotImplementedError(
                f"ONNX BatchNormalization training_mode={attrs['training_mode']} is not supported: training "
                "mode normalizes by the batch statistics and emits running-mean/running-var outputs, and the "
                "compiled graph is a pure function of its ports with no state to update. Export in eval mode."
            )
        if int(attrs.get("spatial", 1)) != 1:
            raise NotImplementedError(
                "ONNX BatchNormalization spatial=0 (the pre-opset-9 per-activation statistics form) is not supported"
            )
        if len(inputs) != 5:
            raise ValueError(
                f"ONNX BatchNormalization must have 5 inputs (X, scale, B, mean, var); got {len(inputs)}"
            )
        x_name = inputs[0]
        x_id = self.tensor(x_name)
        eps = float(attrs.get("epsilon", 1e-5))
        scale = self._bn_param(inputs[1], "scale")
        bias = self._bn_param(inputs[2], "B")
        mean = self._bn_param(inputs[3], "mean")
        var = self._bn_param(inputs[4], "var")
        lengths = {"scale": scale.size, "B": bias.size, "mean": mean.size, "var": var.size}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"ONNX BatchNormalization parameters must all have one entry per channel; got {lengths}"
            )
        channels = scale.size
        denom = var + eps
        if not np.all(np.isfinite(denom)) or np.any(denom <= 0.0):
            raise ValueError(
                "ONNX BatchNormalization var + epsilon must be positive and finite; "
                f"the baking constant gives min {float(np.min(denom)):.3e}"
            )
        a = scale / np.sqrt(denom)
        b = bias - a * mean
        cshape = self._channel_axis(x_id, x_name, channels)
        scaled = self.emit("mul", [x_id, self.const(a.reshape(cshape))])
        return self.emit("add", [scaled, self.const(b.reshape(cshape))])

    def _bn_param(self, name: str, label: str) -> np.ndarray:
        """Read one ``BatchNormalization`` parameter, requiring a baked constant.

        Raises:
            NotImplementedError: If the tensor is not import-time constant — the
                per-channel coefficients are folded at import time, so a
                computed parameter has no place to go.
        """
        node_id = self.tensor(name)
        if self.g.nodes[node_id].op != "const":
            raise NotImplementedError(
                f"ONNX BatchNormalization {label} tensor {name!r} is not a constant; its parameters are "
                "folded into per-channel coefficients at import time"
            )
        return np.asarray(self.value_of(node_id), dtype=np.float64).ravel()

    def _channel_axis(self, x_id: int, x_name: str, channels: int) -> tuple[int, ...]:
        """Resolve the constant shape that broadcasts a per-channel vector.

        ONNX places the channel axis at position 1, but the VM's bound view of an
        image is channel-major ``(C, H*W)`` — the split conv and pool declare —
        so the declaration and the recorded spatial extent decide between the
        column form and the row form. A ``(C,)`` port takes the vector as-is;
        reshaping it to ``(C, 1)`` there would broadcast to ``(C, C)``.

        Raises:
            ValueError: If the activation has no axis of length ``channels``.
        """
        shape = tuple(self.value_of(x_id).shape)
        if len(shape) == 1:
            if shape[0] != channels:
                raise ValueError(
                    f"ONNX BatchNormalization has {channels} per-channel parameters but the activation is "
                    f"{shape}; a flat activation must have one entry per channel"
                )
            return (channels,)
        if len(shape) != 2:
            raise ValueError(
                f"ONNX BatchNormalization on a rank-{len(shape)} activation {shape} is not supported "
                "(the VM is 1-D/2-D)"
            )
        rows, cols = shape
        declared = self.declared_shapes.get(x_name)
        # A recorded spatial extent, or a declared rank of 3+, means this is an
        # image the VM collapsed to channel-major (C, H*W); ONNX's axis-1 reading
        # would put the same count in a different place.
        image = x_id in self.spatial or (declared is not None and len(declared) >= 3)
        if image and rows == channels:
            return (channels, 1)
        if rows == 1 and cols == channels:
            return (1, channels)
        if cols == channels and rows != channels:
            return (1, channels)
        if rows == channels:
            return (channels, 1)
        raise ValueError(
            f"ONNX BatchNormalization has {channels} per-channel parameters but the activation is {shape}; "
            "neither axis has that length, so the channel axis is not identifiable"
        )

    def emit_layernorm(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit the fused ``layernorm`` op for ONNX ``LayerNormalization``.

        The VM op normalizes over the last axis in the canonical torch/ONNX
        form — ``(x - mean) * 1/sqrt(var + eps) * Scale + B`` with the **biased**
        variance — so the accepted ``axis`` is the last axis only (for a rank-1
        input that is its sole axis). ``epsilon`` (default 1e-5) is baked per
        node, like elu's ``alpha``. ``stash_type`` must be 1 (float statistics),
        the only value meaningful on this f64-only machine.

        ``B`` is optional in the spec. A missing bias is emitted as an explicit
        *feature-vector* of zeros (not a scalar): the kernel's comptime gate
        requires one entry per normalized feature, so the uniform three-operand
        contract holds for every node.

        Raises:
            NotImplementedError: On unknown attributes, an axis that is not the
                last axis, or a ``stash_type`` other than 1.
            ValueError: On an input arity other than ``(X, Scale)`` or
                ``(X, Scale, B)``.
        """
        unknown = set(attrs) - {"axis", "epsilon", "stash_type"}
        if unknown:
            raise NotImplementedError(f"ONNX LayerNormalization carries unsupported attribute(s): {sorted(unknown)}")
        if len(inputs) not in (2, 3):
            raise ValueError(f"ONNX LayerNormalization must have 2 or 3 inputs (X, Scale[, B]); got {len(inputs)}")
        if int(attrs.get("stash_type", 1)) != 1:
            raise NotImplementedError(
                f"ONNX LayerNormalization stash_type={attrs['stash_type']} is not supported; "
                "only stash_type=1 (float statistics) is implemented"
            )
        x_id = self.tensor(inputs[0])
        shape = self.value_of(x_id).shape
        rank = len(shape)
        axis = int(attrs.get("axis", -1))
        axis_norm = axis % rank if rank else axis
        # Same last-axis-only rule as emit_softmax: for a rank-1 vector every
        # axis spelling (-1, 0, and opset<17's coerced default 1) names it; for
        # rank-2 only 1/-1 do, and a per-column normalization (axis=0) is
        # rejected rather than silently reinterpreted.
        ok = axis in (-1, 0, 1) if rank <= 1 else axis_norm == rank - 1
        if not ok:
            raise NotImplementedError(
                f"ONNX LayerNormalization axis={axis} on a rank-{rank} input is not the last axis; "
                "only last-axis normalization is supported"
            )
        scale_id = self.tensor(inputs[1])
        if len(inputs) == 3:
            bias_id = self.tensor(inputs[2])
        else:
            bias_id = self.const(np.zeros(int(shape[-1]) if rank else 1))
        return self.emit("layernorm", [x_id, scale_id, bias_id], eps=float(attrs.get("epsilon", 1e-5)))

    def emit_gelu(self, x_id: int, attrs: dict[str, Any]) -> int:
        """Emit the fused tanh-approx ``gelu`` op for ONNX ``Gelu``.

        Only the tanh approximation is implemented (the GPT ``gelu_new``
        formula). ONNX's default ``approximate="none"`` is the exact erf form,
        which this importer deliberately does not support — it is rejected
        loudly rather than silently substituted (the two differ by up to
        ~4.7e-4 absolute).

        Raises:
            NotImplementedError: On unknown attributes, or any approximate mode
                other than ``"tanh"``.
        """
        unknown = set(attrs) - {"approximate"}
        if unknown:
            raise NotImplementedError(f"ONNX Gelu carries unsupported attribute(s): {sorted(unknown)}")
        approx = attrs.get("approximate", "none")
        if isinstance(approx, bytes):
            approx = approx.decode()
        if approx != "tanh":
            raise NotImplementedError(
                f"ONNX Gelu approximate={approx!r} is not supported; only the tanh "
                f"approximation (approximate='tanh') is implemented"
            )
        return self.emit("gelu", [x_id])

    def emit_elu(self, x_id: int, attrs: dict[str, Any]) -> int:
        """Emit the fused ``elu`` op; ``alpha`` (default 1.0) is baked per node."""
        unknown = set(attrs) - {"alpha"}
        if unknown:
            raise NotImplementedError(f"ONNX Elu carries unsupported attribute(s): {sorted(unknown)}")
        return self.emit("elu", [x_id], alpha=float(attrs.get("alpha", 1.0)))

    def emit_leaky_relu(self, x_id: int, attrs: dict[str, Any]) -> int:
        """Emit the fused ``leaky_relu`` op; ``alpha`` (default 0.01) is baked per node."""
        unknown = set(attrs) - {"alpha"}
        if unknown:
            raise NotImplementedError(f"ONNX LeakyRelu carries unsupported attribute(s): {sorted(unknown)}")
        return self.emit("leaky_relu", [x_id], alpha=float(attrs.get("alpha", 0.01)))

    def emit_clip(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit ``clip`` for ONNX ``Clip``.

        Bounds come from the ``min``/``max`` attributes (opset < 11) or the
        trailing inputs (opset >= 11, usually baked initializers). Both bounds
        are required — the VM cannot bake a genuinely unbounded clip.

        Raises:
            NotImplementedError: On extra attributes or a missing bound.
        """
        unknown = set(attrs) - {"min", "max"}
        if unknown:
            raise NotImplementedError(f"ONNX Clip carries unsupported attribute(s): {sorted(unknown)}")
        x_id = self.tensor(inputs[0])
        lo = attrs.get("min")
        hi = attrs.get("max")
        if len(inputs) >= 2:
            lo = float(np.asarray(self.value_of(self.tensor(inputs[1]))).ravel()[0])
        if len(inputs) >= 3:
            hi = float(np.asarray(self.value_of(self.tensor(inputs[2]))).ravel()[0])
        if lo is None or hi is None:
            raise NotImplementedError("ONNX Clip requires both min and max bounds (an unbounded clip is not supported)")
        return self.emit("clip", [x_id], lo=float(lo), hi=float(hi))

    def emit_constant(self, attrs: dict[str, Any]) -> int:
        """Emit a ``const`` node from an ONNX ``Constant`` value attribute.

        Raises:
            NotImplementedError: On an unsupported value attribute (e.g. sparse).
        """
        from onnx import numpy_helper

        unknown = set(attrs) - {"value", "value_float", "value_floats", "value_int", "value_ints"}
        if unknown:
            raise NotImplementedError(f"ONNX Constant carries unsupported attribute(s): {sorted(unknown)}")
        if "value" in attrs:
            arr = numpy_helper.to_array(attrs["value"])
        elif "value_floats" in attrs:
            arr = np.asarray(attrs["value_floats"])
        elif "value_ints" in attrs:
            arr = np.asarray(attrs["value_ints"])
        elif "value_float" in attrs:
            arr = np.asarray(attrs["value_float"])
        elif "value_int" in attrs:
            arr = np.asarray(attrs["value_int"])
        else:
            raise NotImplementedError("ONNX Constant carries no supported value attribute")
        return self.const(np.asarray(arr, dtype=np.float64))

    def _resolved_declared(self, x_name: str, count: int) -> list[int] | None:
        """Declared dims of ``x_name`` with symbolic axes resolved, or None.

        The one home for reading declared shapes against the batch-1 doctrine,
        shared by every op whose spec numbers axes positionally (Flatten's
        split, Reshape's ``0``-copy):

        * a symbolic axis 0 at rank >= 2 is the batch/sequence axis and reads as
          size 1 — this importer runs batch-1 (flatten_output rejects a
          genuinely batched output);
        * a rank-1 declaration has no batch axis, so its only axis is pinned by
          ``count`` like any other single unknown;
        * any one remaining symbolic axis is a single unknown in
          ``count = prod(dims)`` and is pinned by it;
        * anything further, or any resolution failing ``prod(dims) == count``,
          returns None — the caller refuses with :meth:`_declared_refusal`.
        """
        declared = self.declared_shapes.get(x_name)
        if not declared:
            return None
        dims: list[int] = []
        symbolic: list[int] = []
        for i, d in enumerate(declared):
            if d is None or d <= 0:
                dims.append(1)  # batch-1 at axis 0 (rank >= 2); placeholder elsewhere
                if i > 0 or len(declared) == 1:
                    symbolic.append(i)
            else:
                dims.append(d)
        if len(symbolic) > 1:
            return None
        if symbolic:
            others = int(np.prod(dims, dtype=np.int64))
            if count % others:
                return None
            dims[symbolic[0]] = count // others
        return dims if int(np.prod(dims, dtype=np.int64)) == count else None

    def _shape_dims(self, x_name: str) -> tuple[int, ...]:
        """The dims an ONNX ``Shape`` op over ``x_name`` must report.

        ``Shape`` is metadata about the tensor ONNX knows, but the importer's
        bound value has already been squeezed into the VM's 1-D/2-D world, so the
        two disagree exactly where the VM collapsed something:

        * **Declared rank <= 2.** Nothing beyond the batch axis was collapsed,
          and the importer never materialises a batch axis at all (a flat port
          is just its features). The bound shape is then the honest answer, and
          it is what the pre-existing "reshape to the input's own size" idiom
          has always relied on.
        * **Declared rank >= 3.** The VM folded real axes away — an image's
          ``(C, H, W)`` became ``(C, H*W)``. Reporting the bound shape back hands
          the model a lie: MobileNetV2's ``Shape -> Gather(0) -> Concat -> Reshape``
          tail read ``[1280, 49]`` for a tensor ONNX declares ``[1, 1280, 7, 7]``,
          so the target became ``[1280, -1]`` instead of ``[1, -1]``. The declared
          dims are authoritative here.

        A declaration containing a symbolic axis after the first cannot be
        resolved (the batch-1 doctrine fixes axis 0 only), and a declaration whose
        element count disagrees with the bound value is not trusted — both fall
        back to the bound shape rather than inventing numbers.

        That first fallback is a bounded exception, not a default substitution:
        a dynamic spatial extent makes the declaration genuinely unresolvable, and
        the bound value is then the only concrete truth about the tensor. The
        second is refused instead, because a count disagreement means one of the
        two numbers is *wrong* rather than merely unknown — folding the squeezed
        dims there would re-create exactly the ``[1280, 49]`` lie this method
        exists to remove, surfacing later as an unrelated ``Gemm`` shape error.

        Args:
            x_name: ONNX tensor name the ``Shape`` op reads.

        Returns:
            The dims to fold into the constant, innermost axis last.

        Raises:
            NotImplementedError: If the declaration and the bound value disagree
                on the element count.
        """
        bound = self.value_of(self.tensor(x_name)).shape
        declared = self.declared_shapes.get(x_name)
        if not declared or len(declared) <= 2:
            return tuple(int(d) for d in bound)
        if any(d is None or d <= 0 for d in declared[1:]):
            return tuple(int(d) for d in bound)
        dims = [1 if (d is None or d <= 0) else int(d) for d in declared]
        declared_count = int(np.prod(dims, dtype=np.int64))
        bound_count = int(np.prod(bound, dtype=np.int64))
        if declared_count != bound_count:
            raise NotImplementedError(
                f"Shape over {x_name!r}: the declared dims {tuple(declared)} hold {declared_count} "
                f"values but the tensor the importer bound holds {bound_count} - one of the two is "
                "wrong, and folding either would resize a downstream Reshape silently"
            )
        return tuple(dims)

    def _declared_refusal(self, x_name: str, count: int) -> str:
        """Cause-specific text for a tensor whose declared shape is unusable.

        Three distinct states, three messages: the name is absent from the
        model; the declaration exists but carries no tensor dimensions; or the
        dimensions cannot be reconciled with the bound element count. The
        inference-error note is model-level (it may have fired at an unrelated
        node) and says so.
        """
        declared = self.declared_shapes.get(x_name)
        if declared is None:
            raised = f" (model-level shape inference had also raised: {self._shape_inference_error})" if self._shape_inference_error else ""
            return (
                f"ONNX tensor {x_name!r} has no declared shape{raised}: shape inference could not resolve "
                "it and the split is not recoverable from the bound value — use Reshape with an "
                "explicit target instead"
            )
        if not declared:
            return f"ONNX tensor {x_name!r} has a declaration without tensor dimensions (a non-tensor or shapeless value_info)"
        return (
            f"ONNX tensor {x_name!r} declared {tuple(declared)!r} cannot be reconciled with its {count}-element "
            "bound value (underdetermined symbolic axes or a mismatch) — use Reshape with an explicit "
            "target instead"
        )

    def emit_flatten(self, x_id: int, attrs: dict[str, Any], x_name: str) -> int:
        """Emit ``reshape`` for ONNX ``Flatten`` (dims before/after ``axis`` merged).

        ONNX computes the split against the *declared* tensor — batch axis
        included — while the importer's bound value has that axis (and possibly
        more) already collapsed: reading it emitted ``(n, 1)`` for
        ``Flatten(axis=1)`` on a flat port where the spec says ``(1, n)``, a
        column vector the next Gemm then refused. The split therefore resolves
        against ``declared_shapes`` — the same repair :meth:`emit_transpose`
        performs by padding the bound shape back out — and the bound value
        contributes only the element count, which must agree.

        Symbolic declaration axes resolve through :meth:`_resolved_declared`,
        the one home of the batch-1/count-pinning rules; any failure to resolve
        surfaces through :meth:`_declared_refusal`.

        Raises:
            NotImplementedError: On unknown attributes, an unusable
                declaration, an out-of-range ``axis``, or a declared/bound
                count mismatch.
        """
        unknown = set(attrs) - {"axis"}
        if unknown:
            raise NotImplementedError(f"ONNX Flatten carries unsupported attribute(s): {sorted(unknown)}")
        bound_shape = self.value_of(x_id).shape
        count = int(np.prod(bound_shape, dtype=np.int64)) if bound_shape else 1
        dims = self._resolved_declared(x_name, count)
        if dims is None:
            raise NotImplementedError(self._declared_refusal(x_name, count))
        axis = int(attrs.get("axis", 1))
        if not 0 <= axis <= len(dims):
            raise NotImplementedError(f"ONNX Flatten axis={axis} out of range for the declared rank-{len(dims)} tensor {x_name!r}")
        lead = int(np.prod(dims[:axis], dtype=np.int64)) if axis > 0 else 1
        trail = int(np.prod(dims[axis:], dtype=np.int64)) if axis < len(dims) else 1
        # _resolved_declared already guarantees prod(dims) == count, so this is
        # the class guard against a future resolver that stops guaranteeing it:
        # a declaration disagreeing with the bound count fails HERE, at the op,
        # instead of at a consumer.
        if lead * trail != count:
            raise NotImplementedError(
                f"ONNX Flatten {x_name!r} resolved to {tuple(dims)} at axis {axis} giving {lead}x{trail} "
                f"but the bound value holds {count} elements: declared and bound shapes disagree"
            )
        return self.emit("reshape", [x_id], target_shape=(lead, trail))

    def emit_reshape(self, inputs: list[str], attrs: dict[str, Any]) -> int:
        """Emit ``reshape`` for ONNX ``Reshape`` (``0`` copies a dim, ``-1`` infers)."""
        unknown = set(attrs) - {"allowzero"}
        if unknown:
            raise NotImplementedError(f"ONNX Reshape carries unsupported attribute(s): {sorted(unknown)}")
        x_id = self.tensor(inputs[0])
        xshape = self.value_of(x_id).shape
        shape_vals = [int(s) for s in np.asarray(self.value_of(self.tensor(inputs[1]))).ravel()]
        allow_zero = int(attrs.get("allowzero", 0)) == 1
        # A target of 0 copies that axis of the DECLARED input (batch axis
        # included). The bound value may have it collapsed, and reading the
        # bound index here reproduced the exact (n, 1)-vs-(1, n) divergence
        # the Flatten fix closed: target [0, -1] on a flat port emitted a column
        # vector where ONNX says a row. With no declaration there is nothing to
        # contradict the bound shape, so the bound index stands; a declaration
        # that cannot be reconciled with the count refuses.
        copy_declared = not allow_zero and any(v == 0 for v in shape_vals)
        count = int(np.prod(xshape, dtype=np.int64)) if xshape else 1
        declared_dims: list[int] | None = None
        if copy_declared:
            declared_dims = self._resolved_declared(inputs[0], count)
            if declared_dims is None and self.declared_shapes.get(inputs[0]):
                raise NotImplementedError(self._declared_refusal(inputs[0], count))
        target: list[int] = []
        for k, v in enumerate(shape_vals):
            if copy_declared and v == 0:
                if declared_dims is None:
                    target.append(xshape[k] if k < len(xshape) else 1)
                elif k >= len(declared_dims):
                    raise NotImplementedError(
                        f"ONNX Reshape copies axis {k} of {inputs[0]!r}, beyond its declared rank {len(declared_dims)}"
                    )
                else:
                    target.append(declared_dims[k])
            elif v < -1:
                raise ValueError(f"ONNX Reshape target {shape_vals} has an invalid negative dimension {v}")
            else:
                target.append(v)
        # A -1 is ONNX's "infer this dimension". The VM has no runtime shape
        # inference, so resolve it here against the source element count — the
        # lowerer refuses an unresolved (or still rank-3) target anyway.
        if -1 in target:
            if target.count(-1) > 1:
                raise ValueError(f"ONNX Reshape target {shape_vals} has more than one -1")
            known = 1
            for v in target:
                if v > 0:
                    known *= v
            n_src = int(np.prod(xshape)) if xshape else 1
            if known == 0 or n_src % known != 0:
                raise ValueError(f"ONNX Reshape target {shape_vals} does not divide the {n_src} source elements")
            target[target.index(-1)] = n_src // known
        return self.emit("reshape", [x_id], target_shape=tuple(target))

    def emit_transpose(self, x_id: int, attrs: dict[str, Any], x_name: str | None = None) -> int:
        """Emit ``transpose`` (or ``copy`` for ``[0,1]``) for ONNX ``Transpose``.

        The permutation is judged against the **declared** rank first, and only
        against the bound value when the file declares nothing usable. The bound
        value has already lost the leading singleton axes the ONNX perm counts
        (the VM is 2-D), so judging from it alone cannot distinguish a harmless
        singleton slide from a real transpose — and padding the bound shape by
        position *invents* axes the file never had, which is how a genuine
        ``(1,3) -> (3,1)`` transpose once looked like a no-op.

        A perm that only slides size-1 axes leaves the flat f64 order alone and
        is therefore a reshape, usually a no-op; that covers the ``batch_first``
        ``(S,B,E) <-> (B,S,E)`` transpose every torch attention export emits at
        ``B=1``. A perm that reorders axes carrying more than one element moves
        data, which a 2-D VM cannot express: it is refused, naming the fused
        ``attn`` op as the way to keep the block.

        Raises:
            NotImplementedError: On an unknown attribute, or a permutation that
                reorders real axes.
        """
        unknown = set(attrs) - {"perm"}
        if unknown:
            raise NotImplementedError(f"ONNX Transpose carries unsupported attribute(s): {sorted(unknown)}")
        x = self.value_of(x_id)
        n = x.ndim
        perm = attrs.get("perm")
        perm = list(range(n))[::-1] if perm is None else [int(p) for p in perm]
        declared = self.declared_shapes.get(x_name) if x_name else None
        # A fused attention op stores its result token-major, while the graph's
        # declaration for it is head-major: the transposition between the two
        # layouts moves no data here, whatever the perm says. Only the perm that
        # brings the token axis in front of the head axis qualifies.
        if x_id in self._attn_token_major and declared and len(declared) == 4 and len(perm) == 4:
            if perm.index(2) < perm.index(1):
                return x_id
        # Only the higher-rank perms need judging: a rank-2 perm is a real
        # `transpose`/`copy` the VM can run, and it keeps its exact previous
        # behaviour. Above rank 2 the VM has nothing, so the declaration decides
        # whether the node is a singleton slide (a reshape) or data movement.
        if len(perm) > 2 and declared and len(declared) == len(perm) and all(d is not None and d > 0 for d in declared):
            if perm == list(range(len(perm))):
                return x_id
            permuted = tuple(int(declared[p]) for p in perm)
            # The flat order survives iff the axes carrying more than one element
            # keep their relative order; moving a size-1 axis past anything is
            # free. Exact, because it reads the layout the perm is written in.
            moving = [p for p in perm if declared[p] > 1]
            if moving == sorted(moving):
                return self._reshape_to(x_id, _collapse_singletons(permuted))
            if len(moving) == 2 and moving == sorted(moving, reverse=True):
                # Two data-carrying axes in reverse order is exactly the 2-D
                # transpose the VM has; every other entry in the perm is a
                # singleton and moves nothing. This is `flatten(2).transpose(1,2)`
                # after a patch embedding, and it is real data movement — accepted
                # only when the bound value really is the declared layout with its
                # singletons dropped, so a perm over an already-reshaped value
                # still refuses instead of transposing the wrong thing.
                real = _collapse_singletons(declared)
                bound = tuple(int(d) for d in x.shape)
                # The bound value carries the same flat order either way: a rank-3
                # target may have been recorded as the matrix itself or as a
                # 1-channel image (C=1, H*W), and both read H-major.
                if bound == real:
                    return self.emit("transpose", [x_id])
                if bound == (1, int(np.prod(real))):
                    return self.emit("transpose", [self._reshape_to(x_id, real)])
            raise NotImplementedError(
                f"ONNX Transpose perm={perm} reorders real axes of {x_name!r} {declared} -> {permuted}: "
                "the VM has no rank-3 transpose, so a head or batch permutation cannot be expressed as "
                "data movement. Export the block as ONNX Attention (opset 23), which maps onto the "
                "fused attn op, instead of its decomposition."
            )
        # No usable declaration: fall back to the bound value, padding it back out
        # so a perm that only moves the collapsed singletons is still recognised
        # (the sequence-length-1 "take the last step" idiom).
        rank = max(n, len(perm))
        pad = rank - n
        padded = (1,) * pad + tuple(x.shape)
        perm_padded = perm if len(perm) == rank else list(range(rank))
        if all(padded[a] == 1 or perm_padded[a] == a for a in range(rank)):
            # Drop exactly the padding dims we added: collapsing them generically
            # would stop at rank 2 and leave a spurious leading 1, which then
            # reads as a real (non-singleton) axis downstream.
            out = [padded[perm_padded[a]] for a in range(rank)]
            return self._reshape_to(x_id, out[pad:])
        if n != 2 or perm not in ([1, 0], [0, 1]):
            raise NotImplementedError(
                f"ONNX Transpose perm={perm} on a rank-{n} input is not supported "
                f"(only the 2-D [1,0] / [0,1] permutations are implemented) — a perm that moves a batch or "
                f"head axis needs a rank-3 layout the VM does not have; export the block as ONNX Attention "
                f"(which maps onto the fused attn op) instead of its decomposition"
            )
        return self.emit("copy" if perm == [0, 1] else "transpose", [x_id])

    def flatten_output(self, node_id: int) -> int:
        """Reduce a batch-1 output to a 1-D action vector.

        The graph's action port is ``(n_u,)`` like every classical controller. A
        network whose last op produced ``(1, n_u)`` (a rank-2 initializer can
        force that) is reshaped; a genuinely batched output is rejected.

        Args:
            node_id: Node id producing the raw policy output.

        Returns:
            Node id of the flattened ``(n_u,)`` action.

        Raises:
            ValueError: If the output is not 1-D or batch-1 2-D.
        """
        value = self.value_of(node_id)
        if value.ndim == 1:
            return node_id
        if value.ndim == 2 and value.shape[0] == 1:
            return self.emit("reshape", [node_id], target_shape=(value.shape[1],))
        raise ValueError(
            f"policy output shape {value.shape} is not a single action vector — "
            f"only batch-1 policies (a leading dimension of 1) are supported"
        )

    # ── action space ──────────────────────────────────────────────────────

    @property
    def samples_actions(self) -> bool:
        """Whether the graph consumes host noise instead of a deterministic action."""
        return self.action_space != "continuous" and not self.deterministic

    def _resolve_action_cfg(self) -> None:
        """Validate the action config and resolve the constants it bakes.

        Raises:
            ValueError: On an unknown action space, a single-sided clip, or a
                non-finite clip bound. The lowerer writes floats as Zig hex
                literals and ``inf`` is not a Zig identifier, so an ``±inf``
                bound would fail the build — rejecting it here keeps the error
                at import time.
        """
        space = self.action_cfg.get("action_space", "continuous")
        if space not in _ACTION_SPACES:
            raise ValueError(f"action_space must be one of {sorted(_ACTION_SPACES)}, got {space!r}")
        self.action_space = space
        self.deterministic = bool(self.action_cfg.get("deterministic", True))
        self.action_scale = np.asarray(self.action_cfg.get("action_scale", 1.0), dtype=np.float64)
        self.action_bias = np.asarray(self.action_cfg.get("action_bias", 0.0), dtype=np.float64)

        has_low = "action_clip_low" in self.action_cfg
        has_high = "action_clip_high" in self.action_cfg
        if has_low != has_high:
            raise ValueError(
                "action_clip_low and action_clip_high must be given together: a missing bound "
                "would default to ±inf, which the lowerer cannot emit (inf is not a Zig literal)"
            )
        clip = None
        if has_low:
            clip = (float(self.action_cfg["action_clip_low"]), float(self.action_cfg["action_clip_high"]))
            if not all(np.isfinite(clip)):
                raise ValueError(f"action_clip_low/action_clip_high must be finite (got {clip})")
        self.action_clip = clip

    def apply_action(self, raw_id: int, epsilon_id: int | None = None) -> int:
        """Translate the raw policy output into the graph's action port.

        Mirrors the old runtime post-processing exactly: ``continuous`` applies
        scale/bias; ``discrete`` emits an argmax one-hot (scale/bias do not
        apply to a one-hot action, matching the adapter); ``stochastic`` splits
        ``[mean; log_std]`` and either returns the mean or adds
        ``exp(clip(log_std, -10, 2)) * epsilon``. The optional clip is applied
        last in every space.

        Args:
            raw_id: Node id of the flattened raw policy output.
            epsilon_id: Node id of the host-noise port when the space samples,
                else ``None``.

        Returns:
            Node id of the final action.
        """
        if self.action_space == "continuous":
            u = self._scale_bias(raw_id)
        elif self.action_space == "discrete":
            logits = raw_id if epsilon_id is None else self.emit("add", [raw_id, epsilon_id])
            u = self.emit("one_hot", [self.emit("argmax", [logits])], depth=self.value_of(raw_id).size)
        else:  # stochastic
            u = self._stochastic(raw_id, epsilon_id)
        if self.action_clip is not None:
            lo, hi = self.action_clip
            u = self.emit("clip", [u], lo=lo, hi=hi)
        return u

    def _emit_epsilon(self, raw_id: int, ports: list[str]) -> int:
        """Emit the host-noise input port and return its node id.

        The noise kind is part of the deployment contract: ``stochastic``
        expects standard-normal draws of length ``n_u``; ``discrete`` expects
        Gumbel noise of length ``n_actions`` (``g = -log(-log(u))`` from
        ``u ~ U(0, 1)``), which turns ``argmax(logits + g)`` into exact
        categorical sampling from ``softmax(logits)``.
        """
        n_noise = self.value_of(raw_id).size if self.action_space == "discrete" else self._stochastic_half(raw_id)
        self.inputs[EPSILON_PORT] = np.zeros(n_noise, dtype=np.float64)
        ports.append(EPSILON_PORT)
        return self.emit("input", [], name=EPSILON_PORT)

    def _scale_bias(self, x_id: int) -> int:
        """Apply ``scale * x + bias``, emitting both nodes unconditionally.

        Like Gemm's ``alpha`` / ``beta`` multipliers, the default ``1.0`` /
        ``0.0`` still produce their ``mul`` / ``add``: a no-op node is cheap and
        it keeps the action lowering uniform instead of branching on configured
        values.
        """
        x = x_id
        x = self.emit("mul", [x, self.const(self.action_scale)])
        x = self.emit("add", [x, self.const(self.action_bias)])
        return x

    def _stochastic_half(self, raw_id: int) -> int:
        """Return ``n_u`` for a ``[mean; log_std]`` output, validating its size.

        Raises:
            ValueError: If the output size is zero or odd.
        """
        size = self.value_of(raw_id).size
        if size == 0 or size % 2:
            raise ValueError(f"stochastic policy output must be [mean; log_std] with an even, non-zero size (got {size})")
        return size // 2

    def _stochastic(self, raw_id: int, epsilon_id: int | None) -> int:
        """Split ``[mean; log_std]`` and, when sampling, add the scaled noise."""
        half = self._stochastic_half(raw_id)
        mean = self.emit("slice", [raw_id], start=0, stop=half)
        if epsilon_id is None:
            return self._scale_bias(mean)
        log_std = self.emit("slice", [raw_id], start=half, stop=2 * half)
        std = self.emit("exp", [self.emit("clip", [log_std], lo=-10.0, hi=2.0)])
        return self._scale_bias(self.emit("add", [mean, self.emit("mul", [std, epsilon_id])]))


def import_onnx_policy(
    model_path: str,
    *,
    n_x: int | None = None,
    obs_cfg: dict | None = None,
    action_cfg: dict | None = None,
    output_name: str | None = None,
    ports_cfg: dict | None = None,
) -> ComposedGraph:
    """Translate an ONNX policy into a memoryless composed graph.

    The graph's declared output is resolved from the model (or ``output_name``),
    only the nodes it depends on are imported, and the observation encoder is
    folded in front of the network. The returned graph has one input port
    (``state``), one output port (``u``), and no recurrent state.

    Args:
        model_path: Path to the ``.onnx`` policy file.
        n_x: Plant state dimension — the length of the ``state`` port. Defaults
            to ``max(state_keys) + 1`` (or the model's observation dimension
            when no ``state_keys`` are given).
        obs_cfg: Observation-encoder config, mirroring the old adapter's
            ``[observation]`` TOML table. Supported keys: ``input_name``,
            ``state_keys``, ``normalize``, ``obs_mean``, ``obs_std``, ``clip``,
            and (accepted but ignored in the compiled path) ``add_batch_dim``.
        action_cfg: Action-space config, mirroring the old adapter's top-level
            TOML fields: ``action_space``, ``deterministic``, ``action_scale``,
            ``action_bias``, and ``action_clip_low`` / ``action_clip_high``
            (which must be given together — the lowerer cannot emit ``±inf``).
        output_name: ONNX tensor to import as the action. Defaults to the
            model's first declared output.
        ports_cfg: Port-contract config, mirroring a ``[ports]`` TOML table.
            ``mode = "graph"`` imports the ONNX graph as the interface itself
            instead of as a policy: every graph input becomes an input port and
            every output an output port, both named after the ONNX tensor, with
            no observation encoder, action space or ``epsilon`` port. ``outputs``
            optionally selects a subset by name. The default, ``mode = "policy"``,
            is the behaviour described above and is byte-identical.

    Returns:
        A :class:`ComposedGraph` ready for ``interpret`` or ``lower_zig``. Its
        input ports are ``state`` and, for a sampling action space,
        ``epsilon`` — or, in graph mode, the graph's own input tensors.

    Raises:
        ImportError: If the ``onnx`` package is not installed.
        ValueError: On a malformed model/config or an unsupported layout.
        NotImplementedError: On an unsupported ONNX op or attribute.
    """
    return _OnnxImporter(
        model_path,
        n_x=n_x,
        obs_cfg=obs_cfg,
        action_cfg=action_cfg,
        output_name=output_name,
        ports_cfg=ports_cfg,
    ).build()


def _onnx_glue_eval(op_type: str, values: list[Any], attrs: dict[str, Any], numpy_helper: Any) -> np.ndarray:
    """Evaluate one shape-glue ONNX op in numpy (import-time only).

    These ops move integer metadata (shapes, indices) around; the importer stores
    every tensor as float64, so the results are floats here too. Only the ops the
    importer accepts reach this function.
    """
    x = np.asarray(values[0], dtype=np.float64)
    # opset >= 13 passes Squeeze/Unsqueeze axes as a second *input tensor*; older
    # opsets use an attribute. Accept both.
    axes = attrs.get("axes")
    if axes is None and len(values) > 1:
        axes = np.asarray(values[1]).astype(np.int64).ravel().tolist()
    if op_type == "ConstantOfShape":
        dims = tuple(int(v) for v in x.ravel())
        raw = attrs.get("value")
        fill = float(numpy_helper.to_array(raw).ravel()[0]) if raw is not None else 0.0
        return np.full(dims, fill, dtype=np.float64)
    if op_type == "Squeeze":
        if axes is None:
            return np.squeeze(x) if x.ndim else x
        keep = tuple(int(a) for a in axes)
        # An axis at/above the current rank names a leading singleton the VM
        # collapses (batch/seq/direction), so there is nothing to squeeze.
        if any(a >= x.ndim for a in keep):
            return x
        return np.squeeze(x, axis=keep)
    if op_type == "Unsqueeze":
        if axes is None:
            raise NotImplementedError("ONNX Unsqueeze without axes")
        keep = [int(a) for a in axes]
        if any(a > x.ndim for a in keep):
            return x
        out = x
        for axis in sorted(keep):
            out = np.expand_dims(out, axis=axis)
        return out
    if op_type == "Cast":
        return np.asarray(x, dtype=_ONNX_DTYPES.get(int(attrs.get("to", 1)), np.float64)).astype(np.float64)
    if op_type == "Gather":
        axis = int(attrs.get("axis", 0))
        if axis >= x.ndim:  # a collapsed leading singleton axis
            return x
        return np.take(x, np.asarray(values[1]).astype(np.int64), axis=axis)
    if op_type == "Concat":
        return np.concatenate([np.asarray(v, dtype=np.float64) for v in values], axis=int(attrs.get("axis", 0)))
    raise NotImplementedError(f"cannot evaluate ONNX shape op {op_type!r} in numpy")


def _collapse_singletons(shape: Any) -> tuple[int, ...]:
    """Drop every size-1 dim, then apply the leading-singleton 2-D collapse.

    A size-1 axis carries no data, so removing it is exact wherever it sits —
    the leading-only helper cannot reduce ``(5, 1, 8)`` and would refuse a shape
    the VM holds as ``(5, 8)``. Genuinely rank-3 targets still refuse, which is
    what a real 3-D layout deserves.
    """
    dims = tuple(int(d) for d in shape if int(d) != 1) or (1,)
    return _collapse_leading_singletons(dims)


def _collapse_leading_singletons(shape: Any) -> tuple[int, ...]:
    """Drop leading singleton dims so a shape fits the VM's 2-D limit.

    ONNX recurrent exports reshape an activation to ``(1, 1, I)``; the VM stores
    a 1-D tensor as ``rows = n, cols = 1``, so the collapsed form is the 1-D
    ``(I,)``. Values are unchanged (the dropped dims are 1), and a shape that
    still exceeds rank 2 is rejected rather than silently truncated.

    Raises:
        ValueError: If leading singletons cannot reduce the shape to rank <= 2.
    """
    dims = tuple(int(d) for d in shape)
    while len(dims) > 2 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) > 2:
        raise ValueError(f"cannot fit rank-{len(dims)} shape {dims} into the VM's 2-D limit")
    return dims


def _onnx_modules() -> tuple[Any, Any]:
    """Import and return the lazily-required ``(onnx, numpy_helper)`` modules.

    Raises:
        ImportError: If the ``onnx`` package (the ``onnx-rl`` extra) is missing.
    """
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("the ONNX policy importer needs the 'onnx' package — install with `pip install \"shinro[onnx-rl]\"`") from exc
    return onnx, numpy_helper


def _upstream_inputs(node: Any) -> list[str]:
    """The inputs the reachability walk follows for ``node``.

    A recurrent op's ``sequence_lens`` and ``initial_h``/``initial_c`` (indices
    4+) are replaced by fresh graph ports, so they are neither traversed nor
    counted as consumed. W/R/B (indices 1-3) stay in the walk in case they are
    produced rather than baked as initializers.
    """
    return node.input[:4] if node.op_type in _RECURRENT_OPS else node.input


def _needed_node_indices(
    nodes: list[Any],
    output_name: str,
    initializers: dict[str, np.ndarray],
    leaf_names: set[str],
) -> set[int]:
    """Collect the node indices the declared output actually depends on.

    A backwards walk from ``output_name`` through tensor producers. Exporters
    routinely leave nodes that do not feed the output (logging, unused
    branches), and those must not fail the import — only the reachable subgraph
    is translated, so an unsupported op is rejected exactly when it matters.

    The walk stops at a recurrent op's non-weight inputs (indices 4+): its
    ``sequence_lens`` and ``initial_h``/``initial_c`` are replaced by fresh
    graph ports, so the ONNX tensors feeding them — an ML-Agents
    ``recurrent_in``, a torch ``h_in``/``c_in`` — must not pull nodes (or extra
    policy inputs) into the compiled graph. W/R/B (indices 1-3) are still
    followed when they are produced rather than baked as initializers.

    Args:
        nodes: The ONNX graph's nodes, in topological order.
        output_name: ONNX tensor name of the requested output.
        initializers: Initializer names (leaves of the walk).
        leaf_names: The model's real (non-initializer) input tensor names.

    Returns:
        Indices into ``nodes`` of the reachable nodes.

    Raises:
        ValueError: If the graph references a tensor nothing produces.
    """
    producer: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    needed: set[int] = set()
    visited: set[str] = set()
    stack = [output_name]
    while stack:
        name = stack.pop()
        if name in visited:
            continue
        visited.add(name)
        if name in initializers:
            continue
        idx = producer.get(name)
        if idx is None:
            if name in leaf_names:
                continue
            raise ValueError(f"ONNX graph references unknown tensor {name!r}")
        needed.add(idx)
        stack.extend(n for n in _upstream_inputs(nodes[idx]) if n)
    return needed


def _shape_window(
    dims: tuple[int, ...], rank: int, start: Any, end: Any
) -> tuple[int, ...]:
    """ONNX opset-15 ``Shape(start, end)``: the folded dims cut to a window.

    ONNX's own clamping: a negative ``start``/``end`` adds the rank, both are then
    clamped to ``[0, rank]``, and ``start >= end`` yields an empty tensor. The
    defaults are ``0`` and the rank, i.e. the whole vector. With neither attribute
    present the fold is unchanged, which is the pre-opset-15 behaviour every
    existing model relies on.

    The window is measured against the tensor's **declared** rank, which is not
    always the length of ``dims``: at a declared rank <= 2 the fold reports the
    VM-bound shape (no batch axis to keep, the compat the rest of the importer
    shares), so an axis the window could name may not be in the vector at all.
    That case refuses instead of computing an off-by-one window over the wrong
    rank — ``Shape(start=1)`` over a declared ``(1, 6)`` means ``[6]``, and
    slicing the rank-1 bound vector there would yield an empty const.

    Args:
        dims: The dims ``_shape_dims`` folded, outermost axis first.
        rank: The declared rank those dims belong to.
        start: ONNX ``start`` attribute, or None for its default.
        end: ONNX ``end`` attribute, or None for its default.

    Returns:
        The selected dims, outermost axis first.

    Raises:
        NotImplementedError: If a window is asked for on a vector that does not
            carry the declared rank.
    """
    if start is None and end is None:
        return dims
    if rank != len(dims):
        raise NotImplementedError(
            f"Shape start/end over {len(dims)} folded dims of a declared rank-{rank} tensor: "
            "the importer collapsed axis(es) the window would have named - declare the tensor "
            "at rank >= 3, or drop start/end"
        )
    s = 0 if start is None else int(start)
    e = rank if end is None else int(end)
    s = max(0, min(rank, rank + s if s < 0 else s))
    e = max(0, min(rank, rank + e if e < 0 else e))
    return dims[s:e]


def _auto_pad(attrs: dict[str, Any]) -> str:
    """Read ONNX's ``auto_pad`` as text, defaulting to ``NOTSET``.

    ONNX stores a STRING attribute as bytes, so the previous
    ``str(attrs.get("auto_pad", "NOTSET"))`` produced ``"b'NOTSET'"`` for a model
    that spells the default out explicitly — comparing unequal and refusing a
    perfectly ordinary graph as if it had asked for ``SAME_*``. Absent and
    explicitly-``NOTSET`` must read the same, which is what ONNX's own default
    says they are.

    Args:
        attrs: The node's attribute dict.

    Returns:
        The padding mode as a ``str``.
    """
    raw = attrs.get("auto_pad", "NOTSET")
    if isinstance(raw, bytes):
        return raw.decode()
    return str(raw)


def _require_no_attrs(op_type: str, attrs: dict[str, Any]) -> None:
    """Raise if a pointwise ONNX op carries attributes the importer ignores."""
    if attrs:
        raise NotImplementedError(f"ONNX op {op_type!r} carries unsupported attribute(s): {sorted(attrs)}")


def _declared_dims(value_info: Any) -> tuple[int | None, ...]:
    """Declared dims of a value_info: concrete sizes, None for symbolic/absent.

    The single reader for ONNX declaration shapes — ``_declared_obs`` and the
    importer's ``declared_shapes`` map (whose values feed every
    ``_resolved_declared`` call) go through here, so "symbolic" has one
    vocabulary (None), the dim_value>0 test lives in exactly one place, and a
    value_info with no tensor shape reads as fully symbolic instead of reaching
    through a default instance.
    """
    if value_info.type.WhichOneof("value") != "tensor_type":
        return ()
    return tuple(int(d.dim_value) if d.dim_value and d.dim_value > 0 else None for d in value_info.type.tensor_type.shape.dim)


def _declared_obs(value_info: Any) -> tuple[int | None, tuple[int, int] | None]:
    """Return an input's observation length and, for an image, its (h, w) extents.

    A flat policy declares ``(N, n_obs)`` and the count is the last dimension. A
    CNN policy declares its camera frames as ``(N, C, H, W)`` — or ``(C, H, W)``
    with the batch axis already dropped — and the observation the plant supplies
    is the flattened frame, so the count is ``C*H*W``. The extents are returned
    separately because that product is all a flat port can remember: a 4x6 and a
    6x4 frame are both 24 values.

    Returns:
        ``(n_obs, (h, w))``; the extents are None for a flat declaration, and
        ``n_obs`` is None when the declaration is symbolic.
    """
    dims = _declared_dims(value_info)
    # Normalize to rank <= 4 before reading the axes: strip surplus leading 1s
    # (an exporter may keep them), then drop the batch axis of a rank-4 (N, C, H, W)
    # declaration — even when it is symbolic. The old "strip every
    # leading 1" walk collapsed (1, 1, 3, 3) all the way to (3, 3) and read it as
    # flat; the rank-4-only version fixed that but regressed (1, 1, 3, 3, 3).
    while len(dims) > 4 and dims[0] in (None, 1):
        dims = dims[1:]
    if len(dims) == 4:
        dims = dims[1:]
    if len(dims) == 3:
        c_h_w = [d for d in dims if d is not None]
        if len(c_h_w) != 3:
            # A symbolic axis inside an image declaration: the count cannot be known,
            # and falling through would hand the caller a concrete width (dims[-1])
            # that is really only the last axis of a symbolic frame.
            return None, None
        # C may be 1: a grayscale frame is still an image, and the h = 1 case
        # (H = 1) is the 1-D signal spelled as a frame.
        return c_h_w[0] * c_h_w[1] * c_h_w[2], (c_h_w[1], c_h_w[2])
    return (dims[-1] if dims else None), None


def _obs_vector(values: Any, n_obs: int, field: str) -> np.ndarray:
    """Validate and flatten an encoder constant to length ``n_obs``.

    Raises:
        ValueError: If the constant does not have exactly ``n_obs`` entries.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size != n_obs:
        raise ValueError(f"observation.{field} must have {n_obs} entries (got {arr.size})")
    return arr


def _onnx_attrs(node: Any) -> dict[str, Any]:
    """Extract an ONNX node's attributes as plain Python values."""
    from onnx import helper

    return {a.name: helper.get_attribute_value(a) for a in node.attribute}
