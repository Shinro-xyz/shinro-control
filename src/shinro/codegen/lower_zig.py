"""Lower a :class:`~shinro.codegen.compose.ComposedGraph` to a Zig data table.

This is Option B of the lowering design: Python emits **data only** — the node
table, the packed constants, and the port layout — never Zig statements. The
actual program (the comptime graph VM) is handwritten once in
``src/shinro/runtime/lower.zig`` and specialized at compile time over this
table.

As of the schema refactor (see :mod:`shinro.codegen.vm_schema`), this serializer
carries **no per-op knowledge**: the op -> Zig mapping, the baked f64 scalar
tables, the packed ``aux`` word, and the manifest are all derived from the
declarative :class:`~shinro.codegen.vm_schema.VmOp` registrations attached to
``@register_op``. Adding a VM op therefore needs no edit here — it needs a
schema entry in ``ops.py`` and a switch arm in ``lower.zig``.

The generated file ``src/shinro/runtime/graph_data.zig`` contains:

- ``nodes``: the flat list of :class:`Node` records — op enum + input ids +
  rows/cols + an ``aux`` index whose meaning depends on the op.
- ``offsets``: per-node buffer offset (node ``i`` owns ``rows*cols`` f64s at
  ``buf[offsets[i]..offsets[i]+rows*cols]``).
- ``buf_len``: total f64 buffer size for one step.
- ``const_blob``: all non-f32 baked constants (NN biases, estimator gains,
  state matrices, ...). Too large to inline for a real policy, so they ship as
  a raw little-endian sidecar ``<stem>_consts.bin`` next to the generated file
  and are re-exposed here by casting the embedded bytes to a typed slice.
- ``const_blob_f32``: the f32-exact contraction weights. Too large to inline
  as source (a 1M-parameter policy is ~20 MB of hex literals), so they are
  written to a raw little-endian sidecar ``<stem>_weights.bin`` next to the
  generated file and re-exposed here by the same typed cast. The bytes are
  baked into the compiled ``.so`` all the same — they just never pass through
  the Zig parser.
- per-op f64 tables (``gemm_alpha``, ``clip_lo``, ``layernorm_eps``, ...): the
  scalar/array attributes declared by each op's :class:`VmOp` schema.
- ``has_solve_qp``: whether any node performs QP, used by the Zig build to
  decide whether to link the OSQP codegen bake.
- ``n_outputs``, ``output_offsets``, ``state_offsets``: port packing into the
  C-ABI ``shinro_step(inputs, outputs, state_out)`` buffers.

Small scalars and per-node parameter arrays stay as Zig hex floats
(``float.hex()``), which bit-exactly round-trip the f64 the tracer baked in —
the "fixed at compile time" property holds across the language boundary. The
two large numeric blobs (``const_blob`` and ``const_blob_f32``) instead ship as
raw little-endian sidecars (see above).

Usage:

    from shinro.codegen.lower_zig import lower_zig
    lower_zig(composed, out_path="src/shinro/runtime/graph_data.zig")
"""

from __future__ import annotations

import json
import os

import numpy as np

from shinro.codegen import vm_schema
from shinro.codegen.allocate import (
    LiveIntervals,
    allocate_cumulative,
    allocate_workspace,
    compute_live_intervals,
)
from shinro.codegen.compose import ComposedGraph
from shinro.codegen.ops import OP_HANDLERS
from shinro.codegen.optimize import canonicalize, fold_constants
from shinro.codegen.tracing import Graph, Node

#: The compiled VM and every C-ABI buffer are f64, so the manifest's byte
#: metrics are element counts times this.
_FLOAT_BYTES = 8
#: f32 bytes, for the manifest's f32 weight-blob metric.
_FLOAT32_BYTES = 4
# f16 and bf16 are both two bytes; bf16 ships as its u16 code because Zig has no
# bf16 type.
_FLOAT16_BYTES = 2

#: The op -> Zig VM mapping is fully schema-driven; const/input/output declare
#: their ``cst``/``inp``/``out`` renames in ``ops.py``. Only their ``aux``
#: (blob offset / input offset / port index) is computed here rather than
#: declared, because it is plumbing over the graph's port lists.


def lower_zig(
    cg: ComposedGraph,
    out_path: str = "src/shinro/runtime/graph_data.zig",
    provenance: dict | None = None,
    *,
    fold: bool = True,
    reuse: bool = True,
    weight_encoding: str = "f32",
    compute: str | None = None,
    workspace: str = "f64",
) -> None:
    """Serialize a composed graph into a Zig data table at ``out_path``.

    Also writes a deterministic JSON manifest next to it (``<stem>_manifest.json``)
    describing the compiled content — op histogram, port layout, buffer sizes,
    and the ``.solve_qp`` n_vars the graph expects. Same inputs ⇒ byte-identical
    manifest (no timestamps), so manifests are diffable audit records.

    ``provenance`` is an optional opaque dict (e.g. the config paths + hashes
    and tool versions the generator consumed) merged into the manifest under
    ``"provenance"``. It keeps the lowerer generic — the framework doesn't
    need to know what a generator records — while letting each generator pin
    exactly which inputs produced the graph.

    ``fold`` (default on) runs :func:`shinro.codegen.optimize.fold_constants`
    and :func:`shinro.codegen.optimize.canonicalize` first, so the emitted table
    and manifest describe the optimised graph while ``interpret(cg)`` — the
    oracle — still runs on the original. Both passes are bit-exact.

    ``reuse`` (default on) selects the workspace allocation scheme. With reuse,
    :func:`shinro.codegen.allocate.allocate_workspace` assigns slots by live
    interval so a node's buffer can be shared once its last consumer has run;
    with ``reuse=False`` the historical cumulative layout is emitted instead
    (one slot per node, never freed). The node table is byte-identical either
    way — only ``buf_len`` and ``offsets`` differ — so the two schemes can be
    built and diffed against each other as a differential test.

    ``workspace`` is the element type of the VM's working buffer (and therefore
    the activation type of every non-island op). ``"f64"`` (default) reproduces
    the kernel that shipped before the knob existed, byte for byte. A narrow
    workspace forces ``compute`` to match it — see docs/runtime-narrow-vm.md —
    because a contraction round-tripping through f64 would pay exactly the
    conversions the narrow buffer is meant to remove.
    """
    if fold:
        cg = canonicalize(fold_constants(cg))
    g = cg.graph

    # Dimensionality contract: the VM is a flat 2-D row-major machine. A
    # rank-3+ shape would silently collapse to (1, 1) in _rows_cols — one f64
    # slot for a whole tensor, every downstream node misaligned, exit 0,
    # garbage everywhere. Refuse loudly instead.
    for i, node in enumerate(g.nodes):
        if len(node.shape) > 2:
            raise ValueError(
                f"node {i} ({node.op}) has rank-{len(node.shape)} shape "
                f"{tuple(node.shape)} — the lowered VM supports 1-D and 2-D "
                f"tensors only"
            )

    # Every registered op must declare its lowering schema (register_op requires
    # it); assert it here too so a hand-populated registry fails loudly rather
    # than emitting an op the VM could mis-lower.
    missing = vm_schema.missing_schemas(OP_HANDLERS)
    if missing:
        raise ValueError(
            "ops registered without a VmOp lowering schema: "
            + ", ".join(sorted(missing))
            + " — declare vm=VmOp(...) in @register_op"
        )

    # --- buffer layout: slot reuse by live interval (issue #35) ---
    # Liveness is computed on the *optimized* graph (after fold + DCE above), so
    # dead nodes hold no slot. ``reuse=False`` keeps the historical cumulative
    # layout for the differential test; the node table is identical either way.
    live = compute_live_intervals(g, float_bytes=WORKSPACE_BYTES.get(workspace, 8))
    if reuse:
        offsets, buf_len = allocate_workspace(g, live)
    else:
        offsets, buf_len = allocate_cumulative(g)

    # --- input port packing (cg.inputs order) ---
    input_offsets: dict[str, int] = {}
    acc = 0
    for name in cg.inputs:
        input_offsets[name] = acc
        acc += _input_size(g, name)

    # --- consumers, for the f32 weight-blob decision below ---
    # node index → [(consumer node index, input position)]. Bounds the f32 path
    # to constants that only ever feed a contraction's weight operand.
    consumers: dict[int, list[tuple[int, int]]] = {}
    for ci, cnode in enumerate(g.nodes):
        for pos, src in enumerate(cnode.inputs):
            consumers.setdefault(int(src), []).append((ci, pos))

    # --- narrow workspace: constants move into the workspace ---
    # `const_blob` is f64 (and the narrow weight blobs carry their own codec), so a
    # constant read through the generic operand path (`node_input_at`) would have
    # the wrong element once the workspace narrows. Rather than convert per read,
    # give those constants a slot and materialise them once per tick: under a
    # narrow workspace a constant that participates in arithmetic *is* workspace
    # data. A contraction weight never takes this path -- it is read through its
    # codec by `weightsAt` -- so no weight-sized blob is ever duplicated.
    #
    # Slots are appended after the live set, so with the default f64 workspace
    # nothing is allocated and `offsets`/`buf_len` are byte-for-byte unchanged.
    cst_slots = [0] * len(g.nodes)
    # `.get`, not `[...]`: the workspace validation is below (it needs the graph
    # folded first), so an invalid element must reach that error with its reason
    # attached rather than dying here as a bare KeyError on the bytes table.
    # `compute_live_intervals` above already reads it the same way.
    if WORKSPACE_BYTES.get(workspace, 8) != 8:
        extra = 0
        for _i, _node in enumerate(g.nodes):
            # "const" is the graph op; "cst" is the *encoded* op _encode_node
            # returns, which does not exist yet at this point.
            if _node.op != "const":
                continue
            if _is_contraction_weight(_i, _node, consumers, g):
                continue
            cst_slots[_i] = buf_len + extra  # 0 sentinel: no slot, read the blob
            extra += int(np.prod(_node.shape)) if _node.shape else 1
        buf_len += extra


    # Which storage encoding each const got, and the int8 scales. A const stays on
    # the f64 blob unless its consumers are one of the five arms that can read a
    # narrow weight (and, for f32, unless it is f32-exact — that path promises no
    # loss). The resulting tag rides in the emitted `qtag` table, so the VM picks
    # the codec at comptime and one graph instantiates one kernel per encoding.
    # See _weight_tags for the eligibility and coherence rules.
    tags, scales, zeros = _weight_tags(g, consumers, weight_encoding)

    # --- output port packing: separate zero-indexed offsets per buffer ---
    # `outputs` and `state_out` are separate C-ABI buffers, so each needs its
    # own cumulative offset table starting at 0.
    output_offsets: list[int] = []
    acc = 0
    for name in cg.outputs:
        output_offsets.append(acc)
        acc += _output_size(g, name)
    state_offsets: list[int] = []
    acc = 0
    for name in cg.state_outputs:
        state_offsets.append(acc)
        acc += _output_size(g, name)

    if compute is not None and compute not in _COMPUTE_DOMAINS:
        raise ValueError(
            f"unknown compute domain {compute!r} — expected one of {', '.join(_COMPUTE_DOMAINS)}"
        )
    if workspace not in _WORKSPACE_ELEMS:
        raise ValueError(
            f"unknown workspace element {workspace!r} — expected one of "
            f"{', '.join(_WORKSPACE_ELEMS)} (bf16 is refused: Zig has no bf16 type, so "
            f"the buffer would be []u16 and every elementwise op would decode; i8 is "
            f"refused: a per-tick activation scale cannot ride in a comptime type)"
        )
    # An absent compute domain follows the workspace: the activation arrives in
    # the workspace element, so that is what the contraction multiplies in. A
    # graph with an f64 workspace keeps its own default, which is the shipped
    # behaviour and byte-identical to it.
    if compute is None:
        compute = workspace
    if workspace != "f64" and compute != workspace:
        raise ValueError(
            f"workspace={workspace!r} forces compute={workspace!r} (or an absent "
            f"compute, which inherits it) — got compute={compute!r}. A contraction "
            f"that rounds into {compute} and back to {workspace} pays the round-trip "
            f"the narrow workspace exists to remove"
        )

    # --- schema-driven bake: collect per-op tables + encode every node ---
    # The tables are pre-seeded with every schema-declared name so a table is
    # always emitted (empty when the graph has no such node), matching the
    # hand-written emitter's behaviour. The node encodings are the single source
    # of truth consumed by both the emitted table and the manifest.
    const_blob: list[float] = []
    const_blob_f32: list[float] = []
    const_blob_f16: list[float] = []
    const_blob_bf16: list[int] = []
    const_blob_q8: list[int] = []
    tables: dict[str, list[float]] = {name: [] for name in vm_schema.table_names()}
    encodings: list[tuple[str, int]] = [
        _encode_node(
            g, i, node, tags, scales, zeros, input_offsets, cg, tables,
            const_blob, const_blob_f32, const_blob_f16, const_blob_bf16, const_blob_q8,
        )
        for i, node in enumerate(g.nodes)
    ]

    lines: list[str] = []
    lines.append("// Generated by shinro.codegen.lower_zig — DO NOT EDIT.")
    lines.append("// A ComposedGraph serialized as a comptime data table.")
    # The embedded numeric blobs below are reinterpreted in place through an
    # align(1) pointer, so the generated file needs no std at all.
    lines.append("")
    lines.append("pub const Op = enum {")
    enum_names = _op_enum_names()
    for k in range(0, len(enum_names), 6):
        lines.append("    " + ", ".join(enum_names[k : k + 6]) + ",")
    lines.append("};")
    lines.append("")
    lines.append("pub const Node = struct {")
    lines.append("    op: Op,")
    lines.append("    inputs: []const usize,")
    lines.append("    rows: usize,")
    lines.append("    cols: usize,")
    lines.append("    aux: usize,")
    lines.append("    vec: bool,")
    lines.append("};")
    lines.append("")
    lines.append(f"pub const buf_len = {buf_len};")
    # Per-node workspace slot for a baked constant, or 0 when it has none and is
    # read straight from `const_blob` (always the case at the f64 workspace).
    lines.append("pub const cst_slot = [_]usize{")
    lines.append("    " + ", ".join(str(s) for s in cst_slots) + ",")
    lines.append("};")
    # The Zig build reads this flag and links the OSQP solver only when needed.
    lines.append("pub const has_solve_qp = " + ("true" if any(n.op == "solve_qp" for n in g.nodes) else "false") + ";")
    lines.append(f"pub const n_outputs = {len(cg.outputs)};")
    lines.append("")
    lines.append("pub const offsets = [_]usize{")
    lines.append("    " + ", ".join(str(o) for o in offsets) + ",")
    lines.append("};")
    lines.append("")
    lines.append("pub const nodes = [_]Node{")
    for i, node in enumerate(g.nodes):
        vm_op, aux = encodings[i]
        lines.append("    " + _node_line(node, vm_op, aux) + ",")
    lines.append("};")
    lines.append("")
    # --- weight storage encoding, one entry per node ---
    # Dense and indexed by node, so a consumer can ask "what encoding did input 1
    # get?" with a bare node index and no lookup table. `f64` covers every node
    # that is not a narrow constant, including all non-const nodes, so the tables
    # are always exactly `nodes.len` long and `qtag[wi]` can never be an
    # out-of-bounds read in the VM.
    # The *compute* domain: which type the contractions multiply in. One value
    # per graph, not per node — it is an arithmetic policy, not a storage format.
    # The accumulator follows one notch wider, derived in `linalg.Act`.
    lines.append("pub const Compute = enum { f64, f32, f16, bf16, i8 };")
    lines.append(f"pub const act: Compute = .{compute};")
    lines.append("")
    # The workspace element: what the VM's buffer holds and what every non-island
    # arm reads and writes. One value per graph, like `act`, and `f64` is the
    # shipped kernel. `bf16`/`i8` are absent by design, not by omission — see
    # WORKSPACE_ELEMS.
    lines.append("pub const Ws = enum { f64, f32, f16 };")
    lines.append(f"pub const ws: Ws = .{workspace};")
    lines.append("")
    lines.append("pub const QTag = enum { f64, f32, f16, bf16, q8, q8a, q8x8, q8c };")
    lines.append("")
    lines.append(
        "pub const qtag = [_]QTag{"
        + " ".join(f".{tags.get(i, 'f64')}," for i in range(len(g.nodes)))
        + "};"
    )
    lines.append(
        "pub const scale_of = [_]f64{"
        + _zig_floats([scales.get(i, 1.0) for i in range(len(g.nodes))])
        + "};"
    )
    # Affine int8 needs the code that means 0.0 as well as the step; symmetric
    # encodings carry 0.0 and never read it (`finish` branches on `affine`).
    lines.append(
        "pub const zero_of = [_]f64{"
        + _zig_floats([zeros.get(i, 0.0) for i in range(len(g.nodes))])
        + "};"
    )
    lines.append("")
    # --- baked numeric blobs → raw sidecars + @embedFile ---
    # Both blobs leave the generated source: the f64 constants (NN biases,
    # estimator gains, state matrices, ...) and the f32 contraction weights.
    # They ship as raw little-endian .bin sidecars next to this file and are
    # embedded at compile time, so the .so stays self-contained while the .zig
    # stays small. A blob that is empty (no f64 constants, or an all-f64 graph
    # with no f32 weights) keeps its empty literal and writes no sidecar; a
    # stale sidecar from a previous lowering of a different graph is removed so
    # nothing dangles.
    #
    # Embed as a POINTER to the bytes, never as an array value. The obvious
    # spelling --
    #     const _consts: [N]u8 align(@alignOf(f64)) = @embedFile(...).*;
    #     pub const const_blob: []const f64 = bytesAsSlice(f64, &_consts);
    # -- makes the compiler materialise an N-element comptime value, which for
    # resnet18's 89 MB const blob SEGVs zig 0.16 outright (deterministic, ~2.0 GB
    # RSS, ~29 s, regardless of host memory, Debug or ReleaseFast) and costs ~29 s
    # vs 3 s even for graphs that survive. So the bytes are reinterpreting in place
    # instead, and the pointee is declared `align(1)`: @embedFile carries no
    # alignment guarantee (measured: the blob lands at addr % 8 == 1..6 depending
    # on the build), so promising align(8) through an @alignCast would be a lie
    # that LLVM may answer with an aligned vector move and a fault. The VM's read
    # path takes `[]align(1) const f64` for exactly this reason: honest unaligned
    # loads, correct on every target, and the elementwise address arithmetic
    # LLVM already emitted is unchanged.
    out_dir = os.path.dirname(out_path)
    stem = os.path.splitext(os.path.basename(out_path))[0]
    consts_bin = f"{stem}_consts.bin"
    weights_bin = f"{stem}_weights.bin"
    if const_blob:
        raw = np.asarray(const_blob, dtype="<f8").tobytes(order="C")
        with open(os.path.join(out_dir, consts_bin), "wb") as f:
            f.write(raw)
        lines.append(f'const _consts_bytes = @embedFile("{consts_bin}");')
        lines.append(
            f"const _consts: *align(1) const [{len(const_blob)}]f64 = @ptrCast(_consts_bytes);"
        )
        lines.append("pub const const_blob: []align(1) const f64 = _consts;")
    else:
        _remove_stale(out_dir, consts_bin)
        lines.append("pub const const_blob = [_]f64{};")
    if const_blob_f32:
        raw = np.asarray(const_blob_f32, dtype=np.float64).astype("<f4").tobytes(order="C")
        with open(os.path.join(out_dir, weights_bin), "wb") as f:
            f.write(raw)
        lines.append(f'const _weights_bytes = @embedFile("{weights_bin}");')
        lines.append(
            f"const _weights: *align(1) const [{len(const_blob_f32)}]f32 = @ptrCast(_weights_bytes);"
        )
        lines.append("pub const const_blob_f32: []align(1) const f32 = _weights;")
    else:
        _remove_stale(out_dir, weights_bin)
        lines.append("pub const const_blob_f32 = [_]f32{};")

    # The quantized weight blobs follow the same discipline as the two above: a raw
    # little-endian sidecar, embedded as a POINTER (never an array value) with an
    # align(1) pointee, because @embedFile promises no alignment. Each encoding has
    # its own file so its element type is unambiguous.
    blob_specs = [
        ("f16", const_blob_f16, "<f2", "f16", np.asarray(const_blob_f16, dtype="<f2")),
        ("bf16", const_blob_bf16, "<u2", "u16", np.asarray(const_blob_bf16, dtype="<u2")),
        ("q8", const_blob_q8, "i1", "i8", np.asarray(const_blob_q8, dtype="i1")),
    ]
    stems = {
        "f16": f"{stem}_weights16.bin",
        "bf16": f"{stem}_weights_bf16.bin",
        "q8": f"{stem}_weights_q8.bin",
    }
    view_names = {"f16": "const_blob_f16", "bf16": "const_blob_bf16", "q8": "const_blob_q8"}
    for enc, vals, dtype, zig_t, _arr in blob_specs:
        bin_name = stems[enc]
        if vals:
            with open(os.path.join(out_dir, bin_name), "wb") as f:
                f.write(np.asarray(vals).astype(dtype).tobytes(order="C"))
            lines.append(f'const _{enc}_bytes = @embedFile("{bin_name}");')
            lines.append(
                f"const _{enc}: *align(1) const [{len(vals)}]{zig_t} = @ptrCast(_{enc}_bytes);"
            )
            lines.append(f"pub const {view_names[enc]}: []align(1) const {zig_t} = _{enc};")
        else:
            _remove_stale(out_dir, bin_name)
            lines.append(f"pub const {view_names[enc]} = [_]{zig_t}{{}};")
    lines.append("")
    # Per-op f64 scalar/array tables, declared unconditionally (empty when the
    # graph has no node of that op). The VM only references a table from the
    # switch arm of its op, which is comptime-skipped when absent.
    for name, vals in tables.items():
        lines.append(f"pub const {name} = [_]f64{{" + _zig_floats(vals) + "};")
    lines.append("pub const output_offsets = [_]usize{" + ", ".join(str(o) for o in output_offsets) + "};")
    lines.append("pub const state_offsets = [_]usize{" + ", ".join(str(o) for o in state_offsets) + "};")
    lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    manifest = _graph_manifest(
        cg,
        buf_len,
        len(const_blob),
        len(const_blob_f32),
        offsets,
        encodings,
        input_offsets,
        live,
        workspace=workspace,
        ws_bytes=WORKSPACE_BYTES[workspace],
    )
    manifest["weight_encoding"] = weight_encoding
    manifest["nodes_quantized"] = len(tags)
    manifest["const_blob_f16_len"] = len(const_blob_f16)
    manifest["const_blob_f16_bytes"] = len(const_blob_f16) * _FLOAT16_BYTES
    manifest["const_blob_bf16_len"] = len(const_blob_bf16)
    manifest["const_blob_bf16_bytes"] = len(const_blob_bf16) * _FLOAT16_BYTES
    manifest["const_blob_q8_len"] = len(const_blob_q8)
    manifest["const_blob_q8_bytes"] = len(const_blob_q8)
    if provenance:
        manifest["provenance"] = provenance
    manifest_path = os.path.splitext(out_path)[0] + "_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


# ─── node encoding (schema-driven) ───────────────────────────────────────────


def _encode_node(
    g: Graph,
    i: int,
    node: Node,
    tags: dict[int, str],
    scales: dict[int, float],
    zeros: dict[int, float],
    input_offsets: dict[str, int],
    cg: ComposedGraph,
    tables: dict[str, list[float]],
    const_blob: list[float],
    const_blob_f32: list[float],
    const_blob_f16: list[float],
    const_blob_bf16: list[int],
    const_blob_q8: list[int],
) -> tuple[str, int]:
    """Encode one graph node as its Zig ``(vm_op, aux)`` pair.

    Port nodes (``const``/``input``/``output``) compute their own ``aux``
    (blob offset / input offset / port index). Every other op is looked up in
    the :mod:`shinro.codegen.vm_schema` registry and encoded generically:

    - scalar attrs → one ``<op>_<attr>`` table each, shared index in ``aux``;
    - flags → packed bits in ``aux`` (below the index);
    - array attrs → broadcast to the node shape, flat offset in ``aux``;
    - ``slot`` → structural selector (``attr:<name>`` / ``axis_code``).

    Args:
        g: The composed graph being serialized.
        i: Node index in ``g.nodes``.
        node: The node to encode.
        tags: Const node index → its narrow storage encoding (absent ⇒ f64).
        scales: Const node index → its int8 dequantization scale.
        input_offsets: Input port name → offset in the packed input buffer.
        cg: The composed graph (for the ``outputs``/``state_outputs`` order).
        tables: Per-op f64 tables, mutated in place (pre-seeded with all names).
        const_blob: f64 constants blob, appended in place.
        const_blob_f32: f32 contraction-weights blob, appended in place.
        const_blob_f16: f16 weight blob, appended in place.
        const_blob_bf16: bf16 weight codes, appended in place.
        const_blob_q8: int8 weight codes, appended in place.

    Returns:
        The ``(vm_op, aux)`` pair for the node.
    """
    if node.op == "const":
        vals = np.asarray(node.attrs["value"], dtype=np.float64).ravel()
        # Each encoding gets its own sidecar blob, so a node's `aux` is an element
        # offset into exactly one typed view and the VM never has to know a width
        # at runtime. A tag is only ever set for a const whose consumers can read
        # that blob (see _weight_tags), so this cannot strand a value.
        tag = tags.get(i, "f64")
        if tag == "f32":
            off = len(const_blob_f32)
            const_blob_f32.extend(vals.tolist())
            return "cst_f32", off
        if tag == "f16":
            off = len(const_blob_f16)
            const_blob_f16.extend(_quantize_f16(vals).tolist())
            return "cst_f16", off
        if tag == "bf16":
            off = len(const_blob_bf16)
            const_blob_bf16.extend(int(x) for x in _quantize_bf16(vals))
            return "cst_bf16", off
        if tag in ("q8", "q8a", "q8x8"):
            # `q8x8` is the same *storage* as `q8` — same blob, same codes, same
            # scale — and differs only in what the kernel does with it (an int8
            # activation and an i32 interior). The op therefore stays `cst_q8`;
            # the distinction lives in `qtag`, which is what `codecAt` reads.
            off = len(const_blob_q8)
            codes = (_quantize_int8_affine(vals, scales[i], zeros[i]) if tag == "q8a"
                     else _quantize_int8(vals, scales[i]))
            const_blob_q8.extend(int(x) for x in codes)
            return "cst_q8", off
        if tag == "q8c":
            # One step per output channel. The codes are the same blob the other
            # int8 encodings use; the steps are appended **after** them as raw
            # little-endian f64, so a per-channel weight stays one blob and the
            # graph schema needs no table. `lower.zig`'s `chanScalesAt` slices that
            # tail with an align(1) pointer — byte storage carries no alignment
            # promise, so it must not claim one.
            off = len(const_blob_q8)
            rows = _per_channel_scales(vals, tuple(node.shape))
            per_row = _quantize_int8_rows(vals, rows)
            const_blob_q8.extend(int(x) for x in per_row)
            const_blob_q8.extend(
                int(x)
                for x in np.frombuffer(np.asarray(rows, dtype="<f8").tobytes(), dtype=np.int8)
            )
            return "cst_q8", off
        off = len(const_blob)
        const_blob.extend(vals.tolist())
        return "cst", off
    if node.op == "input":
        return "inp", input_offsets[node.attrs["name"]]
    if node.op == "output":
        name = node.attrs["name"]
        if name in cg.outputs:
            return "out", cg.outputs.index(name)
        return "out", len(cg.outputs) + cg.state_outputs.index(name)

    spec = vm_schema.get_vm_op(node.op)
    vm_name = spec.vm_name or node.op

    if spec.array_attrs:
        # Array attrs (only clip's lo/hi). A scalar bound — the common case by far
        # (ReLU6 is 0.0/6.0) — is stored ONCE per node and broadcast by the VM;
        # only a genuinely non-scalar bound is expanded to the output shape. Aux
        # packs `((table_index << 1) | scalar)` below any flag bits.
        #
        # Expanding a scalar instead costs one f64 literal per output element:
        # mobilenetv2's 35 Clip nodes came to 12.2M values per bound, i.e. a
        # 93 MiB clip_blob and a 186 MiB graph_data.zig whose longest line was
        # 134 MB — large enough to thrash tree-sitter and zls on open. The values
        # were identical; only the storage was pathological.
        raw0 = np.asarray(node.attrs[spec.array_attrs[0]], dtype=np.float64)
        scalar = raw0.size == 1 and all(
            np.asarray(node.attrs[a], dtype=np.float64).size == 1 for a in spec.array_attrs
        )
        idx = len(tables.setdefault(f"{node.op}_{spec.array_attrs[0]}", []))
        for attr in spec.array_attrs:
            raw = np.asarray(node.attrs[attr], dtype=np.float64)
            if scalar:
                vals = raw.ravel()
            else:
                try:
                    vals = np.broadcast_to(raw, node.shape).ravel()
                except ValueError as exc:
                    raise ValueError(
                        f"{node.op} node {i}: {attr!r} bound shape {raw.shape} cannot "
                        f"broadcast against shape {node.shape}"
                    ) from exc
            tables.setdefault(f"{node.op}_{attr}", []).extend(vals.tolist())
        packed = (idx << 1) | (1 if scalar else 0)
        return vm_name, (packed << len(spec.flags)) | _flag_bits(node, spec)

    if spec.attrs:
        idx = len(tables.setdefault(f"{node.op}_{spec.attrs[0].name}", []))
        for a in spec.attrs:
            tables.setdefault(f"{node.op}_{a.name}", []).append(float(node.attrs.get(a.name, a.default)))
        # alpha/beta are baked into <op>_<attr> (index = aux >> nflags); the flag
        # bits ride in the low bits — the gemm transB pattern generalized.
        return vm_name, (idx << len(spec.flags)) | _flag_bits(node, spec)

    if spec.flags:
        return vm_name, _flag_bits(node, spec)

    if spec.slot == "none":
        return vm_name, 0
    if spec.slot == "axis_code":
        axis = node.attrs.get("axis")
        return vm_name, 0 if axis is None else int(axis) + 1
    if spec.slot.startswith("attr:"):
        return vm_name, int(node.attrs.get(spec.slot[len("attr:") :], 0))
    raise ValueError(f"unknown slot source {spec.slot!r} for op {node.op!r}")


def _flag_bits(node: Node, spec: vm_schema.VmOp) -> int:
    """Pack a schema's bool attrs into a bitfield (declaration order, bit 0 first)."""
    bits = 0
    for k, name in enumerate(spec.flags):
        if bool(node.attrs.get(name, False)):
            bits |= 1 << k
    return bits


def _op_enum_names() -> list[str]:
    """Derive the emitted Zig ``Op`` enum from the registry.

    Includes the structural port variants (``cst``/``cst_f32``/``cst_f16``/
    ``cst_bf16``/``cst_q8``/``inp``/``out``) and every registered op's VM name
    (renamed ops included). This is what makes adding an op turnkey: the enum can
    never drift from the registered set, and a missing ``lower.zig`` switch arm
    fails the Zig build with an exhaustive-switch error rather than silently
    mis-lowering.

    The quantized constants are *storage selectors*, not ops: they name which
    sidecar blob a const node's bytes live in, and they never reach the
    interpreter or the composed graph. They stay out of ``OP_HANDLERS`` for that
    reason — :func:`_encode_node` is the only producer.
    """
    structural = ["cst", "cst_f32", "cst_f16", "cst_bf16", "cst_q8"]
    names = set(structural[1:])
    for op in OP_HANDLERS:
        names.add(vm_schema.vm_op_name(op))
    return structural + sorted(n for n in names if n not in structural)


def _node_line(node: Node, vm_op: str, aux: int) -> str:
    """Render one node as a Zig ``Node`` struct literal."""
    rows, cols = _rows_cols(node.shape)
    inputs = "&.{" + ", ".join(str(x) for x in node.inputs) + "}"
    vec = str(len(node.shape) == 1).lower()
    return f".{{ .op = .{vm_op}, .inputs = {inputs}, .rows = {rows}, .cols = {cols}, .aux = {aux}, .vec = {vec} }}"


# ─── manifest ───────────────────────────────────────────────────────────────


def _graph_manifest(
    cg: ComposedGraph,
    buf_len: int,
    const_blob_len: int,
    const_blob_f32_len: int,
    offsets: list[int],
    encodings: list[tuple[str, int]],
    input_offsets: dict[str, int],
    live: LiveIntervals,
    *,
    workspace: str = "f64",
    ws_bytes: int = 8,
) -> dict:
    """Build the deterministic graph manifest for a composed graph.

    Describes what the compiled ``.so`` contains (the node table the VM
    executes): op histogram, the ordered node list (dual Python/Zig op names,
    wiring, shape, buffer offset, aux), the C-ABI port layout, buffer sizes,
    whether the graph contains a ``.solve_qp`` node, and, when present, the
    n_vars that node expects. No timestamps — the manifest is a pure function
    of the graph, so identical inputs produce identical bytes.

    Args:
        cg: The composed graph being serialized.
        buf_len: Total f64 buffer size for one step.
        const_blob_len: Number of f64s in the baked constants blob.
        const_blob_f32_len: Number of f32s in the baked contraction weights.
        offsets: Per-node buffer offset (node ``i`` owns ``rows*cols`` f64s at
            ``buf[offsets[i]..]``).
        encodings: Per-node ``(vm_op, aux)`` pairs from :func:`_encode_node`.
        input_offsets: Maps input port name → offset into the packed input
            buffer.
        live: The graph's live intervals, for the workspace lower-bound report.
        workspace: The workspace element type (``f64`` / ``f32`` / ``f16``), the
            arithmetic the VM runs. Reported as ``workspace`` and as
            ``float_type`` so a deployment record names the type it was built for.
        ws_bytes: Bytes per workspace element. Only the *workspace* figures scale
            with it — the C-ABI ports are host ``double`` and the baked blobs keep
            their own element widths, so ``input_bytes``/``const_blob_bytes``
            etc. are deliberately left on f64.

    Returns:
        A JSON-serializable dict (keys sorted for stable output).
    """
    g = cg.graph
    op_histogram: dict[str, int] = {}
    for node in g.nodes:
        op_histogram[node.op] = op_histogram.get(node.op, 0) + 1

    def _port(name: str) -> dict:
        for node in g.nodes:
            if node.op == "output" and node.attrs["name"] == name:
                return {"name": name, "shape": list(node.shape), "bytes": _size(node.shape) * _FLOAT_BYTES}
        raise KeyError(f"output port '{name}' not found in graph")

    solve_qp = None
    for node in g.nodes:
        if node.op == "solve_qp":
            solve_qp = {"expected_n_vars": _size(node.shape)}
            break

    nodes = []
    for i, node in enumerate(g.nodes):
        vm_op, aux = encodings[i]
        rows, cols = _rows_cols(node.shape)
        nodes.append(
            {
                "i": i,
                "op": node.op,
                "vm_op": vm_op,
                "inputs": list(node.inputs),
                "rows": rows,
                "cols": cols,
                "offset": offsets[i],
                "aux": aux,
            }
        )

    # Size metrics. Element counts above; byte figures here, because the three
    # sizes that matter to a deployment differ by orders of magnitude: the
    # C-ABI buffers the host packs per tick, the VM's stack buffer
    # (`buf: [buf_len]f64`), and the baked blobs. Recorded in the manifest so
    # every graph self-reports them (the audit trail already carried buf_len).
    input_bytes = sum(_input_size(g, n) for n in cg.inputs) * _FLOAT_BYTES
    output_bytes = sum(_output_size(g, n) for n in cg.outputs) * _FLOAT_BYTES
    state_bytes = sum(_output_size(g, n) for n in cg.state_outputs) * _FLOAT_BYTES
    # clip_blob_len counts one bound's elements (lo == hi in length); the VM
    # bakes both, so the byte figure doubles it. A scalar bound occupies a single
    # slot for the whole node (see _encode_node), so it counts 1 rather than the
    # node's element count.
    clip_blob_len = 0
    for n in g.nodes:
        if n.op != "clip":
            continue
        if all(np.asarray(n.attrs[a], dtype=np.float64).size == 1 for a in ("lo", "hi")):
            clip_blob_len += 1
        else:
            clip_blob_len += _size(n.shape)

    return {
        # `float_type` names the arithmetic the artifact runs; with a narrow
        # workspace that is no longer f64, so it follows the knob. The build
        # manifest (build.zig) reads the emitted `ws` for the same value.
        "float_type": workspace,
        "workspace": workspace,
        "workspace_element_bytes": ws_bytes,
        "buf_len": buf_len,
        "buf_bytes": buf_len * ws_bytes,
        # The allocation audit (issue #35): ``max_live_bytes`` is the widest live
        # cross-section — the provable lower bound for any workspace — and
        # ``buf_bytes / max_live_bytes`` is how far this layout sits above it.
        # Reported for both allocation schemes, so a cumulative build shows a
        # ratio > 1 while a reuse build lands at 1.0 (equal-sized buffers) or
        # just above it. Zero for a graph with no workspace-hungry nodes.
        "max_live_len": live.max_live_elements,
        "max_live_bytes": live.max_live_bytes,
        "workspace_reuse_ratio": (
            round(buf_len * ws_bytes / live.max_live_bytes, 6) if live.max_live_bytes else 0.0
        ),
        "const_blob_len": const_blob_len,
        "const_blob_bytes": const_blob_len * _FLOAT_BYTES,
        "const_blob_f32_len": const_blob_f32_len,
        "const_blob_f32_bytes": const_blob_f32_len * _FLOAT32_BYTES,
        "clip_blob_len": clip_blob_len,
        "clip_blob_bytes": 2 * clip_blob_len * _FLOAT_BYTES,
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "state_bytes": state_bytes,
        "has_solve_qp": solve_qp is not None,
        "nodes_total": len(g.nodes),
        "nodes": nodes,
        "ops": sorted(op_histogram),
        "op_histogram": op_histogram,
        "inputs": [
            {"name": n, "shape": list(_input_shape(g, n)), "bytes": _input_size(g, n) * _FLOAT_BYTES} for n in cg.inputs
        ],
        "outputs": [_port(n) for n in cg.outputs],
        "state_outputs": [_port(n) for n in cg.state_outputs],
        "solve_qp": solve_qp,
    }


def _input_shape(g: Graph, name: str) -> tuple[int, ...]:
    """Return the shape of the ``input`` port named ``name``."""
    for node in g.nodes:
        if node.op == "input" and node.attrs["name"] == name:
            return node.shape
    raise KeyError(f"input port '{name}' not found in graph")


# ─── helpers ───────────────────────────────────────────────────────────────


def _input_size(g: Graph, name: str) -> int:
    """Return the flat element count of the ``input`` port named ``name``.

    Args:
        g: The graph being serialized.
        name: The input port name.

    Returns:
        The number of f64s the port occupies in the packed input buffer.

    Raises:
        KeyError: If no ``input`` node with that name exists in the graph.
    """
    for node in g.nodes:
        if node.op == "input" and node.attrs["name"] == name:
            return _size(node.shape)
    raise KeyError(f"input port '{name}' not found in graph")


def _output_size(g: Graph, name: str) -> int:
    """Return the number of f64s an ``output`` port occupies in its C-ABI buffer.

    Args:
        g: The graph being serialized.
        name: The output port name.

    Returns:
        The element count the port takes in the packed ``outputs`` or
        ``state_out`` buffer.

    Raises:
        KeyError: If no output node with that name exists in the graph.
    """
    for node in g.nodes:
        if node.op == "output" and node.attrs["name"] == name:
            return _size(node.shape)
    raise KeyError(f"output port '{name}' not found in graph")


def _size(shape: tuple[int, ...]) -> int:
    """Return the total element count for a shape (empty shape counts as 1)."""
    if not shape:
        return 1
    out = 1
    for d in shape:
        out *= d
    return out


def _rows_cols(shape: tuple[int, ...]) -> tuple[int, int]:
    """Map a graph shape to Zig VM ``rows``/``cols`` (2D → as-is, 1D → (n, 1), else (1, 1))."""
    if len(shape) == 2:
        return shape[0], shape[1]
    if len(shape) == 1:
        return shape[0], 1
    return 1, 1


def _zig_float(x: float) -> str:
    """Format an f64 as a Zig hex float literal (bit-exact round-trip).

    ``float.hex()`` emits the exact binary representation numpy stored, so
    the "fixed at compile time" property holds across the language boundary.
    """
    return float(x).hex()


def _zig_floats(vals: list[float]) -> str:
    """Format a list of f64s as a comma-separated Zig hex-float literal."""
    return ", ".join(_zig_float(x) for x in vals)


def _remove_stale(directory: str, name: str) -> None:
    """Delete a sidecar left by a previous lowering of a different graph."""
    path = os.path.join(directory, name)
    if os.path.exists(path):
        os.remove(path)


# ─── weight storage encodings ────────────────────────────────────────────────
#
# Tier 1 quantizes **storage only**: the weight bytes are baked narrower, the
# arithmetic stays f64 at the port. Which encoding a const got is a build-time
# decision recorded in the emitted ``qtag`` table, and ``lower.zig`` maps that tag
# to a comptime codec (see docs/runtime-quant-codec.md) — so a graph that uses one
# encoding instantiates one kernel and the others are dead-code-eliminated.
#
# The tag names match the emitted ``QTag`` enum members.

# Which type a contraction multiplies in. `f64` is the ordinary path and emits
# byte-for-byte what the runtime did before this existed; `f32`/`f16`/`bf16` round
# the activation into that domain and accumulate one notch wider (always `f32`);
# `i8` is the integer interior. A domain narrower than the storage is allowed on
# purpose — it is a compute policy, not a packing step.
COMPUTE_DOMAINS = ("f64", "f32", "f16", "bf16", "i8")

WEIGHT_ENCODINGS = ("f64", "f32", "f16", "bf16", "q8", "q8a", "q8x8", "q8c")

# The element type of the VM's working buffer. `f64` is the default and emits
# byte-for-byte the kernel that shipped before the knob existed. `bf16` is
# refused (Zig has no bf16 type, so the buffer would be []u16 and every
# elementwise op would decode and re-encode per element) and `i8` is refused (a
# per-tick activation scale cannot ride in a comptime type, which is the design's
# own limit) — both are named, with their reason, in the refusal. See
# docs/runtime-narrow-vm.md.
#
# Derived from the bytes table rather than listed a second time: one of the two
# was missing an entry and a bare `WORKSPACE_BYTES[workspace]` therefore raised
# KeyError before the refusal below could name the problem. Same reasoning as
# `_COMPUTE_DOMAINS` — a hand-maintained duplicate drifts silently.

#: Bytes per workspace element, for the RAM figures the manifest reports. Only the
#: workspace scales with this: the C-ABI ports and the baked blobs stay f64.
WORKSPACE_BYTES = {"f64": 8, "f32": 4, "f16": 2}

#: The accepted elements, in the order the refusal message lists them.
WORKSPACE_ELEMS = tuple(WORKSPACE_BYTES)

# Module-private aliases: the knobs are validated here and by the scenario spec,
# and two hand-maintained lists would drift silently.
_COMPUTE_DOMAINS = COMPUTE_DOMAINS
_WEIGHT_ENCODINGS = WEIGHT_ENCODINGS
_WORKSPACE_ELEMS = WORKSPACE_ELEMS

# f16 is IEEE binary16: max finite 65504, and the smallest normal is 6.1e-5.
# Anything outside the finite range is refused rather than allowed to become inf,
# and a value that would land in the subnormals is allowed (it costs precision,
# not correctness).
_F16_MAX = 65504.0

# bf16 rounding is round-to-nearest-even on the truncation of f32's low 16 mantissa
# bits. Doing it in one integer expression is the standard trick and, unlike
# numpy's float16 cast, has no dependency on a dtype numpy may not provide.
_BF16_ROUND = 0x7FFF


def _is_contraction_weight(
    node_index: int,
    node: Node,
    consumers: dict[int, list[tuple[int, int]]],
    g: Graph,
) -> bool:
    """Whether a constant is only ever read as a contraction's weight operand.

    Bounds the mixed-storage paths to the five VM arms that can consume a narrow
    weight — ``gemm``'s B (input position 1), ``conv``'s weight (position 1), and a
    recurrent cell's W/R (positions 1/2) — so no other arm can ever see a
    non-f64 constant. A cell's bias B (position 3) deliberately stays on the f64
    blob: it is tiny.

    A cell's W and R are two separate constants, so each carries its own codec
    (``la.Cells(CW, CR)``) and its own scale — that is what lets a cell quantize its
    two matrices independently, with different ranges.
    """
    uses = consumers.get(node_index)
    if not uses:
        return False
    for ci, pos in uses:
        cop = g.nodes[ci].op
        # "conv", not the pre-pooling "conv1d": the op name here is the
        # registered graph op, and reading it wrong left the f32 conv weight on the
        # f64 blob — so ``lower.zig``'s mixed-dtype .conv arm was unreachable and
        # the weight-halving the seam exists for never happened.
        if cop in ("gemm", "conv") and pos == 1:
            continue
        if cop in ("lstm", "gru", "rnn") and pos in (1, 2):
            continue
        return False
    return True


def _is_f32_weight(node_index: int, node: Node, consumers: dict[int, list[tuple[int, int]]], g: Graph) -> bool:
    """Whether a constant can be baked as f32 (the contraction-weight fast path).

    The f32 path is a *lossless* storage swap — f32 is narrower than the f64
    arithmetic but wide enough that every value round-trips exactly — so it
    demands both the consumer-position contract and f32-exactness. A lossy
    encoding (f16/bf16/int8) makes no such promise, which is why it does not test
    exactness: its error is the quantization itself.
    """
    if not _is_contraction_weight(node_index, node, consumers, g):
        return False
    vals = np.asarray(node.attrs["value"], dtype=np.float64).ravel()
    return bool(np.array_equal(vals.astype(np.float32).astype(np.float64), vals))


def _quantize_f16(vals: np.ndarray) -> np.ndarray:
    """Round to IEEE binary16. Refuses values f16 cannot hold rather than emitting inf."""
    if vals.size:
        peak = float(np.abs(vals).max())
        if not np.isfinite(peak) or peak > _F16_MAX:
            raise ValueError(
                f"f16 weight: |w|max = {peak!r} exceeds the f16 finite range "
                f"({_F16_MAX}) — lowering it would bake inf into the artifact. "
                f"Pick a scheme with more range (bf16) or rescale the weights."
            )
    return vals.astype(np.float16)


def _quantize_bf16(vals: np.ndarray) -> np.ndarray:
    """Round to bfloat16, returned as the u16 code (Zig has no bf16 type).

    Round-to-nearest-even on the truncation of f32's low 16 mantissa bits. f32's
    exponent range is kept, so unlike f16 there is no range failure to refuse.
    """
    u = vals.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = (u + _BF16_ROUND + ((u >> 16) & 1)) >> 16
    return (rounded & 0xFFFF).astype(np.uint16)


def _int8_scale(vals: np.ndarray) -> float:
    """Symmetric per-tensor scale: ``max|w| / 127``, with the all-zero guard.

    An all-zero tensor gives ``m = 0``; dividing by that scale would be inf/NaN,
    so it maps to ``scale = 1.0, q = 0`` — the only representation that decodes
    back to zero. A dead output channel or a pruned head produces exactly this.
    """
    if not vals.size:
        return 1.0
    peak = float(np.abs(vals).max())
    if not np.isfinite(peak):
        raise ValueError("int8 weight: non-finite value in the tensor")
    return peak / 127.0 if peak > 0.0 else 1.0


def _quantize_int8(vals: np.ndarray, scale: float) -> np.ndarray:
    """Symmetric int8: ``q = clamp(rint(x / s), -127, 127)``.

    Round-to-nearest-even (``np.rint``, not ``floor(x + 0.5)``, which biases every
    value up by half a step and shows up as a DC shift in a controller). The
    symmetric ``[-127, 127]`` range is what makes the error bound symmetric on both
    sides of zero; ``+/-128`` would spend one level on asymmetry.
    """
    return np.clip(np.rint(vals / scale), -127, 127).astype(np.int8)


def _int8_affine(vals: np.ndarray) -> tuple[float, float]:
    """Affine (asymmetric) int8: the step and the code that means 0.0.

    Symmetric int8 spends its range on ``[-max|w|, max|w|]``, so a tensor that is
    not centred on zero — a ReLU output projection, a bias-heavy head — pays for a
    half it never uses. Affine uses all 256 codes instead.

    The range is widened to contain zero (``[min(lo,0), max(hi,0)]``), which is what
    guarantees a representable zero point for an all-positive tensor. The offset is
    then computed in unsigned code space and reported shifted by -128, because the
    stored element is ``i8``:

        scale = span / 255
        zero_u8 = round(-lo / scale)          # 0..255, the code for 0.0
        q_u8 = clamp(rint(w / scale + zero_u8), 0, 255)

    Storing ``q = q_u8 - 128`` and ``zero = zero_u8 - 128`` leaves the kernel's
    ``w = scale * (q - zero)`` unchanged — the two -128s cancel — and keeps ``zero``
    inside ``i8``'s range for every tensor, which ``Quant`` checks at comptime.
    """
    if not vals.size:
        return 1.0, -128.0
    lo, hi = float(vals.min()), float(vals.max())
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("affine int8 weight: non-finite value in the tensor")
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo
    scale = span / 255.0 if span > 0.0 else 1.0
    return scale, float(np.rint(-lo / scale)) - 128.0


def _quantize_int8_affine(vals: np.ndarray, scale: float, zero: float) -> np.ndarray:
    """Affine int8 codes: ``q = clamp(rint(x / scale + zero), -128, 127)``.

    ``zero`` is already in signed code space, so ``x / scale + zero`` is the code
    directly. The full ``[-128, 127]`` span is available because the offset, not
    symmetry, places the range.
    """
    return np.clip(np.rint(vals / scale + zero), -128, 127).astype(np.int8)


def _is_per_channel_weight(
    node_index: int,
    node: Node,
    consumers: dict[int, list[tuple[int, int]]],
    g: Graph,
) -> bool:
    """Whether a constant can take one int8 step per **output channel**.

    A per-channel step is `scales[o]` multiplied into the result for output
    channel `o`, so the packed weight's axis 0 has to *be* the weight-row axis and
    the kernel has to be one that loops over it:

    - `conv`, in either layout. With `groups == 1` the shared and grouped blobs are
      the same matrix; with more groups the blob is `(groups*cout_s, patch_len)`
      and `conv.zig` slices the step per group (`scales[si*cout_s + o]`), which is
      exactly the row the code came from.
    - `gemm` with `transB=True`, where axis 0 is the `n` (output) axis. The other
      layout puts the output channel on axis 1.
    - not a recurrent cell: `Cells` reads its W/R through a codec with no scale
      channel, so a per-channel tag there would be read as per-tensor.

    Everything else keeps the per-tensor blob it would have had.
    """
    if not _is_contraction_weight(node_index, node, consumers, g):
        return False
    if len(tuple(node.shape)) < 2:
        return False
    for ci, _pos in consumers[node_index]:
        c = g.nodes[ci]
        if c.op == "gemm" and not c.attrs.get("transB", False):
            return False
        if c.op in ("lstm", "gru", "rnn"):
            return False
    return True


def _per_channel_scales(vals: np.ndarray, shape: tuple[int, ...]) -> list[float]:
    """One symmetric int8 step per row of axis 0 (one per output channel)."""
    rows = int(shape[0])
    if rows <= 0 or vals.size % rows:
        raise ValueError(
            f"q8c: {vals.size} values do not split into {rows} output channels"
        )
    return [_int8_scale(row) for row in vals.reshape(rows, -1)]


def _quantize_int8_rows(vals: np.ndarray, scales: list[float]) -> np.ndarray:
    """[`_quantize_int8`] row by row, each row against its own step."""
    rows = len(scales)
    m = vals.reshape(rows, -1)
    out = np.empty(m.shape, dtype=np.int8)
    for r, s in enumerate(scales):
        out[r] = _quantize_int8(m[r], s)
    return out.ravel()


def _weight_tags(
    g: Graph,
    consumers: dict[int, list[tuple[int, int]]],
    encoding: str,
) -> tuple[dict[int, str], dict[int, float], dict[int, float]]:
    """Decide the storage encoding of every const node, plus the int8 step and zero.

    Returns ``(tags, scales, zeros)``: ``tags[i]`` is one of ``_WEIGHT_ENCODINGS[1:]`` for
    a const node that gets a narrower blob (absent ⇒ f64), and ``scales[i]`` is the
    per-tensor dequantization scale (only int8 uses one). A ``q8c`` node's
    ``scales[i]`` stays 1.0 on purpose — its steps are per output channel, so they
    ride the blob (`_encode_node` writes them) and a second comptime-scale would
    multiply the result twice.

    One rule keeps ``lower.zig`` sound: **eligibility** — only the consumer positions
    the five narrow-weight arms read, so no other arm can meet a non-f64 const.

    A cell's W and R used to share one codec, which forced a coherence rule keeping
    them on the same encoding. ``la.Cells(CW, CR)`` gives each side its own, so they
    may now differ and each side's kernel type follows its own blob's tag.
    """
    if encoding not in _WEIGHT_ENCODINGS:
        raise ValueError(
            f"unknown weight encoding {encoding!r} — expected one of {', '.join(_WEIGHT_ENCODINGS)}"
        )
    if encoding == "f64":
        return {}, {}, {}

    tags: dict[int, str] = {}
    scales: dict[int, float] = {}
    zeros: dict[int, float] = {}
    for i, n in enumerate(g.nodes):
        if n.op != "const":
            continue
        if encoding == "f32":
            eligible = _is_f32_weight(i, n, consumers, g)
        elif encoding == "q8c":
            eligible = _is_per_channel_weight(i, n, consumers, g)
        else:
            eligible = _is_contraction_weight(i, n, consumers, g)
        if not eligible:
            continue
        tags[i] = encoding
        vals = np.asarray(n.attrs["value"], dtype=np.float64).ravel()
        if encoding == "q8a":
            # Affine spends the full 256 codes on a tensor that is not centred on
            # zero; symmetric int8 would pay for a range half of it never uses.
            scales[i], zeros[i] = _int8_affine(vals)
        elif encoding in ("q8", "q8x8"):
            scales[i] = _int8_scale(vals)
        elif encoding == "q8c":
            # One step per output channel; the steps themselves are written into the
            # blob by `_encode_node`, which is the only place that knows the layout.
            scales[i] = 1.0
    return tags, scales, zeros
