"""Live-interval workspace allocation for the compiled VM.

The lowered VM has no allocator: every node's output lives in a fixed slot of
one comptime-sized ``workspace`` array (``lower.zig``: ``var workspace:
[g.buf_len]f64``). This module decides those slots.

Two schemes are provided, and the choice is a *lowering* policy, not a VM
change — the emitted node table is identical either way, only ``buf_len`` and
the ``offsets`` array differ:

``allocate_cumulative``
    The historical scheme: walk the node table and append each node's slot to
    the end, never freeing. ``buf_len`` is the sum of every slot. Kept so the
    differential test can emit both schemes from the same graph.

``allocate_workspace``
    Live-interval reuse: a slot is only occupied while its value is still
    needed. Intervals are ``[def, last_use]`` over the topological node order,
    so interference is interval overlap on one timeline and the lower bound is
    the widest live cross-section. ``buf_len`` approaches that bound instead of
    the node count.

    Slots are assigned **largest first** (ties broken by definition index) into
    the lowest offset that clears every currently-conflicting buffer. Order
    matters: an in-execution-order greedy places a small early buffer at offset
    0 and then cannot fit a larger one into the hole it leaves, so it overshoots
    the bound on real graphs (the toy MLP lands at 1.375x the bound). Allocating
    by decreasing size hits the bound exactly on every graph measured so far.

Liveness is a static property of the graph — there is no profiling and no
runtime bookkeeping. It follows directly from the topological order the
composer already guarantees (every node's inputs have strictly smaller ids),
so one forward scan of the ``inputs`` lists yields every ``last_use``.

Why reuse is safe: a node's output may be aliased with an expired slot, never
with a slot that is still live. That rule is what keeps ``matmul``/``conv``/
``pool`` (which read their inputs while writing their output) correct without
any per-op knowledge in this module.

The acceptance bar from issue #35 is a *measured* one: the manifest reports
``max_live_bytes`` (the bound) next to ``buf_bytes`` (what this pass achieved),
so the gap is auditable rather than claimed. Equal-sized buffers reach the
bound exactly (interval graphs are perfect, so greedy left-edge hits the clique
number); unequal sizes are bin packing, hence the 1.25x tolerance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shinro.codegen.tracing import Graph

#: The VM's working buffer is f64 by default, so slot sizes are element counts
#: and byte figures are counts times this. A narrow workspace passes its own
#: element width to :func:`compute_live_intervals` instead of changing this
#: default, so a caller that does not ask for one keeps f64 figures.
FLOAT_BYTES = 8

#: Ops that own no workspace slot: a ``const`` node's data is baked into
#: ``const_blob`` (or ``const_blob_f32``) and read in place by its consumers.
_NO_SLOT_OPS = frozenset({"const"})


@dataclass(frozen=True)
class LiveIntervals:
    """Static liveness for one graph, computed in a single pass.

    Attributes:
        sizes: Per-node slot size in f64 elements (0 for nodes with no slot).
        has_slot: Per-node flag — whether the node owns a workspace slot.
        last_use: Per-node index of the last consumer (``i`` when the node is
            a sink). A node is live on the closed interval
            ``[def_index[i], last_use[i]]`` where ``def_index[i] == i``.
        max_live_elements: The widest live cross-section in f64 elements, i.e.
            ``max_k sum(size_i for i live at k)``. This is the lower bound any
            allocator is measured against.
        float_bytes: Bytes per workspace element, so ``max_live_bytes`` reports
            the buffer's real width. Defaults to f64.
    """

    sizes: tuple[int, ...]
    has_slot: tuple[bool, ...]
    last_use: tuple[int, ...]
    max_live_elements: int
    float_bytes: int = FLOAT_BYTES

    @property
    def max_live_bytes(self) -> int:
        """The lower bound in bytes (elements x the workspace element width)."""
        return self.max_live_elements * self.float_bytes


def _element_count(shape: tuple[int, ...]) -> int:
    """Flat element count for a shape (an empty shape counts as one scalar)."""
    if not shape:
        return 1
    return math.prod(int(d) for d in shape)


def compute_live_intervals(g: Graph, float_bytes: int = FLOAT_BYTES) -> LiveIntervals:
    """Compute ``last_use`` and the live-bytes lower bound from a graph.

    The graph must be in topological order (every input id strictly smaller
    than the consuming node's id), which :func:`shinro.codegen.compose.compose`
    and the optimizer passes preserve. One forward scan of the ``inputs`` lists
    resolves every ``last_use``; a second (cheap) sweep over a difference array
    gives the peak live bytes.

    Args:
        g: The composed graph to analyse (already constant-folded and
            dead-code-eliminated — dead nodes would otherwise hold slots).
        float_bytes: Bytes per workspace element, carried into the
            ``max_live_bytes`` figure. The default reports f64.

    Returns:
        The :class:`LiveIntervals` for the graph.

    Raises:
        ValueError: If the graph is not in topological order, or if an
            ``output`` node is used as an input (outputs copy to the C-ABI
            buffers and never write a workspace slot, so reading one as a
            value would be a lowering bug).
    """
    nodes = g.nodes
    n = len(nodes)

    sizes = [0] * n
    has_slot = [False] * n
    for i, node in enumerate(nodes):
        if node.op in _NO_SLOT_OPS:
            continue
        sizes[i] = _element_count(node.shape)
        has_slot[i] = True

    # A sink (e.g. every ``output`` node) is live only at its own position.
    last_use = list(range(n))
    for j, node in enumerate(nodes):
        for src in node.inputs:
            src = int(src)
            if src < 0 or src >= j:
                raise ValueError(
                    f"node {j} ({node.op}) consumes node {src}; the graph must be in "
                    f"topological order with every input id < the consumer id"
                )
            if nodes[src].op == "output":
                raise ValueError(
                    f"node {j} ({node.op}) consumes node {src}, which is an 'output' "
                    f"port node; output nodes copy to the C-ABI buffers and own no "
                    f"value to read"
                )
            if j > last_use[src]:
                last_use[src] = j

    # Peak live bytes via a difference array: add a slot at its def, remove it
    # the position after its last use.
    delta = [0] * (n + 1)
    for i in range(n):
        if not has_slot[i]:
            continue
        delta[i] += sizes[i]
        delta[last_use[i] + 1] -= sizes[i]
    running = 0
    peak = 0
    for k in range(n):
        running += delta[k]
        if running > peak:
            peak = running

    return LiveIntervals(
        sizes=tuple(sizes),
        has_slot=tuple(has_slot),
        last_use=tuple(last_use),
        max_live_elements=peak,
        float_bytes=float_bytes,
    )


def allocate_cumulative(g: Graph) -> tuple[list[int], int]:
    """The historical scheme: append every slot, never free (issue #35's bug).

    ``buf_len`` becomes the sum of every node output. Const nodes still receive
    their running offset for indexing uniformity, though the VM never slices
    them (they read from the baked blob).

    Args:
        g: The composed graph to lay out.

    Returns:
        ``(offsets, buf_len)`` with one offset per node and the total in f64
        elements.
    """
    offsets: list[int] = []
    total = 0
    for node in g.nodes:
        offsets.append(total)
        if node.op not in _NO_SLOT_OPS:
            total += _element_count(node.shape)
    return offsets, total


def allocate_workspace(g: Graph, live: LiveIntervals) -> tuple[list[int], int]:
    """Assign slots by live-interval reuse (largest-first, lowest-fit).

    Buffers are placed in decreasing size order, ties broken by definition
    index (so the result is deterministic). Each buffer takes the lowest offset
    at which it overlaps none of the buffers whose live intervals intersect its
    own — buffers that never coexist in time may freely share bytes.

    The offset search is a single sweep over the conflicting buffers sorted by
    offset: advance past each one until a gap at least ``size`` wide appears.
    This is the classic interval-gap search, O(c log c) per node rather than
    testing every candidate offset against every conflict.

    Why largest-first: with unequal sizes this is bin packing (NP-hard per issue
    #35), so no ordering is provably optimal. In execution order a small early
    buffer grabs offset 0 and strands a hole too narrow for the next, larger
    one; ordering by decreasing size removes that failure mode and reached the
    live-bytes bound on every graph measured (KF+LQR, toy MLP, toy LSTM, MPPI).

    Correctness rests on interval exclusion, not on per-op knowledge: two
    buffers share bytes only when their live intervals are disjoint, so a node
    never overwrites an input that is still being read (``matmul``/``conv``/
    ``pool`` write while reading) and a consumer never reads a slot that a
    later node has already reused, because the consumer executes before the
    slot's next owner's definition.

    Args:
        g: The composed graph (topological order, already optimized).
        live: The intervals from :func:`compute_live_intervals` for ``g``.

    Returns:
        ``(offsets, buf_len)`` — one sentinel offset per node (``0`` for nodes
        with no slot) and the total workspace size in f64 elements.
    """
    nodes = g.nodes
    n = len(nodes)
    if len(live.sizes) != n:
        raise ValueError(
            f"live intervals describe {len(live.sizes)} nodes but the graph has {n}"
        )

    offsets = [0] * n
    # Placed slots: (offset, size, def, last_use), in placement order.
    placed: list[tuple[int, int, int, int]] = []

    order = sorted(
        (i for i in range(n) if live.has_slot[i]),
        key=lambda i: (-live.sizes[i], i),
    )

    for i in order:
        size = live.sizes[i]
        # Buffers whose live interval intersects [i, last_use[i]] must not
        # share bytes with this one; all others may.
        conflicts = sorted(
            (off, other_size)
            for off, other_size, other_def, other_last in placed
            if not (other_last < i or live.last_use[i] < other_def)
        )
        # Lowest offset that clears every conflicting range.
        offset = 0
        for start, other_size in conflicts:
            if offset + size <= start:
                break  # the gap before this range already fits
            offset = max(offset, start + other_size)
        offsets[i] = offset
        placed.append((offset, size, i, live.last_use[i]))

    buf_len = max((off + size for off, size, _def, _last in placed), default=0)
    return offsets, buf_len
