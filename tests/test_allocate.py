"""Unit tests for the live-interval workspace allocator (``shinro.codegen.allocate``).

These cover the allocator in isolation from the lowering pipeline. The
end-to-end wiring — the ``buf_len``/``offsets`` in the manifest, and the
bit-identical ``.so`` differential test — lives in ``test_zig_lowering.py``.
"""

from pathlib import Path

import numpy as np
import pytest

from scripts.gen_base import build_base_graph
from shinro.codegen.allocate import (
    FLOAT_BYTES,
    allocate_cumulative,
    allocate_workspace,
    compute_live_intervals,
)
from shinro.codegen.optimize import canonicalize, fold_constants
from shinro.codegen.tracing import Graph


def _folded_composed():
    return canonicalize(fold_constants(build_base_graph())).graph


def _chain_graph(n, size):
    """n nodes in a straight line: x -> f -> f -> ... All slots are `size` wide."""
    g = Graph()
    prev = g.input("x", (size,))
    for _ in range(n):
        prev = g.emit("neg", [prev], (size,))
    g.output("u", prev)
    return g


def _fanout_graph(size):
    """x -> (a, b, c) -> out(a, b, c): x, a, b, c all coexist at the sink."""
    g = Graph()
    x = g.input("x", (size,))
    a = g.emit("neg", [x], (size,))
    b = g.emit("neg", [x], (size,))
    c = g.emit("neg", [x], (size,))
    s = g.emit("add", [a, b], (size,))
    s = g.emit("add", [s, c], (size,))
    g.output("u", s)
    return g


def _interval_of(live, i):
    return (i, live.last_use[i])


def _brute_force_peak(g, live):
    """Recompute the widest live cross-section with a plain O(n^2) sweep."""
    peak = 0
    for k in range(len(g.nodes)):
        cross = sum(
            live.sizes[i]
            for i in range(len(g.nodes))
            if live.has_slot[i] and _interval_of(live, i)[0] <= k <= _interval_of(live, i)[1]
        )
        peak = max(peak, cross)
    return peak


def _assert_no_overlap(g, live, offsets, buf_len):
    n = len(g.nodes)
    for i in range(n):
        if not live.has_slot[i]:
            continue
        a0, a1 = offsets[i], offsets[i] + live.sizes[i]
        assert 0 <= a0 and a1 <= buf_len, f"node {i} slot escapes [{0}, {buf_len})"
        for j in range(i + 1, n):
            if not live.has_slot[j]:
                continue
            if j > live.last_use[i]:
                break  # node i is already dead — no overlap possible
            b0, b1 = offsets[j], offsets[j] + live.sizes[j]
            assert a1 <= b0 or b1 <= a0, f"nodes {i} and {j} overlap: [{a0}, {a1}) vs [{b0}, {b1})"


class TestLiveIntervals:
    def test_rejects_non_topological_graph(self):
        g = Graph()
        g.emit("add", [1], (3,))  # input id 1 does not exist yet
        with pytest.raises(ValueError, match="topological"):
            compute_live_intervals(g)

    def test_rejects_output_node_as_input(self):
        g = Graph()
        x = g.input("x", (3,))
        g.output("u", x)
        g.emit("add", [1], (3,))  # node 2 consumes the output node 1
        with pytest.raises(ValueError, match="output"):
            compute_live_intervals(g)

    def test_last_use_tracks_last_consumer(self):
        g = _chain_graph(3, 4)
        live = compute_live_intervals(g)
        # node 0 (input) is consumed only by node 1
        assert live.last_use[0] == 1
        # node 1 consumed by node 2, node 2 by node 3; only the output node
        # (4) keeps node 3 alive past that
        assert live.last_use[1] == 2
        assert live.last_use[2] == 3

    def test_const_nodes_own_no_slot(self):
        g = Graph()
        x = g.input("x", (3,))
        w = g.const(np.ones((3, 3)))
        y = g.emit("matmul", [x, w], (3,))
        g.output("u", y)
        live = compute_live_intervals(g)
        assert not live.has_slot[w]
        assert live.sizes[w] == 0
        assert live.has_slot[x]

    def test_peak_matches_brute_force(self):
        g = _folded_composed()
        live = compute_live_intervals(g)
        assert live.max_live_elements == _brute_force_peak(g, live)

    def test_max_live_bytes_is_elements_times_8(self):
        g = _folded_composed()
        live = compute_live_intervals(g)
        assert live.max_live_bytes == live.max_live_elements * FLOAT_BYTES

    def test_empty_graph_has_zero_peak(self):
        g = Graph()
        live = compute_live_intervals(g)
        assert live.max_live_elements == 0
        assert allocate_workspace(g, live) == ([], 0)


class TestAllocateWorkspace:
    def test_no_overlap_on_shipped_graph(self):
        g = _folded_composed()
        live = compute_live_intervals(g)
        offsets, buf_len = allocate_workspace(g, live)
        _assert_no_overlap(g, live, offsets, buf_len)

    def test_no_overlap_on_synthetic_branched_graph(self):
        g = _fanout_graph(4)
        live = compute_live_intervals(g)
        offsets, buf_len = allocate_workspace(g, live)
        _assert_no_overlap(g, live, offsets, buf_len)

    def test_never_below_the_lower_bound(self):
        graphs = [_folded_composed(), _chain_graph(12, 3), _fanout_graph(4)]
        for g in graphs:
            live = compute_live_intervals(g)
            offsets, buf_len = allocate_workspace(g, live)
            assert buf_len >= live.max_live_elements
            _assert_no_overlap(g, live, offsets, buf_len)

    def test_equal_size_chain_uses_two_slots(self):
        """A chain of equal-size buffers needs exactly two (double buffering)."""
        g = _chain_graph(10, 4)
        live = compute_live_intervals(g)
        _, buf_len = allocate_workspace(g, live)
        assert buf_len == 2 * 4

    def test_fanout_reaches_the_bound(self):
        g = _fanout_graph(4)
        live = compute_live_intervals(g)
        _, buf_len = allocate_workspace(g, live)
        assert buf_len == live.max_live_elements

    def test_shipped_graph_hits_the_bound(self):
        """The shipped KF+LQR graph allocates exactly the live-bytes bound."""
        g = _folded_composed()
        live = compute_live_intervals(g)
        _, buf_len = allocate_workspace(g, live)
        assert buf_len == live.max_live_elements

    def test_mismatched_live_intervals_raise(self):
        g = _chain_graph(3, 4)
        live = compute_live_intervals(_chain_graph(2, 4))
        with pytest.raises(ValueError, match="nodes"):
            allocate_workspace(g, live)

    def test_deterministic(self):
        g = _folded_composed()
        live = compute_live_intervals(g)
        assert allocate_workspace(g, live) == allocate_workspace(g, live)

    def test_const_offsets_are_sentinels_and_sizing_ignores_them(self):
        g = Graph()
        x = g.input("x", (3,))
        w = g.const(np.ones((3, 3)))
        y = g.emit("matmul", [x, w], (3,))
        g.output("u", y)
        live = compute_live_intervals(g)
        offsets, buf_len = allocate_workspace(g, live)
        assert offsets[w] == 0
        # Only the input and the matmul output occupy workspace.
        assert buf_len == live.sizes[x] + live.sizes[y]

    def test_reuse_beats_or_matches_cumulative(self):
        g = _folded_composed()
        live = compute_live_intervals(g)
        _, reuse_len = allocate_workspace(g, live)
        _, cum_len = allocate_cumulative(g)
        assert reuse_len <= cum_len


class TestCumulativeLayout:
    def test_matches_the_definition(self):
        g = _folded_composed()
        offsets, buf_len = allocate_cumulative(g)
        expected_total = 0
        expected_offsets = []
        for node in g.nodes:
            expected_offsets.append(expected_total)
            if node.op != "const":
                expected_total += int(np.prod(node.shape)) if node.shape else 1
        assert offsets == expected_offsets
        assert buf_len == expected_total


class TestRealPolicies:
    def test_toy_mlp_within_tolerance(self):
        """The acceptance bar from #35: reuse must be within 1.25x of the bound."""
        pytest.importorskip("onnx")
        from shinro.codegen.onnx_import import import_onnx_policy

        model = Path(__file__).parent / "fixtures" / "models" / "toy_mlp.onnx"
        cg = canonicalize(
            fold_constants(
                import_onnx_policy(
                    str(model),
                    obs_cfg={"state_keys": [0, 1, 2]},
                    action_cfg={"action_space": "continuous"},
                )
            )
        ).graph
        live = compute_live_intervals(cg)
        _, buf_len = allocate_workspace(cg, live)
        assert buf_len <= 1.25 * live.max_live_elements
