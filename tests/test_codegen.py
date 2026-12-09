"""Tests for the XLA-style tracing layer (slice a).

These tests verify that the tracer captures a component's math correctly:
the interpreted graph must match the live ``NumpyBackend`` computation to
float-exactness (``atol=1e-12``) across 50 seeded random inputs.

Tests 1-2 trace a single component (KalmanFilter, LQR) in isolation. The
composition and swap tests (3-7) live in :mod:`tests.test_codegen_compose`
and exercise the composition pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from shinro.codegen import (
    available_ops,
    has_op,
    interpret,
    interpret_step,
    register_op,
    trace_node,
    trace_node_with_state,
)
from shinro.codegen.infer_contract import (
    _is_array_like,
    detect_state,
    infer_contract,
    snapshot_instance_attrs,
)
from shinro.codegen.ops import OP_HANDLERS, missing_op_error
from shinro.codegen.trace_backend import TraceBackend
from shinro.codegen.trace_node import NodeGraph, _collect_output_nodes
from shinro.codegen.tracing import (
    Graph,
    Node,
    ShapeMismatchError,
    Tracer,
    _broadcast_shape,
    _lift,
    _matmul_out_shape,
)
from shinro.codegen.vm_schema import VmOp
from shinro.components import Controller
from shinro.controllers.lqr import LQR
from shinro.estimators.kalman_filter import KalmanFilter
from shinro.factories.controller_factory import ControllerFactory
from shinro.factories.estimator_factory import EstimatorFactory
from shinro.utils.array_backend import NumpyBackend  # ─── helpers ───────────────────────────────────────────────────────────────


def _load_kalman() -> KalmanFilter:
    return EstimatorFactory("samples/estimators/kalman_base.toml").create(backend=NumpyBackend())


def _load_lqr() -> LQR:
    return ControllerFactory("samples/controllers/lqr_base.toml").create(backend=NumpyBackend())


# ─── Test 1: trace KalmanFilter alone ──────────────────────────────────────


class TestTraceKalman:
    """Tracing KalmanFilter.estimate captures the predict/update cycle."""

    def test_trace_matches_numpy_50_inputs(self, rng):
        """Interpreted KF graph == NumpyBackend KF on 50 random inputs."""
        kf_np = _load_kalman()
        kf_trace = _load_kalman()

        # KF.estimate signature: estimate(self, measurement, control_input)
        # Both are (n_x, 1) column vectors; n_x = 3 for the base config.
        input_shapes = {"measurement": (3,), "control_input": (3,)}

        # Snapshot the initial state so each trial starts from the same P and
        # x_hat. The KF carries both across calls; if we don't reset them, the
        # numpy reference accumulates while the traced KF (which restores
        # attrs after each trace) doesn't, causing a spurious divergence.
        initial_P = kf_np.P.copy()

        for trial in range(50):
            y = rng.normal(0.0, 0.1, (3,))
            u = rng.normal(0.0, 0.1, (3,))
            x_hat_init = rng.normal(0.0, 0.1, (3,))

            # Ground truth: run the live numpy KF from a fresh state.
            kf_np.P = initial_P.copy()
            kf_np.x_hat = x_hat_init.copy()
            expected = kf_np.estimate(y, u)

            # Trace: inject the same initial x_hat and let P be the frozen
            # const value (the traced KF's P is restored to initial_P after
            # each trace, matching the numpy reference's reset above).
            kf_trace.P = initial_P.copy()
            kf_trace.x_hat = x_hat_init.copy()
            node_graph = trace_node(
                kf_trace,
                input_shapes=input_shapes,
                state_shapes={"x_hat": (3,)},
            )

            # Interpret the captured graph on the same inputs.
            traced = interpret(
                node_graph.graph,
                {
                    "measurement": y,
                    "control_input": u,
                    "state_x_hat": x_hat_init,
                },
            )

            # The KF returns self.x_hat and mutates it — both should appear.
            # Primary output is "out" (the return value); state is "state_x_hat".
            got = traced.get("out", traced.get("state_x_hat"))
            assert got is not None, f"trial {trial}: no output. got {list(traced)}"
            assert np.allclose(got, expected, atol=1e-12), f"trial {trial}: KF trace diverged. max err = {np.max(np.abs(got - expected))}"

    def test_graph_has_matmul_and_inv_nodes(self):
        """The captured KF graph contains matmul and inv ops (predict + update)."""
        kf = _load_kalman()
        kf.x_hat = np.zeros(3)
        node_graph = trace_node(
            kf,
            input_shapes={"measurement": (3,), "control_input": (3,)},
            state_shapes={"x_hat": (3,)},
        )
        ops = {n.op for n in node_graph.graph.nodes}
        assert "matmul" in ops, f"KF graph missing matmul; ops = {sorted(ops)}"
        assert "inv" in ops, f"KF graph missing inv; ops = {sorted(ops)}"

    def test_state_x_hat_detected(self):
        """The tracer detects x_hat as a mutated state attr."""
        kf = _load_kalman()
        kf.x_hat = np.zeros(3)
        node_graph = trace_node(
            kf,
            input_shapes={"measurement": (3,), "control_input": (3,)},
            state_shapes={"x_hat": (3,)},
        )
        assert "x_hat" in node_graph.state_attrs, f"x_hat not detected as state; detected = {node_graph.state_attrs}"


# ─── Test 1b: trace UnscentedKF alone ──────────────────────────────────────


def _make_ukf(n: int = 3):
    """A batch-capable UKF over a stable linear model with identity C."""
    from shinro.estimators.unscented_kf import UnscentedKF

    def dynamics(x, u, bk=None):
        # batch-capable and trace-safe: no reduction ops (the trace backend has
        # no `sum`); constant-foldable into scalar/const nodes
        return 0.5 * x + 0.0

    return UnscentedKF(
        dynamics, None, dt=0.01, alpha=1.0, beta=2.0, kappa=0.0,
        Q=0.01 * np.eye(n), R=0.1 * np.eye(n), backend=NumpyBackend(),
        measurement_matrix=np.eye(n),
    )


class TestTraceUnscentedKF:
    """Tracing UnscentedKF.estimate locks in its trace-safety.

    Regression: the weighted mean/covariance helpers must express the sigma
    points as a batch without numpy-only rank broadcasts. The baked weights are
    reshaped on the array (lifting to a ``const``) and each mean is lifted to a
    ``(1, d)`` row before subtracting. Before that, tracing raised inside
    ``bk.reshape`` and on a rank-2 minus rank-1 broadcast.
    """

    def test_trace_matches_numpy(self, rng):
        """Interpreted UKF graph == NumpyBackend UKF on 20 random inputs."""
        n = 3
        for _ in range(20):
            y = rng.normal(0.0, 0.1, n)
            u = rng.normal(0.0, 0.1, 1)
            x0 = rng.normal(0.0, 0.1, n)

            ukf_np = _make_ukf(n)
            ukf_np.reset(x0)
            expected = ukf_np.estimate(y, u)

            ng = trace_node(
                _make_ukf(n),
                input_shapes={"measurement": (n,), "control_input": (1,)},
                state_shapes={"x_hat": (n,), "P": (n, n)},
            )
            traced = interpret(
                ng.graph,
                {"measurement": y, "control_input": u, "state_x_hat": x0, "state_P": 0.1 * np.eye(n)},
            )
            got = traced.get("out", traced.get("state_x_hat"))
            assert got is not None, f"no output; got {list(traced)}"
            assert np.allclose(got, expected, atol=1e-10), f"UKF trace diverged: {np.max(np.abs(got - expected))}"

    def test_graph_has_cholesky_and_state(self):
        """The sigma-point ops (cholesky/concat/matmul/inv) and state attrs are captured."""
        ng = trace_node(
            _make_ukf(3),
            input_shapes={"measurement": (3,), "control_input": (1,)},
            state_shapes={"x_hat": (3,), "P": (3, 3)},
        )
        ops = {n.op for n in ng.graph.nodes}
        assert {"cholesky", "concat", "matmul", "inv"}.issubset(ops), f"ops = {sorted(ops)}"
        assert "x_hat" in ng.state_attrs and "P" in ng.state_attrs


# ─── Test 1c: trace ComplementaryFilter alone ──────────────────────────────


class TestTraceComplementaryFilter:
    """Tracing ComplementaryFilter.estimate locks in its trace-safety."""

    @staticmethod
    def _cf(n=2):
        from shinro.estimators.complementary_filter import ComplementaryFilter

        return ComplementaryFilter(alpha=0.9, channels=n, dt=0.01, backend=NumpyBackend())

    def test_trace_matches_numpy(self, rng):
        """Interpreted complementary-filter graph == NumpyBackend on 20 random inputs."""
        n = 2
        for _ in range(20):
            meas = rng.normal(0.0, 0.1, 2 * n)
            x0 = rng.normal(0.0, 0.1, n)

            cf_np = self._cf(n)
            cf_np.reset(x0)
            expected = cf_np.estimate(meas, np.zeros(1))

            ng = trace_node(
                self._cf(n),
                input_shapes={"measurement": (2 * n,), "control_input": (1,)},
                state_shapes={"x_hat": (n,)},
            )
            traced = interpret(
                ng.graph,
                {"measurement": meas, "control_input": np.zeros(1), "state_x_hat": x0},
            )
            got = traced.get("out", traced.get("state_x_hat"))
            assert got is not None, f"no output; got {list(traced)}"
            assert np.allclose(got, expected, atol=1e-12), f"trace diverged: {np.max(np.abs(got - expected))}"

    def test_graph_has_slice_and_state(self):
        """The measurement split (slice) and the recurrent x_hat are captured."""
        ng = trace_node(
            self._cf(3),
            input_shapes={"measurement": (6,), "control_input": (1,)},
            state_shapes={"x_hat": (3,)},
        )
        ops = {n.op for n in ng.graph.nodes}
        assert "slice" in ops, f"ops = {sorted(ops)}"
        assert "x_hat" in ng.state_attrs


# ─── Test 2: trace LQR alone ───────────────────────────────────────────────


class TestTraceLQR:
    """Tracing LQR.compute captures the single gain matvec."""

    def test_trace_matches_numpy_50_inputs(self, rng):
        """Interpreted LQR graph == NumpyBackend LQR on 50 random inputs."""
        lqr_np = _load_lqr()
        lqr_trace = _load_lqr()

        # LQR.compute signature: compute(self, current_state, target_state)
        # Both are (n_x,) flat vectors; n_x = 3 for the base config.
        input_shapes = {"current_state": (3,), "target_state": (3,)}

        for trial in range(50):
            x = rng.normal(0.0, 0.1, (3,))
            x_ref = rng.normal(0.0, 0.1, (3,))

            # Ground truth.
            expected = lqr_np.compute(x, x_ref)

            # Trace and interpret.
            node_graph = trace_node(lqr_trace, input_shapes=input_shapes)
            traced = interpret(
                node_graph.graph,
                {"current_state": x, "target_state": x_ref},
            )

            got = traced.get("out")
            assert got is not None, f"trial {trial}: no output. got {list(traced)}"
            assert np.allclose(got, expected, atol=1e-12), f"trial {trial}: LQR trace diverged. max err = {np.max(np.abs(got - expected))}"

    def test_graph_is_a_single_matmul(self):
        """LQR lowers to K @ (x_ref - x): one sub, one matmul, no inv."""
        lqr = _load_lqr()
        node_graph = trace_node(
            lqr,
            input_shapes={"current_state": (3,), "target_state": (3,)},
        )
        ops = [n.op for n in node_graph.graph.nodes]
        assert "matmul" in ops, f"LQR graph missing matmul; ops = {ops}"
        assert "inv" not in ops, f"LQR graph should have no inv; ops = {ops}"

    def test_lqr_has_no_state(self):
        """LQR is stateless — no attrs should be detected as mutated."""
        lqr = _load_lqr()
        node_graph = trace_node(
            lqr,
            input_shapes={"current_state": (3,), "target_state": (3,)},
        )
        assert node_graph.state_attrs == [], f"LQR should be stateless; detected = {node_graph.state_attrs}"


# ─── Test 3: trace a deterministic MLP policy ──────────────────────────────


class _NumpyMLPPolicy(Controller):
    """Deterministic 2-layer MLP policy (tanh hidden, tanh output).

    Mirrors how a deterministic learned policy would be written against the
    ArrayBackend surface so it traces and lowers like a classical controller.
    """

    def __init__(self, W1, b1, W2, b2, backend=None):
        self.bk = backend or NumpyBackend()
        self.W1 = self.bk.array(W1)
        self.b1 = self.bk.array(b1)
        self.W2 = self.bk.array(W2)
        self.b2 = self.bk.array(b2)

    def compute(self, state, target=None):
        h = self.bk.tanh(state @ self.W1 + self.b1)
        u = self.bk.tanh(h @ self.W2 + self.b2)
        return u

    def reset(self):
        pass


class TestTraceMLPPolicy:
    """Tracing a deterministic MLP policy captures activations + matmuls."""

    def test_trace_matches_numpy_20_inputs(self, rng):
        """Interpreted MLP graph == NumpyBackend MLP on 20 random inputs."""
        W1 = rng.normal(size=(3, 16))
        b1 = rng.normal(size=(16,))
        W2 = rng.normal(size=(16, 2))
        b2 = rng.normal(size=(2,))
        policy_np = _NumpyMLPPolicy(W1, b1, W2, b2, backend=NumpyBackend())
        policy_tr = _NumpyMLPPolicy(W1, b1, W2, b2, backend=NumpyBackend())

        input_shapes = {"state": (3,), "target": (3,)}

        for trial in range(20):
            x = rng.normal(0.0, 0.1, (3,))
            expected = policy_np.compute(x)

            node_graph = trace_node(policy_tr, input_shapes=input_shapes)
            traced = interpret(node_graph.graph, {"state": x, "target": np.zeros((3,))})
            got = traced.get("out")
            assert got is not None, f"trial {trial}: no output. got {list(traced)}"
            assert np.allclose(got, expected, atol=1e-12), f"trial {trial}: MLP trace diverged. max err = {np.max(np.abs(got - expected))}"

    def test_graph_has_tanh_and_multiple_matmul(self):
        """The MLP graph contains tanh nodes and one matmul per layer."""
        rng = np.random.default_rng(0)
        policy = _NumpyMLPPolicy(
            rng.normal(size=(3, 16)),
            rng.normal(size=(16,)),
            rng.normal(size=(16, 2)),
            rng.normal(size=(2,)),
            backend=NumpyBackend(),
        )
        node_graph = trace_node(policy, input_shapes={"state": (3,), "target": (3,)})
        ops = [n.op for n in node_graph.graph.nodes]
        assert "tanh" in ops, f"MLP graph missing tanh; ops = {ops}"
        assert ops.count("matmul") == 2, f"expected 2 matmuls (one per layer); got {ops}"


# ─── sanity: the tracer primitives themselves ──────────────────────────────
class TestTracerPrimitives:
    """Direct unit tests for the Tracer operator overloads."""

    def test_matmul_records_node(self):
        g = Graph()
        a = np.eye(3)
        b = np.ones((3, 1))
        ta = _lift(g, a)
        tb = _lift(g, b)
        tc = ta @ tb
        assert isinstance(tc, Tracer)
        assert tc.shape == (3, 1)
        assert g.nodes[tc.node].op == "matmul"

    def test_numpy_at_tracer_records_via_rmatmul(self):
        """The @ bypass: numpy array @ Tracer must record, not coerce."""
        g = Graph()
        a = np.eye(3)
        b = np.ones((3, 1))
        tb = _lift(g, b)
        tc = a @ tb  # should call Tracer.__rmatmul__
        assert isinstance(tc, Tracer), "numpy @ Tracer coerced instead of recording"
        assert g.nodes[tc.node].op == "matmul"

    def test_sub_and_neg(self):
        g = Graph()
        a = np.ones((3,))
        b = np.full((3,), 2.0)
        ta = _lift(g, a)
        tb = _lift(g, b)
        tc = ta - tb
        assert g.nodes[tc.node].op == "sub"
        td = -ta
        assert g.nodes[td.node].op == "neg"

    def test_transpose(self):
        g = Graph()
        a = np.ones((3, 2))
        ta = _lift(g, a)
        tb = ta.T
        assert tb.shape == (2, 3)
        assert g.nodes[tb.node].op == "transpose"


# ─── _lift promotion paths ─────────────────────────────────────────────────


class TestLift:
    """Direct unit tests for _lift's promotion of concrete values to Tracers."""

    def test_tracer_passes_through(self):
        g = Graph()
        ta = _lift(g, np.ones((2, 2)))
        tb = _lift(g, ta)
        assert tb is ta
        assert tb.node == ta.node

    def test_ndarray_becomes_const(self):
        g = Graph()
        arr = np.arange(6.0).reshape(2, 3)
        t = _lift(g, arr)
        assert isinstance(t, Tracer)
        assert t.shape == (2, 3)
        node = g.nodes[t.node]
        assert node.op == "const"
        assert np.array_equal(node.attrs["value"], arr)

    def test_list_and_tuple_become_const(self):
        g = Graph()
        tl = _lift(g, [1.0, 2.0, 3.0])
        assert tl.shape == (3,)
        assert g.nodes[tl.node].op == "const"
        assert g.nodes[tl.node].attrs["value"].dtype == np.float64
        tt = _lift(g, (1.0, 2.0))
        assert tt.shape == (2,)
        assert g.nodes[tt.node].op == "const"

    def test_scalar_becomes_0d_const(self):
        g = Graph()
        t = _lift(g, 2.5)
        assert t.shape == ()
        node = g.nodes[t.node]
        assert node.op == "const"
        assert node.attrs["value"].shape == ()


# ─── _matmul_out_shape shape rules ─────────────────────────────────────────


class TestMatmulOutShape:
    """Direct unit tests for the matmul output-shape rules."""

    def test_2d_at_2d(self):
        assert _matmul_out_shape((3, 4), (4, 5)) == (3, 5)

    def test_2d_at_2d_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError):
            _matmul_out_shape((3, 4), (3, 5))

    def test_2d_at_1d(self):
        assert _matmul_out_shape((3, 4), (4,)) == (3,)

    def test_2d_at_1d_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError):
            _matmul_out_shape((3, 4), (3,))

    def test_1d_at_2d(self):
        assert _matmul_out_shape((4,), (4, 5)) == (5,)

    def test_1d_at_2d_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError):
            _matmul_out_shape((4,), (3, 5))

    def test_0d_or_3d_raises(self):
        with pytest.raises(ShapeMismatchError):
            _matmul_out_shape((), (3, 3))
        with pytest.raises(ShapeMismatchError):
            _matmul_out_shape((2, 2, 2), (2, 2))


# ─── _broadcast_shape rules ────────────────────────────────────────────────


class TestBroadcastShape:
    """Direct unit tests for the broadcasting rules used by add/sub/mul."""

    def test_equal_shapes_pass_through(self):
        assert _broadcast_shape((3, 1), (3, 1)) == (3, 1)

    def test_0d_broadcasts_with_anything(self):
        assert _broadcast_shape((), (3, 4)) == (3, 4)
        assert _broadcast_shape((3, 4), ()) == (3, 4)

    def test_size_1_axis_broadcasts(self):
        assert _broadcast_shape((1, 4), (3, 4)) == (3, 4)
        assert _broadcast_shape((3, 1), (3, 4)) == (3, 4)

    def test_rank_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError):
            _broadcast_shape((3,), (3, 1))

    def test_conflicting_dims_raise(self):
        with pytest.raises(ShapeMismatchError):
            _broadcast_shape((2, 3), (4, 3))


# ─── remaining Tracer operator overloads ────────────────────────────────────


class TestTracerArith:
    """Direct unit tests for the add/radd/mul/rmul/rsub overloads."""

    def test_add_and_radd(self):
        g = Graph()
        ta = _lift(g, np.ones((3,)))
        tb = _lift(g, np.ones((3,)))
        tc = ta + tb
        assert g.nodes[tc.node].op == "add"
        td = 1.0 + ta  # scalar on the left → __radd__
        assert g.nodes[td.node].op == "add"
        assert td.shape == (3,)

    def test_mul_and_rmul(self):
        g = Graph()
        ta = _lift(g, np.ones((3,)))
        tb = _lift(g, np.ones((3,)))
        tc = ta * tb
        assert g.nodes[tc.node].op == "mul"
        td = 2.0 * ta  # scalar on the left → __rmul__
        assert g.nodes[td.node].op == "mul"

    def test_rsub_operand_order(self):
        g = Graph()
        ta = _lift(g, np.ones((3,)))
        tc = 5.0 - ta  # __rsub__: (5.0) - ta
        node = g.nodes[tc.node]
        assert node.op == "sub"
        # First input is the lifted scalar const, second is ta.
        assert g.nodes[node.inputs[0]].op == "const"
        assert node.inputs[1] == ta.node

    def test_transpose_1d_raises(self):
        g = Graph()
        ta = _lift(g, np.ones((3,)))
        with pytest.raises(ShapeMismatchError):
            _ = ta.T


# ─── TraceBackend direct unit tests ────────────────────────────────────────


class TestTraceBackend:
    """Direct unit tests for the recording backend's named methods."""

    def _bk(self):
        return TraceBackend(Graph())

    def test_array_passthrough_and_const(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((2, 2)))
        assert bk.array(ta) is ta
        tb = bk.array([1.0, 2.0])
        assert tb.shape == (2,)
        assert bk.g.nodes[tb.node].op == "const"

    def test_zeros_variants(self):
        bk = self._bk()
        t1 = bk.zeros(3, 1)
        assert t1.shape == (3, 1)
        t2 = bk.zeros((3, 1))  # type: ignore[arg-type]
        assert t2.shape == (3, 1)
        assert bk.g.nodes[t1.node].op == "const"

    def test_zeros_like_matches_shape(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((4, 2)))
        tz = bk.zeros_like(ta)
        assert tz.shape == (4, 2)
        assert bk.g.nodes[tz.node].op == "const"

    def test_eye(self):
        bk = self._bk()
        te = bk.eye(3)
        assert te.shape == (3, 3)
        node = bk.g.nodes[te.node]
        assert node.op == "const"
        assert np.array_equal(node.attrs["value"], np.eye(3))

    def test_diag_1d(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((3,)))
        td = bk.diag(ta)
        assert td.shape == (3, 3)
        assert bk.g.nodes[td.node].op == "diag"

    def test_diag_2d_raises(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((3, 3)))
        with pytest.raises(NotImplementedError):
            bk.diag(ta)

    def test_copy_emits_copy_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((2, 2)))
        tc = bk.copy(ta)
        assert tc.shape == (2, 2)
        assert bk.g.nodes[tc.node].op == "copy"

    def test_sigmoid_emits_sigmoid_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((4,)))
        ts = bk.sigmoid(ta)
        assert ts.shape == (4,)
        assert bk.g.nodes[ts.node].op == "sigmoid"

    def test_softmax_emits_softmax_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((2, 3)))
        ts = bk.softmax(ta)
        assert ts.shape == (2, 3)
        assert bk.g.nodes[ts.node].op == "softmax"

    def test_gelu_emits_gelu_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((4,)))
        tg = bk.gelu(ta)
        assert tg.shape == (4,)
        assert bk.g.nodes[tg.node].op == "gelu"

    def test_elu_emits_elu_op_with_alpha(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((4,)))
        te = bk.elu(ta, alpha=0.5)
        assert te.shape == (4,)
        node = bk.g.nodes[te.node]
        assert node.op == "elu"
        assert node.attrs["alpha"] == 0.5

    def test_inv_emits_inv_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.eye(3))
        ti = bk.inv(ta)
        assert ti.shape == (3, 3)
        assert bk.g.nodes[ti.node].op == "inv"

    def test_solve_is_inv_matmul_decomposition(self):
        # A traced linear solve is `inv(A) @ b` — registered ops only, no `solve`
        # node; `bk.solve` under the tracer is unregistered and fails loudly.
        bk = self._bk()
        A = _lift(bk.g, np.eye(3))
        b = _lift(bk.g, np.ones((3,)))
        x = bk.inv(A) @ b
        assert x.shape == (3,)
        ops = [n.op for n in bk.g.nodes]
        assert "inv" in ops and "matmul" in ops and "solve" not in ops
        with pytest.raises(NotImplementedError, match="solve"):
            bk.solve(A, b)

    def test_inv_matmul_matches_solve_within_oracle_tol(self):
        # The `inv(A) @ b` decomposition stays inside the non-QP oracle
        # tolerance (1e-12) of np.linalg.solve up to n=12, so a component can
        # use it with no tolerance carve-out. (A hand-written LU cannot:
        # ~4.5e-11 at n=6.)
        rng = np.random.default_rng(0)
        worst = 0.0
        for n in (2, 3, 4, 6, 8, 12):
            for _ in range(50):
                A = rng.normal(size=(n, n)) + n * np.eye(n)
                b = rng.normal(size=n)
                worst = max(worst, float(np.max(np.abs(np.linalg.inv(A) @ b - np.linalg.solve(A, b)))))
        assert worst < 1e-12

    def test_clip_records_lo_hi_attrs(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((3,)))
        tc = bk.clip(ta, -1.0, 1.0)
        node = bk.g.nodes[tc.node]
        assert node.op == "clip"
        assert np.array_equal(node.attrs["lo"], np.asarray(-1.0))
        assert np.array_equal(node.attrs["hi"], np.asarray(1.0))

    def test_where_input_order(self):
        bk = self._bk()
        cond = _lift(bk.g, np.array([True, False]))
        a = _lift(bk.g, np.ones((2,)))
        b = _lift(bk.g, np.zeros((2,)))
        tw = bk.where(cond, a, b)
        node = bk.g.nodes[tw.node]
        assert node.op == "where"
        assert node.inputs == [cond.node, a.node, b.node]

    def test_any_is_0d(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((3, 3)))
        tany = bk.any(ta)
        assert tany.shape == ()
        assert bk.g.nodes[tany.node].op == "any"

    def test_stack(self):
        bk = self._bk()
        a = _lift(bk.g, np.ones((2, 2)))
        b = _lift(bk.g, np.zeros((2, 2)))
        ts = bk.stack([a, b])
        assert ts.shape == (2, 2, 2)
        assert bk.g.nodes[ts.node].op == "stack"

    def test_stack_empty_raises(self):
        bk = self._bk()
        with pytest.raises(NotImplementedError):
            bk.stack([])

    def test_to_numpy_passthrough(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((2,)))
        assert bk.to_numpy(ta) is ta

    def test_from_numpy_lifts(self):
        bk = self._bk()
        t = bk.from_numpy(np.ones((2, 2)))
        assert t.shape == (2, 2)
        assert bk.g.nodes[t.node].op == "const"

    def test_allclose_rejects_traced_values(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((2,)))
        tb = _lift(bk.g, np.ones((2,)))
        with pytest.raises(NotImplementedError, match="allclose"):
            bk.allclose(ta, tb)

    def test_unknown_method_raises_actionable_error(self):
        bk = self._bk()
        with pytest.raises(NotImplementedError, match="register_op"):
            bk.some_unknown_op()

    def test_reshape_records_reshape_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((3, 1)))
        tr = bk.reshape(ta, (3,))  # type: ignore[arg-type]
        assert tr.shape == (3,)
        node = bk.g.nodes[tr.node]
        assert node.op == "reshape"
        assert node.attrs["target_shape"] == (3,)

    def test_policy_elementwise_ops(self):
        bk = self._bk()
        ta = _lift(bk.g, np.ones((4,)))
        assert bk.g.nodes[bk.tanh(ta).node].op == "tanh"
        assert bk.g.nodes[bk.relu(ta).node].op == "relu"
        assert bk.g.nodes[bk.exp(ta).node].op == "exp"
        tb = _lift(bk.g, np.full((4,), 2.0))
        td = bk.div(ta, tb)
        assert bk.g.nodes[td.node].op == "div"
        assert td.shape == (4,)

    def test_policy_discrete_ops(self):
        bk = self._bk()
        ta = _lift(bk.g, np.array([0.1, 0.5, 0.9, 0.3]))
        targ = bk.argmax(ta)
        assert targ.shape == ()
        assert bk.g.nodes[targ.node].op == "argmax"
        toh = bk.one_hot(targ, 4)
        assert toh.shape == (4,)
        node = bk.g.nodes[toh.node]
        assert node.op == "one_hot"
        assert node.attrs["depth"] == 4

    def test_slice_records_slice_op(self):
        bk = self._bk()
        ta = _lift(bk.g, np.arange(6.0).reshape(2, 3))
        ts = bk.slice_(ta, 0, 1)
        assert ts.shape == (1, 3)
        node = bk.g.nodes[ts.node]
        assert node.op == "slice"
        assert node.attrs["start"] == 0
        assert node.attrs["stop"] == 1


# ─── op registry and handlers ───────────────────────────────────────────────


class TestOps:
    """Direct unit tests for the op registry and its helpers."""

    def test_available_ops_sorted_and_complete(self):
        ops = available_ops()
        assert ops == sorted(ops)
        for expected in ("const", "input", "output", "matmul", "add", "sub", "mul", "neg", "transpose", "inv"):
            assert expected in ops, f"missing {expected} in {ops}"

    def test_has_op(self):
        assert has_op("matmul")
        assert not has_op("definitely_not_an_op")

    def test_missing_op_error_message(self):
        err = missing_op_error("foo")
        assert isinstance(err, NotImplementedError)
        assert "foo" in str(err)
        assert "register_op" in str(err)

    def test_register_op_round_trip(self):
        from shinro.codegen import vm_schema

        name = "test_only_double"

        @register_op(name, vm=VmOp())
        def _double(node, values, inputs):
            return 2.0 * values[node.inputs[0]]

        try:
            assert has_op(name)
            g = Graph()
            c = g.const(np.asarray(21.0))
            d = g.emit(name, [c], ())
            g.output("out", d)
            result = interpret(g, {})
            assert result["out"] == 42.0
        finally:
            OP_HANDLERS.pop(name, None)
            vm_schema.unregister_vm_op(name)
        assert not has_op(name)


# ─── the op -> Zig lowering schema ────────────────────────────────────────


class TestVmSchema:
    """The op -> Zig lowering schema is the single source of truth.

    These guard the turnkey property: the emitted ``Op`` enum and the baked
    per-op tables are derived from this registry, so an op that forgets its
    schema (or a rename) surfaces here rather than as a silent mis-lowering.
    """

    def test_every_registered_op_maps_to_a_valid_zig_variant(self):
        from shinro.codegen import vm_schema

        # Zig reserved words the enum cannot collide with.
        reserved = {
            "fn", "const", "var", "pub", "return", "error", "union", "struct",
            "enum", "switch", "op", "type", "test", "and", "or", "if", "else",
            "for", "while",
        }
        for op in available_ops():
            name = vm_schema.vm_op_name(op)
            assert name.isidentifier(), f"{op} -> {name!r} is not a Zig identifier"
            assert name not in reserved, f"{op} -> {name!r} collides with a Zig keyword"

    def test_renamed_and_attributed_ops_declared(self):
        from shinro.codegen import vm_schema

        assert vm_schema.vm_op_name("where") == "where_op"
        gemm = vm_schema.get_vm_op("gemm")
        assert [a.name for a in gemm.attrs] == ["alpha", "beta"] and gemm.flags == ("transB",)
        assert vm_schema.get_vm_op("layernorm").attrs[0].name == "eps"
        assert vm_schema.get_vm_op("clip").array_attrs == ("lo", "hi")
        assert vm_schema.get_vm_op("slice").slot == "attr:start"
        assert vm_schema.get_vm_op("min").slot == "axis_code"

    def test_every_registered_op_declares_a_schema(self):
        """No op may register without a VmOp: the schema set == the handler set."""
        from shinro.codegen import vm_schema

        assert vm_schema.missing_schemas(available_ops()) == []

    def test_register_op_requires_a_schema(self):
        """``register_op`` without ``vm=`` is a TypeError, not a silent default."""
        with pytest.raises(TypeError):
            register_op("no_schema_here")  # type: ignore[call-arg]

    def test_emitted_enum_covers_every_registered_op(self, tmp_path):
        """An enum derived from the registry can never silently drop an op."""
        from shinro.codegen import vm_schema
        from shinro.codegen.compose import ComposedGraph
        from shinro.codegen.lower_zig import lower_zig

        out = tmp_path / "graph_data.zig"
        lower_zig(ComposedGraph(graph=Graph()), str(out))
        enum = out.read_text().split("pub const Op = enum {", 1)[1].split("};", 1)[0]
        variants = {tok.strip() for line in enum.splitlines() for tok in line.replace(",", " ").split()}
        for op in available_ops():
            assert vm_schema.vm_op_name(op) in variants, f"{op} missing from emitted enum"


# ─── interpreter dispatch and errors ───────────────────────────────────────


class TestInterpreter:
    """Direct unit tests for interpret / interpret_step."""

    def test_const_to_output(self):
        g = Graph()
        c = g.const(np.asarray([1.0, 2.0]))
        g.output("out", c)
        result = interpret(g, {})
        assert np.array_equal(result["out"], [1.0, 2.0])

    def test_missing_input_raises_keyerror(self):
        g = Graph()
        i = g.input("y", (3,))
        g.output("out", i)
        with pytest.raises(KeyError, match="y"):
            interpret(g, {})

    def test_unknown_op_raises(self):
        g = Graph()
        c = g.const(np.asarray(1.0))
        g.emit("not_a_real_op", [c], ())
        g.output("out", c)
        with pytest.raises(NotImplementedError, match="not_a_real_op"):
            interpret(g, {})

    def test_interpret_step_splits_state(self):
        g = Graph()
        c = g.const(np.asarray([1.0]))
        g.output("out", c)
        g.output("state_x_hat", c)
        outputs, state = interpret_step(g, {})
        assert "out" in outputs
        assert "x_hat" in state
        assert "out" not in state
        assert "x_hat" not in outputs


# ─── contract inference ─────────────────────────────────────────────────────


class TestInferContract:
    """Direct unit tests for infer_contract and the state-detection helpers."""

    def test_lqr_contract(self):
        lqr = _load_lqr()
        contract = infer_contract(lqr, {"current_state": (3,), "target_state": (3,)})
        assert contract.method_name == "compute"
        assert contract.input_names == ["current_state", "target_state"]
        assert contract.input_shapes == {"current_state": (3,), "target_state": (3,)}

    def test_kalman_contract(self):
        kf = _load_kalman()
        contract = infer_contract(kf, {"measurement": (3,), "control_input": (3,)})
        assert contract.method_name == "estimate"
        assert contract.input_names == ["measurement", "control_input"]

    def test_non_abc_component_raises_typeerror(self):
        class NotAComponent:
            def compute(self, x):
                return x

        with pytest.raises(TypeError, match="ABC"):
            infer_contract(NotAComponent())

    def test_snapshot_and_detect_state(self):
        class Dummy:
            def __init__(self):
                self.a = np.zeros((2,))
                self.b = np.ones((2,))
                self.scalar = 3.0

        d = Dummy()
        before = snapshot_instance_attrs(d)
        assert set(before) == {"a", "b"}  # scalar excluded
        d.a = np.zeros((2,))  # reassignment → new id
        d.scalar = 4.0  # not array-like, ignored
        state = detect_state(d, before)
        assert state == ["a"]

    def test_is_array_like(self):
        assert _is_array_like(np.zeros((2,)))
        assert _is_array_like(Tracer(Graph(), (2,), 0))
        assert not _is_array_like(3.0)
        assert not _is_array_like([1.0, 2.0])


# ─── trace_node edges ──────────────────────────────────────────────────────


class TestTraceNode:
    """Direct unit tests for trace_node's error and restoration behavior."""

    def test_missing_input_shape_raises_keyerror(self):
        kf = _load_kalman()
        with pytest.raises(KeyError, match="measurement"):
            trace_node(kf, input_shapes={"control_input": (3,)})

    def test_backend_restored_after_trace(self):
        kf = _load_kalman()
        original_bk = kf.bk
        trace_node(
            kf,
            input_shapes={"measurement": (3,), "control_input": (3,)},
            state_shapes={"x_hat": (3,)},
        )
        assert kf.bk is original_bk

    def test_attrs_restored_to_ndarrays_after_trace(self):
        kf = _load_kalman()
        trace_node(
            kf,
            input_shapes={"measurement": (3,), "control_input": (3,)},
            state_shapes={"x_hat": (3,)},
        )
        assert isinstance(kf.P, np.ndarray), "P leaked a Tracer"
        assert isinstance(kf.x_hat, np.ndarray), "x_hat leaked a Tracer"

    def test_trace_node_with_state_returns_restored_values(self):
        kf = _load_kalman()
        x_hat_init = np.zeros(3)
        node_graph, state_outputs = trace_node_with_state(
            kf,
            input_shapes={"measurement": (3,), "control_input": (3,)},
            state_inputs={"x_hat": x_hat_init},
        )
        assert isinstance(node_graph, NodeGraph)
        assert "x_hat" in state_outputs
        assert isinstance(state_outputs["x_hat"], np.ndarray), "state_outputs leaked a Tracer"
        assert np.array_equal(state_outputs["x_hat"], x_hat_init)

    def test_collect_output_nodes(self):
        g = Graph()
        c = g.const(np.asarray(1.0))
        g.output("out", c)
        g.output("state_x_hat", c)
        assert _collect_output_nodes(g) == {"out": c, "state_x_hat": c}


# ─── TraceBackend.jacobian (batched FD probing) ─────────────────────────────


class TestTraceBackendJacobian:
    """The trace-time FD Jacobian: batched probes, dup escape hatch, contracts."""

    N = 3  # state dim
    M = 4  # output dim

    @staticmethod
    def _map(bk, w):
        """Batch-coherent nonlinear map (n,) -> (m,): ``(sin(v)*v + v) @ W``."""
        return lambda v: (bk.sin(v) * v + v) @ w

    @staticmethod
    def _eager_map(w):
        return lambda v: (np.sin(v) * v + v) @ w

    def _w(self):
        return np.arange(self.N * self.M, dtype=np.float64).reshape(self.N, self.M) / 10.0 + 0.1

    def test_batched_matches_numpy_jacobian(self):
        w = self._w()
        g = Graph()
        bk = TraceBackend(g)
        x = Tracer(g, (self.N,), g.input("x", (self.N,)))
        j = bk.jacobian(self._map(bk, w), x)
        g.output("j", j.node)
        x_val = np.array([0.3, -0.7, 1.1])
        got = interpret(g, {"x": x_val})["j"]
        want = NumpyBackend().jacobian(self._eager_map(w), x_val)
        assert got.shape == (self.M, self.N)
        assert np.allclose(got, want, atol=1e-12), f"max|d|={np.max(np.abs(got - want)):.2e}"

    def test_dup_mode_matches_numpy_jacobian(self):
        w = self._w()
        g = Graph()
        bk = TraceBackend(g)
        x = Tracer(g, (self.N,), g.input("x", (self.N,)))
        j = bk.jacobian(self._map(bk, w), x, batched=False)
        g.output("j", j.node)
        x_val = np.array([0.3, -0.7, 1.1])
        got = interpret(g, {"x": x_val})["j"]
        want = NumpyBackend().jacobian(self._eager_map(w), x_val)
        assert got.shape == (self.M, self.N)
        assert np.allclose(got, want, atol=1e-12), f"max|d|={np.max(np.abs(got - want)):.2e}"

    def test_batched_and_dup_agree(self):
        w = self._w()
        x_val = np.array([0.3, -0.7, 1.1])
        got = []
        for batched in (True, False):
            g = Graph()
            bk = TraceBackend(g)
            x = Tracer(g, (self.N,), g.input("x", (self.N,)))
            j = bk.jacobian(self._map(bk, w), x, batched=batched)
            g.output("j", j.node)
            got.append(interpret(g, {"x": x_val})["j"])
        # Per-probe arithmetic is identical, but a shape-sensitive kernel (the
        # BLAS matmul here) can differ in the last ulp, which the 1/(2*eps)
        # division amplifies by ~5e5 — hence a roundoff tolerance, not exactness.
        assert np.allclose(got[0], got[1], atol=1e-8), f"max|d|={np.max(np.abs(got[0] - got[1])):.2e}"

    def test_batched_emits_one_model_subgraph(self):
        """The default is ONE model evaluation, not 2n copies of it."""
        w = self._w()
        counts = {}
        for batched in (True, False):
            g = Graph()
            bk = TraceBackend(g)
            x = Tracer(g, (self.N,), g.input("x", (self.N,)))
            bk.jacobian(self._map(bk, w), x, batched=batched)
            counts[batched] = sum(1 for n in g.nodes if n.op in ("sin", "matmul"))
        assert counts[True] < counts[False], f"batched={counts[True]} not smaller than dup={counts[False]}"
        assert counts[True] == 2, f"expected one sin + one matmul in the batched graph, got {counts[True]}"

    def test_linear_map_jacobian_is_the_matrix(self):
        """Orientation check: d(x @ W)/dx == W.T."""
        w = np.arange(self.N * 2, dtype=np.float64).reshape(self.N, 2)
        g = Graph()
        bk = TraceBackend(g)
        x = Tracer(g, (self.N,), g.input("x", (self.N,)))
        j = bk.jacobian(lambda v: v @ w, x)
        g.output("j", j.node)
        got = interpret(g, {"x": np.array([1.0, 2.0, 3.0])})["j"]
        assert np.allclose(got, w.T, atol=1e-9)

    def test_non_batch_capable_callable_raises(self):
        g = Graph()
        bk = TraceBackend(g)
        x = Tracer(g, (self.N,), g.input("x", (self.N,)))
        with pytest.raises(ShapeMismatchError, match="batch-capable"):
            bk.jacobian(lambda v: _lift(g, np.ones((self.M,))), x)

    def test_requires_1d_point(self):
        g = Graph()
        bk = TraceBackend(g)
        x = Tracer(g, (self.N, 1), g.input("x", (self.N, 1)))
        with pytest.raises(ShapeMismatchError, match="1-D"):
            bk.jacobian(lambda v: v, x)


class TestConvContract:
    """``groups`` is torch's groups; ``shared`` is the MPPI sample batch.

    The trap this guards: the two conventions take different weight matrices —
    ``(cout_g, patch)`` when shared, ``(channel_out, patch)`` grouped — while
    both are perfectly valid 2-D matrices, so the shape alone cannot tell them
    apart. The row count is the second witness, and a disagreement is refused
    instead of silently returning a differently grouped tensor.
    """

    def test_grouped_weight_gives_each_group_its_own_filter(self):
        g = Graph()
        x = g.input("x", (2, 6))
        # (C_out=2, cin_g*K=2): channel 0 filters only input channel 0,
        # channel 1 only input channel 1 — torch's groups, two filters.
        w = g.const(np.array([[1.0, -1.0], [0.5, 2.0]]))
        b = g.const(np.zeros(2))
        g.output("y", g.emit("conv", [x, w, b], (2, 5), kernel_w=2, spatial_w=6, groups=2))
        out = interpret(g, {"x": np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]])})["y"]
        # ch0: x0[p]-x0[p+1] = -1 each; ch1: 0.5*x1[p] + 2*x1[p+1] = 45,70,...
        np.testing.assert_allclose(
            out,
            np.array([[-1.0, -1.0, -1.0, -1.0, -1.0], [45.0, 70.0, 95.0, 120.0, 145.0]]),
        )

    def test_shared_filter_is_one_kernel_for_every_group(self):
        g = Graph()
        x = g.input("x", (2, 4))
        w = g.const(np.array([[1.0, -1.0]]))  # (cout_g=1, cin_g*K=2), shared
        b = g.const(np.zeros(1))
        g.output("y", g.emit("conv", [x, w, b], (2, 3), kernel_w=2, spatial_w=4, groups=2, shared=True))
        # identical signals must give identical rows: one filter, two groups
        out = interpret(g, {"x": np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])})["y"]
        np.testing.assert_allclose(out, np.array([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]))

    def test_grouped_weight_refused_for_a_shared_layer(self):
        g = Graph()
        x = g.input("x", (2, 6))
        # channel_out rows where shared=True demands cout_g: the row count is
        # the only witness, so this must be refused rather than guessed.
        w = g.const(np.ones((2, 2)))
        b = g.const(np.zeros(2))
        g.output("y", g.emit("conv", [x, w, b], (2, 5), kernel_w=2, spatial_w=6, groups=2, shared=True))
        with pytest.raises(ValueError, match="shared=True"):
            interpret(g, {"x": np.ones((2, 6))})


class TestPoolContract:
    """The declared geometry is a contract, not a hint.

    Pooling has no weight, so the second witness available to ``conv`` (the
    weight's row count) does not exist; what remains is the *declared output
    shape* against the derived extent, and the operand's length against the
    declared extents. Both are refused loudly — the whole class guards against a
    graph that disagrees with its own arithmetic, which the lowered ``.so`` would
    otherwise turn into a compile error three files away.
    """

    def test_declared_output_must_match_the_derived_extent(self):
        g = Graph()
        x = g.input("x", (7,))
        # 7 with a 3-window gives 5 positions; (6,) claims one fewer.
        g.output("y", g.emit("pool", [x], (6,), kernel_w=3, spatial_w=7))
        with pytest.raises(ValueError, match="position"):
            interpret(g, {"x": np.ones(7)})

    def test_operand_length_pinned_to_the_declared_extents(self):
        g = Graph()
        x = g.input("x", (9,))
        # A 3x4 frame claims 12 positions' worth of geometry; the operand holds 9.
        # (4x6 and 6x4 would be the same count, so the claim is the only witness.)
        g.output("y", g.emit("pool", [x], (3,), kernel_h=2, kernel_w=2, spatial_h=3, spatial_w=4))
        with pytest.raises(ValueError, match="is not"):
            interpret(g, {"x": np.ones(9)})

    def test_count_include_pad_is_refused_on_a_max(self):
        g = Graph()
        x = g.input("x", (5,))
        g.output(
            "y",
            g.emit("pool", [x], (5,), kernel_w=3, spatial_w=5, pad_w=1, count_include_pad=True),
        )
        with pytest.raises(ValueError, match="count_include_pad"):
            interpret(g, {"x": np.ones(5)})

    def test_1d_input_stays_1d(self):
        g = Graph()
        x = g.input("x", (7,))
        g.output("y", g.emit("pool", [x], (5,), kernel_w=3, spatial_w=7, average=True))
        out = interpret(g, {"x": np.arange(1.0, 8.0)})["y"]
        # A 1-D operand yields a 1-D result: the VM's vec convention means
        # "one channel, one row of positions", and flattening it here would
        # silently reinterpret a (1, L) operand as a flat one.
        assert out.ndim == 1
        np.testing.assert_allclose(out, [2.0, 3.0, 4.0, 5.0, 6.0])


class TestAttentionContract:
    """`attn`'s declarations are a contract, and the probe path is a code path.

    Attention has no weight and no derived extent, so the declarations
    (`heads`, `seq_len`) *are* the geometry: the operands are flat and their
    length is ambiguous between a 16-token 2-head block and a 4-token 8-head one.
    That makes two failure modes worth pinning — a declaration that silently
    defaults, and a probe that trips the declared-output check — plus the rank and
    `scale` semantics the lowering mirrors.
    """

    def test_traced_emit_survives_the_shape_probe(self):
        """`TraceBackend.attn` must not trip the declared-output check.

        The tracer asks the handler for a shape by running it on zeros with
        ``node.shape == ()`` (``trace_backend._handler_shape``), and the ONNX
        importer probes the same way. Comparing the declaration unconditionally
        made every *traced* emit raise while the direct ``g.emit`` cells stayed
        green — the shape probe is a code path a graph-building test never takes.
        """
        g = Graph()
        traced = TraceBackend(g).attn(np.zeros(3), np.zeros(3), np.zeros(3), heads=1, seq_len=1)
        assert traced.shape == (3,)
        node = next(n for n in g.nodes if n.op == "attn")
        assert (node.attrs["heads"], node.attrs["seq_len"]) == (1, 1)
        assert node.attrs["scale"] < 0, "the traced node must carry the sentinel, not a substituted scale"

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"heads": 1}, {"seq_len": 1}],
        ids=["neither", "no-seq-len", "no-heads"],
    )
    def test_heads_and_seq_len_are_required(self, kwargs):
        """No schema default: an omitted declaration refuses instead of meaning 1.

        A defaulted `heads` is the dangerous case — the block still computes, just
        a valid 1-head one, so nothing downstream can notice.
        """
        with pytest.raises(TypeError, match="required"):
            TraceBackend(Graph()).attn(np.zeros(3), np.zeros(3), np.zeros(3), **kwargs)

    def test_a_node_without_its_declarations_is_refused(self):
        """The handler gate covers a hand-emitted node the tracer never saw."""
        node = Node(op="attn", inputs=[0, 1, 2], shape=(3,), attrs={})
        zeros = {i: np.zeros(3) for i in range(3)}
        with pytest.raises(ValueError, match="must be >= 1"):
            OP_HANDLERS["attn"](node, zeros, {})

    def test_mixed_rank_operands_are_refused(self):
        """q/k/v must agree on rank: a flat key tensor has no token axis to split on."""
        g = Graph()
        q = g.input("q", (3, 2))
        k = g.input("k", (6,))  # flat, while q names its tokens
        v = g.input("v", (3, 2))
        g.output("y", g.emit("attn", [q, k, v], (3, 2), heads=1, seq_len=3))
        with pytest.raises(ValueError, match="all be 1-D or all 2-D"):
            interpret(g, {"q": np.ones((3, 2)), "k": np.ones(6), "v": np.ones((3, 2))})

    def test_declared_output_rank_must_mirror_the_operands(self):
        """A flat result over a 2-D block is a rank lie the manifest would bake in."""
        g = Graph()
        q, k, v = (g.input(n, (3, 2)) for n in ("q", "k", "v"))
        g.output("y", g.emit("attn", [q, k, v], (6,), heads=1, seq_len=3))
        feed = {"q": np.ones((3, 2)), "k": np.ones((3, 2)), "v": np.ones((3, 2))}
        with pytest.raises(ValueError, match="is not the operand shape"):
            interpret(g, feed)

    def test_scale_zero_is_no_scaling_not_the_default(self):
        """`scale=0` means uniform attention; `scale<0` selects `1/sqrt(head_dim)`.

        The two readings were once the same branch, so both engines agreed on the
        substitution and no oracle could see it. `scale=0` has an exact closed
        form — the mean of the value rows, whatever q and k are — which is what
        makes the distinction testable.
        """
        g = Graph()
        q, k, v = (g.input(n, (2, 2)) for n in ("q", "k", "v"))
        g.output("zero", g.emit("attn", [q, k, v], (2, 2), heads=1, seq_len=2, scale=0.0))
        g.output("default", g.emit("attn", [q, k, v], (2, 2), heads=1, seq_len=2))
        feed = {
            "q": np.array([[3.0, 4.0], [5.0, 6.0]]),
            "k": np.array([[7.0, -2.0], [0.5, 9.0]]),
            "v": np.array([[10.0, 20.0], [30.0, 40.0]]),
        }
        out = interpret(g, feed)
        np.testing.assert_allclose(out["zero"], np.tile([20.0, 30.0], (2, 1)))
        assert not np.allclose(out["zero"], out["default"])
