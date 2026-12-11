"""Tests for the ONNX policy → shinro graph importer.

The importer is the only path into the codegen machinery that does not use the
tracer: ``onnx.load(path).graph`` is already a dataflow graph, so these tests
build tiny models with ``onnx.helper`` and assert the *translated* graph runs
``interpret()`` to the hand-computed values. Zig parity for the same graphs is
covered separately in ``tests/test_zig_lowering.py``.
"""

from typing import Any, cast

import numpy as np
import pytest

from shinro.codegen.interpreter import interpret
from shinro.codegen.onnx_import import EPSILON_PORT, OUTPUT_PORT, STATE_PORT, import_onnx_policy

onnx = pytest.importorskip("onnx")


def _vi(name, shape):
    """Build a float ValueInfoProto."""
    from onnx import TensorProto, helper

    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _init(name, array):
    """Build a float initializer from a numpy array."""
    from onnx import TensorProto, helper

    a = np.asarray(array, dtype=np.float32)
    return helper.make_tensor(name, TensorProto.FLOAT, a.shape, a.flatten().tolist())


def _save(nodes, inputs, outputs, initializers, tmp_path, name="policy.onnx", opset=13):
    """Serialize an ONNX graph to a temp file and return its path."""
    from onnx import helper

    graph = helper.make_graph(nodes, "g", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    path = tmp_path / name
    onnx.save(model, str(path))
    return str(path)


def _run(cg, x):
    """Interpret the imported graph on a state vector."""
    return interpret(cg.graph, {STATE_PORT: np.asarray(x, dtype=np.float64)})[OUTPUT_PORT]


def _sample(cg, x, epsilon):
    """Interpret the imported graph feeding both the state and the noise port."""
    feed = {
        STATE_PORT: np.asarray(x, dtype=np.float64),
        EPSILON_PORT: np.asarray(epsilon, dtype=np.float64),
    }
    return interpret(cg.graph, feed)[OUTPUT_PORT]


def _op_names(cg):
    return [n.op for n in cg.graph.nodes]


class TestPortLayout:
    def test_graph_is_memoryless_single_port(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Gemm", ["state", "w", "b"], ["y"], transB=1)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2, 3)), _init("b", [0.0, 0.0])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert cg.inputs == [STATE_PORT]
        assert cg.outputs == [OUTPUT_PORT]
        assert cg.state_inputs == []
        assert cg.state_outputs == []

    def test_all_nodes_rank_at_most_two(self, tmp_path):
        """The lowered VM is 2-D only — the importer must not emit rank-3 nodes."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Gemm", ["state", "w1", "b1"], ["h"], transB=1),
                helper.make_node("Tanh", ["h"], ["a"]),
                helper.make_node("Gemm", ["a", "w2", "b2"], ["y"], transB=1),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [
                _init("w1", np.ones((4, 3))),
                _init("b1", np.zeros(4)),
                _init("w2", np.ones((2, 4))),
                _init("b2", np.zeros(2)),
            ],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert all(len(n.shape) <= 2 for n in cg.graph.nodes)


class TestGemm:
    def test_torch_layout_transB(self, tmp_path):
        from onnx import helper

        w = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)  # (2, 3)
        b = np.array([0.5, -0.5], dtype=np.float32)
        path = _save(
            [helper.make_node("Gemm", ["state", "w", "b"], ["y"], transB=1)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w), _init("b", b)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), x @ w.T + b, rtol=1e-6)
        # The fused gemm op: one node, no materialized transpose / matmul / mul.
        assert _op_names(cg).count("gemm") == 1
        assert "transpose" not in _op_names(cg)
        assert "matmul" not in _op_names(cg)
        assert _op_names(cg).count("add") == 1  # the action bias; the Gemm bias is fused

    def test_default_layout_transB_off(self, tmp_path):
        from onnx import helper

        w = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)  # (3, 2)
        path = _save(
            [helper.make_node("Gemm", ["state", "w"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 1.0, 1.0])
        np.testing.assert_allclose(_run(cg, x), x @ w, rtol=1e-6)
        assert "gemm" in _op_names(cg)
        assert "transpose" not in _op_names(cg)

    def test_alpha_beta(self, tmp_path):
        from onnx import helper

        w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)  # (2, 3) for transB
        c = np.array([2.0, 4.0], dtype=np.float32)
        path = _save(
            [helper.make_node("Gemm", ["state", "w", "c"], ["y"], transB=1, alpha=0.5, beta=2.0)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w), _init("c", c)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([2.0, 3.0, 0.0])
        np.testing.assert_allclose(_run(cg, x), 0.5 * (x @ w.T) + 2.0 * c, rtol=1e-6)
        # alpha/beta are baked into the fused gemm node (aux-indexed tables),
        # so the only remaining mul is the action-surface scale.
        assert _op_names(cg).count("mul") == 1

    def test_no_bias(self, tmp_path):
        from onnx import helper

        w = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        path = _save(
            [helper.make_node("Gemm", ["state", "w"], ["y"], transB=1)],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", w)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, [3.0, 4.0]), [3.0, 4.0], rtol=1e-6)
        assert _op_names(cg).count("add") == 1  # the action bias only; the Gemm has none

    def test_transA_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Gemm", ["state", "w"], ["y"], transA=1)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("w", np.eye(3))],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="transA"):
            import_onnx_policy(path)

    def test_unknown_attribute_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Gemm", ["state", "w"], ["y"], broadcast=1)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("w", np.eye(3))],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="broadcast"):
            import_onnx_policy(path)


class TestActivations:
    def test_mlp_tanh(self, tmp_path):
        from onnx import helper

        w1 = np.arange(12, dtype=np.float32).reshape(4, 3) / 10.0
        b1 = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        w2 = np.arange(8, dtype=np.float32).reshape(2, 4) / 5.0
        b2 = np.array([0.5, -0.5], dtype=np.float32)
        path = _save(
            [
                helper.make_node("Gemm", ["state", "w1", "b1"], ["h"], transB=1),
                helper.make_node("Tanh", ["h"], ["a"]),
                helper.make_node("Gemm", ["a", "w2", "b2"], ["y"], transB=1),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w1", w1), _init("b1", b1), _init("w2", w2), _init("b2", b2)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([0.5, -1.5, 2.0])
        expected = np.tanh(x @ w1.T + b1) @ w2.T + b2
        np.testing.assert_allclose(_run(cg, x), expected, rtol=1e-6, atol=1e-6)

    def test_relu(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Gemm", ["state", "w"], ["h"], transB=1),
                helper.make_node("Relu", ["h"], ["y"]),
            ],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, [3.0, -4.0]), [3.0, 0.0])
        assert "relu" in _op_names(cg)

    def test_sigmoid_lowered_to_fused_op(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Sigmoid", ["state"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        # Sigmoid is a single fused VM op — not the old exp/neg/add/div chain.
        # (`add`/`mul` remain from the action-space scale/bias baking.)
        assert "sigmoid" in _op_names(cg)
        assert not {"neg", "exp", "div"} & set(_op_names(cg)), _op_names(cg)
        x = np.array([-1.0, 0.0, 2.0])
        np.testing.assert_allclose(_run(cg, x), 1.0 / (1.0 + np.exp(-x)), rtol=1e-12)

    def test_softmax_last_axis(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Softmax", ["state"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "softmax" in _op_names(cg)
        x = np.array([-1.0, 0.0, 2.0])
        e = np.exp(x - x.max())
        np.testing.assert_allclose(_run(cg, x), e / e.sum(), rtol=1e-12)

    def test_softmax_rank2_is_per_row(self, tmp_path):
        from onnx import helper

        w = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        path = _save(
            [
                helper.make_node("Softmax", ["w"], ["s"]),
                helper.make_node("MatMul", ["s", "state"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "softmax" in _op_names(cg)
        x = np.array([1.0, 1.0, 1.0])
        w64 = w.astype(np.float64)  # initializers are float32; the graph stores them as f64
        e = np.exp(w64 - w64.max(axis=-1, keepdims=True))
        expected = (e / e.sum(axis=-1, keepdims=True)) @ x
        np.testing.assert_allclose(_run(cg, x), expected, rtol=1e-12)

    def test_softmax_rejects_non_last_axis(self, tmp_path):
        from onnx import helper

        w = np.ones((2, 3), dtype=np.float32)
        path = _save(
            [
                helper.make_node("Softmax", ["w"], ["s"], axis=0),
                helper.make_node("MatMul", ["s", "state"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w)],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="last axis"):
            import_onnx_policy(path)

    def test_gelu_tanh(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Gelu", ["state"], ["y"], approximate="tanh")],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
            opset=20,
        )
        cg = import_onnx_policy(path)
        assert "gelu" in _op_names(cg)
        x = np.array([-2.0, 0.5, 2.0])
        expected = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))
        np.testing.assert_allclose(_run(cg, x), expected, rtol=1e-12)

    def test_gelu_exact_default_rejected(self, tmp_path):
        from onnx import helper

        # No approximate attr -> ONNX default "none" = exact erf, unsupported.
        path = _save(
            [helper.make_node("Gelu", ["state"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
            opset=20,
        )
        with pytest.raises(NotImplementedError, match="tanh"):
            import_onnx_policy(path)


class TestLayerNorm:
    """ONNX LayerNormalization -> the fused last-axis ``layernorm`` op."""

    def test_last_axis_with_scale_and_bias(self, tmp_path):
        from onnx import helper

        scale = np.array([2.0, 3.0, 4.0], dtype=np.float32)
        bias = np.array([0.5, -0.5, 1.0], dtype=np.float32)
        path = _save(
            [helper.make_node("LayerNormalization", ["state", "scale", "bias"], ["y"], axis=-1, epsilon=1e-5)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("scale", scale), _init("bias", bias)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "layernorm" in _op_names(cg)
        x = np.array([1.0, 2.0, 3.0])
        mean = x.mean()
        var = ((x - mean) ** 2).mean()
        expected = (x - mean) * (1.0 / np.sqrt(var + 1e-5)) * scale + bias
        np.testing.assert_allclose(_run(cg, x), expected, rtol=1e-6)

    def test_missing_bias_is_a_zero_feature_vector(self, tmp_path):
        from onnx import helper

        # ONNX's B is optional; the importer must still satisfy the kernel's
        # one-entry-per-feature contract, so it emits an explicit zero vector.
        scale = np.array([1.0, 2.0, 1.0], dtype=np.float32)
        path = _save(
            [helper.make_node("LayerNormalization", ["state", "scale"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("scale", scale)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 2.0, 3.0])
        mean = x.mean()
        var = ((x - mean) ** 2).mean()
        expected = (x - mean) * (1.0 / np.sqrt(var + 1e-5)) * scale
        np.testing.assert_allclose(_run(cg, x), expected, rtol=1e-6)

    def test_rejects_non_last_axis(self, tmp_path):
        from onnx import helper

        # w is a (2,3) initializer normalized over axis 0; state keeps the
        # observation input on the reachable path so the rejection is the axis
        # check, not the port-layout check.
        path = _save(
            [
                helper.make_node("LayerNormalization", ["w", "scale", "bias"], ["ln"], axis=0),
                helper.make_node("MatMul", ["ln", "state"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [
                _init("w", np.ones((2, 3), dtype=np.float32)),
                _init("scale", np.ones((2, 3), dtype=np.float32)),
                _init("bias", np.zeros((2, 3), dtype=np.float32)),
            ],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="not the last axis"):
            import_onnx_policy(path)

    def test_rejects_non_float_stash_type(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("LayerNormalization", ["state", "scale", "bias"], ["y"], stash_type=10)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("scale", np.ones(3, dtype=np.float32)), _init("bias", np.zeros(3, dtype=np.float32))],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="stash_type"):
            import_onnx_policy(path)


class TestExpandedOps:
    """The elementwise / utility ONNX ops added for real small policies."""

    def test_elu(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Elu", ["state"], ["y"], alpha=1.0)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "elu" in _op_names(cg)
        x = np.array([-2.0, 0.0, 2.0])
        np.testing.assert_allclose(_run(cg, x), np.where(x > 0, x, np.exp(x) - 1.0), rtol=1e-12)

    def test_normalized_mlp_matches_manual(self, tmp_path):
        # Mirrors the real legged-locomotion policies: baked obs normalization
        # (Sub/Div) -> Gemm (torch layout) -> Elu.
        from onnx import helper

        w = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)  # (out=2, in=3)
        b = np.array([0.1, -0.2], dtype=np.float32)
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([2.0, 2.0, 2.0], dtype=np.float32)
        path = _save(
            [
                helper.make_node("Sub", ["state", "mean"], ["d"]),
                helper.make_node("Div", ["d", "std"], ["n"]),
                helper.make_node("Gemm", ["n", "w", "b"], ["y"], transB=1),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w), _init("b", b), _init("mean", mean), _init("std", std)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert {"sub", "div", "gemm"} <= set(_op_names(cg))
        x = np.array([1.0, 2.0, 3.0])
        n = (x - mean.astype(np.float64)) / std.astype(np.float64)
        expected = n @ w.astype(np.float64).T + b.astype(np.float64)
        np.testing.assert_allclose(_run(cg, x), expected, rtol=1e-12)

    def test_binary_elementwise(self, tmp_path):
        from onnx import helper

        two = _init("two", np.full(3, 2.0))
        path = _save(
            [
                helper.make_node("Mul", ["state", "two"], ["m"]),
                helper.make_node("Sub", ["m", "state"], ["s"]),
                helper.make_node("Div", ["s", "two"], ["d"]),
                helper.make_node("Pow", ["d", "two"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [two],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert {"mul", "sub", "div", "pow"} <= set(_op_names(cg))
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), ((x * 2 - x) / 2) ** 2, rtol=1e-12)

    def test_unary_elementwise(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Neg", ["state"], ["n"]),
                helper.make_node("Abs", ["n"], ["a"]),
                helper.make_node("Exp", ["a"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert {"neg", "abs", "exp"} <= set(_op_names(cg))
        x = np.array([0.0, 1.0, -2.0])
        np.testing.assert_allclose(_run(cg, x), np.exp(np.abs(-x)), rtol=1e-12)

    def test_clip_attrs(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Clip", ["state"], ["y"], min=-1.0, max=1.0)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "clip" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([-5.0, 0.5, 5.0])), [-1.0, 0.5, 1.0], rtol=1e-12)

    def test_constant(self, tmp_path):
        from onnx import helper

        c = helper.make_node(
            "Constant", [], ["c"], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [3], [1.0, 2.0, 3.0])
        )
        path = _save(
            [c, helper.make_node("Add", ["state", "c"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "const" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.zeros(3)), [1.0, 2.0, 3.0], rtol=1e-12)

    def test_identity(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Identity", ["state"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "copy" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0], rtol=1e-12)

    def test_reshape_and_flatten(self, tmp_path):
        from onnx import helper

        shape = _int_init("shape", [1, 3])
        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node("Flatten", ["r"], ["y"], axis=1),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [shape],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "reshape" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0], rtol=1e-12)

    def test_transpose_2d(self, tmp_path):
        from onnx import helper

        shape = _int_init("shape", [3, 1])
        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node("Transpose", ["r"], ["t"], perm=[1, 0]),
            ],
            [_vi("state", [None, 3])],
            [_vi("t", [None, 3])],
            [shape],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "transpose" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0], rtol=1e-12)

    def test_transpose_rank1_identity_is_a_noop(self, tmp_path):
        """A rank-1 transpose with the default perm moves nothing: it is a no-op."""
        from onnx import helper

        path = _save(
            [helper.make_node("Transpose", ["state"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0], rtol=1e-12)
        assert "transpose" not in _op_names(cg)  # collapsed to nothing at all

    def test_transpose_that_reorders_a_real_axis_is_rejected(self, tmp_path):
        """Only size-1 axes may move; a perm that shuffles real data needs a rank-3 op."""
        from onnx import helper

        path = _save(
            [helper.make_node("Transpose", ["state"], ["y"], perm=[2, 1, 0])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="Transpose"):
            import_onnx_policy(path)


class TestSqrtLogMod:
    """Sqrt/Log map onto the VM's std.math elementwise ops; Mod folds or runs."""

    def test_sqrt(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Sqrt", ["state"], ["y"])],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "sqrt" in _op_names(cg)
        x = np.array([1.0, 4.0, 9.0, 2.25])
        np.testing.assert_allclose(_run(cg, x), np.sqrt(x), rtol=1e-12)

    def test_log(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Log", ["state"], ["y"])],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "log" in _op_names(cg)
        x = np.array([0.5, 1.0, 2.0, np.e])
        np.testing.assert_allclose(_run(cg, x), np.log(x), rtol=1e-12)

    def test_mod_constant_folds(self, tmp_path):
        """The DT attention idiom ``2 % 3`` is import-time const arithmetic."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Constant", [], ["c2"], value=helper.make_tensor("v2", 1, [], [2.0])),
                helper.make_node("Constant", [], ["c3"], value=helper.make_tensor("v3", 1, [], [3.0])),
                helper.make_node("Mod", ["c2", "c3"], ["m"]),
                helper.make_node("Mul", ["state", "m"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "mod" not in _op_names(cg)  # folded to a const
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), x * np.mod(2.0, 3.0), rtol=1e-12)

    def test_mod_runtime_fmod_sign(self, tmp_path):
        """fmod=1 is C fmod (sign of the dividend) and stays a runtime op."""
        from onnx import helper

        path = _save(
            [helper.make_node("Mod", ["state", "d"], ["y"], fmod=1)],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [_init("d", np.full(4, 2.0))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "mod" in _op_names(cg)
        node = next(n for n in cg.graph.nodes if n.op == "mod")
        assert node.attrs.get("fmod") is True
        x = np.array([-7.5, 7.5, -3.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), np.fmod(x, 2.0), rtol=1e-12)

    def test_mod_runtime_fmod_default_is_python_mod(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Mod", ["state", "d"], ["y"])],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [_init("d", np.full(4, 2.0))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        node = next(n for n in cg.graph.nodes if n.op == "mod")
        assert node.attrs.get("fmod") is False
        x = np.array([-7.5, 7.5, -3.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), np.mod(x, 2.0), rtol=1e-12)

    def test_mod_unknown_attribute_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Mod", ["state", "state"], ["y"], bogus=1)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="bogus"):
            import_onnx_policy(path)


class TestLeakyRelu:
    """LeakyRelu maps onto a fused VM op with a baked slope."""

    def test_default_alpha(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("LeakyRelu", ["state"], ["y"])],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "leaky_relu" in _op_names(cg)
        x = np.array([-4.0, -1.0, 0.0, 2.0])
        np.testing.assert_allclose(_run(cg, x), np.where(x >= 0.0, x, 0.01 * x), rtol=1e-12)

    def test_explicit_alpha(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("LeakyRelu", ["state"], ["y"], alpha=0.2)],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        node = next(n for n in cg.graph.nodes if n.op == "leaky_relu")
        alpha = float(node.attrs["alpha"])
        assert alpha == pytest.approx(0.2, abs=1e-6)  # ONNX FLOAT attr is f32
        x = np.array([-4.0, -1.0, 0.0, 2.0])
        np.testing.assert_allclose(_run(cg, x), np.where(x >= 0.0, x, alpha * x), rtol=1e-12)

    def test_unknown_attribute_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("LeakyRelu", ["state"], ["y"], bogus=1)],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="bogus"):
            import_onnx_policy(path)


class TestPointwiseGraphs:
    def test_matmul_add(self, tmp_path):
        from onnx import helper

        w = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)  # (3, 2)
        b = np.array([1.0, -1.0], dtype=np.float32)
        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Add", ["m", "b"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w), _init("b", b)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), x @ w + b, rtol=1e-6)


class TestObservationEncoder:
    def test_selection_normalize_clip(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Gemm", ["state", "w"], ["y"], transB=1)],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        cg = import_onnx_policy(
            path,
            n_x=3,
            obs_cfg={
                "state_keys": [2, 0],
                "normalize": True,
                "obs_mean": [1.0, 2.0],
                "obs_std": [2.0, 4.0],
                "clip": [-1.0, 1.0],
            },
        )
        # state [10, 0, 5] -> obs [5, 10] -> ([4, 8])/[2,4] = [2,2] -> clip [1,1]
        np.testing.assert_allclose(_run(cg, [10.0, 0.0, 5.0]), [1.0, 1.0], rtol=1e-6)

    def test_identity_selection_skips_matmul(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=2, obs_cfg={"state_keys": [0, 1]})
        assert _op_names(cg).count("matmul") == 1  # only the policy's own matmul

    def test_state_keys_infer_n_x(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        cg = import_onnx_policy(path, obs_cfg={"state_keys": [2, 0]})
        # n_x = max(state_keys)+1 = 3; state [7, 8, 9] -> obs [9, 7]
        np.testing.assert_allclose(_run(cg, [7.0, 8.0, 9.0]), [9.0, 7.0], rtol=1e-6)

    def test_normalize_without_stats_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        with pytest.raises(ValueError, match="obs_mean"):
            import_onnx_policy(path, obs_cfg={"normalize": True})

    def test_obs_dim_mismatch_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("w", np.eye(3))],
            tmp_path,
        )
        with pytest.raises(ValueError, match="state_keys"):
            import_onnx_policy(path, obs_cfg={"state_keys": [0, 1]})

    def test_state_keys_out_of_range_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        with pytest.raises(ValueError, match="out of range"):
            import_onnx_policy(path, n_x=2, obs_cfg={"state_keys": [0, 5]})

    def test_unknown_observation_key_rejected(self, tmp_path):
        """A typo like `obs_means` must not silently drop normalization."""
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        with pytest.raises(ValueError, match="unknown key"):
            import_onnx_policy(path, obs_cfg={"obs_means": [0.0, 0.0]})


class TestRejections:
    def test_unsupported_op_names_itself(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Conv", ["state"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="Conv"):
            import_onnx_policy(path)

    def test_unreachable_unsupported_node_ignored(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Conv", ["state"], ["junk"]),
                helper.make_node("MatMul", ["state", "w"], ["y"]),
            ],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "conv" not in _op_names(cg)
        np.testing.assert_allclose(_run(cg, [1.0, 2.0]), [1.0, 2.0], rtol=1e-6)

    def test_multi_input_policy_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Add", ["a", "b"], ["y"])],
            [_vi("a", [None, 2]), _vi("b", [None, 2])],
            [_vi("y", [None, 2])],
            [],
            tmp_path,
        )
        with pytest.raises(ValueError, match="exactly one"):
            import_onnx_policy(path)

    def test_rank2_batch1_output_flattened(self, tmp_path):
        from onnx import helper

        # (3,) + (1, 3) broadcasts to (1, 3), a rank-2 batch-1 result the
        # importer must reshape down to the (n_u,) action port.
        path = _save(
            [helper.make_node("Add", ["state", "c"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("c", np.array([[1.0, 2.0, 3.0]], dtype=np.float32))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        u = _run(cg, [1.0, 1.0, 1.0])
        assert u.shape == (3,)
        np.testing.assert_allclose(u, [2.0, 3.0, 4.0], rtol=1e-6)
        assert "reshape" in _op_names(cg)

    def test_batched_output_rejected(self, tmp_path):
        from onnx import helper

        # (3,) + (2, 1) broadcasts to (2, 3) — a genuine batch, not a single
        # action vector, so the importer must refuse it rather than drop a row.
        path = _save(
            [helper.make_node("Add", ["state", "c"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("c", np.array([[1.0], [2.0]], dtype=np.float32))],
            tmp_path,
        )
        with pytest.raises(ValueError, match="action vector"):
            import_onnx_policy(path)

    def test_unknown_tensor_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Add", ["state", "missing"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [],
            tmp_path,
        )
        with pytest.raises(ValueError, match="unknown tensor"):
            import_onnx_policy(path)


def _gemm_policy(tmp_path, w, b=None, *, name="policy.onnx"):
    """Build a single-Gemm policy in torch layout (transB=1)."""
    from onnx import helper

    w = np.asarray(w, dtype=np.float32)
    inputs = ["state", "w"] + (["b"] if b is not None else [])
    inits = [_init("w", w)] + ([_init("b", np.asarray(b, dtype=np.float32))] if b is not None else [])
    return _save(
        [helper.make_node("Gemm", inputs, ["y"], transB=1)],
        [_vi("state", [None, w.shape[1]])],
        [_vi("y", [None, w.shape[0]])],
        inits,
        tmp_path,
        name,
    )


class TestActionSurface:
    """The baked post-processing must mirror the old runtime `_postprocess`."""

    def _tiny(self, tmp_path):
        """2-output policy: raw(x) = [x0 + 0.5, 2*x1 - 0.5]."""
        return _gemm_policy(tmp_path, [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [0.5, -0.5])

    def _stochastic(self, tmp_path):
        """4-output policy: raw(x) = [x0+1, x1+2, x2+3, 4] = [mean; log_std]."""
        w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
        return _gemm_policy(tmp_path, w, [1.0, 2.0, 3.0, 4.0], name="stochastic.onnx")

    def test_continuous_default_passthrough(self, tmp_path):
        cg = import_onnx_policy(self._tiny(tmp_path))
        assert cg.inputs == [STATE_PORT]
        assert "clip" not in _op_names(cg)  # no clip configured
        np.testing.assert_allclose(_run(cg, [1.0, 2.0, 3.0]), [1.5, 3.5], rtol=1e-6)

    def test_continuous_default_still_emits_scale_bias(self, tmp_path):
        """Uniform lowering: the default 1.0 / 0.0 still produce the mul/add nodes."""
        from onnx import helper

        path = _save(
            [helper.make_node("MatMul", ["state", "w"], ["y"])],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(2, dtype=np.float32))],
            tmp_path,
        )
        cg = import_onnx_policy(path)  # default continuous action config
        ops = _op_names(cg)
        assert ops.count("mul") == 1  # action scale, emitted even though it is 1.0
        assert ops.count("add") == 1  # action bias, emitted even though it is 0.0

    def test_continuous_scale_bias_clip(self, tmp_path):
        cg = import_onnx_policy(
            self._tiny(tmp_path),
            action_cfg={"action_scale": 2.0, "action_bias": 1.0, "action_clip_low": -3.0, "action_clip_high": 3.0},
        )
        # raw [1.5, 1.5] -> *2+1 = [4, 4] -> clipped to 3
        np.testing.assert_allclose(_run(cg, [1.0, 1.0, 0.0]), [3.0, 3.0], rtol=1e-6)

    def test_continuous_vector_scale_bias(self, tmp_path):
        path = _gemm_policy(tmp_path, [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], name="vec.onnx")
        cg = import_onnx_policy(path, action_cfg={"action_scale": [2.0, 3.0], "action_bias": [1.0, -1.0]})
        # raw [1, 2] -> [1*2+1, 2*3-1] = [3, 5]
        np.testing.assert_allclose(_run(cg, [1.0, 1.0, 0.0]), [3.0, 5.0], rtol=1e-6)

    def test_discrete_deterministic_one_hot(self, tmp_path):
        cg = import_onnx_policy(self._tiny(tmp_path), action_cfg={"action_space": "discrete"})
        assert cg.inputs == [STATE_PORT]  # deterministic: no noise port
        assert {"argmax", "one_hot"} <= set(_op_names(cg))
        # equal logits [1.5, 1.5] -> first-max wins, matching numpy argmax
        np.testing.assert_allclose(_run(cg, [1.0, 1.0, 1.0]), [1.0, 0.0], rtol=1e-6)

    def test_discrete_ignores_scale_bias(self, tmp_path):
        cg = import_onnx_policy(
            self._tiny(tmp_path),
            action_cfg={"action_space": "discrete", "action_scale": 5.0, "action_bias": 1.0},
        )
        np.testing.assert_allclose(_run(cg, [1.0, 1.0, 1.0]), [1.0, 0.0], rtol=1e-6)

    def test_discrete_gumbel_max_uses_epsilon(self, tmp_path):
        cg = import_onnx_policy(self._tiny(tmp_path), action_cfg={"action_space": "discrete", "deterministic": False})
        assert cg.inputs == [STATE_PORT, EPSILON_PORT]
        state = np.array([1.0, 1.0, 1.0])
        # A huge positive Gumbel draw flips the argmax; the kernel only adds.
        np.testing.assert_allclose(_sample(cg, state, [0.0, 100.0]), [0.0, 1.0], rtol=1e-6)
        np.testing.assert_allclose(_sample(cg, state, [100.0, 0.0]), [1.0, 0.0], rtol=1e-6)

    def test_discrete_gumbel_max_matches_softmax(self, tmp_path):
        # logits = [0, ln 3] -> softmax p(1) = 0.75; Gumbel-max must reproduce it.
        path = _gemm_policy(tmp_path, np.zeros((2, 3), dtype=np.float32), [0.0, np.log(3.0)], name="dist.onnx")
        cg = import_onnx_policy(path, action_cfg={"action_space": "discrete", "deterministic": False})
        rng = np.random.default_rng(0)
        n = 2000
        draws = -np.log(-np.log(rng.uniform(size=(n, 2))))
        state = np.zeros(3)
        hits = sum(int(np.argmax(_sample(cg, state, eps))) for eps in draws)
        assert abs(hits / n - 0.75) < 0.06

    def test_stochastic_deterministic_returns_mean(self, tmp_path):
        cg = import_onnx_policy(self._stochastic(tmp_path), action_cfg={"action_space": "stochastic"})
        assert cg.inputs == [STATE_PORT]
        # raw = [11, 22, 33, 4] -> mean = [11, 22]
        np.testing.assert_allclose(_run(cg, [10.0, 20.0, 30.0]), [11.0, 22.0], rtol=1e-6)

    def test_stochastic_epsilon_formula(self, tmp_path):
        cg = import_onnx_policy(self._stochastic(tmp_path), action_cfg={"action_space": "stochastic", "deterministic": False})
        assert cg.inputs == [STATE_PORT, EPSILON_PORT]
        # raw = [11, 22, 33, 4]; log_std clipped to 2 -> std = e^2
        u = _sample(cg, [10.0, 20.0, 30.0], [0.5, -1.0])
        std = np.exp(2.0)
        np.testing.assert_allclose(u, [11.0 + std * 0.5, 22.0 - std], rtol=1e-6)

    def test_stochastic_odd_output_rejected(self, tmp_path):
        path = _gemm_policy(tmp_path, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], name="odd.onnx")
        with pytest.raises(ValueError, match="even"):
            import_onnx_policy(path, action_cfg={"action_space": "stochastic"})

    def test_invalid_action_space_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="action_space"):
            import_onnx_policy(self._tiny(tmp_path), action_cfg={"action_space": "bogus"})

    def test_single_sided_clip_rejected(self, tmp_path):
        # The missing bound would be ±inf, which Zig cannot represent as a literal.
        with pytest.raises(ValueError, match="together"):
            import_onnx_policy(self._tiny(tmp_path), action_cfg={"action_clip_low": -1.0})

    def test_infinite_clip_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="finite"):
            import_onnx_policy(
                self._tiny(tmp_path),
                action_cfg={"action_clip_low": -np.inf, "action_clip_high": np.inf},
            )


# ─── recurrent policies (LSTM / GRU / RNN) ──────────────────────────────────


def _int_init(name, values):
    """Build an int64 initializer (Slice/Reshape shape inputs are int64)."""
    from onnx import TensorProto, helper

    a = np.asarray(values, dtype=np.int64)
    return helper.make_tensor(name, TensorProto.INT64, a.shape, a.flatten().tolist())


# The three fused cells, and the ONNX gate-stack width each one expects.
_RECURRENT_OPS = ("LSTM", "GRU", "RNN")
_RECURRENT_GATES = {"LSTM": 4, "GRU": 3, "RNN": 1}


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def _ref_cell(op, x, h, c, w, r, b, H, lbr=0):
    """Independent numpy implementation of the ONNX cell (test oracle).

    Deliberately hand-written rather than routed through ``ops.py`` so a bug in
    both the handler and the kernel cannot hide behind a shared implementation.
    Returns ``(h_next, c_next)`` (``c_next`` is None for GRU/RNN).
    """
    gx = x @ w.T
    gh = h @ r.T
    if op == "LSTM":
        z = gx + gh + b[: 4 * H] + b[4 * H :]
        i_g = _sigmoid(z[:H])
        o_g = _sigmoid(z[H : 2 * H])
        f_g = _sigmoid(z[2 * H : 3 * H])
        cand = np.tanh(z[3 * H : 4 * H])
        c_next = f_g * c + i_g * cand
        return o_g * np.tanh(c_next), c_next
    if op == "GRU":
        z = _sigmoid(gx[:H] + gh[:H] + b[:H] + b[3 * H : 4 * H])
        r_g = _sigmoid(gx[H : 2 * H] + gh[H : 2 * H] + b[H : 2 * H] + b[4 * H : 5 * H])
        if lbr:
            cand = np.tanh(gx[2 * H : 3 * H] + r_g * (gh[2 * H : 3 * H] + b[5 * H : 6 * H]) + b[2 * H : 3 * H])
        else:
            cand = np.tanh(gx[2 * H : 3 * H] + (r_g * h) @ r[2 * H :].T + b[5 * H : 6 * H] + b[2 * H : 3 * H])
        return (1.0 - z) * cand + z * h, None
    return np.tanh(gx + gh + b[:H] + b[H:]), None


def _recurrent_policy(
    op,
    tmp_path,
    *,
    H=3,
    I=4,
    OBS=5,
    ACT=2,
    layers=1,
    lbr=0,
    direction="forward",
    activations=None,
    clip=None,
    sequence_lens=False,
    peepholes=False,
    consume_sequence=False,
    last_step=False,
    batch=1,
    seq=1,
    extra_direction=False,
):
    """Build a torch-style recurrent export: ``forward(x, h[, c]) -> action, h'[, c']``.

    Layer ``L``'s hidden state enters as ``h{L}_in`` / ``c{L}_in`` and leaves as
    ``h_out`` (last layer, also a graph output) or ``h_{L}`` (intermediate, fed
    to the next cell). Returns ``(path, ref)`` where ``ref`` is everything the
    independent numpy oracle needs.
    """
    from onnx import helper

    rng = np.random.default_rng(7)
    ng = _RECURRENT_GATES[op]
    nodes = []
    inits = [_init("Win", rng.normal(0.0, 0.3, (OBS, I))), _init("Whead", rng.normal(0.0, 0.3, (H, ACT)))]
    inits += [_int_init("sx", [1, seq, I]), _int_init("sh", [1, H]), _int_init("sl", [1])]
    weights = []
    ndir = 2 if extra_direction else 1
    for layer in range(layers):
        in_w = I if layer == 0 else H
        w = rng.normal(0.0, 0.3, (ndir, ng * H, in_w)).astype(np.float32)
        r = rng.normal(0.0, 0.3, (ndir, ng * H, H)).astype(np.float32)
        b = rng.normal(0.0, 0.3, (ndir, 2 * ng * H)).astype(np.float32)
        weights.append((w[0].astype(np.float64), r[0].astype(np.float64), b[0].astype(np.float64)))
        inits += [_init(f"W{layer}", w), _init(f"R{layer}", r), _init(f"B{layer}", b)]

    nodes.append(helper.make_node("MatMul", ["obs", "Win"], ["x2"]))
    nodes.append(helper.make_node("Reshape", ["x2", "sx"], ["X0"]))

    cell_attrs: dict[str, Any] = {"hidden_size": H}
    if op == "GRU":
        cell_attrs["linear_before_reset"] = int(lbr)
    if direction != "forward":
        cell_attrs["direction"] = direction
    if activations is not None:
        cell_attrs["activations"] = activations
    if clip is not None:
        cell_attrs["clip"] = clip

    prev = "X0"
    for layer in range(layers):
        last = layer == layers - 1
        h_name = "h_out" if last else f"h_{layer}"
        cell_in = [prev, f"W{layer}", f"R{layer}", f"B{layer}", "sl" if sequence_lens else "", f"h{layer}_in"]
        cell_out = [f"Y_{layer}", h_name]
        if op == "LSTM":
            cell_in.append(f"c{layer}_in")
            cell_out.append(f"c{layer}_out")
            if peepholes:
                inits.append(_init(f"P{layer}", np.zeros(3 * H, dtype=np.float32)))
                cell_in.append(f"P{layer}")
        nodes.append(helper.make_node(op, cell_in, cell_out, **cell_attrs))
        prev = h_name

    # Head: consume h_out, the sequence output Y_0, or the real drone chain that
    # extracts the last step from Y (Squeeze -> Transpose -> Gather).
    if consume_sequence:
        nodes.append(helper.make_node("Reshape", ["Y_0", "sh"], ["yflat"]))
        head_src = "yflat"
    elif last_step:
        inits += [_int_init("ax1", [1]), _int_init("last", [-1])]
        nodes += [
            helper.make_node("Squeeze", ["Y_0", "ax1"], ["ls_sq"]),
            helper.make_node("Transpose", ["ls_sq"], ["ls_tr"], perm=[1, 0, 2]),
            helper.make_node("Gather", ["ls_tr", "last"], ["ls_g"], axis=1),
            helper.make_node("Reshape", ["ls_g", "sh"], ["hflat"]),
        ]
        head_src = "hflat"
    else:
        nodes.append(helper.make_node("Reshape", ["h_out", "sh"], ["hflat"]))
        head_src = "hflat"
    nodes.append(helper.make_node("MatMul", [head_src, "Whead"], ["action"]))

    ins = [_vi("obs", [batch, OBS])]
    outs = [_vi("action", [batch, ACT]), _vi("h_out", [1, seq, H])]
    for layer in range(layers):
        ins.append(_vi(f"h{layer}_in", [1, seq, H]))
        if op == "LSTM":
            ins.append(_vi(f"c{layer}_in", [1, seq, H]))
    if op == "LSTM":
        outs.append(_vi("c_out", [1, seq, H]))

    path = _save(nodes, ins, outs, inits, tmp_path, name=f"{op.lower()}.onnx", opset=14)
    ref = {"weights": weights, "Win": None, "Whead": None, "H": H, "lbr": lbr}
    # Recover W1/W2 as f64 for the oracle.
    ref["Win"] = np.asarray([t for t in inits if t.name == "Win"][0].float_data).reshape(OBS, I).astype(np.float64)
    ref["Whead"] = np.asarray([t for t in inits if t.name == "Whead"][0].float_data).reshape(H, ACT).astype(np.float64)
    return path, ref


def _ref_forward(op, obs, states, ref):
    """Run the numpy oracle through every layer; returns (action, new_states)."""
    H = ref["H"]
    x = np.asarray(obs, dtype=np.float64) @ ref["Win"]
    new_states = []
    for layer, (w, r, b) in enumerate(ref["weights"]):
        h, c = states[layer]
        h_next, c_next = _ref_cell(op, x, h, c, w, r, b, H, ref["lbr"])
        new_states.append((h_next, c_next))
        x = h_next
    return x @ ref["Whead"], new_states


def _state_names(op, layers=1):
    ports = []
    for layer in range(layers):
        ports.append(f"state_h_{layer}")
        if op == "LSTM":
            ports.append(f"state_c_{layer}")
    return ports


def _feed_states(op, states, layers=1):
    feed = {}
    for layer, (h, c) in enumerate(states):
        feed[f"state_h_{layer}"] = h
        if op == "LSTM":
            feed[f"state_c_{layer}"] = c
    return feed


@pytest.mark.parametrize("op", _RECURRENT_OPS)
class TestRecurrent:
    def test_ports_and_state_ports(self, op, tmp_path):
        path, _ = _recurrent_policy(op, tmp_path)
        cg = import_onnx_policy(path)
        assert cg.inputs == [STATE_PORT, *_state_names(op)]
        assert cg.outputs == [OUTPUT_PORT]
        assert cg.state_inputs == _state_names(op)
        assert cg.state_outputs == ["state_hc_0"] if op == "LSTM" else cg.state_outputs == ["state_h_0"]

    def test_cell_is_one_fused_node(self, op, tmp_path):
        """The whole cell is a single VM node, not a gate-by-gate decomposition."""
        path, _ = _recurrent_policy(op, tmp_path)
        cg = import_onnx_policy(path)
        assert _op_names(cg).count(op.lower()) == 1
        # and nothing from the decomposed form leaked in
        for leaked in ("sigmoid", "tanh"):
            assert leaked not in _op_names(cg)

    def test_matches_numpy_reference(self, op, tmp_path):
        path, ref = _recurrent_policy(op, tmp_path)
        cg = import_onnx_policy(path)
        H = ref["H"]
        rng = np.random.default_rng(11)
        obs = rng.normal(0.0, 0.5, 5)
        h0 = rng.normal(0.0, 0.5, H)
        c0 = rng.normal(0.0, 0.5, H)
        feed = {STATE_PORT: obs, **_feed_states(op, [(h0, c0)])}
        got = interpret(cg.graph, feed)
        exp_u, exp_states = _ref_forward(op, obs, [(h0, c0)], ref)
        np.testing.assert_allclose(got[OUTPUT_PORT], exp_u, atol=1e-12)
        h_next, c_next = exp_states[0]
        if op == "LSTM":
            assert c_next is not None
            np.testing.assert_allclose(got["state_hc_0"], np.concatenate([h_next, c_next]), atol=1e-12)
        else:
            np.testing.assert_allclose(got["state_h_0"], h_next, atol=1e-12)

    def test_all_nodes_rank_at_most_two(self, op, tmp_path):
        path, _ = _recurrent_policy(op, tmp_path)
        cg = import_onnx_policy(path)
        assert all(len(n.shape) <= 2 for n in cg.graph.nodes)

    def test_state_feedback_changes_the_next_tick(self, op, tmp_path):
        """The recurrence is live: feeding the state back must change the action."""
        path, ref = _recurrent_policy(op, tmp_path)
        cg = import_onnx_policy(path)
        H = ref["H"]
        obs = np.linspace(-0.4, 0.4, 5)
        first = interpret(cg.graph, {STATE_PORT: obs, **_feed_states(op, [(np.zeros(H), np.zeros(H))])})
        state = first["state_hc_0"] if op == "LSTM" else first["state_h_0"]
        h = state[:H]
        c = state[H:] if op == "LSTM" else np.zeros(H)
        second = interpret(cg.graph, {STATE_PORT: obs, **_feed_states(op, [(h, c)])})
        assert not np.allclose(first[OUTPUT_PORT], second[OUTPUT_PORT])

    def test_stacked_cells_get_distinct_state_ports(self, op, tmp_path):
        """Two stacked cells (a real G1-humanoid shape) get one port pair each."""
        path, ref = _recurrent_policy(op, tmp_path, layers=2)
        cg = import_onnx_policy(path)
        assert cg.state_inputs == _state_names(op, layers=2)
        assert cg.state_outputs == (["state_hc_0", "state_hc_1"] if op == "LSTM" else ["state_h_0", "state_h_1"])
        H = ref["H"]
        rng = np.random.default_rng(3)
        states = [(rng.normal(0, 0.5, H), rng.normal(0, 0.5, H)) for _ in range(2)]
        obs = rng.normal(0, 0.5, 5)
        got = interpret(cg.graph, {STATE_PORT: obs, **_feed_states(op, states, layers=2)})
        exp_u, _ = _ref_forward(op, obs, states, ref)
        np.testing.assert_allclose(got[OUTPUT_PORT], exp_u, atol=1e-12)
        assert _op_names(cg).count(op.lower()) == 2


class TestRecurrentGruFlag:
    def test_linear_before_reset_is_baked_and_changes_the_result(self, tmp_path):
        """The two reset placements must produce different graphs and numbers."""
        h = np.array([0.3, -0.2, 0.5])
        x = np.linspace(-0.5, 0.5, 5)  # the fixture obs port is 5-wide
        outs = {}
        for lbr in (0, 1):
            path, ref = _recurrent_policy("GRU", tmp_path, lbr=lbr)
            cg = import_onnx_policy(path)
            node = next(n for n in cg.graph.nodes if n.op == "gru")
            assert bool(node.attrs.get("linear_before_reset", False)) == bool(lbr)
            outs[lbr] = interpret(cg.graph, {STATE_PORT: x, "state_h_0": h})[OUTPUT_PORT]
            exp, _ = _ref_forward("GRU", x, [(h, None)], ref)
            np.testing.assert_allclose(outs[lbr], exp, atol=1e-12)
        assert not np.allclose(outs[0], outs[1])


class TestRecurrentProducedWeights:
    def test_gru_weight_sliced_from_a_larger_initializer(self, tmp_path):
        """A torch GRU export slices/reorders its gate blocks into W.

        The shape-glue fold turns that Slice subtree into a constant, so the
        cell's weight is a *produced* constant rather than an initializer name;
        ``_cell_weight`` must resolve it.
        """
        from onnx import helper

        H, I, OBS, ACT = 3, 4, 5, 2
        ng = 3
        rng = np.random.default_rng(11)
        w_real = rng.normal(0, 0.3, (ng * H, I))
        w_pad = rng.normal(0, 0.3, (ng * H, I))
        w_src = np.concatenate([w_real, w_pad], axis=0).astype(np.float32)
        r = rng.normal(0, 0.3, (ng * H, H)).astype(np.float32)
        b = rng.normal(0, 0.3, (2 * ng * H,)).astype(np.float32)
        inits = [
            _init("Win", rng.normal(0, 0.3, (OBS, I))),
            _init("Whead", rng.normal(0, 0.3, (H, ACT))),
            _init("Wsrc", w_src),
            _init("R", r),
            _init("B", b),
            _int_init("sx", [1, 1, I]),
            _int_init("sh", [1, H]),
            _int_init("sl", [0]),
            _int_init("se", [ng * H]),
            _int_init("sax", [0]),
        ]
        nodes = [
            helper.make_node("MatMul", ["obs", "Win"], ["x2"]),
            helper.make_node("Reshape", ["x2", "sx"], ["X"]),
            helper.make_node("Slice", ["Wsrc", "sl", "se", "sax"], ["W"]),
            helper.make_node("GRU", ["X", "W", "R", "B", "", "h_in"], ["Y", "h_out"], hidden_size=H),
            helper.make_node("Reshape", ["h_out", "sh"], ["hf"]),
            helper.make_node("MatMul", ["hf", "Whead"], ["action"]),
        ]
        ins = [_vi("obs", [1, OBS]), _vi("h_in", [1, 1, H])]
        outs = [_vi("action", [1, ACT]), _vi("h_out", [1, 1, H])]
        path = _save(nodes, ins, outs, inits, tmp_path, name="gru_sliced.onnx", opset=14)

        cg = import_onnx_policy(path)
        assert cg.inputs == [STATE_PORT, "state_h_0"]
        rng2 = np.random.default_rng(5)
        obs = rng2.normal(0, 0.5, OBS)
        h0 = rng2.normal(0, 0.5, H)
        got = interpret(cg.graph, {STATE_PORT: obs, "state_h_0": h0})
        w1 = np.asarray([t for t in inits if t.name == "Win"][0].float_data).reshape(OBS, I).astype(np.float64)
        w2 = np.asarray([t for t in inits if t.name == "Whead"][0].float_data).reshape(H, ACT).astype(np.float64)
        h_next, _ = _ref_cell("GRU", obs @ w1, h0, None, w_real.astype(np.float64), r.astype(np.float64), b.astype(np.float64), H)
        np.testing.assert_allclose(got[OUTPUT_PORT], h_next @ w2, atol=1e-12)
        np.testing.assert_allclose(got["state_h_0"], h_next, atol=1e-12)


class TestRecurrentMlAgentsLayout:
    def test_recurrent_in_and_out_are_intercepted(self, tmp_path):
        """An ML-Agents LSTM slices ``recurrent_in`` and concats ``recurrent_out``.

        Both are glue around the cell's state; the importer must bind its own
        state ports and drop the glue (the cell's ``[h ‖ c]`` output already is
        ``recurrent_out``).
        """
        from onnx import helper

        H, I, OBS, ACT = 3, 4, 5, 2
        rng = np.random.default_rng(2)
        ng = 4
        inits = [
            _init("Win", rng.normal(0, 0.3, (OBS, I))),
            _init("Whead", rng.normal(0, 0.3, (H, ACT))),
            _init("W", rng.normal(0, 0.3, (1, ng * H, I))),
            _init("R", rng.normal(0, 0.3, (1, ng * H, H))),
            _init("B", rng.normal(0, 0.3, (1, 2 * ng * H))),
            _int_init("sx", [1, 1, I]),
            _int_init("sh", [1, H]),
            _int_init("s0", [0]),
            _int_init("e0", [H]),
            _int_init("sH", [H]),
            _int_init("eMAX", [2**31 - 1]),
            _int_init("ax", [2]),
        ]
        nodes = [
            helper.make_node("MatMul", ["obs", "Win"], ["x2"]),
            helper.make_node("Reshape", ["x2", "sx"], ["X"]),
            helper.make_node("Slice", ["recurrent_in", "s0", "e0", "ax"], ["h0"]),
            helper.make_node("Slice", ["recurrent_in", "sH", "eMAX", "ax"], ["c0"]),
            helper.make_node("LSTM", ["X", "W", "R", "B", "", "h0", "c0"], ["Y", "Y_h", "Y_c"], hidden_size=H),
            helper.make_node("Reshape", ["Y_h", "sh"], ["hf"]),
            helper.make_node("MatMul", ["hf", "Whead"], ["action"]),
            helper.make_node("Concat", ["Y_h", "Y_c"], ["recurrent_out"], axis=2),
        ]
        ins = [_vi("obs", [1, OBS]), _vi("recurrent_in", [1, 1, 2 * H])]
        outs = [_vi("action", [1, ACT]), _vi("recurrent_out", [1, 1, 2 * H])]
        path = _save(nodes, ins, outs, inits, tmp_path, name="mlagents.onnx", opset=14)

        cg = import_onnx_policy(path)
        assert cg.inputs == [STATE_PORT, "state_h_0", "state_c_0"]
        assert cg.state_outputs == ["state_hc_0"]
        # the ONNX glue is unreachable from the action, so it is not translated
        assert "concat" not in _op_names(cg)

        H_ = H
        rng2 = np.random.default_rng(5)
        obs = rng2.normal(0, 0.5, OBS)
        h0 = rng2.normal(0, 0.5, H_)
        c0 = rng2.normal(0, 0.5, H_)
        got = interpret(cg.graph, {STATE_PORT: obs, "state_h_0": h0, "state_c_0": c0})
        w = np.asarray([t for t in inits if t.name == "W"][0].float_data).reshape(4 * H_, I).astype(np.float64)
        r = np.asarray([t for t in inits if t.name == "R"][0].float_data).reshape(4 * H_, H_).astype(np.float64)
        b = np.asarray([t for t in inits if t.name == "B"][0].float_data).reshape(8 * H_).astype(np.float64)
        w1 = np.asarray([t for t in inits if t.name == "Win"][0].float_data).reshape(OBS, I).astype(np.float64)
        w2 = np.asarray([t for t in inits if t.name == "Whead"][0].float_data).reshape(H_, ACT).astype(np.float64)
        h_next, c_next = _ref_cell("LSTM", obs @ w1, h0, c0, w, r, b, H_)
        assert c_next is not None
        np.testing.assert_allclose(got[OUTPUT_PORT], h_next @ w2, atol=1e-12)
        np.testing.assert_allclose(got["state_hc_0"], np.concatenate([h_next, c_next]), atol=1e-12)


class TestRecurrentRejections:
    def _expect(self, op, tmp_path, match, **kwargs):
        path, _ = _recurrent_policy(op, tmp_path, **kwargs)
        with pytest.raises(NotImplementedError, match=match):
            import_onnx_policy(path)

    def test_bidirectional_rejected(self, tmp_path):
        self._expect("LSTM", tmp_path, "direction", direction="reverse")

    def test_gate_clip_rejected(self, tmp_path):
        self._expect("LSTM", tmp_path, "clip", clip=2.0)

    def test_custom_activations_rejected(self, tmp_path):
        self._expect("LSTM", tmp_path, "activations", activations=["Sigmoid", "Tanh", "Relu"])

    def test_sequence_lens_rejected(self, tmp_path):
        self._expect("GRU", tmp_path, "sequence_lens", sequence_lens=True)

    def test_peepholes_rejected(self, tmp_path):
        self._expect("LSTM", tmp_path, "peepholes", peepholes=True)

    def test_sequence_output_aliases_the_step_output(self, tmp_path):
        """With seq == 1 the ONNX sequence output Y *is* Y_h, so consuming Y works.

        The drone policies depend on this: they read ``Y`` through a
        Squeeze/Transpose/Gather "take the last step" chain.
        """
        path, ref = _recurrent_policy("LSTM", tmp_path, consume_sequence=True)
        cg = import_onnx_policy(path)
        H = ref["H"]
        rng = np.random.default_rng(11)
        obs = rng.normal(0.0, 0.5, 5)
        h0 = rng.normal(0.0, 0.5, H)
        c0 = rng.normal(0.0, 0.5, H)
        got = interpret(cg.graph, {STATE_PORT: obs, **_feed_states("LSTM", [(h0, c0)])})
        exp_u, _ = _ref_forward("LSTM", obs, [(h0, c0)], ref)
        np.testing.assert_allclose(got[OUTPUT_PORT], exp_u, atol=1e-12)

    def test_extra_direction_axis_rejected(self, tmp_path):
        self._expect("GRU", tmp_path, "num_directions", extra_direction=True)

    def test_default_valued_activation_alpha_is_accepted(self, tmp_path):
        """alpha/beta only parameterize non-default activations.

        Some exporters always emit a default-valued pair; since the activations
        themselves must be the ONNX defaults, these can be ignored rather than
        failing the import.
        """
        from onnx import helper

        path, _ref = _recurrent_policy("LSTM", tmp_path)
        model = onnx.load(path)
        lstm = next(n for n in model.graph.node if n.op_type == "LSTM")
        lstm.attribute.extend(
            [
                helper.make_attribute("activation_alpha", [0.5, 0.0, 0.0]),
                helper.make_attribute("activation_beta", [0.0, 0.0, 0.0]),
            ]
        )
        onnx.save(model, path)
        cg = import_onnx_policy(path)
        assert "lstm" in _op_names(cg)


# ─── shape / metadata glue ──────────────────────────────────────────────────


class TestShapeGlue:
    """ONNX's integer-tensor shape algebra has no VM representation.

    Every operand is known at import time, so each op must either fold to a
    constant or collapse to a reshape — never become a runtime op. The last-step
    idiom (Squeeze/Transpose/Gather over a sequence output) is what makes the
    real drone policies importable.
    """

    def test_squeeze_of_a_singleton_axis_is_shape_only(self, tmp_path):
        from onnx import helper

        # const w (1, 3) -> Squeeze(axes=[0]) -> (3,) -> Mul with the state.
        w = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        path = _save(
            [
                helper.make_node("Squeeze", ["w", "ax0"], ["w1d"]),
                helper.make_node("Mul", ["state", "w1d"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_init("w", w), _int_init("ax0", [0])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 1.0, 1.0])), [1.0, 2.0, 3.0], rtol=1e-12)
        # the squeeze is metadata: it must not survive as a runtime op
        assert "squeeze" not in _op_names(cg)

    def test_unsqueeze_round_trips_to_the_same_values(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Unsqueeze", ["state", "ax0"], ["u"]),
                helper.make_node("Squeeze", ["u", "ax0"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [_int_init("ax0", [0])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([0.5, -1.5, 2.5])
        np.testing.assert_allclose(_run(cg, x), x, rtol=1e-12)

    def test_cast_to_float_is_a_noop(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Cast", ["state"], ["y"], to=1)],  # to = FLOAT
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.5, 2.5, 3.5])
        np.testing.assert_allclose(_run(cg, x), x, rtol=1e-12)
        assert "cast" not in _op_names(cg)

    def test_dynamic_shape_idiom_folds_to_constants(self, tmp_path):
        """Shape -> Gather -> Unsqueeze -> Concat -> Reshape is pure metadata.

        This is the exporter's generic "reshape to the input's own size" pattern;
        with the whole subtree known at import time it must fold away entirely.
        """
        from onnx import helper

        path = _save(
            [
                helper.make_node("Shape", ["state"], ["s"]),
                helper.make_node("Gather", ["s", "idx0"], ["d"], axis=0),
                helper.make_node("Unsqueeze", ["d", "ax0"], ["d1"]),
                helper.make_node("Concat", ["d1"], ["shape"], axis=0),
                helper.make_node("Reshape", ["state", "shape"], ["y"]),
            ],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_int_init("idx0", 0), _int_init("ax0", [0])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([4.0, 5.0])
        np.testing.assert_allclose(_run(cg, x), x, rtol=1e-12)
        # the shape algebra is gone; only the data path remains
        assert not {"shape", "gather", "unsqueeze", "concat"} & set(_op_names(cg))

    def test_shape_reports_declared_dims_of_a_collapsed_image(self, tmp_path):
        """``Shape`` over an image must report the ONNX dims, not the VM's 2-D ones.

        A declared rank-4 ``(1, C, H, W)`` observation is folded to ``(C, H*W)``
        inside the VM, so reading the bound shape back reported ``[C, H*W]`` where
        ONNX declares ``[1, C, H, W]``. MobileNetV2's classifier tail is exactly
        this idiom — ``Shape -> Gather(0) -> Unsqueeze -> Concat([-1]) -> Reshape``
        — and it produced a ``[C, -1]`` target that killed the final ``Gemm``.
        The assertion is on values, since the whole subtree runs before that Gemm.
        """
        from onnx import helper

        # obs (1, 2, 3, 4): channel 0 = 1..12 (mean 6.5), channel 1 = 13..24 (18.5).
        path = _save(
            [
                helper.make_node("GlobalAveragePool", ["obs"], ["gap"]),
                helper.make_node("Shape", ["obs"], ["s"]),
                helper.make_node("Gather", ["s", "idx0"], ["d"], axis=0),
                helper.make_node("Unsqueeze", ["d", "ax0"], ["d1"]),
                helper.make_node("Concat", ["d1", "neg1"], ["target"], axis=0),
                helper.make_node("Reshape", ["gap", "target"], ["flat"]),
                helper.make_node("Gemm", ["flat", "w", "b"], ["y"], transB=1),
            ],
            [_vi("obs", [1, 2, 3, 4])],
            [_vi("y", [1, 2])],
            [
                _init("w", np.eye(2, dtype=np.float32)),
                _init("b", np.array([0.5, -0.5], dtype=np.float32)),
                _int_init("idx0", 0),
                _int_init("ax0", [0]),
                _int_init("neg1", [-1]),
            ],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, np.arange(1.0, 25.0)).ravel(), [7.0, 18.0], atol=1e-6)

    def test_shape_honors_the_opset15_start_end_window(self, tmp_path):
        """``Shape(start, end)`` is a window, not the whole vector.

        The op was folded as the full dim vector regardless of ``start``/``end``,
        so ``Shape(obs, start=1, end=2)`` over a declared ``(1, 2, 6)`` yielded
        ``[1, 2, 6]``: a ``Reshape`` target with the wrong rank, refused later at
        an unrelated op. ``[2, -1]`` here is only reachable if the window is read.
        """
        from onnx import helper

        # obs (1, 2, 3, 3): channel 0 = 1..9 (mean 5), channel 1 = 10..18 (14).
        path = _save(
            [
                helper.make_node("GlobalAveragePool", ["obs"], ["gap"]),
                helper.make_node("Shape", ["obs"], ["s"], start=1, end=2),
                # [-1, 2]: the window dim trails, so the target is a row vector
                helper.make_node("Concat", ["neg1", "s"], ["target"], axis=0),
                helper.make_node("Reshape", ["gap", "target"], ["flat"]),
                helper.make_node("Gemm", ["flat", "w", "b"], ["y"], transB=1),
            ],
            [_vi("obs", [1, 2, 3, 3])],
            [_vi("y", [1, 2])],
            [
                _init("w", np.eye(2, dtype=np.float32)),
                _init("b", np.array([0.5, -0.5], dtype=np.float32)),
                _int_init("ax0", [0]),
                _int_init("neg1", [-1]),
            ],
            tmp_path,
            opset=15,  # start/end exist from opset 15 on
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(
            _run(cg, np.arange(1.0, 19.0)).ravel(), [5.5, 13.5], atol=1e-6
        )

    @pytest.mark.parametrize(
        "start,end,expected",
        [
            (None, None, (1, 2, 3, 4)),
            (1, None, (2, 3, 4)),
            (None, 2, (1, 2)),
            (-2, None, (3, 4)),
            (None, -1, (1, 2, 3)),
            (3, 1, ()),
        ],
    )
    def test_shape_window_clamps_like_onnx(self, start, end, expected):
        """The window follows ONNX's own clamping, so a negative index is not a slice bug."""
        from shinro.codegen.onnx_import import _shape_window

        assert _shape_window((1, 2, 3, 4), 4, start, end) == expected

    def test_a_window_over_a_collapsed_batch_axis_refuses(self):
        """No window is computable when the fold dropped the axis it would name.

        At a declared rank <= 2 the fold reports the VM-bound shape, so a declared
        ``(1, 6)`` arrives as ``(6,)``: ``Shape(start=1)`` means ``[6]`` to ONNX
        but the vector has no axis 1. Slicing it anyway yields an empty const and
        the failure lands on a downstream ``Reshape``.
        """
        from shinro.codegen.onnx_import import _shape_window

        assert _shape_window((6,), 2, None, None) == (6,)
        with pytest.raises(NotImplementedError, match="declared rank-2"):
            _shape_window((6,), 2, 1, None)

    def test_a_disagreeing_declaration_refuses(self):
        """A declaration whose element count contradicts the bound value is refused.

        Folding the squeezed bound dims there would re-create exactly the
        ``[C, -1]`` target ``_shape_dims`` exists to remove, and the failure would
        surface later as an unrelated ``Reshape``/``Gemm`` shape error.
        """
        from types import SimpleNamespace
        from typing import Any

        from shinro.codegen.onnx_import import _OnnxImporter

        # A stand-in for the importer: _shape_dims reads exactly these three members.
        fake: Any = SimpleNamespace(
            value_of=lambda _id: np.zeros(12),
            tensor=lambda name: name,
            declared_shapes={"obs": (1, 2, 7)},  # 14 values, not 12
        )
        with pytest.raises(NotImplementedError, match="hold 14 values but the tensor"):
            _OnnxImporter._shape_dims(fake, "obs")

    def test_last_step_idiom_collapses(self, tmp_path):
        """The real drone chain over the sequence output Y collapses away.

        Squeeze -> Transpose(perm longer than the rank) -> Gather of the last
        element only moves axes the VM already collapsed, so it must vanish
        instead of needing a rank-3 runtime op.
        """
        path, ref = _recurrent_policy("GRU", tmp_path, last_step=True)
        cg = import_onnx_policy(path)
        assert not {"squeeze", "transpose", "gather"} & set(_op_names(cg))
        H = ref["H"]
        rng = np.random.default_rng(11)
        obs = rng.normal(0.0, 0.5, 5)
        h0 = rng.normal(0.0, 0.5, H)
        got = interpret(cg.graph, {STATE_PORT: obs, **_feed_states("GRU", [(h0, None)])})
        exp_u, _ = _ref_forward("GRU", obs, [(h0, None)], ref)
        np.testing.assert_allclose(got[OUTPUT_PORT], exp_u, atol=1e-12)

    def test_gather_selects_from_a_data_tensor(self, tmp_path):
        """A genuine selection becomes a runtime ``gather`` node."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Gather", ["m", "idx"], ["y"], axis=0),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(3, 4, dtype=np.float32)), _int_init("idx", [0, 2])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "gather" in _op_names(cg)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), [x[0], x[2]], rtol=1e-12)

    def test_gather_negative_index(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Gather", ["m", "idx"], ["y"], axis=0),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 1])],
            [_init("w", np.eye(3, 4, dtype=np.float32)), _int_init("idx", [-1])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 2.0, 3.0])
        m = x @ np.eye(3, 4)  # the gathered tensor is (4,), not the 3-wide state
        np.testing.assert_allclose(_run(cg, x), [m[-1]], rtol=1e-12)

    def test_gather_scalar_index_rejected(self, tmp_path):
        """A scalar index drops the axis in ONNX, which the flat VM cannot express."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Gather", ["m", "idx"], ["y"], axis=0),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None])],
            [_init("w", np.eye(3, 4, dtype=np.float32)), _int_init("idx", 1)],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="scalar index"):
            import_onnx_policy(path)

    def test_gather_out_of_range_index_rejected(self, tmp_path):
        """A baked index is checked at import, so the kernel's clamp is unreachable."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Gather", ["m", "idx"], ["y"], axis=0),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 1])],
            [_init("w", np.eye(3, 4, dtype=np.float32)), _int_init("idx", [9])],
            tmp_path,
        )
        with pytest.raises(ValueError, match="out of range"):
            import_onnx_policy(path)

    def test_concat_single_input_is_a_noop(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Concat", ["m"], ["y"], axis=-1),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", np.eye(3, 2, dtype=np.float32))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), x @ np.eye(3, 2), rtol=1e-12)
        assert "concat" not in _op_names(cg)

    def test_concat_joins_two_data_tensors(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Concat", ["state", "state"], ["y"], axis=0)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 6])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "concat" in _op_names(cg)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), np.concatenate([x, x]), rtol=1e-12)

    def test_concat_negative_axis_on_1d_is_axis_zero(self, tmp_path):
        """axis=-1 on 1-D operands normalizes to the only representable axis."""
        from onnx import helper

        path = _save(
            [helper.make_node("Concat", ["state", "state"], ["y"], axis=-1)],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 6])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([4.0, 5.0, 6.0])
        np.testing.assert_allclose(_run(cg, x), np.concatenate([x, x]), rtol=1e-12)


# ─── Slice / ArgMax (decomposed attention & gate reordering) ────────────────


class TestSlice:
    """ONNX ``Slice`` folds to a const, or becomes a single-axis VM slice."""

    def test_constant_weight_slice_folds_to_const(self, tmp_path):
        """Slicing an initializer is import-time arithmetic (torch GRU gates)."""
        from onnx import helper

        w = np.arange(12, dtype=np.float32).reshape(6, 2)
        path = _save(
            [
                helper.make_node("Slice", ["w", "st", "en", "ax"], ["ws"]),
                helper.make_node("MatMul", ["state", "ws"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [_init("w", w), _int_init("st", [3]), _int_init("en", [6]), _int_init("ax", [0])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "slice" not in _op_names(cg)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), x @ w[3:6].astype(np.float64), rtol=1e-6)

    def test_constant_slice_negative_step_reverses(self, tmp_path):
        """A negative step and negative bounds follow numpy indexing exactly."""
        from onnx import helper

        w = np.arange(12, dtype=np.float32).reshape(6, 2)
        path = _save(
            [
                helper.make_node("Slice", ["w", "st", "en", "ax", "sp"], ["ws"]),
                helper.make_node("MatMul", ["state", "ws"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 2])],
            [
                _init("w", w),
                _int_init("st", [-1]),
                _int_init("en", [2]),
                _int_init("ax", [0]),
                _int_init("sp", [-1]),
            ],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(_run(cg, x), x @ w[5:2:-1].astype(np.float64), rtol=1e-6)

    def test_opset1_attribute_form(self, tmp_path):
        """The opset-1 spelling carries starts/ends/axes as attributes."""
        from onnx import helper

        path = _save(
            [helper.make_node("Slice", ["state"], ["s"], starts=[1], ends=[3], axes=[0])],
            [_vi("state", [None, 4])],
            [_vi("s", [None, 2])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "slice" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 2.0, 3.0, 4.0])), [2.0, 3.0], rtol=1e-12)

    def test_runtime_1d_slice_normalizes_negative_bounds(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Slice", ["state", "st", "en"], ["s"])],
            [_vi("state", [None, 5])],
            [_vi("s", [None, 3])],
            [_int_init("st", [-2]), _int_init("en", [2**63 - 1])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "slice" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.arange(5.0)), [3.0, 4.0], rtol=1e-12)

    def test_runtime_2d_column_slice_becomes_gather(self, tmp_path):
        """A single-axis step-1 slice on axis 1 reuses the gather kernel."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "sh2"], ["x"]),
                helper.make_node("Slice", ["x", "st", "en", "ax"], ["s"]),
                helper.make_node("Reshape", ["s", "sh1"], ["s1"]),
                helper.make_node("MatMul", ["s1", "w"], ["y"]),
            ],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 2])],
            [
                _init("w", np.ones((2, 2))),
                _int_init("sh2", [1, 4]),
                _int_init("sh1", [2]),
                _int_init("st", [1]),
                _int_init("en", [3]),
                _int_init("ax", [1]),
            ],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "gather" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([10.0, 20.0, 30.0, 40.0])), [50.0, 50.0], rtol=1e-12)

    def test_full_slice_is_a_noop(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Slice", ["state", "st", "en"], ["s"])],
            [_vi("state", [None, 3])],
            [_vi("s", [None, 3])],
            [_int_init("st", [0]), _int_init("en", [3])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "slice" not in _op_names(cg) and "gather" not in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0], rtol=1e-12)

    def test_stepped_runtime_slice_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Slice", ["state", "st", "en", "ax", "sp"], ["s"])],
            [_vi("state", [None, 6])],
            [_vi("s", [None, 3])],
            [_int_init("st", [0]), _int_init("en", [6]), _int_init("ax", [0]), _int_init("sp", [2])],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="step"):
            import_onnx_policy(path)

    def test_multi_axis_runtime_slice_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "sh2"], ["x"]),
                helper.make_node("Slice", ["x", "st", "en", "ax"], ["s"]),
            ],
            [_vi("state", [None, 4])],
            [_vi("s", [None, 1])],
            [
                _int_init("sh2", [2, 2]),
                _int_init("st", [0, 0]),
                _int_init("en", [1, 1]),
                _int_init("ax", [0, 1]),
            ],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="one axis at a time"):
            import_onnx_policy(path)

    def test_non_constant_bounds_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Abs", ["state"], ["st"]),
                helper.make_node("Slice", ["state", "st", "en"], ["s"]),
            ],
            [_vi("state", [None, 4])],
            [_vi("s", [None, 2])],
            [_int_init("en", [2])],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="not a constant"):
            import_onnx_policy(path)

    def test_unknown_attribute_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Slice", ["state"], ["s"], starts=[0], ends=[2], bogus=1)],
            [_vi("state", [None, 4])],
            [_vi("s", [None, 2])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="bogus"):
            import_onnx_policy(path)


class TestArgMax:
    """ONNX ``ArgMax`` maps onto the VM's whole-tensor ``argmax``."""

    def test_1d_default_keepdims(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("ArgMax", ["state"], ["idx"], axis=0)],
            [_vi("state", [None, 4])],
            [_vi("idx", [1])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "argmax" in _op_names(cg)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 5.0, 2.0, 0.0])), [1.0], rtol=1e-12)

    def test_1d_no_keepdims_is_scalar(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("ArgMax", ["state"], ["idx"], axis=0, keepdims=0),
                helper.make_node("Reshape", ["idx", "sh1"], ["i1"]),
            ],
            [_vi("state", [None, 4])],
            [_vi("i1", [1])],
            [_int_init("sh1", [1])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 5.0, 2.0, 0.0])), [1.0], rtol=1e-12)

    def test_2d_batch1_last_axis(self, tmp_path):
        """An ML-Agents ``(1, n)`` logits block reduces over the last axis."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "sh2"], ["x"]),
                helper.make_node("ArgMax", ["x"], ["idx"], axis=1, keepdims=1),
                helper.make_node("Reshape", ["idx", "sh1"], ["i1"]),
                helper.make_node("MatMul", ["i1", "w"], ["y"]),
            ],
            [_vi("state", [None, 4])],
            [_vi("y", [None, 2])],
            [
                _init("w", np.ones((1, 2))),
                _int_init("sh2", [1, 4]),
                _int_init("sh1", [1]),
            ],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        np.testing.assert_allclose(_run(cg, np.array([1.0, 5.0, 2.0, 0.0])), [1.0, 1.0], rtol=1e-12)

    def test_non_collapsible_axis_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "sh2"], ["x"]),
                helper.make_node("ArgMax", ["x"], ["idx"], axis=1),
            ],
            [_vi("state", [None, 4])],
            [_vi("idx", [None, 2])],
            [_int_init("sh2", [2, 2])],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="every other axis must be 1"):
            import_onnx_policy(path)

    def test_select_last_index_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("ArgMax", ["state"], ["idx"], axis=0, select_last_index=1)],
            [_vi("state", [None, 4])],
            [_vi("idx", [1])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="select_last_index"):
            import_onnx_policy(path)

    def test_unknown_attribute_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("ArgMax", ["state"], ["idx"], axis=0, bogus=1)],
            [_vi("state", [None, 4])],
            [_vi("idx", [1])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="bogus"):
            import_onnx_policy(path)


# ─── host-supplied randomness ───────────────────────────────────────────────


class TestHostNoise:
    """In-network RNG is the *host's* job: the kernel stays a pure function.

    ``RandomNormalLike`` therefore becomes a ``noise_<k>`` input port the adapter
    fills with standard-normal draws, exactly like MPPI's epsilon and the
    sampling action spaces — no random op enters the VM.
    """

    def _noise_policy(self, tmp_path, op="RandomNormalLike", attrs: dict[str, Any] | None = None):
        """``y = state + <noise>(state)`` — the host noise is the only unknown."""
        from onnx import helper

        node = helper.make_node(op, ["state"], ["eps"], **(attrs or {"dtype": 1}))
        return _save(
            [node, helper.make_node("Add", ["state", "eps"], ["y"])],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )

    def test_random_normal_like_becomes_a_noise_port(self, tmp_path):
        cg = import_onnx_policy(self._noise_policy(tmp_path))
        assert cg.inputs == [STATE_PORT, "noise_0"]
        assert cg.state_outputs == []
        out = interpret(cg.graph, {STATE_PORT: np.array([1.0, 1.0, 1.0]), "noise_0": np.array([1.0, 2.0, 3.0])})
        np.testing.assert_allclose(out[OUTPUT_PORT], [2.0, 3.0, 4.0], rtol=1e-12)

    def test_two_noise_ops_get_distinct_ports(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("RandomNormalLike", ["state"], ["e0"], dtype=1),
                helper.make_node("RandomNormalLike", ["state"], ["e1"], dtype=1),
                helper.make_node("Add", ["state", "e0"], ["a"]),
                helper.make_node("Add", ["a", "e1"], ["y"]),
            ],
            [_vi("state", [None, 3])],
            [_vi("y", [None, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert cg.inputs == [STATE_PORT, "noise_0", "noise_1"]

    def test_random_normal_non_default_scale_rejected(self, tmp_path):
        """The host supplies N(0,1); silently ignoring a scale would be wrong."""
        path = self._noise_policy(
            tmp_path,
            op="RandomNormal",
            attrs={"dtype": 1, "scale": 2.0, "shape": None} if False else {"dtype": 1, "scale": 2.0},
        )
        with pytest.raises(ValueError, match="scale"):
            import_onnx_policy(path)

    def test_rank3_noise_shape_rejected(self, tmp_path):
        """A rank-3 noise tensor has no flat representation in the VM."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("RandomNormal", ["shape"], ["e"], dtype=1),
                helper.make_node("Add", ["state", "e"], ["y"]),
            ],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2, 2, 2])],
            [_int_init("shape", [2, 2, 2])],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="rank-3"):
            import_onnx_policy(path)


class TestReshapeMinusOne:
    """ONNX's ``-1`` infers a dimension; the VM has no runtime shape inference."""

    def test_minus_one_is_resolved(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node("Mul", ["r", "two"], ["y"]),
            ],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 6])],
            [_int_init("shape", [-1]), _init("two", np.float64(2.0))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.arange(6.0)
        np.testing.assert_allclose(_run(cg, x), x * 2.0, rtol=1e-12)

    def test_two_minus_ones_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Reshape", ["state", "shape"], ["y"])],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 3, 2])],
            [_int_init("shape", [-1, -1])],
            tmp_path,
        )
        with pytest.raises(ValueError, match="more than one -1"):
            import_onnx_policy(path)

    def test_indivisible_target_rejected(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Reshape", ["state", "shape"], ["y"])],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 4, 2])],
            [_int_init("shape", [-1, 4])],
            tmp_path,
        )
        with pytest.raises(ValueError, match="does not divide"):
            import_onnx_policy(path)


# ─── 1-D convolution ───────────────────────────────────────────────────────


class TestConv:
    """ONNX ``Conv`` → the fused ``conv`` op.

    The importer folds ONNX's ``(C_out, C_in, *kernel)`` weight into the
    kernel's flat ``(C_out, cin_g * kH * kW)`` rows and refuses the shapes the
    kernel genuinely cannot express (a 3-D kernel, ``SAME_*`` auto padding,
    asymmetric width padding) instead of approximating them. ``group > 1`` is
    expressed as torch's groups: one filter per group, all rows kept.
    """

    def test_cross_correlation_with_padding(self, tmp_path):
        from onnx import helper

        # out[p] = x[p - 1] - x[p + 1] + 0.5  (a difference filter, pad=1)
        w = np.array([[[[1.0, 0.0, -1.0]]]], dtype=np.float32)
        b = np.array([0.5], dtype=np.float32)
        path = _save(
            [helper.make_node("Conv", ["state", "w", "b"], ["y"], pads=[0, 1, 0, 1])],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 1, 1, 6])],
            [_init("w", w), _init("b", b)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "conv" in _op_names(cg)
        # A true convolution would flip the kernel and give x[p+1] - x[p-1].
        got = _run(cg, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        np.testing.assert_allclose(got.ravel(), np.array([-1.5] * 5 + [5.5]), atol=1e-12)

    def test_multi_channel_output(self, tmp_path):
        from onnx import helper

        # (C_out=2, C_in=1, 1, K=3): row 0 differences, row 1 is a unit tap
        w = np.array([[[[1.0, 0.0, -1.0]]], [[[0.0, 1.0, 0.0]]]], dtype=np.float32)
        b = np.array([0.5, -0.5], dtype=np.float32)
        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["x"]),
                helper.make_node("Conv", ["x", "w", "b"], ["c"], pads=[0, 1, 0, 1]),
                helper.make_node("Reshape", ["c", "flat"], ["y"]),
            ],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 12])],
            [_init("w", w), _init("b", b), _int_init("shape", [1, 6]), _int_init("flat", [-1])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        got = _run(cg, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        # channel-major: the two rows are concatenated, not interleaved by position
        expected = np.concatenate([np.full(5, -1.5), [5.5], np.arange(6) + 0.5])
        np.testing.assert_allclose(got.ravel(), expected, atol=1e-12)

    def test_grouped_conv_maps_to_groups(self, tmp_path):
        from onnx import helper

        # ONNX group conv stores a distinct filter per group. The kernel's
        # torch-style `groups` axis does exactly that (rows == channel_out),
        # so this must import as groups=2, shared=False — NOT be refused.
        w = np.array([[[[1.0]]], [[[1.0]]]], dtype=np.float32)
        path = _save(
            [
                helper.make_node("Conv", ["state", "w"], ["c"], group=2),
                helper.make_node("Reshape", ["c", "flat"], ["y"]),
            ],
            [_vi("state", [None, 2])],
            [_vi("y", [None, 2])],
            [_init("w", w), _int_init("flat", [-1])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        node = next(n for n in cg.graph.nodes if n.op == "conv")
        assert node.attrs["groups"] == 2
        assert node.attrs["shared"] is False
        # channel-major rows: one per output channel, both groups present
        got = _run(cg, np.array([1.0, 2.0])).ravel()
        np.testing.assert_allclose(got, np.array([1.0, 2.0]), atol=1e-12)

    def test_auto_pad_rejected(self, tmp_path):
        from onnx import helper

        w = np.array([[[[1.0, 1.0, 1.0]]]], dtype=np.float32)
        path = _save(
            [helper.make_node("Conv", ["state", "w"], ["y"], auto_pad="SAME_UPPER")],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 1, 1, 6])],
            [_init("w", w)],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="auto_pad"):
            import_onnx_policy(path)

    def test_auto_pad_notset_is_accepted_however_it_is_spelled(self, tmp_path):
        """An explicit ``auto_pad="NOTSET"`` must read as absent.

        ONNX stores a STRING attribute as bytes, so the default spelled out in
        the model arrived as ``b"NOTSET"``: unequal to ``"NOTSET"``, and a plain
        convolution was refused as if it had asked for ``SAME_*``. Both call
        sites (Conv and the pool ops) are exercised here, since each read the
        attribute its own way.
        """
        from onnx import helper

        w = np.array([[[[1.0, 1.0, 1.0]]]], dtype=np.float32)
        path = _save(
            [helper.make_node("Conv", ["state", "w"], ["y"], auto_pad="NOTSET")],
            [_vi("state", [None, 6])],
            [_vi("y", [None, 1, 1, 6])],
            [_init("w", w)],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "conv" in _op_names(cg)
        # unit taps, no padding: each window sums its own three samples
        np.testing.assert_allclose(
            _run(cg, np.arange(1.0, 7.0)).ravel(), [6.0, 9.0, 12.0, 15.0], atol=1e-12
        )

        pool = _save(
            [
                helper.make_node(
                    "MaxPool", ["state"], ["y"], kernel_shape=[2], auto_pad="NOTSET"
                )
            ],
            [_vi("state", [1, 1, 4])],
            [_vi("y", [None, 1, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(pool, n_x=4)
        assert "pool" in _op_names(cg)
        # default stride 1: windows [1,3] [3,2] [2,4] -> 3, 3, 4
        np.testing.assert_allclose(
            _run(cg, np.array([1.0, 3.0, 2.0, 4.0])).ravel(), [3.0, 3.0, 4.0]
        )


class TestPool:
    """ONNX pooling → the fused ``pool`` op.

    ``MaxPool``/``AveragePool``/``GlobalAveragePool``/``GlobalMaxPool`` map onto
    one node whose reducer, divisor and extent rounding are node attributes.
    The images arrive as a declared ``(N, C, H, W)`` input — pooling has no
    weight to take the channel count from, so the split must be declared — and
    a 1-D pool is the ``h = 1`` case on a flat port. Attributes the kernel
    genuinely cannot express (``auto_pad``, ``storage_order``, asymmetric pads,
    ``count_include_pad`` on a max, rank-3 windows) are refused by name.
    """

    def test_max_pool_2d_on_image_port(self, tmp_path):
        from onnx import helper

        obs = np.array([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]])
        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[2, 2], strides=[1, 1])],
            [_vi("state", [1, 1, 3, 3])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=9)
        assert "pool" in _op_names(cg)
        node = next(n for n in cg.graph.nodes if n.op == "pool")
        assert node.attrs["kernel_h"] == 2 and node.attrs["spatial_h"] == 3
        # 2x2 windows stride 1 over a 3x3 (2 starts per axis):
        # [max(1,2,4,5), max(2,3,5,6), max(4,5,7,8), max(5,6,8,9)] = [5, 6, 8, 9]
        np.testing.assert_allclose(_run(cg, obs.ravel()).ravel(), [5.0, 6.0, 8.0, 9.0], atol=1e-12)

    @pytest.mark.parametrize("cip", [0, 1])
    def test_average_pool_padded_divisors(self, tmp_path, cip):
        from onnx import helper

        # 1x4 signal, 3-window, pad 1: sum/2 (real-image window) or sum/3 (padded).
        # A kernel_shape with one entry has one spatial axis, so ONNX pads is
        # [begin, end] — two entries.
        obs = np.array([[[[1.0, 3.0, 2.0, 4.0]]]])
        path = _save(
            [helper.make_node("AveragePool", ["state"], ["y"], kernel_shape=[3],
                              pads=[1, 1], count_include_pad=cip)],
            [_vi("state", [1, 1, 4])],
            [_vi("y", [None, 1, 4])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=4)
        node = next(n for n in cg.graph.nodes if n.op == "pool")
        assert node.attrs["average"] is True
        assert node.attrs["count_include_pad"] is bool(cip)
        # windows [1,3] [1,3,2] [3,2,4] [2,4] -> sums 4, 6, 9, 6
        want = [4 / 2, 6 / 3, 9 / 3, 6 / 2] if not cip else [4 / 3, 6 / 3, 9 / 3, 6 / 3]
        np.testing.assert_allclose(_run(cg, obs.ravel()).ravel(), want, atol=1e-12)

    def test_ceil_mode_rounds_the_extent(self, tmp_path):
        from onnx import helper

        # L=6, K=3, stride 2: floor gives 2 windows, ceil_mode gives 3 — the
        # third one reads the (zero/−inf) pad, so the extent itself must move.
        obs = np.array([[[[1.0, 3.0, 2.0, 4.0, 0.0, 5.0]]]])
        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[3], strides=[2], ceil_mode=1)],
            [_vi("state", [1, 1, 1, 6])],
            [_vi("y", [None, 1, 3])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=6)
        node = next(n for n in cg.graph.nodes if n.op == "pool")
        assert node.attrs["ceil_mode"] is True
        # windows (start s=0,2,4): [1,3,2]->3 [2,4,0]->4 [0,5,pad]->5
        np.testing.assert_allclose(_run(cg, obs.ravel()).ravel(), [3.0, 4.0, 5.0], atol=1e-12)

    @pytest.mark.parametrize("op,expected", [("GlobalAveragePool", 5.0), ("GlobalMaxPool", 9.0)])
    def test_global_pools_reduce_the_whole_extent(self, tmp_path, op, expected):
        from onnx import helper

        obs = np.arange(1.0, 10.0).reshape(1, 1, 3, 3)
        path = _save(
            [helper.make_node(op, ["state"], ["y"])],
            [_vi("state", [1, 1, 3, 3])],
            [_vi("y", [None, 1, 1])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=9)
        node = next(n for n in cg.graph.nodes if n.op == "pool")
        # the window is the recorded extent, so the global op needs no attribute
        assert node.attrs["kernel_h"] == 3 and node.attrs["kernel_w"] == 3
        assert node.attrs["average"] is (op == "GlobalAveragePool")
        np.testing.assert_allclose(_run(cg, obs.ravel()).ravel(), [expected], atol=1e-12)

    def test_pool_1d_is_the_unit_height_case(self, tmp_path):
        from onnx import helper

        obs = np.array([[[[1.0, 3.0, 2.0, 4.0]]]])
        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[3])],
            [_vi("state", [1, 1, 1, 4])],
            [_vi("y", [None, 1, 2])],
            [],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=4)
        node = next(n for n in cg.graph.nodes if n.op == "pool")
        # kH = 1 with an untouched height axis: the 1-D collapse, not a new rank
        assert node.attrs["kernel_h"] == 1 and node.attrs["spatial_h"] == 1
        np.testing.assert_allclose(_run(cg, obs.ravel()).ravel(), [3.0, 4.0], atol=1e-12)

    def test_conv_then_pool_extents_flow(self, tmp_path):
        from onnx import helper

        # conv records (H, W); the pool must inherit them, or a flat (C, H*W)
        # operand cannot state its split and the chain breaks right there.
        obs = np.arange(1.0, 25.0).reshape(1, 2, 3, 4)
        w = np.ones((1, 2, 2, 2), dtype=np.float32)  # out = sum of each 2x2 patch
        path = _save(
            [
                helper.make_node("Conv", ["state", "w"], ["c"]),
                helper.make_node("MaxPool", ["c"], ["y"], kernel_shape=[2, 2], strides=[2, 2]),
            ],
            [_vi("state", [1, 2, 3, 4])],
            [_vi("y", [None, 1, 1, 1])],
            [_init("w", w)],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=24)
        assert _op_names(cg).count("pool") == 1
        # conv over 2x2 patches: h_out=2, w_out=3 -> pool 2x2 s2 -> 1x1
        got = _run(cg, obs.ravel())
        # manual: conv patch sums then max of the 2x2 block of patch sums
        patch = np.zeros((1, 2, 3))
        for i in range(2):
            for j in range(3):
                patch[0, i, j] = obs[0, :, i : i + 2, j : j + 2].sum()
        np.testing.assert_allclose(got.ravel(), [patch[0, :2, :2].max()], atol=1e-12)

    @pytest.mark.parametrize(
        "node_factory,match",
        [
            (lambda: {"auto_pad": "SAME_UPPER"}, "auto_pad"),
            (lambda: {"storage_order": 1}, "storage_order"),
            (lambda: {"count_include_pad": 1}, "count_include_pad"),
        ],
        ids=["auto_pad", "storage_order", "cip_on_max"],
    )
    def test_unsupported_attributes_refused(self, tmp_path, node_factory, match):
        from onnx import helper

        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[2, 2], **node_factory())],
            [_vi("state", [1, 1, 3, 3])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        with pytest.raises((NotImplementedError, ValueError), match=match):
            import_onnx_policy(path, n_x=9)

    def test_asymmetric_pads_refused(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[2, 2], pads=[0, 0, 1, 1])],
            [_vi("state", [1, 1, 3, 3])],
            [_vi("y", [None, 4])],
            [],
            tmp_path,
        )
        with pytest.raises(ValueError, match="asymmetric"):
            import_onnx_policy(path, n_x=9)

    def test_rank3_window_refused(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[2, 2, 2])],
            [_vi("state", [1, 1, 3, 3])],
            [_vi("y", [None, 1])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="rank-3"):
            import_onnx_policy(path, n_x=9)

    def test_2d_pool_needs_declared_extents(self, tmp_path):
        from onnx import helper

        # A flat 24-value port with no (N, C, H, W) declaration: 4x6 and 6x4 are
        # both 24 values, so the split cannot be guessed — refused, not guessed.
        path = _save(
            [helper.make_node("MaxPool", ["state"], ["y"], kernel_shape=[2, 2])],
            [_vi("state", [None, 24])],
            [_vi("y", [None, 11])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="height and width"):
            import_onnx_policy(path, n_x=24)


class TestDeclaredObs:
    """``_declared_obs``: a declaration shape -> (n_obs, extents), pinned.

    The gate caught two regressions in this function from opposite directions:
    the \"strip every leading 1\" walk read a single-channel ``(1, 1, H, W)`` as
    flat, and a rank-4-only batch drop regressed ``((1, 1, C, H, W))``. The
    matrix below pins every axis arrangement an exporter actually produces.
    """

    @pytest.mark.parametrize(
        "shape,want",
        [
            ((1, 24), (24, None)),  # flat (N, n_obs)
            ((24,), (24, None)),  # batch already dropped
            ((1, 2, 3, 4), (24, (3, 4))),  # standard NCHW
            ((0, 2, 3, 4), (24, (3, 4))),  # symbolic batch
            ((1, 1, 3, 3), (9, (3, 3))),  # single-channel frame (the old bug)
            ((1, 1, 3, 3, 3), (27, (3, 3))),  # surplus leading axes (the gate's case)
            ((1, 3, 3), (9, (3, 3))),  # (C, H, W) with C = 1
            ((1, 1, 4), (4, (1, 4))),  # 1-D signal spelled as a frame
            ((-1, 3, 4), (None, None)),  # symbolic inside an image -> unknown
            ((-1, -1, 3, 4), (None, None)),
        ],
    )
    def test_declaration_shapes(self, shape, want):
        from shinro.codegen.onnx_import import _declared_obs

        assert tuple(_declared_obs(_vi("x", list(shape)))) == tuple(want)


class TestFlatten:
    """ONNX ``Flatten`` resolves its split against the DECLARED shape.

    The importer's bound value has the batch axis collapsed, so reading it made
    ``Flatten(axis=1)`` emit a column vector where the spec says a row — the
    next Gemm then died on its inner dimension (``size 24 is different from
    1``). The declared shape now comes from the port's value_info plus
    ``shape_inference`` over the intermediates, the bound value contributes only
    the element count, and a declaration that disagrees with that count is
    refused at the op instead of at a consumer.
    """

    @pytest.mark.parametrize("batch", [1, None], ids=["concrete-batch", "symbolic-batch"])
    def test_flatten_axis1_on_a_flat_port_is_a_row_vector(self, tmp_path, batch):
        """The regression: bound ``(24,)``, declared ``(batch, 24)`` -> ``(1, 24)``."""
        from onnx import helper

        w = np.arange(1.0, 49.0).reshape(24, 2)
        b = np.zeros(2, dtype=np.float32)
        path = _save(
            [
                helper.make_node("Flatten", ["state"], ["f"], axis=1),
                helper.make_node("Gemm", ["f", "w", "b"], ["y"]),
            ],
            [_vi("state", [batch, 24])],
            [_vi("y", [1, 2])],
            [_init("w", w), _init("b", b)],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=24)
        x = np.arange(1.0, 25.0)
        # before the fix the import itself died: reshape -> (24, 1) against a
        # (24, 2) weight, inner dimension 1 vs 24
        np.testing.assert_allclose(_run(cg, x).ravel(), x @ w, atol=1e-12)

    @pytest.mark.parametrize("axis", [0, 2], ids=["axis0", "axis2"])
    def test_flatten_axis_edges_resolve_from_the_declaration(self, tmp_path, axis):
        """axis=0 -> (1, count); axis=2 on (1, 6) -> (6, 1).

        Both splits are unreadable from the rank-1 bound value — axis=2 was
        refused outright as \"out of range for a rank-1 input\" — and both were
        pinned against onnx.shape_inference before being coded. An explicit
        Reshape brings the result back to the flat action port.
        """
        from onnx import helper

        path = _save(
            [
                helper.make_node("Flatten", ["state"], ["f"], axis=axis),
                helper.make_node("Reshape", ["f", "flat"], ["y"]),
            ],
            [_vi("state", [1, 6])],
            [_vi("y", [1, 6])],
            [_int_init("flat", [-1])],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=6)
        x = np.arange(1.0, 7.0)
        np.testing.assert_allclose(_run(cg, x).ravel(), x, atol=1e-12)

    def test_unknown_flatten_attribute_refused(self, tmp_path):
        from onnx import helper

        path = _save(
            [helper.make_node("Flatten", ["state"], ["y"], axis=1, extra=1)],
            [_vi("state", [1, 6])],
            [_vi("y", [1, 6])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="unsupported attribute"):
            import_onnx_policy(path, n_x=6)

    @pytest.mark.parametrize(
        "declared",
        [[1, None], [None, None]],
        ids=["concrete-batch-symbolic-feature", "fully-symbolic"],
    )
    def test_flatten_symbolic_feature_resolves_from_the_count(self, tmp_path, declared):
        """A symbolic feature axis is pinned by the bound element count.

        ``(1, None)`` is the ``dynamic_axes`` export; ``(None, None)`` is the
        fully-symbolic port ``state_keys`` already supports — so the import
        carries ``state_keys``, the declared shape cannot give the length.
        Batch-1 doctrine fixes axis 0, the count fixes the one remaining
        unknown, and the result must match onnx.reference.ReferenceEvaluator —
        before the count resolution these refused with "declared and bound
        shapes disagree".
        """
        from onnx import helper

        w = np.arange(1.0, 49.0).reshape(24, 2)
        b = np.zeros(2, dtype=np.float32)
        path = _save(
            [
                helper.make_node("Flatten", ["state"], ["f"], axis=1),
                helper.make_node("Gemm", ["f", "w", "b"], ["y"]),
            ],
            [_vi("state", declared)],
            [_vi("y", [1, 2])],
            [_init("w", w), _init("b", b)],
            tmp_path,
        )
        cg = import_onnx_policy(path, obs_cfg={"state_keys": list(range(24))})
        x = np.arange(1.0, 25.0)
        np.testing.assert_allclose(_run(cg, x).ravel(), x @ w, atol=1e-12)


class TestDeclaredShapeClass:
    """The bound-vs-declared class, closed on both remaining members.

    Round 2 of the gate found two reachable members beyond Flatten: a rank-1
    ``(None,)`` declaration regressed under batch-1 substitution, and
    ``Reshape``'s ``0``-copy clause read the collapsed bound axis — the exact
    ``(n, 1)``-vs-``(1, n)`` divergence ``emit_flatten`` was fixed for. Both
    now resolve through ``_resolved_declared``.
    """

    @pytest.mark.parametrize("batch", [1, None], ids=["concrete-batch", "symbolic-batch"])
    def test_reshape_zero_copy_reads_the_declared_axis(self, tmp_path, batch):
        """target ``[0, -1]`` copies the DECLARED axis, not the bound one.

        On a flat port the bound axis 0 is the feature (24), the declared one
        is batch (1): the bound copy emits ``(24, 1)`` where ONNX says
        ``(1, 24)`` and the next Gemm dies on ``size 24 is different from 1``.
        """
        from onnx import helper

        w = np.arange(1.0, 49.0).reshape(24, 2)
        b = np.zeros(2, dtype=np.float32)
        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node("Gemm", ["r", "w", "b"], ["y"]),
            ],
            [_vi("state", [batch, 24])],
            [_vi("y", [1, 2])],
            [_init("w", w), _init("b", b), _int_init("shape", [0, -1])],
            tmp_path,
        )
        cg = import_onnx_policy(path, n_x=24)
        x = np.arange(1.0, 25.0)
        np.testing.assert_allclose(_run(cg, x).ravel(), x @ w, atol=1e-12)

    @pytest.mark.parametrize("axis", [0, 1], ids=["axis0", "axis1"])
    def test_flatten_on_a_rank1_declaration(self, tmp_path, axis):
        """A ``(None,)`` declaration has no batch axis: its only axis pins from the count.

        Unconditional batch-1 substitution turned ``(None,)`` into ``(1,)`` and
        refused every split with \"declared and bound shapes disagree\", where
        the parent commit imported the same model from the bound shape.
        """
        from onnx import helper

        path = _save(
            [
                helper.make_node("Flatten", ["state"], ["f"], axis=axis),
                helper.make_node("Reshape", ["f", "flat"], ["y"]),
            ],
            [_vi("state", [None])],
            [_vi("y", [24])],
            [_int_init("flat", [-1])],
            tmp_path,
        )
        cg = import_onnx_policy(path, obs_cfg={"state_keys": list(range(24))})
        x = np.arange(1.0, 25.0)
        np.testing.assert_allclose(_run(cg, x).ravel(), x, atol=1e-12)


class TestBatchNorm:
    """ONNX ``BatchNormalization`` (inference mode) -> a per-channel affine.

    ``(x - mean) / sqrt(var + eps) * scale + bias`` is exactly ``a * x + b``, so
    the op needs no kernel: the VM's ``mul``/``add`` already broadcast a
    ``(C, 1)`` column over a channel-major ``(C, H*W)`` activation. These tests
    pin the arithmetic against ``onnx.reference``, that the ``(H, W)`` split
    survives the affine (the conv *after* the BN is the real assertion, since a
    conv cannot be emitted without it), and the refusals.
    """

    C_IN, C_OUT, S = 3, 4, 8

    def _conv_bn_conv(self, tmp_path, **bn_attrs):
        """Conv -> BN -> Conv -> Flatten, weights fixed by a seeded rng."""
        from onnx import helper

        rng = np.random.default_rng(0)
        c, co, s = self.C_IN, self.C_OUT, self.S
        nodes = [
            helper.make_node("Conv", ["obs", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node(
                "BatchNormalization",
                ["c1", "bn_scale", "bn_b", "bn_mean", "bn_var"],
                ["n1"],
                epsilon=1e-5,
                **bn_attrs,
            ),
            helper.make_node("Conv", ["n1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Flatten", ["c2"], ["out"], axis=1),
        ]
        inits = [
            _init("w1", rng.normal(size=(c, c, 3, 3)) * 0.2),
            _init("b1", rng.normal(size=c) * 0.1),
            _init("w2", rng.normal(size=(co, c, 3, 3)) * 0.2),
            _init("b2", rng.normal(size=co) * 0.1),
            _init("bn_scale", rng.uniform(0.5, 1.5, c)),
            _init("bn_b", rng.normal(size=c)),
            _init("bn_mean", rng.normal(size=c)),
            _init("bn_var", rng.uniform(0.5, 2.0, c)),
        ]
        path = _save(
            nodes,
            [_vi("obs", [1, c, s, s])],
            [_vi("out", [co * s * s])],
            inits,
            tmp_path,
            opset=17,
        )
        return path, (1, c, s, s), c * s * s

    def test_matches_onnx_reference(self, tmp_path):
        from onnx.reference import ReferenceEvaluator

        path, in_shape, n_x = self._conv_bn_conv(tmp_path)
        cg = import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})
        x = np.random.default_rng(1).normal(size=(n_x,))
        got = _run(cg, x)
        # run() is annotated Union[List, Dict]; output_names=None always returns the list.
        outs = ReferenceEvaluator(onnx.load(path)).run(None, {"obs": x.reshape(in_shape).astype(np.float32)})
        ref = cast(list, outs)[0]
        # The reference computes in f32, this importer in f64: ~1e-7 is the
        # float32 quantisation of the conv weights, not an arithmetic error.
        np.testing.assert_allclose(got, np.asarray(ref, dtype=np.float64).reshape(-1), rtol=1e-5, atol=1e-5)

    def test_spatial_split_survives_the_affine(self, tmp_path):
        path, _, _ = self._conv_bn_conv(tmp_path)
        cg = import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})
        ops = _op_names(cg)
        # The second conv is the assertion: it can only be emitted if the (H, W)
        # extents recorded before the BN are still attached after the mul/add.
        assert ops.count("conv") == 2
        assert "mul" in ops and "add" in ops

    def test_batch1_row_form(self, tmp_path):
        """A ``(1, C)`` activation takes the row broadcast, not the column one."""
        from onnx import helper
        from onnx.reference import ReferenceEvaluator

        c = 6
        rng = np.random.default_rng(2)
        nodes = [
            helper.make_node("Gemm", ["obs", "gw", "gb"], ["g"], transB=1),
            helper.make_node("BatchNormalization", ["g", "bs", "bb", "bm", "bv"], ["n"], epsilon=1e-3),
            helper.make_node("Reshape", ["n", "shape_flat"], ["out"]),
        ]
        inits = [
            _init("gw", rng.normal(size=(c, c)) * 0.3),
            _init("gb", rng.normal(size=c) * 0.1),
            _init("bs", rng.uniform(0.5, 1.5, c)),
            _init("bb", rng.normal(size=c)),
            _init("bm", rng.normal(size=c)),
            _init("bv", rng.uniform(0.5, 2.0, c)),
            _int_init("shape_flat", [c]),
        ]
        path = _save(nodes, [_vi("obs", [1, c])], [_vi("out", [c])], inits, tmp_path, opset=17)
        cg = import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})
        x = rng.normal(size=(c,))
        got = _run(cg, x)
        outs = ReferenceEvaluator(onnx.load(path)).run(None, {"obs": x.reshape(1, c).astype(np.float32)})
        ref = cast(list, outs)[0]
        np.testing.assert_allclose(got, np.asarray(ref, dtype=np.float64).reshape(-1), rtol=1e-5, atol=1e-5)

    def test_training_mode_is_refused(self, tmp_path):
        path, _, _ = self._conv_bn_conv(tmp_path, training_mode=1)
        with pytest.raises(NotImplementedError, match="training_mode"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})

    def test_non_constant_parameter_is_refused(self, tmp_path):
        """A computed scale has no import-time coefficient to bake."""
        from onnx import helper

        c = 3
        nodes = [
            helper.make_node("Mul", ["obs", "two"], ["computed_scale"]),
            helper.make_node(
                "BatchNormalization", ["obs", "computed_scale", "bb", "bm", "bv"], ["out"], epsilon=1e-5
            ),
        ]
        inits = [
            _init("two", 2.0),
            _init("bb", np.zeros(c)),
            _init("bm", np.zeros(c)),
            _init("bv", np.ones(c)),
        ]
        path = _save(nodes, [_vi("obs", [1, c])], [_vi("out", [1, c])], inits, tmp_path, opset=17)
        with pytest.raises(NotImplementedError, match="is not a constant"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})

    def test_variance_must_keep_the_sqrt_real(self, tmp_path):
        from onnx import helper

        c = 3
        path = _save(
            [helper.make_node("BatchNormalization", ["obs", "bs", "bb", "bm", "bv"], ["out"], epsilon=1e-5)],
            [_vi("obs", [1, c])],
            [_vi("out", [1, c])],
            [
                _init("bs", np.ones(c)),
                _init("bb", np.zeros(c)),
                _init("bm", np.zeros(c)),
                _init("bv", -2.0 * np.ones(c)),
            ],
            tmp_path,
            opset=17,
        )
        with pytest.raises(ValueError, match="positive and finite"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})


class TestAttention:
    """ONNX ``Attention`` -> the fused encoder ``attn`` op, one node for one.

    The standard op's operands are already the projected Q/K/V, so the mapping
    carries no arithmetic of its own: ``q_num_heads`` becomes the kernel's
    ``heads``, the token count its ``seq_len``, and an absent ``scale`` its
    ``1/sqrt(head_dim)`` sentinel. The oracle here is an independent numpy
    multi-head implementation, not ``onnx.reference``: the point is to check the
    fused op against the formula, not against another reading of the same file.
    """

    S, D, H = 5, 8, 2

    def _qkv_attention(self, tmp_path, **attn_attrs):
        from onnx import helper

        s, d = self.S, self.D
        rng = np.random.default_rng(0)
        # float32, because that is what the initializer round-trip keeps: the
        # reference below must see the same values the graph does.
        weights = [(rng.normal(size=(d, d)) * 0.4).astype(np.float32) for _ in range(3)]
        nodes = [
            helper.make_node("Reshape", ["obs", "shape_sd"], ["x2"]),
            helper.make_node("MatMul", ["x2", "w0"], ["q"]),
            helper.make_node("MatMul", ["x2", "w1"], ["k"]),
            helper.make_node("MatMul", ["x2", "w2"], ["v"]),
            helper.make_node("Attention", ["q", "k", "v"], ["y"], **attn_attrs),
            helper.make_node("Reshape", ["y", "shape_flat"], ["out"]),
        ]
        inits = [
            *(_init(f"w{i}", w) for i, w in enumerate(weights)),
            _int_init("shape_sd", [s, d]),
            _int_init("shape_flat", [s * d]),
        ]
        path = _save(nodes, [_vi("obs", [1, s * d])], [_vi("out", [s * d])], inits, tmp_path, opset=23)
        return path, weights

    def _reference(self, x, weights, scale):
        """Independent numpy multi-head attention: (S, H*head_dim) in and out."""
        s, h, d = self.S, self.H, self.D
        x2 = np.asarray(x, dtype=np.float64).reshape(s, d)

        def heads(t):
            return t.reshape(s, h, d // h).transpose(1, 0, 2)

        q, k, v = (heads(x2 @ np.asarray(w, dtype=np.float64)) for w in weights)
        scores = scale * (q @ np.swapaxes(k, 1, 2))
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=-1, keepdims=True)
        return (p @ v).transpose(1, 0, 2).reshape(s, d).reshape(-1)

    def test_matches_multi_head_reference(self, tmp_path):
        path, weights = self._qkv_attention(tmp_path, q_num_heads=self.H)
        cg = import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})
        assert _op_names(cg).count("attn") == 1
        x = np.random.default_rng(1).normal(size=(self.S * self.D,))
        want = self._reference(x, weights, 1.0 / np.sqrt(self.D // self.H))
        np.testing.assert_allclose(_run(cg, x), want, rtol=1e-12, atol=1e-12)

    def test_scale_attribute_is_honoured(self, tmp_path):
        path, weights = self._qkv_attention(tmp_path, q_num_heads=self.H, scale=0.5)
        cg = import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})
        x = np.random.default_rng(1).normal(size=(self.S * self.D,))
        np.testing.assert_allclose(_run(cg, x), self._reference(x, weights, 0.5), rtol=1e-12, atol=1e-12)

    def test_is_causal_is_refused(self, tmp_path):
        path, _ = self._qkv_attention(tmp_path, q_num_heads=self.H, is_causal=1)
        with pytest.raises(NotImplementedError, match="is_causal"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})

    def test_gqa_is_refused(self, tmp_path):
        path, _ = self._qkv_attention(tmp_path, q_num_heads=self.H, kv_num_heads=1)
        with pytest.raises(NotImplementedError, match="GQA/MQA"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})

    def test_attn_mask_operand_is_refused(self, tmp_path):
        from onnx import helper

        # The fused kernel has no mask port, so the operand itself is the
        # refusal — a mask silently dropped would change the answer.
        path = _save(
            [helper.make_node("Attention", ["obs", "obs", "obs", "mask"], ["out"], q_num_heads=self.H)],
            [_vi("obs", [1, self.S * self.D])],
            [_vi("out", [1, self.S * self.D])],
            [_init("mask", np.ones((self.S, self.S)))],
            tmp_path,
            opset=23,
        )
        with pytest.raises(NotImplementedError, match="only encoder self-attention"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})

    def test_missing_q_num_heads_is_refused(self, tmp_path):
        path, _ = self._qkv_attention(tmp_path)
        with pytest.raises(ValueError, match="q_num_heads"):
            import_onnx_policy(path, action_cfg={"action_space": "continuous", "deterministic": True})


class TestRankAwareTranspose:
    """A perm is judged against the ONNX declaration, not the collapsed value.

    The VM is 2-D, so the bound value has lost the leading singleton axes the
    perm counts. Judging from the value alone cannot tell a harmless singleton
    slide from a real transpose, and padding it by position *invents* axes the
    file never had. The declaration is the layout the perm is written in.
    """

    S, D = 5, 8

    def test_batch_first_singleton_slide_is_a_noop(self, tmp_path):
        """(1,S,D) -> (S,1,D), the transposition every torch attention export makes at B=1."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Transpose", ["state"], ["t"], perm=[1, 0, 2]),
                helper.make_node("Reshape", ["t", "shape_flat"], ["y"]),
            ],
            [_vi("state", [1, self.S, self.D])],
            [_vi("y", [1, self.S * self.D])],
            [_int_init("shape_flat", [1, self.S * self.D])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "transpose" not in _op_names(cg)
        x = np.arange(self.S * self.D, dtype=np.float64)
        np.testing.assert_allclose(_run(cg, x), x, rtol=0)

    def test_head_permutation_is_refused_as_data_movement(self, tmp_path):
        """Moving the head axis in front of the token axis reorders real data."""
        from onnx import helper

        s, d, h = self.S, self.D, 2
        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node("Transpose", ["r"], ["y"], perm=[0, 2, 1, 3]),
            ],
            [_vi("state", [1, s, d])],
            [_vi("y", [1, h, s, d // h])],
            [_int_init("shape", [1, s, h, d // h])],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="reorders real axes"):
            import_onnx_policy(path)


class TestRankNReshape:
    """A Reshape target above rank 2 reaches the VM's 2-D form without losing data.

    Shape-only ops never move data, so an interior size-1 axis can be dropped
    exactly — but only while the shape is still rank 4+, because dropping one
    earlier would eat a 1-channel image's channel axis.
    """

    S, D = 5, 8

    def test_interior_singleton_folds_to_2d(self, tmp_path):
        """(S,1,3,D): torch's packed-QKV split, whose flat order is untouched."""
        from onnx import helper
        from onnx.reference import ReferenceEvaluator

        s, d = self.S, self.D
        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node("Reshape", ["r", "shape_flat"], ["y"]),
            ],
            [_vi("state", [1, s, 3 * d])],
            [_vi("y", [1, s * 3 * d])],
            [_int_init("shape", [s, 1, 3, d]), _int_init("shape_flat", [1, s * 3 * d])],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        x = np.arange(s * 3 * d, dtype=np.float64)
        outs = ReferenceEvaluator(onnx.load(path)).run(None, {"state": x.reshape(1, s, 3 * d).astype(np.float32)})
        ref = cast(list, outs)[0]
        np.testing.assert_allclose(_run(cg, x), np.asarray(ref, dtype=np.float64).reshape(-1), rtol=1e-6)

    def test_one_channel_image_keeps_its_channel_axis(self, tmp_path):
        """(1,1,H,W) is (C,H,W) with C=1: collapsing it would move H into the channels."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape"], ["r"]),
                helper.make_node(
                    "Conv", ["r", "w"], ["y"], kernel_shape=[2, 2], group=1
                ),
            ],
            [_vi("state", [1, 6, 6])],
            [_vi("y", [1, 1, 5, 5])],
            [_int_init("shape", [1, 1, 6, 6]), _init("w", np.ones((1, 1, 2, 2)))],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert "conv" in _op_names(cg)


class TestPackedQkvSplit:
    """torch's single in_proj_weight splits with reshape -> 5-D transpose -> Gathers.

    The transpose moves real data, so it can never be a layout no-op — but the
    split is three column blocks of the same product, which column-sliced weights
    reproduce exactly. The rewrite has to fire before the chain is emitted: its
    middle node refuses on its own, so waiting for the Gather that ends it would
    never be reached.
    """

    S, IN, N, D = 3, 2, 3, 2

    def _model(self, tmp_path):
        from onnx import helper

        s, i, n, d = self.S, self.IN, self.N, self.D
        nodes = [
            helper.make_node("Reshape", ["state", "shape_in"], ["x2"]),
            helper.make_node("MatMul", ["x2", "w"], ["linear"]),
            helper.make_node("Add", ["linear", "bias"], ["packed"]),
            helper.make_node("Reshape", ["packed", "shape4"], ["r"]),
            helper.make_node("Unsqueeze", ["r", "axes"], ["u"]),
            helper.make_node("Transpose", ["u"], ["t"], perm=[3, 1, 2, 0, 4]),
            helper.make_node("Squeeze", ["t", "sq_axes"], ["sq"]),
            helper.make_node("Gather", ["sq", "i0"], ["g0"], axis=0),
            helper.make_node("Gather", ["sq", "i1"], ["g1"], axis=0),
            helper.make_node("Gather", ["sq", "i2"], ["g2"], axis=0),
            helper.make_node("Add", ["g0", "g1"], ["a0"]),
            helper.make_node("Add", ["a0", "g2"], ["a1"]),
            helper.make_node("Reshape", ["a1", "shape_flat"], ["y"]),
        ]
        inits = [
            _init("w", np.random.default_rng(0).normal(size=(i, n * d))),
            _init("bias", np.random.default_rng(1).normal(size=(n * d,))),
            _int_init("shape_in", [s, i]),
            _int_init("shape4", [s, 1, n, d]),
            _int_init("axes", [0]),
            _int_init("sq_axes", [2, 3]),
            _int_init("i0", [0]),
            _int_init("i1", [1]),
            _int_init("i2", [2]),
            _int_init("shape_flat", [1, s * d]),
        ]
        return _save(
            nodes,
            [_vi("state", [1, s * i])],
            [_vi("y", [1, s * d])],
            inits,
            tmp_path,
        )

    def test_split_imports_and_matches_the_reference(self, tmp_path):
        from onnx.reference import ReferenceEvaluator

        path = self._model(tmp_path)
        cg = import_onnx_policy(path)
        ops = _op_names(cg)
        # Three sliced projections replace the one packed one.
        assert ops.count("matmul") == 3
        x = np.random.default_rng(1).normal(size=self.S * self.IN)
        outs = ReferenceEvaluator(onnx.load(path)).run(None, {"state": x.reshape(1, self.S * self.IN).astype(np.float32)})
        ref = cast(list, outs)[0]
        np.testing.assert_allclose(_run(cg, x), np.asarray(ref, dtype=np.float64).reshape(-1), rtol=1e-5, atol=1e-5)

    def test_a_non_split_gather_is_left_alone(self, tmp_path):
        """One sibling with a constant index is not enough to claim the chain."""
        from onnx import helper

        path = _save(
            [
                helper.make_node("Reshape", ["state", "shape_in"], ["x2"]),
                helper.make_node("MatMul", ["x2", "w"], ["linear"]),
                helper.make_node("Reshape", ["linear", "shape"], ["r"]),
                helper.make_node("Gather", ["r", "i0"], ["y"], axis=0),
            ],
            [_vi("state", [1, 6])],
            [_vi("y", [1, 3])],
            [
                _init("w", np.eye(3)),
                _int_init("shape_in", [2, 3]),
                _int_init("shape", [2, 3]),
                _int_init("i0", [0]),
            ],
            tmp_path,
        )
        cg = import_onnx_policy(path)
        assert _op_names(cg).count("matmul") == 1


class TestAttentionHeadMajorOperands:
    """opset 23 takes Q/K/V head-major; the fused op takes them token-major.

    The exporter's reshape -> Transpose[1,0,2] -> reshape restates a layout rather
    than moving values, so it is aliased away and the op reads the token-major
    tensor the chain started from. `q_num_heads` is optional in the spec (it is
    only used with 3-D operands), so the 4-D form names the count on axis 1.
    """

    S, D, H = 4, 8, 2

    def _model(self, tmp_path):
        from onnx import helper

        s, d, h = self.S, self.D, self.H
        nodes = []

        def chain(tag, src):
            nodes.append(helper.make_node("Reshape", [src, "shape_inner"], [f"r_{tag}"]))
            nodes.append(helper.make_node("Transpose", [f"r_{tag}"], [f"t_{tag}"], perm=[1, 0, 2]))
            nodes.append(helper.make_node("Reshape", [f"t_{tag}", "shape_outer"], [f"f_{tag}"]))
            return f"f_{tag}"

        q = chain("q", "state")
        k = chain("k", "state")
        v = chain("v", "state")
        nodes.append(helper.make_node("Attention", [q, k, v], ["attn_out"]))
        nodes.append(helper.make_node("Transpose", ["attn_out"], ["t_out"], perm=[2, 0, 1, 3]))
        nodes.append(helper.make_node("Reshape", ["t_out", "shape_flat"], ["y"]))
        return _save(
            nodes,
            [_vi("state", [1, s, d])],
            [_vi("y", [1, s * d])],
            [
                _int_init("shape_inner", [s, h, d // h]),
                _int_init("shape_outer", [1, h, s, d // h]),
                _int_init("shape_flat", [1, s * d]),
            ],
            tmp_path,
            opset=23,
        )

    def test_imports_and_matches_the_reference(self, tmp_path):
        from onnx.reference import ReferenceEvaluator

        path = self._model(tmp_path)
        cg = import_onnx_policy(path)
        ops = _op_names(cg)
        assert ops.count("attn") == 1
        assert "transpose" not in ops  # the head-major restatement is gone
        x = np.random.default_rng(2).normal(size=self.S * self.D)
        outs = ReferenceEvaluator(onnx.load(path)).run(None, {"state": x.reshape(1, self.S, self.D).astype(np.float32)})
        ref = cast(list, outs)[0]
        np.testing.assert_allclose(_run(cg, x), np.asarray(ref, dtype=np.float64).reshape(-1), rtol=1e-5, atol=1e-5)

    def test_head_count_must_be_derivable(self, tmp_path):
        """No q_num_heads and no 4-D Q: the head count is unknowable, so refuse."""
        from onnx import helper

        s, d = self.S, self.D
        path = _save(
            [helper.make_node("Attention", ["q", "q", "q"], ["y"])],
            [_vi("q", [s, d])],
            [_vi("y", [s, d])],
            [],
            tmp_path,
            opset=23,
        )
        with pytest.raises(ValueError, match="q_num_heads"):
            import_onnx_policy(path)


class TestGraphPortContract:
    """`ports.mode = "graph"` makes the ONNX graph itself the port contract.

    No observation encoder, no action space, no `epsilon` port: every graph
    input becomes an input port named after its tensor and every declared output
    an output port of the same name. This is the seam for a module that is not a
    policy — a transformer block, an encoder/decoder pair — where a `state` and a
    `u` port would be fiction.
    """

    def _two_output_model(self, tmp_path):
        from onnx import helper

        nodes = [
            helper.make_node("MatMul", ["state", "w"], ["y1"]),
            helper.make_node("Add", ["y1", "b"], ["y2"]),
        ]
        return _save(
            nodes,
            [_vi("state", [1, 4])],
            [_vi("y1", [1, 4]), _vi("y2", [1, 4])],
            [_init("w", np.eye(4)), _init("b", np.ones(4))],
            tmp_path,
        )

    def test_the_graphs_own_ports_are_the_contract(self, tmp_path):
        path = self._two_output_model(tmp_path)
        cg = import_onnx_policy(path, ports_cfg={"mode": "graph"})
        assert cg.inputs == ["state"]
        assert cg.outputs == ["y1", "y2"]
        assert cg.state_inputs == [] and cg.state_outputs == []
        # No action seam: no scale/bias, no one-hot, no noise port.
        assert "epsilon" not in cg.inputs
        out = interpret(cg.graph, {"state": np.arange(4.0)})
        np.testing.assert_allclose(out["y2"], np.arange(4.0) + 1.0)

    def test_a_single_output_can_be_selected(self, tmp_path):
        path = self._two_output_model(tmp_path)
        cg = import_onnx_policy(path, ports_cfg={"mode": "graph", "outputs": ["y1"]})
        assert cg.outputs == ["y1"]
        assert set(interpret(cg.graph, {"state": np.arange(4.0)})) == {"y1"}

    def test_a_rank_2_output_is_flattened_into_the_port(self, tmp_path):
        from onnx import helper

        path = _save(
            [
                helper.make_node("MatMul", ["state", "w"], ["m"]),
                helper.make_node("Reshape", ["m", "shape"], ["y"]),
            ],
            [_vi("state", [1, 6])],
            [_vi("y", [2, 3])],
            [_init("w", np.eye(6)), _int_init("shape", [2, 3])],
            tmp_path,
        )
        cg = import_onnx_policy(path, ports_cfg={"mode": "graph"})
        assert np.asarray(interpret(cg.graph, {"state": np.arange(6.0)})["y"]).shape == (6,)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"obs_cfg": {"normalize": True}}, "observation encoder has no meaning"),
            ({"action_cfg": {"action_space": "discrete"}}, "action space has no meaning"),
            ({"output_name": "y1"}, "output_name"),
        ],
    )
    def test_the_policy_seam_is_refused_rather_than_ignored(self, tmp_path, kwargs, match):
        path = self._two_output_model(tmp_path)
        with pytest.raises((ValueError, NotImplementedError), match=match):
            import_onnx_policy(path, ports_cfg={"mode": "graph"}, **kwargs)

    @pytest.mark.parametrize(
        ("ports_cfg", "match"),
        [
            ({"mode": "policyish"}, "ports.mode must be one of"),
            ({"mode": "graph", "portz": 1}, "ports has unknown key"),
            ({"mode": "graph", "outputs": ["nope"]}, "does not declare"),
            ({"outputs": ["y1"]}, "only the graph mode has"),
        ],
    )
    def test_bad_port_config_is_named(self, tmp_path, ports_cfg, match):
        path = self._two_output_model(tmp_path)
        with pytest.raises(ValueError, match=match):
            import_onnx_policy(path, ports_cfg=ports_cfg)

    def test_the_default_mode_is_the_unchanged_policy_contract(self, tmp_path):
        """An explicit `mode = "policy"` must be byte-identical to no config."""
        from onnx import helper

        nodes = [
            helper.make_node("MatMul", ["state", "w"], ["u"]),
            helper.make_node("Add", ["u", "b"], ["y"]),
        ]
        path = _save(
            nodes,
            [_vi("state", [1, 3])],
            [_vi("y", [1, 3])],
            [_init("w", np.eye(3)), _init("b", np.zeros(3))],
            tmp_path,
        )
        plain = import_onnx_policy(path, n_x=3)
        explicit = import_onnx_policy(path, n_x=3, ports_cfg={"mode": "policy"})
        assert plain.inputs == explicit.inputs == ["state"]
        assert plain.outputs == explicit.outputs == ["u"]
        x = np.arange(3.0)
        np.testing.assert_allclose(
            interpret(plain.graph, {"state": x})["u"],
            interpret(explicit.graph, {"state": x})["u"],
        )


class TestGraphImagePortExtents:
    """A graph-mode image port remembers (C, H, W) where the port itself is flat.

    Regression for c31d8bf. A port is flat, and a flat frame has forgotten which
    axis is which: (1, C, 6, 4) and (1, C, 4, 6) are both C*24 values. The policy
    path records the declared extents of an observation, but ``mode = "graph"``
    bound its ports and stopped there — so the first conv over a vision module's
    image port refused with *"needs the activation's height and width, and
    (3, 24) carries only their product"*. The declaration is the only place that
    still says which axis is the height.

    The frame is non-square on purpose: (6, 4) and (4, 6) carry the same product,
    so only reading the declaration itself passes the reference comparison.
    """

    def test_a_conv_over_a_graph_image_port_matches_the_reference(self, tmp_path):
        from onnx import helper
        from onnx.reference import ReferenceEvaluator

        rng = np.random.default_rng(0)
        w = rng.normal(size=(2, 3, 3, 3)).astype(np.float32)
        b = rng.normal(size=(2,)).astype(np.float32)
        path = _save(
            [
                helper.make_node("Conv", ["image", "w", "b"], ["c"], pads=[1, 1, 1, 1]),
                helper.make_node("Reshape", ["c", "flat"], ["y"]),
            ],
            [_vi("image", [1, 3, 6, 4])],
            [_vi("y", [1, 48])],
            [_init("w", w), _init("b", b), _int_init("flat", [1, -1])],
            tmp_path,
        )
        # Before c31d8bf this raised NotImplementedError at the Conv: no extents.
        cg = import_onnx_policy(path, ports_cfg={"mode": "graph"})
        assert cg.inputs == ["image"] and cg.outputs == ["y"]
        assert "conv" in _op_names(cg)

        frame = rng.normal(size=(3, 6, 4))
        got = np.asarray(interpret(cg.graph, {"image": frame.ravel()})["y"]).ravel()
        outs = ReferenceEvaluator(onnx.load(path)).run(None, {"image": frame[None].astype(np.float32)})
        want = np.asarray(cast(list, outs)[0], dtype=np.float64).ravel()
        assert got.shape == (48,)
        np.testing.assert_allclose(got, want, atol=1e-5)


class TestBatchOneAxisSwap:
    """A batch-1 axis swap is the VM's 2-D transpose, not a missing rank-3 op.

    Regression for c31d8bf. ``flatten(2).transpose(1, 2)`` after a patch
    embedding exports as ``perm=[0, 2, 1]`` on ``(1, S, D)``; with the leading
    axis carrying a single batch element, the perm restricted to the axes that
    carry data is ``[1, 0]`` — a plain matrix transpose, which the VM has. It was
    refused as *"the VM has no rank-3 transpose"* before the code asked what the
    perm does to the real axes. Accepted only when the bound value really is the
    declared layout with its singletons dropped, so a perm over a value that was
    already reshaped still refuses — that guard is the second test.
    """

    S, D = 3, 4

    def _swap_model(self, tmp_path):
        """state -> (1, S, D) -> transpose [0, 2, 1] -> flat, the export idiom."""
        from onnx import helper

        return _save(
            [
                helper.make_node("Reshape", ["state", "shape_r"], ["r"]),
                helper.make_node("Transpose", ["r"], ["t"], perm=[0, 2, 1]),
                helper.make_node("Reshape", ["t", "shape_y"], ["y"]),
            ],
            [_vi("state", [None, self.S * self.D])],
            [_vi("y", [1, self.S * self.D])],
            [_int_init("shape_r", [1, self.S, self.D]), _int_init("shape_y", [1, -1])],
            tmp_path,
        )

    def test_the_swap_transposes_the_matrix(self, tmp_path):
        path = self._swap_model(tmp_path)
        # Before c31d8bf this raised NotImplementedError: "no rank-3 transpose".
        cg = import_onnx_policy(path)
        assert "transpose" in _op_names(cg)
        x = np.arange(self.S * self.D, dtype=np.float64)
        # Reshape and transpose move no data, so the result is bit-exact:
        # the (S, D) matrix read by rows is written by columns.
        np.testing.assert_allclose(_run(cg, x), x.reshape(self.S, self.D).T.ravel(), rtol=0, atol=0)

    def test_three_real_axes_are_still_refused(self, tmp_path):
        """The swap is not a loophole: a perm over three real axes is data movement."""
        from onnx import helper

        s1, s2, s3 = 2, 3, 4
        path = _save(
            [helper.make_node("Transpose", ["state"], ["y"], perm=[2, 0, 1])],
            [_vi("state", [s1, s2, s3])],
            [_vi("y", [None, s1 * s2 * s3])],
            [],
            tmp_path,
        )
        with pytest.raises(NotImplementedError, match="reorders real axes"):
            import_onnx_policy(path)
