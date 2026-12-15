"""Quantization capability tests: the weight-encoding emitter and its contract.

Tier 1 (``docs/runtime-quant-codec.md``) quantizes **storage**: a const that only
feeds a contraction's weight operand is baked into a narrow sidecar blob
(f32/f16/bf16/int8), the emitted ``qtag`` table tells the VM which codec to bind
at comptime, and the arithmetic at the ports stays f64. Four levels pin that:

1. **Encoders** — given these values, these codes/scales, plus the documented
   refusals (f16 range, non-finite tensors, the all-zero guard, round-half-to-even).
2. **Tag policy** — which consts may take a narrow blob at all: the consumer
   position rule, the f32 exactness promise, encoding/compute validation.
3. **Emission** — ``lower_zig(weight_encoding=..., compute=...)`` writes the
   right tables, sidecars and manifest fields, and stale sidecars are removed.
4. **Compiled fidelity** — when ``zig`` is on PATH, the built ``.so`` stays
   inside the *analytic* error bound of the f64 graph it came from, one case per
   encoding, and the integer interior reproduces its reference bit for bit.
   Oracle B reports this drift as well — it runs the .so against the interpreter
   on the original f64 graph, so a lossy encoding fails its 1e-12 tier default
   loudly (f16 on the toy policy reads 8.264e-09) — but a fixed 1e-12 only says
   the artifact moved, never whether the move is the right size. What these
   tests add: the drift checked against a bound *derived* from the encoder's
   rounding rule, proof the error actually moved (the encoding reached the
   artifact, not silently skipped), and a bit-exact integer reference. Note
   both this class and oracle B are per-tick; accumulated rollout divergence is
   still covered only by the accuracy tables in the codec doc.

All bounds below are derived from the encoder's own rounding rule, not tuned
against measured output: a weight error of at most half a step per element
propagates linearly through the contraction because the bias and every other
part of the pipeline stay f64 (``gemmInto`` applies ``alpha/beta`` and the bias
*after* the quantized contraction).
"""

from __future__ import annotations

import ctypes
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shinro.codegen import interpret
from shinro.codegen.compose import ComposedGraph
from shinro.codegen.lower_zig import (
    _int8_affine,
    _int8_scale,
    _quantize_bf16,
    _quantize_f16,
    _quantize_int8,
    _quantize_int8_affine,
    _weight_tags,
    lower_zig,
)
from shinro.codegen.optimize import canonicalize, fold_constants
from shinro.codegen.tracing import Graph
from shinro.verification.oracle import output_split, step_so

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME = REPO_ROOT / "src/shinro/runtime"

# Graph dims for the emission and fidelity graphs: input / hidden-less output.
K, N = 6, 3
H = 5

# FP model constants for the narrow-compute bound: f32 has a 24-bit mantissa,
# f16 an 11-bit one (relative half-ulp 2^-11 for normals, 2^-24 for f32), and
# bf16 an 8-bit one (7 fraction bits + the implicit bit, 2^-8).
R16 = 2.0**-11
RBF16 = 2.0**-8
R32 = 2.0**-24
U32 = 2.0**-24


# ─── graph builders ──────────────────────────────────────────────────────────


def _shift_away_from_zero(v: np.ndarray) -> np.ndarray:
    """Push every element to |v| >= 0.05.

    The f16 bounds below are *relative* (half an ulp = |w| * 2^-11), which only
    holds for normal-range values — a subnormal would break the bound while
    still encoding correctly. Test data keeps every weight and activation
    comfortably inside f16's normal range (and under its 65504 finite range).
    """
    return np.where(v >= 0, v + 0.05, v - 0.05)


def _weights(shape: tuple[int, ...], rng: np.random.Generator, *, exact_f32: bool = False) -> np.ndarray:
    v = _shift_away_from_zero(rng.uniform(-3.0, 3.0, size=shape))
    if exact_f32:
        v = v.astype(np.float32).astype(np.float64)
    return v


def _mlp(*, seed: int = 11, exact_f32: bool = False) -> tuple[ComposedGraph, dict[str, np.ndarray]]:
    """A two-layer policy graph: x -> gemm(W1, b1) -> tanh -> gemm(W2, b2).

    Two weights and two biases, all distinct, so the tag table can be checked
    against every consumer position and the f64 sidecar still has content when
    the weights move to a narrow blob. ``exact_f32=True`` rounds the weights
    through float32 first — the f32 encoding's lossless-swap precondition.
    """
    rng = np.random.default_rng(seed)
    w1 = _weights((H, K), rng, exact_f32=exact_f32)
    b1 = rng.uniform(-1.0, 1.0, H)
    w2 = _weights((N, H), rng, exact_f32=exact_f32)
    b2 = rng.uniform(-1.0, 1.0, N)
    g = Graph()
    x = g.input("x", (K,))
    w1i = g.emit("const", [], (H, K), value=w1)
    b1i = g.emit("const", [], (H,), value=b1)
    h = g.emit("gemm", [x, w1i, b1i], (H,), transB=True)
    t = g.emit("tanh", [h], (H,))
    w2i = g.emit("const", [], (N, H), value=w2)
    b2i = g.emit("const", [], (N,), value=b2)
    y = g.emit("gemm", [t, w2i, b2i], (N,), transB=True)
    g.output("y", y)
    cg = ComposedGraph(graph=g, inputs=["x"], outputs=["y"])
    return cg, {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def _single_layer(seed: int = 5) -> tuple[ComposedGraph, np.ndarray, np.ndarray]:
    """x -> gemm(W, b) -> y: the graph the fidelity bounds are derived for."""
    rng = np.random.default_rng(seed)
    W = _weights((N, K), rng)
    b = rng.uniform(-1.0, 1.0, N)
    g = Graph()
    x = g.input("x", (K,))
    wi = g.emit("const", [], (N, K), value=W)
    bi = g.emit("const", [], (N,), value=b)
    g.output("y", g.emit("gemm", [x, wi, bi], (N,), transB=True))
    return ComposedGraph(graph=g, inputs=["x"], outputs=["y"]), W, b


def _folded(cg: ComposedGraph) -> ComposedGraph:
    """Apply exactly what ``lower_zig(fold=True)`` applies, so node indices in
    the lowered table are visible to assertions (dedupe/DCE can move or merge
    consts, and the assertions address them by index)."""
    return canonicalize(fold_constants(cg))


def _mlp_folded(**kw) -> tuple[ComposedGraph, dict[str, np.ndarray]]:
    """``_mlp`` followed by the same fold/canonicalize pass: returns the folded
    graph (addressable node indices) together with the weight arrays the
    assertions compare against."""
    cg, m = _mlp(**kw)
    return _folded(cg), m


def _consumers(g: Graph) -> dict[int, list[tuple[int, int]]]:
    """node index -> [(consumer node, input position)]; mirrors lower_zig's own build."""
    consumers: dict[int, list[tuple[int, int]]] = {}
    for ci, node in enumerate(g.nodes):
        for pos, src in enumerate(node.inputs):
            consumers.setdefault(int(src), []).append((ci, pos))
    return consumers


def _const_index(cg: ComposedGraph, value: np.ndarray) -> int:
    """The unique const node carrying ``value`` (values are distinct by construction)."""
    hits = [
        i
        for i, n in enumerate(cg.graph.nodes)
        if n.op == "const" and np.array_equal(np.asarray(n.attrs["value"], dtype=np.float64), value)
    ]
    assert len(hits) == 1, f"expected exactly one const matching the value, found {hits}"
    return hits[0]


# ─── emitted-table parsing ───────────────────────────────────────────────────


def _emitted_table(text: str, name: str, cast) -> list:
    m = re.search(rf"pub const {name} = \[_\]\w+\{{(.*?)\}};", text, re.S)
    assert m is not None, f"table {name!r} not emitted"
    body = m.group(1).strip()
    if not body:
        return []
    return [cast(tok.strip()) for tok in body.split(",") if tok.strip()]


def _qtags(text: str) -> list[str]:
    return _emitted_table(text, "qtag", lambda t: t.lstrip("."))


def _scales(text: str) -> list[float]:
    # float.fromhex undoes float.hex exactly, so this compares the *emitted*
    # scale bit for bit against the value the kernel will bake into its type.
    return _emitted_table(text, "scale_of", float.fromhex)


def _zeros(text: str) -> list[float]:
    return _emitted_table(text, "zero_of", float.fromhex)


def _lower(cg: ComposedGraph, tmp_path: Path, name: str = "graph_data.zig", **kw) -> Path:
    path = tmp_path / name
    lower_zig(cg, str(path), **kw)
    return path


def _manifest(tmp_path: Path, name: str = "graph_data_manifest.json") -> dict:
    return json.loads((tmp_path / name).read_text())


# ─── 1. encoders ─────────────────────────────────────────────────────────────


class TestEncoders:
    """Given these values, these codes — and the documented refusals."""

    # --- f16 ---

    def test_f16_round_trips_exactly_what_binary16_can_hold(self):
        v = np.array([0.5, -2.25, 0.125, 65504.0, -65504.0, 1.0 / 8])
        got = _quantize_f16(v)
        assert got.dtype == np.float16
        np.testing.assert_array_equal(got.astype(np.float64), v)

    @pytest.mark.parametrize(
        "bad,why",
        [
            (np.array([65504.0, 65504.1]), "just past the finite range"),
            (np.array([1e6]), "far past it"),
            (np.array([np.inf]), "infinite"),
            (np.array([np.nan]), "NaN"),
        ],
    )
    def test_f16_refuses_values_binary16_cannot_hold(self, bad, why):
        # Invariant 4 (no silent fallback): refused, not baked as inf.
        with pytest.raises(ValueError, match="exceeds the f16 finite range"):
            _quantize_f16(bad)

    def test_f16_empty_tensor_is_empty_output(self):
        assert _quantize_f16(np.array([])).size == 0

    # --- bf16 ---

    @pytest.mark.parametrize(
        "bits,want",
        [
            (0x3F808000, 0x3F80),  # tail exactly 0x8000, kept LSB 0 -> ties to even (down)
            (0x3F818000, 0x3F82),  # tail exactly 0x8000, kept LSB 1 -> ties to even (up)
            (0x3F807FFF, 0x3F80),  # below halfway -> down
            (0x3F808001, 0x3F81),  # above halfway -> up
        ],
    )
    def test_bf16_rounds_half_to_nearest_even(self, bits, want):
        v = np.array([struct.unpack("<f", struct.pack("<I", bits))[0]], dtype=np.float64)
        got = _quantize_bf16(v)
        assert got.dtype == np.uint16
        assert int(got[0]) == want

    def test_bf16_is_exact_on_values_it_can_hold(self):
        v = np.array([1.0, -2.5, 0.375, 256.0])
        codes = _quantize_bf16(v)
        dec = ((codes.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        np.testing.assert_array_equal(dec, v)

    def test_bf16_keeps_f32_exponent_range_unlike_f16(self):
        # f16 would refuse 1e30; bf16 keeps f32's exponent, landing within
        # half an f32 ulp — |w| * 2^-8 — of the value.
        v = np.array([1e30, -1e30])
        codes = _quantize_bf16(v)
        dec = ((codes.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        assert np.all(np.isfinite(dec))
        np.testing.assert_allclose(dec, v, rtol=2.0**-8)

    # --- symmetric int8 ---

    def test_int8_symmetric_scale_is_peak_over_127(self):
        assert _int8_scale(np.array([1.0, -2.0, 0.5])) == 2.0 / 127.0

    @pytest.mark.parametrize("vals", [np.zeros(4), np.array([])])
    def test_int8_scale_all_zero_guard(self, vals):
        # A dead output channel: scale 1.0 / q 0 is the only representation
        # that decodes back to zero (peak/0 would be NaN).
        assert _int8_scale(vals) == 1.0

    @pytest.mark.parametrize("bad", [np.array([1.0, np.nan]), np.array([np.inf])])
    def test_int8_scale_refuses_non_finite(self, bad):
        with pytest.raises(ValueError, match="non-finite"):
            _int8_scale(bad)

    def test_int8_rounds_half_to_even_not_up(self):
        # floor(x + 0.5) would DC-shift every value (0.5 -> 1, -0.5 -> -1);
        # rint rounds ties to even instead.
        q = _quantize_int8(np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5]), 1.0)
        np.testing.assert_array_equal(q, np.array([0, 2, 2, 0, -2, -2], dtype=np.int8))

    def test_int8_clamps_at_127_not_128(self):
        # The symmetric range is [-127, 127]: +/-128 would spend one code on
        # asymmetry and break the symmetric error bound.
        q = _quantize_int8(np.array([1000.0, -1000.0]), 1.0)
        np.testing.assert_array_equal(q, np.array([127, -127], dtype=np.int8))

    def test_int8_reconstruction_stays_inside_half_a_step(self):
        rng = np.random.default_rng(3)
        v = rng.uniform(-1.5, 2.5, 64)
        s = _int8_scale(v)
        dec = _quantize_int8(v, s).astype(np.float64) * s
        assert np.max(np.abs(dec - v)) <= 0.5 * s + 1e-12

    # --- affine int8 ---

    @pytest.mark.parametrize(
        "vals,want_zero",
        [
            (np.arange(5.0, 10.01, 0.5), -128.0),  # all positive: zero at the floor
            (-np.arange(5.0, 10.01, 0.5), 127.0),  # all negative: zero at the ceiling
        ],
    )
    def test_affine_widens_the_range_to_contain_zero(self, vals, want_zero):
        s, z = _int8_affine(vals)
        # span [0, 10] (or [-10, 0]) after widening -> (max-min)/255, and the
        # zero point lands on the range floor/ceiling in signed code space.
        assert s == pytest.approx(10.0 / 255.0)
        assert z == want_zero

    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda rng: rng.uniform(0.1, 4.0, 16), id="all-positive"),
            pytest.param(lambda rng: rng.uniform(-4.0, -0.1, 16), id="all-negative"),
            pytest.param(lambda rng: rng.uniform(-4.0, 4.0, 16), id="mixed"),
        ],
    )
    def test_affine_zero_is_always_a_representable_i8_code(self, make):
        # `Quant` checks zero in [-128, 127] at comptime; the emitter must never
        # hand it an out-of-range value (this is the check that caught the
        # first, wrong version of the emitter).
        rng = np.random.default_rng(4)
        for _ in range(10):
            s, z = _int8_affine(make(rng))
            assert s > 0.0
            assert float(np.floor(z)) == z
            assert -128.0 <= z <= 127.0

    def test_affine_encodes_zero_exactly(self):
        v = np.arange(5.0, 10.01, 0.5)
        s, z = _int8_affine(v)
        q = _quantize_int8_affine(np.array([0.0]), s, z)
        assert int(q[0]) == int(z)  # the code that means 0.0 is z itself
        assert float(q[0]) - z == 0.0  # and w = scale * (q - zero) decodes to 0 exactly

    def test_affine_reconstruction_stays_inside_half_a_step(self):
        rng = np.random.default_rng(5)
        for v in (rng.uniform(2.0, 9.0, 32), rng.uniform(-9.0, -2.0, 32), rng.uniform(-6.0, 6.0, 32)):
            s, z = _int8_affine(v)
            dec = s * (_quantize_int8_affine(v, s, z).astype(np.float64) - z)
            assert np.max(np.abs(dec - v)) <= 0.5 * s + 1e-12

    def test_affine_all_zero_tensor_decodes_to_zero(self):
        s, z = _int8_affine(np.zeros(8))
        assert (s, z) == (1.0, -128.0)
        dec = s * (_quantize_int8_affine(np.zeros(8), s, z).astype(np.float64) - z)
        np.testing.assert_array_equal(dec, np.zeros(8))

    @pytest.mark.parametrize("bad", [np.array([1.0, np.nan]), np.array([-np.inf])])
    def test_affine_refuses_non_finite(self, bad):
        with pytest.raises(ValueError, match="non-finite"):
            _int8_affine(bad)

    def test_affine_clamps_to_full_signed_range(self):
        q = _quantize_int8_affine(np.array([1e6, -1e6]), 1.0, 0.0)
        np.testing.assert_array_equal(q, np.array([127, -128], dtype=np.int8))

    def test_affine_beats_symmetric_on_a_tensor_not_centred_on_zero(self):
        # [5, 10]: affine spends all 255 steps on span 10 -> step 10/255, while
        # symmetric covers [-10, 10] -> step 10/127, twice as coarse. Both the
        # step and the realised error must favour affine.
        v = np.arange(5.0, 10.01, 0.5)
        s_sym = _int8_scale(v)
        err_sym = np.max(np.abs(_quantize_int8(v, s_sym).astype(np.float64) * s_sym - v))
        s_aff, z_aff = _int8_affine(v)
        err_aff = np.max(np.abs(s_aff * (_quantize_int8_affine(v, s_aff, z_aff).astype(np.float64) - z_aff) - v))
        assert s_aff < s_sym
        assert err_aff < err_sym

    def test_affine_empty_tensor(self):
        assert _int8_affine(np.array([])) == (1.0, -128.0)
        assert _quantize_int8_affine(np.array([]), 1.0, -128.0).size == 0


# ─── 2. tag policy ───────────────────────────────────────────────────────────


def _eligibility_graph() -> tuple[Graph, dict[str, int]]:
    """One const in every consumer position the eligibility rule distinguishes."""
    g = Graph()
    x = g.input("x", (4,))

    def c(val) -> int:
        arr = np.asarray(val, dtype=np.float64)
        return g.emit("const", [], arr.shape, value=arr)

    # positions: gemm reads weight at 1, bias at 2; conv the same; a recurrent
    # cell reads W at 1, R at 2, bias at 3; elementwise arms read at 0.
    w_gemm = c(np.arange(8.0).reshape(2, 4))  # gemm weight      -> eligible
    b_gemm = c(np.array([0.5, -0.5]))  # gemm bias         -> not
    a_gemm = c(np.array([1.0, 2.0, 3.0, 4.0]))  # const in activation slot -> not
    g.emit("gemm", [a_gemm, w_gemm, b_gemm], (2,), transB=True)

    w_conv = c(np.arange(6.0).reshape(3, 2))  # conv weight      -> eligible
    b_conv = c(np.array([0.25]))  # conv bias         -> not
    g.emit("conv", [x, w_conv, b_conv], (3,), kernel_w=2, spatial_w=4)

    w_cell = c(np.arange(12.0).reshape(3, 4))  # cell W           -> eligible
    r_cell = c(np.arange(9.0).reshape(3, 3) + 100.0)  # cell R           -> eligible
    b_cell = c(np.zeros(3))  # cell bias         -> not
    g.emit("gru", [x, w_cell, r_cell, b_cell], (3,))

    w_elem = c(np.ones(4))  # elementwise input -> not
    g.emit("tanh", [w_elem], (4,))

    c(np.ones((2, 2)))  # no consumer at all -> not

    mixed = c(np.arange(4.0))  # one eligible use and one not -> disqualified
    b_mixed = c(np.full(3, 0.125))
    g.emit("gemm", [x, mixed, b_mixed], (3,), transB=True)
    g.emit("tanh", [mixed], (4,))

    return g, {
        "gemm": w_gemm,
        "gemm_bias": b_gemm,
        "gemm_act": a_gemm,
        "conv": w_conv,
        "conv_bias": b_conv,
        "cell_w": w_cell,
        "cell_r": r_cell,
        "cell_bias": b_cell,
        "elem": w_elem,
        "mixed": mixed,
        "mixed_bias": b_mixed,
    }


class TestTagPolicy:
    """Which consts may take a narrow blob — the eligibility rule and its guards."""

    def test_only_contraction_weight_positions_may_take_a_narrow_blob(self):
        g, ids = _eligibility_graph()
        tags, scales, zeros = _weight_tags(g, _consumers(g), "q8")
        assert set(tags) == {ids["gemm"], ids["conv"], ids["cell_w"], ids["cell_r"]}
        assert set(scales) == set(tags)  # exactly the int8 tags carry a step
        assert zeros == {}  # symmetric encodings never read zero_of

    @pytest.mark.parametrize("encoding", ["f16", "bf16", "q8", "q8a", "q8x8", "f32"])
    def test_every_non_weight_position_stays_on_the_f64_blob(self, encoding):
        g, ids = _eligibility_graph()
        tags, _, _ = _weight_tags(g, _consumers(g), encoding)
        for key in ("gemm_bias", "gemm_act", "conv_bias", "cell_bias", "elem", "mixed", "mixed_bias"):
            assert ids[key] not in tags, f"{key} was tagged under {encoding}"

    def test_no_consumer_is_never_eligible(self):
        g, _ = _eligibility_graph()
        consumers = _consumers(g)
        orphans = [i for i, n in enumerate(g.nodes) if n.op == "const" and i not in consumers]
        assert orphans, "fixture must contain an unconsumed const"
        for encoding in ("f16", "q8"):
            tags, _, _ = _weight_tags(g, consumers, encoding)
            assert not (set(tags) & set(orphans))

    def test_a_const_with_mixed_consumers_is_disqualified(self):
        # Eligible in one position and not in another => no narrow blob, because
        # the non-contraction arm could then meet a narrow value.
        g, ids = _eligibility_graph()
        tags, _, _ = _weight_tags(g, _consumers(g), "q8")
        assert ids["mixed"] not in tags

    def test_f32_requires_exactness_a_lossy_encoding_does_not(self):
        cg_exact, _ = _mlp_folded(exact_f32=True)
        cg_lossy, _ = _mlp_folded()
        g_e, g_l = cg_exact.graph, cg_lossy.graph
        w_exact = _mlp_weights(cg_exact)
        w_lossy = _mlp_weights(cg_lossy)
        widx_e = {_const_index(cg_exact, w_exact[0]), _const_index(cg_exact, w_exact[1])}
        widx_l = {_const_index(cg_lossy, w_lossy[0]), _const_index(cg_lossy, w_lossy[1])}
        tags_e, _, _ = _weight_tags(g_e, _consumers(g_e), "f32")
        tags_l, _, _ = _weight_tags(g_l, _consumers(g_l), "f32")
        tags_f16, _, _ = _weight_tags(g_l, _consumers(g_l), "f16")
        assert set(tags_e) == widx_e  # f32-exact weights take the lossless swap
        assert tags_l == {}  # non-exact values must not be promised lossless
        assert set(tags_f16) == widx_l  # lossy encodings make no exactness promise

    def test_f64_selects_nothing(self):
        g, _ = _eligibility_graph()
        assert _weight_tags(g, _consumers(g), "f64") == ({}, {}, {})

    def test_unknown_encoding_is_refused_with_the_options(self):
        g, _ = _eligibility_graph()
        with pytest.raises(ValueError, match="unknown weight encoding 'q4'.*expected one of"):
            _weight_tags(g, _consumers(g), "q4")


def _mlp_weights(cg: ComposedGraph) -> list[np.ndarray]:
    """The two gemm weights of a folded _mlp graph, in node order."""
    out = []
    for n in cg.graph.nodes:
        if n.op == "const" and np.asarray(n.attrs["value"], dtype=np.float64).shape in ((H, K), (N, H)):
            out.append(np.asarray(n.attrs["value"], dtype=np.float64))
    assert len(out) == 2, f"expected the two W matrices, found {len(out)}"
    return out


# ─── 3. emission ─────────────────────────────────────────────────────────────


class TestEmission:
    """lower_zig(weight_encoding=..., compute=...): tables, sidecars, manifest, refusals."""

    @pytest.mark.parametrize(
        "encoding,tag,exact",
        [
            ("f32", "f32", True),
            ("f16", "f16", False),
            ("bf16", "bf16", False),
            ("q8", "q8", False),
            ("q8a", "q8a", False),
            ("q8x8", "q8x8", False),
        ],
    )
    def test_qtag_marks_the_two_weights_and_only_the_weights(self, tmp_path, encoding, tag, exact):
        cg, m = _mlp_folded(exact_f32=exact)
        path = _lower(cg, tmp_path, weight_encoding=encoding)
        tags = _qtags(path.read_text())
        w1i, w2i = _const_index(cg, m["W1"]), _const_index(cg, m["W2"])
        b1i, b2i = _const_index(cg, m["b1"]), _const_index(cg, m["b2"])
        assert len(tags) == len(cg.graph.nodes)  # dense: one entry per node, no OOB read
        assert tags[w1i] == tag and tags[w2i] == tag
        assert tags[b1i] == "f64" and tags[b2i] == "f64"
        assert tags.count(tag) == 2

    @pytest.mark.parametrize("encoding", ["f64", "f32", "f16", "bf16"])
    def test_non_int8_encodings_never_carry_a_scale_or_zero(self, tmp_path, encoding):
        cg, _ = _mlp_folded(exact_f32=(encoding == "f32"))
        path = _lower(cg, tmp_path, weight_encoding=encoding)
        text = path.read_text()
        assert _scales(text) == [1.0] * len(cg.graph.nodes)
        assert _zeros(text) == [0.0] * len(cg.graph.nodes)

    @pytest.mark.parametrize("encoding", ["q8", "q8x8"])
    def test_symmetric_int8_scale_rides_in_the_table_bit_exact(self, tmp_path, encoding):
        cg, m = _mlp_folded()
        path = _lower(cg, tmp_path, weight_encoding=encoding)
        text = path.read_text()
        scales = _scales(text)
        zeros = _zeros(text)
        for key in ("W1", "W2"):
            i = _const_index(cg, m[key])
            assert scales[i] == _int8_scale(m[key])  # hex-float round trip is exact
        # symmetric never reads zero_of: it stays at the default everywhere
        assert all(z == 0.0 for z in zeros)
        b1i = _const_index(cg, m["b1"])
        assert scales[b1i] == 1.0  # an ineligible const's slot is untouched

    def test_affine_int8_carries_scale_and_zero_for_each_weight(self, tmp_path):
        cg, m = _mlp_folded()
        path = _lower(cg, tmp_path, weight_encoding="q8a")
        text = path.read_text()
        scales, zeros = _scales(text), _zeros(text)
        for key in ("W1", "W2"):
            i = _const_index(cg, m[key])
            s, z = _int8_affine(m[key])
            assert scales[i] == s
            assert zeros[i] == z
            assert -128.0 <= zeros[i] <= 127.0  # the comptime Quant guard, pre-checked here
        b1i, b2i = _const_index(cg, m["b1"]), _const_index(cg, m["b2"])
        assert zeros[b1i] == 0.0 and zeros[b2i] == 0.0

    def test_f16_sidecar_is_binary16_of_the_same_values(self, tmp_path):
        cg, m = _mlp_folded()
        _lower(cg, tmp_path, weight_encoding="f16")
        blob = np.fromfile(tmp_path / "graph_data_weights16.bin", dtype="<f2").astype(np.float64)
        orig = np.concatenate([m["W1"].ravel(), m["W2"].ravel()])
        np.testing.assert_array_equal(blob, orig.astype(np.float16).astype(np.float64))
        # Inside the documented bound too: |w~ - w| <= |w| * 2^-11 (all normals).
        assert np.max(np.abs(blob - orig)) <= np.max(np.abs(orig)) * R16 + 1e-15

    def test_bf16_sidecar_holds_round_to_nearest_even_u16_codes(self, tmp_path):
        cg, m = _mlp_folded()
        _lower(cg, tmp_path, weight_encoding="bf16")
        codes = np.fromfile(tmp_path / "graph_data_weights_bf16.bin", dtype="<u2")
        orig = np.concatenate([m["W1"].ravel(), m["W2"].ravel()])
        assert codes.size == orig.size
        dec = ((codes.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        assert np.max(np.abs(dec - orig)) <= np.max(np.abs(orig)) * 2.0**-8 + 1e-15
        # Re-encoding the decoded value must return the same codes: the blob is
        # self-consistent, so the kernel's shift-decode cannot drift from the emitter.
        np.testing.assert_array_equal(_quantize_bf16(dec), codes)

    @pytest.mark.parametrize("encoding", ["q8", "q8a", "q8x8"])
    def test_int8_sidecar_decodes_inside_half_a_step(self, tmp_path, encoding):
        cg, m = _mlp_folded()
        path = _lower(cg, tmp_path, weight_encoding=encoding)
        codes = np.fromfile(tmp_path / "graph_data_weights_q8.bin", dtype="i1").astype(np.int64)
        scales = _scales(path.read_text())
        i1, i2 = _const_index(cg, m["W1"]), _const_index(cg, m["W2"])
        # q8 / q8a / q8x8 share ONE blob (same codes, same scales); each const
        # carries its own per-tensor step, so split by the const's own length.
        parts = [
            (codes[: m["W1"].size], m["W1"].ravel(), i1),
            (codes[m["W1"].size :], m["W2"].ravel(), i2),
        ]
        for c, w, i in parts:
            assert c.size == w.size
            if encoding == "q8a":
                s, z = _int8_affine(w)
                assert np.all((c >= -128) & (c <= 127))
                dec = s * (c - z)
            else:
                s = _int8_scale(w)
                assert np.all(np.abs(c) <= 127)  # symmetric range is [-127, 127]
                dec = s * c
            assert scales[i] == s  # the step in the type is the step in the blob
            assert np.max(np.abs(dec - w)) <= 0.5 * s + 1e-12

    @pytest.mark.parametrize(
        "encoding,exact,len_key,bytes_per",
        [
            ("f32", True, "const_blob_f32_len", 4),
            ("f16", False, "const_blob_f16_len", 2),
            ("bf16", False, "const_blob_bf16_len", 2),
            ("q8", False, "const_blob_q8_len", 1),
            ("q8a", False, "const_blob_q8_len", 1),
            ("q8x8", False, "const_blob_q8_len", 1),
        ],
    )
    def test_manifest_records_encoding_quantized_count_and_blob_sizes(
        self, tmp_path, encoding, exact, len_key, bytes_per
    ):
        cg, m = _mlp_folded(exact_f32=exact)
        _lower(cg, tmp_path, weight_encoding=encoding)
        man = _manifest(tmp_path)
        n_w = m["W1"].size + m["W2"].size
        n_b = m["b1"].size + m["b2"].size
        assert man["weight_encoding"] == encoding
        assert man["nodes_quantized"] == 2
        assert man["float_type"] == "f64"  # it describes the arithmetic, which is unchanged
        assert man["const_blob_len"] == n_b  # the ineligible biases stayed on the f64 blob
        assert man[len_key] == n_w
        assert man[len_key.replace("_len", "_bytes")] == n_w * bytes_per

    def test_f64_keeps_every_const_on_the_f64_blob_and_writes_no_sidecar(self, tmp_path):
        cg, m = _mlp_folded()
        _lower(cg, tmp_path, weight_encoding="f64")
        man = _manifest(tmp_path)
        assert man["weight_encoding"] == "f64"
        assert man["nodes_quantized"] == 0
        assert man["const_blob_len"] == m["W1"].size + m["W2"].size + m["b1"].size + m["b2"].size
        for stale in ("graph_data_weights16.bin", "graph_data_weights_bf16.bin", "graph_data_weights_q8.bin"):
            assert not (tmp_path / stale).exists()

    def test_ineligible_consts_stay_on_the_f64_sidecar(self, tmp_path):
        cg, m = _mlp_folded()
        _lower(cg, tmp_path, weight_encoding="q8")
        raw = (tmp_path / "graph_data_consts.bin").read_bytes()
        assert m["b1"].astype("<f8").tobytes() in raw
        assert m["b2"].astype("<f8").tobytes() in raw
        # The quantized weights moved OUT of the f64 blob — reading them from
        # the wrong blob is exactly the hazard the qtag/op invariant guards.
        assert m["W1"].astype("<f8").tobytes() not in raw

    def test_re_lowering_a_different_encoding_removes_the_stale_sidecar(self, tmp_path):
        cg, _ = _mlp_folded()
        _lower(cg, tmp_path, weight_encoding="f16")
        sidecar = tmp_path / "graph_data_weights16.bin"
        assert sidecar.exists()
        _lower(cg, tmp_path, weight_encoding="f64")
        assert not sidecar.exists()

    @pytest.mark.parametrize("domain", ["f64", "f32", "f16", "bf16", "i8"])
    def test_act_table_follows_the_compute_knob(self, tmp_path, domain):
        cg, _ = _mlp_folded()
        path = _lower(cg, tmp_path, compute=domain)
        m = re.search(r"pub const act: Compute = \.(\w+);", path.read_text())
        assert m is not None, "act table not emitted"
        assert m.group(1) == domain

    def test_unknown_weight_encoding_is_refused(self, tmp_path):
        cg, _ = _mlp_folded()
        with pytest.raises(ValueError, match="unknown weight encoding 'q4'"):
            _lower(cg, tmp_path, weight_encoding="q4")

    def test_unknown_compute_domain_is_refused(self, tmp_path):
        cg, _ = _mlp_folded()
        with pytest.raises(ValueError, match="unknown compute domain 'i16'"):
            _lower(cg, tmp_path, compute="i16")

    @pytest.mark.parametrize(
        "encoding,value,match",
        [
            ("f16", np.full((2, 2), 1e5), "exceeds the f16 finite range"),
            ("q8", np.array([[1.0, np.nan], [2.0, 3.0]]), "non-finite"),
            ("q8a", np.array([[1.0, np.inf], [2.0, 3.0]]), "non-finite"),
        ],
    )
    def test_impossible_weights_are_refused_loudly(self, tmp_path, encoding, value, match):
        # Invariant 4: refused, never baked. The failure surfaces from the
        # lowering itself, before any file is written.
        g = Graph()
        x = g.input("x", (2,))
        w = g.emit("const", [], value.shape, value=value)
        b = g.emit("const", [], (), value=np.float64(0.0))
        g.output("y", g.emit("gemm", [x, w, b], (2,), transB=True))
        cg = ComposedGraph(graph=g, inputs=["x"], outputs=["y"])
        with pytest.raises(ValueError, match=match):
            _lower(cg, tmp_path, weight_encoding=encoding)
        assert not (tmp_path / "graph_data.zig").exists()

    def test_prefolded_and_internally_folded_lowerings_are_byte_identical(self, tmp_path):
        cg, _ = _mlp()
        a, b = tmp_path / "a", tmp_path / "b"
        a.mkdir()
        b.mkdir()
        lower_zig(cg, str(a / "graph_data.zig"), weight_encoding="q8")  # folds internally
        lower_zig(_folded(cg), str(b / "graph_data.zig"), weight_encoding="q8", fold=False)
        assert (a / "graph_data.zig").read_bytes() == (b / "graph_data.zig").read_bytes()
        assert (a / "graph_data_manifest.json").read_bytes() == (b / "graph_data_manifest.json").read_bytes()
        assert (a / "graph_data_weights_q8.bin").read_bytes() == (b / "graph_data_weights_q8.bin").read_bytes()


# ─── 4. compiled fidelity ────────────────────────────────────────────────────


def _build_so(tmp_path: Path, cg: ComposedGraph, *, weight_encoding: str, compute: str):
    """Lower to tmp and compile. Skips ONLY when zig is absent — a build
    failure is a real failure (the shared _build_so helper converts build
    errors into skips, which would hide exactly what these tests are for)."""
    if shutil.which("zig") is None:
        pytest.skip("zig not on PATH; the compiled-artifact fidelity check needs it")
    graph = tmp_path / "graph_data.zig"
    lower_zig(cg, str(graph), weight_encoding=weight_encoding, compute=compute)
    prefix = tmp_path / "build"
    res = subprocess.run(
        ["zig", "build", "--build-file", str(RUNTIME / "build.zig"), "--prefix", str(prefix), f"-Dgraph={graph}"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.fail(
            f"zig build failed (weight_encoding={weight_encoding}, compute={compute}):\n"
            f"{res.stderr[-800:]}"
        )
    so = prefix / "lib" / "libbase.so"
    assert so.exists(), f"zig build produced no {so}"
    lib = ctypes.CDLL(str(so))
    lib.shinro_step.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3
    lib.shinro_step.restype = None
    return lib


def _feeds(seed: int = 6, n: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _shift_away_from_zero(rng.uniform(-2.0, 2.0, size=(n, K)))


def _int8_interior_bound(W: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Bound for the int8 interior, whichever spelling reached it.

    The fused ``q8x8`` tag and ``weight_encoding=q8`` + ``compute=i8`` are two
    paths to one arithmetic — same codes, same scales, i32-exact accumulation —
    measured identical on ``_feeds``, so they share this one formula:
    integer-interior error is |x|·dW + |W|·dA + k·dW·dA with both roundings
    at most half a step.
    """
    s_w = float(np.abs(x).sum())
    s = float(np.abs(W).max()) / 127.0
    a_s = float(np.abs(x).max()) / 127.0
    return 0.5 * s * s_w + 0.5 * a_s * np.abs(W).sum(axis=1) + K * 0.25 * s * a_s


def _bound(encoding: str, compute: str, W: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per-output analytic error bound for one (encoding, compute) case.

    Derived from the encoder's rounding rule alone — the bias and the f64
    boundary are untouched, so a per-weight error e_jk contributes x_k * e_jk
    to output j, and the terms add in absolute value.
    """
    s_w = float(np.abs(x).sum())
    if compute == "i8":
        # Checked before the per-encoding branches because an i8 interior adds
        # activation quantization the weight-only q8/q8a bounds do not model.
        # q8a cannot pair with i8 (quant.zig refuses the affine zero point at
        # build time — see the dedicated refusal test), so the domain is q8 and
        # q8x8 only; anything else fails loudly with "no bound model".
        assert encoding in ("q8", "q8x8"), f"no bound model for {encoding}/i8"
        return _int8_interior_bound(W, x)
    if encoding == "f16":
        # weight error <= |w| * 2^-11 per element (f16 normals by construction)
        return np.abs(W) @ np.abs(x) * R16
    if encoding == "q8":
        s = float(np.abs(W).max()) / 127.0
        return np.full(N, 0.5 * s * s_w)
    if encoding == "q8a":
        s = _int8_affine(W)[0]
        return np.full(N, 0.5 * s * s_w)
    if encoding == "q8x8":
        # integer interior: weight step s, dynamic activation step a_s,
        # error = |x|*dW + |W|*dA + k*dW*dA, with both roundings <= half a step
        return _int8_interior_bound(W, x)
    # compute="f16"/"bf16" over f64 storage: activations round to the compute
    # element (relative 2^-11 / 2^-8), weights widen to f32 in the f32
    # accumulator (quant.Act maps .f32/.f16/.bf16 => .f32), and <= 2K+4 f32
    # rounding steps accumulate with gamma = nu / (1 - nu).
    assert compute in ("f16", "bf16") and encoding == "f64", f"no bound model for {encoding}/{compute}"
    r = R16 if compute == "f16" else RBF16
    S = np.abs(W) @ np.abs(x)
    gamma = (2 * K + 4) * U32 / (1.0 - (2 * K + 4) * U32)
    return S * (r + R32 + r * R32 + (1.0 + r) * (1.0 + R32) * gamma)


def _int8_interior_reference(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The q8x8 interior, recomputed here exactly as quant.zig defines it.

    quantizeInto: inv-scale multiply, clamp to +-127, round *half away from
    zero*; weight codes come from the emitter's np.rint (half to even); the
    i32 accumulator is exact; finishInt does ``f64(acc) * (w_scale * a_scale)``
    and gemmInto adds the f64 bias after. Bit-for-bit equality with the .so is
    the assertion — any deviation (rounding mode, scale application, epilogue
    order) fails it.
    """
    peak_w = float(np.abs(W).max())
    s = peak_w / 127.0 if peak_w > 0.0 else 1.0
    q = np.clip(np.rint(W / s), -127, 127).astype(np.int64)
    peak_a = float(np.abs(x).max())
    a_s = peak_a / 127.0 if peak_a > 0.0 else 1.0
    t = np.clip(x * (1.0 / a_s), -127.0, 127.0)
    qa = np.sign(t) * np.floor(np.abs(t) + 0.5)  # @round: ties away from zero
    acc = qa.astype(np.int64) @ q.T  # i32-exact in the kernel; int64 is the same integer
    return acc.astype(np.float64) * (s * a_s) + b


_SO_CASES = [
    ("f16", "f64", "f16-storage"),
    ("q8", "f64", "q8-storage"),
    ("q8a", "f64", "q8a-affine"),
    ("q8x8", "f64", "q8x8-interior"),
    ("f64", "f16", "act-f16-compute"),
    # The last two arrived late: the emitter accepted compute=bf16 and i8, the
    # refusal text quoted oracle_tol guidance for them, and nothing in this file
    # (or the fixtures — every one declares act=.f64) ever compiled them. An arm
    # the emitter can produce must be reachable and proven.
    ("f64", "bf16", "act-bf16-compute"),
    ("q8", "i8", "act-i8-compute"),
]


class TestCompiledFidelity:
    """The built .so vs the f64 graph it came from — per-encoding drift checked
    against a bound derived from the encoder's rounding rule.

    Oracle B sees this drift too (it compares the .so against the interpreter on
    the original f64 graph and fails at 1e-12), but its fixed tolerance only
    reports that the artifact moved: it cannot say whether 8e-9 is the right
    magnitude for f16 or a mis-encoded scale. The bounds here are derived from
    the rounding rule, not tuned against measured output."""

    @pytest.mark.parametrize(
        "encoding,compute",
        [(c[0], c[1]) for c in _SO_CASES],
        ids=[c[2] for c in _SO_CASES],
    )
    def test_artifact_stays_inside_the_analytic_error_bound(self, tmp_path, encoding, compute):
        cg, W, b = _single_layer()
        lib = _build_so(tmp_path, cg, weight_encoding=encoding, compute=compute)
        n_out, n_state = output_split(cg)
        worst = 0.0
        for x in _feeds():
            ref = np.asarray(interpret(cg.graph, {"x": x})["y"]).ravel()
            got, _ = step_so(lib, np.ascontiguousarray(x, dtype=np.float64), n_out, n_state)
            err = np.abs(got - ref)
            bound = _bound(encoding, compute, W, x) + 1e-12  # + f64 noise floor
            assert np.all(err <= bound), (
                f"{encoding}/{compute}: |y_q - y_f64| = {err} exceeds the derived bound {bound} "
                f"for x = {x}"
            )
            # The bound alone is satisfiable by an artifact that ignored the
            # encoding entirely; require the error to actually move.
            assert err.max() > 0.0, f"{encoding}/{compute}: output is bit-identical to f64 — encoding never reached the artifact"
            worst = max(worst, float(err.max()))
        assert worst > 0.0

    def test_q8x8_integer_interior_matches_its_reference_bit_for_bit(self, tmp_path):
        cg, W, b = _single_layer()
        lib = _build_so(tmp_path, cg, weight_encoding="q8x8", compute="f64")
        n_out, n_state = output_split(cg)
        for x in _feeds():
            got, _ = step_so(lib, np.ascontiguousarray(x, dtype=np.float64), n_out, n_state)
            expected = _int8_interior_reference(x, W, b)
            np.testing.assert_array_equal(
                got, expected, err_msg=f"integer interior diverged from its reference at x = {x}"
            )

    def test_q8a_with_i8_compute_is_accepted_by_the_emitter_and_refused_at_build_time(self, tmp_path):
        # The emitter validates each knob's membership but not the pair, so
        # weight_encoding="q8a" + compute="i8" writes a graph AND a manifest
        # claiming that configuration. quant.zig's comptime guard then refuses
        # the codec: affine needs an activation zero point, which the integer
        # interior does not implement. This test pins that boundary — loud at
        # build time, never a silently mis-built artifact. If the emitter ever
        # gains a cross-check (or the interior gains affine support), this is
        # the test that moves.
        if shutil.which("zig") is None:
            pytest.skip("zig not on PATH; the build-refusal check needs it")
        cg, _ = _mlp()
        graph = tmp_path / "graph_data.zig"
        lower_zig(cg, str(graph), weight_encoding="q8a", compute="i8")
        text = graph.read_text()
        assert re.search(r"pub const act: Compute = \.i8;", text), "the compute knob never reached the graph"
        man = _manifest(tmp_path)
        assert man["weight_encoding"] == "q8a"  # the manifest already claims the pair
        res = subprocess.run(
            ["zig", "build", "--build-file", str(RUNTIME / "build.zig"), "--prefix",
             str(tmp_path / "build"), f"-Dgraph={graph}"],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, (
            "affine int8 weights + an integer interior built — quant.zig's comptime guard "
            "is gone (or the interior learned an activation zero point); update this test "
            "to the new contract"
        )
        assert "affine int8 activations" in res.stderr, res.stderr[-400:]
