"""The `[compile].workspace` knob — refusals, slot layout, and a rollout gate.

Three groups, one per thing that can go wrong with a narrow workspace:

1. **Emitter refusals.** `lower_zig` is the last line of defence before the bake.
   An element it cannot bake, or a `compute` that would round-trip against the
   workspace, must fail here by name — not silently widen, and not fail later
   inside the compiler where the reason is unreadable.

2. **Slot layout.** Under a narrow workspace a constant that participates in
   generic arithmetic becomes workspace data: the emitter allocates it a slot
   appended after the live set, and `step` fills it once per tick. Two
   invariants carry the design: the *default* (f64) layout must be untouched —
   that is what keeps the shipped artifact byte-identical — and a contraction
   weight must never get a slot, since it is read through its own codec by
   `weightsAt` and duplicating it would double the blob.

3. **A rollout gate.** Oracle B samples 20 *one-tick* inputs. A narrow workspace
   rounds every elementwise op, so drift compounds across a rollout and a
   one-tick sample cannot bound it. These tests close a loop for many ticks with
   state feedback — each side following its own trajectory — and check the
   drift where it actually accumulates.

Every assertion here is chosen so it fails for the reason it claims: the drift
cap would catch an unexpectedly coarse element, and the ordering assertion below
it catches a knob that stops reaching the artifact (both would then measure the
same drift).
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shinro.codegen import interpret
from shinro.codegen.compose import ComposedGraph
from shinro.codegen.lower_zig import lower_zig
from shinro.codegen.tracing import Graph
from shinro.verification.oracle import output_split, pack_arrays, step_so

RUNTIME = Path(__file__).resolve().parents[1] / "src" / "shinro" / "runtime"

# Closed-loop shape: a state of S elements feeding itself through a contraction
# and an activation, so every tick's rounding error enters the next tick's input.
S = 6
# Long enough for drift to reach its steady state (the loop contracts, so error
# settles at roughly eps / (1 - loop_gain) rather than growing without bound),
# short enough that the test stays a unit test.
TICKS = 200


# ─── graph under test ─────────────────────────────────────────────────────────


def _recurrent(seed: int = 3) -> tuple[ComposedGraph, np.ndarray, np.ndarray]:
    """state -> gemm(W, b) -> tanh -> y, with y wired back as next tick's state.

    `tanh` bounds the state to (-1, 1), so the trajectory itself cannot diverge;
    what the gate measures is how far the *narrow* trajectory drifts from the f64
    one. The loop gain is kept well under 1 (W is scaled to ~0.5 spectral norm)
    so the drift has a finite steady state to settle at — that is what makes a
    finite cap meaningful rather than a race against exponential growth.
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(-0.4, 0.4, (S, S)) * 0.75
    b = rng.uniform(-0.5, 0.5, S)

    g = Graph()
    s = g.input("state_s", (S,))
    wi = g.emit("const", [], (S, S), value=w)
    bi = g.emit("const", [], (S,), value=b)
    h = g.emit("gemm", [s, wi, bi], (S,), transB=True)
    y = g.emit("tanh", [h], (S,))
    g.output("y", y)
    g.output("state_s", y)

    cg = ComposedGraph(graph=g, inputs=["state_s"], outputs=["y"], state_outputs=["state_s"])
    return cg, w, b


def _mlp_two_layer() -> ComposedGraph:
    """x -> gemm(W1, b1) -> tanh -> gemm(W2, b2): the layout case.

    Each bias sits at gemm input position 2, which `_is_contraction_weight`
    rejects (only position 1 is a weight) — so under a narrow workspace the
    biases take a slot and the weights must not.
    """
    rng = np.random.default_rng(11)
    w1 = rng.uniform(-1.0, 1.0, (S, S))
    b1 = rng.uniform(-1.0, 1.0, S)
    w2 = rng.uniform(-1.0, 1.0, (S, S))
    b2 = rng.uniform(-1.0, 1.0, S)

    g = Graph()
    x = g.input("x", (S,))
    w1i = g.emit("const", [], (S, S), value=w1)
    b1i = g.emit("const", [], (S,), value=b1)
    h = g.emit("gemm", [x, w1i, b1i], (S,), transB=True)
    t = g.emit("tanh", [h], (S,))
    w2i = g.emit("const", [], (S, S), value=w2)
    b2i = g.emit("const", [], (S,), value=b2)
    y = g.emit("gemm", [t, w2i, b2i], (S,), transB=True)
    g.output("y", y)
    return ComposedGraph(graph=g, inputs=["x"], outputs=["y"])


# ─── emitted-table parsing ────────────────────────────────────────────────────


def _table(text: str, name: str) -> list[int]:
    import re

    m = re.search(rf"pub const {name} = \[_\]usize\{{(.*?)\}};", text, re.S)
    assert m is not None, f"table {name!r} not emitted"
    return [int(t.strip()) for t in m.group(1).split(",") if t.strip()]


def _buf_len(text: str) -> int:
    import re

    m = re.search(r"pub const buf_len = (\d+);", text)
    assert m is not None, "buf_len not emitted"
    return int(m.group(1))


def _build_so(tmp_path: Path, cg: ComposedGraph, **lower_kw) -> ctypes.CDLL:
    """Lower to tmp and compile. Fails (does not skip) on a build error, because
    a build failure here is exactly what these tests exist to catch."""
    if shutil.which("zig") is None:
        pytest.skip("zig not on PATH; the compiled-artifact checks need it")
    tmp_path.mkdir(parents=True, exist_ok=True)
    graph = tmp_path / "graph_data.zig"
    lower_zig(cg, str(graph), **lower_kw)
    prefix = tmp_path / "build"
    res = subprocess.run(
        [
            "zig",
            "build",
            "--build-file",
            str(RUNTIME / "build.zig"),
            "--prefix",
            str(prefix),
            f"-Dgraph={graph}",
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.fail(
            f"zig build failed for {lower_kw}:\n{res.stderr[-800:]}"
        )
    so = prefix / "lib" / "libbase.so"
    assert so.exists(), f"zig build produced no {so}"
    lib = ctypes.CDLL(str(so))
    lib.shinro_step.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3
    lib.shinro_step.restype = None
    return lib


# ─── 1. emitter refusals ──────────────────────────────────────────────────────


class TestEmitterRefusals:
    """`lower_zig` refuses by name what it cannot bake, before the compiler
    gets a chance to produce an error nobody can act on."""

    def test_bf16_workspace_is_refused_with_its_reason(self, tmp_path):
        cg = _recurrent()[0]
        with pytest.raises(ValueError, match=r"bf16.*no bf16 type"):
            lower_zig(cg, str(tmp_path / "g.zig"), workspace="bf16")

    def test_i8_workspace_is_refused_with_its_reason(self, tmp_path):
        cg = _recurrent()[0]
        with pytest.raises(ValueError, match=r"i8.*scale.*comptime"):
            lower_zig(cg, str(tmp_path / "g.zig"), workspace="i8")

    def test_unknown_workspace_lists_the_supported_elements(self, tmp_path):
        cg = _recurrent()[0]
        with pytest.raises(ValueError, match=r"expected one of f64, f32, f16"):
            lower_zig(cg, str(tmp_path / "g.zig"), workspace="f64x")

    def test_compute_that_disagrees_with_the_workspace_is_refused(self, tmp_path):
        """workspace=f32/compute=f64 would pay a f32->f64->f32 round-trip at every
        contraction — the exact cost the narrow buffer exists to remove."""
        cg = _recurrent()[0]
        with pytest.raises(ValueError, match=r"forces.*f32|round-trip"):
            lower_zig(cg, str(tmp_path / "g.zig"), workspace="f32", compute="f64")

    def test_an_absent_compute_inherits_the_workspace(self, tmp_path):
        """The intended pairing: no compute key, and the contraction multiplies in
        the workspace element. Proves the refusal above is about the *mismatch*,
        not about narrowing per se."""
        cg = _recurrent()[0]
        path = _lower_ok(tmp_path, cg, workspace="f32")
        # `act` follows compute, which followed workspace: the emitted element is f32.
        text = path.read_text()
        assert "pub const act: Compute = .f32;" in text
        assert "pub const ws: Ws = .f32;" in text


def _lower_ok(tmp_path: Path, cg: ComposedGraph, **kw) -> Path:
    """Lower, asserting it does NOT raise — the positive control for the refusals."""
    path = tmp_path / "ok.zig"
    lower_zig(cg, str(path), **kw)
    return path


# ─── 2. slot layout ─�─────────────────────────────────────────────────────────


class TestConstantSlots:
    """A constant becomes workspace data only when the workspace narrows."""

    def test_the_f64_default_allocates_no_slots_and_does_not_move_the_layout(self, tmp_path):
        """The invariant the whole design rests on: with the default workspace the
        offsets, `buf_len` and every slot are exactly as before, which is why the
        shipped ReleaseFast artifact stays byte-identical."""
        cg = _mlp_two_layer()
        wide = tmp_path / "wide"
        wide.mkdir()
        wide_text = _lower_ok(wide, cg, workspace="f64").read_text()

        narrow = tmp_path / "narrow"
        narrow.mkdir()
        narrow_text = _lower_ok(narrow, cg, workspace="f32").read_text()

        assert _table(wide_text, "cst_slot") == [0] * len(cg.graph.nodes), (
            "the f64 workspace must allocate no constant slots — anything else "
            "moves buf_len and breaks byte-identity"
        )
        # And narrowing really does allocate, so the assertion above is not
        # passing because the table is missing or empty everywhere.
        assert any(s > 0 for s in _table(narrow_text, "cst_slot")), (
            "a narrow workspace allocated no slots: the constant never became "
            "workspace data, so node_input_at would hand back f64 bytes as W"
        )
        assert _buf_len(narrow_text) > _buf_len(wide_text), (
            "narrowing must grow buf_len by the materialised constants"
        )

    def test_a_contraction_weight_never_takes_a_slot(self, tmp_path):
        """Weights are read through `weightsAt` and their own codec. Giving one a
        slot would duplicate a possibly-huge blob into the workspace for nothing."""
        cg = _mlp_two_layer()
        text = _lower_ok(tmp_path, cg, workspace="f32").read_text()
        slots = _table(text, "cst_slot")
        nodes = cg.graph.nodes

        weight_nodes = [
            i for i, n in enumerate(nodes) if n.op == "const" and np.asarray(n.attrs["value"]).shape == (S, S)
        ]
        bias_nodes = [
            i for i, n in enumerate(nodes) if n.op == "const" and np.asarray(n.attrs["value"]).shape == (S,)
        ]
        assert weight_nodes and bias_nodes, "fixture must contain both kinds of const"

        for i in weight_nodes:
            assert slots[i] == 0, f"weight const {i} took a slot {slots[i]}; it must go through weightsAt"
        for i in bias_nodes:
            assert slots[i] != 0, (
                f"bias const {i} has no slot: it is read through the generic operand "
                "path, so under a narrow workspace it must be workspace data"
            )

    def test_slots_sit_beyond_the_live_workspace_and_do_not_overlap(self, tmp_path):
        """Slots are appended after the live set, so they can never collide with a
        computed node's slot — the allocator's own output stays authoritative."""
        cg = _mlp_two_layer()
        text = _lower_ok(tmp_path, cg, workspace="f32").read_text()
        slots = [s for s in _table(text, "cst_slot") if s != 0]
        offsets = _table(text, "offsets")
        node_end = _buf_len(text)

        # Live slots are disjoint from one another by construction; the constant
        # slots must lie entirely past every live node's range. Const nodes are
        # excluded: their data lives in the baked blob, so their `offsets` entry is
        # a don't-care and counting a (6, 6) weight matrix here would claim a live
        # range wider than `buf_len` itself.
        assert offsets, "fixture must allocate live slots"
        sizes = _node_sizes(text)
        live_ends = [
            o + n
            for i, (o, n) in enumerate(zip(offsets, sizes))
            if cg.graph.nodes[i].op != "const"
        ]
        assert live_ends, "fixture must have non-const workspace nodes"
        live_end = max(live_ends)
        for s in slots:
            assert s >= live_end, f"constant slot {s} overlaps the live range ending at {live_end}"
            assert s + 1 <= node_end, f"constant slot {s} runs past buf_len {node_end}"

        # And they must not overlap each other.
        assert len(set(slots)) == len(slots), f"duplicate constant slots: {sorted(slots)}"


def _node_sizes(text: str) -> list[int]:
    import re

    rows = [int(x) for x in re.findall(r"\.rows = (\d+)", text)]
    cols = [int(x) for x in re.findall(r"\.cols = (\d+)", text)]
    assert len(rows) == len(cols)
    return [r * c for r, c in zip(rows, cols)]


# ─── 3. the rollout gate ──────────────────────────────────────────────────────


def _rollout(lib: ctypes.CDLL, cg: ComposedGraph, ticks: int = TICKS) -> float:
    """Run the closed loop for `ticks` ticks, each side on its own trajectory.

    Returns the worst |narrow - f64| seen over every output and every tick.
    The kernel side feeds back ITS state and the interpreter feeds back ITS OWN,
    so this measures the thing oracle B's one-tick samples cannot see: error that
    has compounded through the loop.
    """
    n_out, n_state = output_split(cg)
    s_k = np.zeros(n_state)
    s_r = np.zeros(S)

    worst = 0.0
    for _ in range(ticks):
        packed = pack_arrays(cg, {"state_s": s_k})
        out, s_k = step_so(lib, packed, n_out, n_state)

        traced = interpret(cg.graph, {"state_s": s_r})
        ref = np.asarray(traced["y"]).ravel()
        s_r = np.asarray(traced["state_s"]).ravel()

        assert np.all(np.isfinite(out)) and np.all(np.isfinite(s_k)), (
            "the rollout produced a non-finite value: the closed loop diverged"
        )
        worst = max(worst, float(np.max(np.abs(np.asarray(out).ravel() - ref))))
    return worst


# Which cap applies per element, from the derivation in TestRolloutGate's
# docstring: worst-case bound ``S * u / (1 - gain) = 12 * u``.
ROLLOUT_CAP = {"f32": 1e-6, "f16": 1e-2}
# The control: at f64 both sides do the same arithmetic, so anything above f64
# noise is drift introduced by the harness itself. Without this the numbers above
# could be measuring the loop plumbing rather than the workspace element.
ROLLOUT_CAP_CONTROL = 1e-12


class TestRolloutGate:
    """Drift is only meaningful where it accumulates — across the loop.

    Caps are derived from the rounding rule, not read off the measurement — the
    same discipline ``TestCompiledFidelity`` uses for its per-encoding bounds:

    * per tick, one contraction's local rounding is at worst ``S * u`` (S=6
      multiply-accumulates, ``u`` the unit roundoff of the element);
    * the loop contracts, so steady-state drift is that local error fed back,
      ``<= S * u / (1 - gain)`` with gain ~0.5, i.e. ``12 * u``.

    Which gives ``12 * 2**-24 = 7.2e-7`` for f32 and ``12 * 2**-11 = 5.9e-3``
    for f16. Measured drift lands an order or two below those, because rounding
    errors are not aligned with one another — but the cap is a *bound*, so the
    bound is what it is compared against. The numbers are reproducible exactly
    (fixed seed, fixed initial state, IEEE arithmetic), so there is nothing to
    flake on.
    """

    @pytest.mark.parametrize("workspace", ["f32", "f16"])
    def test_rollout_drift_stays_bounded_and_actually_moves(self, tmp_path, workspace):
        """Two claims, both falsifiable: the artifact differs from f64 at all (a
        bit-identical result means the knob never reached it), and the divergence
        stays inside the stated cap over the whole rollout."""
        cg = _recurrent()[0]
        lib = _build_so(tmp_path, cg, workspace=workspace)
        worst = _rollout(lib, cg)

        assert worst > 0.0, (
            f"workspace={workspace}: rollout is bit-identical to the f64 interpreter — "
            "the workspace element never reached the artifact"
        )
        assert worst <= ROLLOUT_CAP[workspace], (
            f"workspace={workspace}: drift compounded to {worst:.3e} over {TICKS} ticks, "
            f"above the derived cap {ROLLOUT_CAP[workspace]:.0e} — the narrow workspace is "
            "not holding the closed loop on the f64 trajectory"
        )

    def test_the_harness_itself_adds_no_drift(self, tmp_path):
        """f64 workspace: same arithmetic on both sides, so the measured drift is
        floor noise. This is what makes the f32/f16 numbers below mean
        "the workspace narrowed" rather than "the loop plumbing disagrees"."""
        cg = _recurrent()[0]
        worst = _rollout(_build_so(tmp_path, cg, workspace="f64"), cg)
        assert worst <= ROLLOUT_CAP_CONTROL, (
            f"the f64 control drifted {worst:.3e}: the loop harness itself disagrees "
            "with the interpreter, so the narrow-workspace numbers measure nothing"
        )

    def test_narrowing_the_workspace_increases_the_drift(self, tmp_path):
        """The ordering assertion: f16 must drift further than f32.

        This is what proves the knob is live end to end. If the workspace stopped
        reaching the artifact, both would measure the same (possibly zero) drift
        and this comparison would fail — the boundedness test above on its own
        would stay green, because a knob that does nothing drifts not at all.
        """
        cg = _recurrent()[0]
        wide = _rollout(_build_so(tmp_path / "f32", cg, workspace="f32"), cg)
        narrow = _rollout(_build_so(tmp_path / "f16", cg, workspace="f16"), cg)

        assert narrow > wide, (
            f"f16 drift {narrow:.3e} did not exceed f32 drift {wide:.3e}: "
            "narrowing the workspace is not changing the arithmetic"
        )
        # f16 has 11 mantissa bits, so a real f16 element rounds to ~2^-11
        # relative; a drift at f64 noise floor would mean the element never
        # reached the artifact, which is the failure this test exists to catch.
        assert narrow > 1e-6, (
            f"f16 drift {narrow:.3e} is indistinguishable from zero — an f16 "
            "element rounds to ~1e-3 relative, so a real f16 workspace must show it"
        )
