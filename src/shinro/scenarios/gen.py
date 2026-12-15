"""Generate the graph pair for a scenario TOML (zig-free stage of the e2e pipeline).

Reads a scenario TOML's ``[controller]`` / ``[estimator]`` config paths,
``[scenario].input_limits``, and the ``[compile]`` section (``n_x`` / ``n_u`` /
``recipe`` / ``out``), dispatches to a registered :mod:`shinro.scenarios.recipes`
recipe to compose the step graph, and lowers it to an **isolated** path
(``--out``) — the shipped ``src/shinro/runtime/graph_data.zig`` is never
touched, so compiling a custom scenario never clobbers the shipped graph.

An optional plant-only ``[plant]`` section (``type`` + ``config``) derives
``n_x``/``n_u`` and the ``A_dynamics``/``B_dynamics`` model from the plant (the
same derivation the simulation path uses), so a scenario can be written as
specs + weights with no hand-computed model. The plant is authoritative:
``[compile]`` dims may be omitted, and a declared value that disagrees with the
plant is a loud error.

The ``[compile]`` section is the build spec: it is validated strictly (unknown
keys and invalid ``optimize`` values are loud errors) and its sha256 is
recorded in the graph manifest's provenance, so the deployment record commits
to the exact build flags that produced the artifact. ``recipe`` selects the
compose wiring (``closed_loop_tracking`` by default; ``policy_only`` when
``[estimator]`` is absent).

Run::

    python3 -m shinro.scenarios.gen tests/integration/scenarios/base_tracking.toml --out build/base

Exit codes: 0 ok · 1 untraceable · 2 usage/config error.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
from pathlib import Path

import numpy as np

from shinro.codegen import lower_zig
from shinro.codegen.lower_zig import COMPUTE_DOMAINS, WEIGHT_ENCODINGS, WORKSPACE_ELEMS
from shinro.scenarios.bake import SOLVERS
from shinro.scenarios.recipes import available_graphs, build_recipe, tool_versions, type_from_component_config
from shinro.utils.config_resolver import resolve_config_path

EXIT_OK = 0
EXIT_UNTRACEABLE = 1
EXIT_USAGE = 2

_COMPILE_KEYS = {
    "n_x", "n_u", "optimize", "target", "solver_dir", "oracle_tol", "artifact_name",
    "recipe", "out", "solver", "weight_encoding", "compute", "workspace",
}
_ALLOWED_OPTIMIZE = {"debug", "release"}
_DEFAULT_RECIPE = "closed_loop_tracking"
_POLICY_RECIPE = "policy_only"


def _sha256(path: str) -> str:
    """Return the sha256 of a file's raw bytes (hermetic: no preprocessing)."""
    with open(resolve_config_path(path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _sha256_raw(path: str) -> str:
    """Return the sha256 of a file by literal path (no config-dir resolution).

    Used for the ``.onnx`` weights, which live wherever the controller config
    points and are not one of the resolved config locations.
    """
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _validate_compile(compile_cfg: dict | None, scenario_path: str) -> dict:
    """Parse and strictly validate the ``[compile]`` section.

    Returns a dict with ``n_x`` / ``n_u`` (optional — derived from ``[plant]``
    when absent), ``recipe`` (optional — inferred from the sections when
    absent), and ``target`` / ``solver_dir`` / ``out`` / ``solver`` (optional,
    with defaults). ``optimize`` and ``artifact_name`` are **required** — the
    section is the build spec, and a missing key is a loud error rather than a
    substituted default. Unknown keys and invalid ``optimize`` values are loud
    errors too, so a typo must not silently change the build.

    Raises:
        ValueError: On a missing section, unknown keys, or a missing/invalid
            ``optimize`` or ``artifact_name``.
    """
    if compile_cfg is None:
        raise ValueError(f"{scenario_path}: missing [compile] section")
    unknown = set(compile_cfg) - _COMPILE_KEYS
    if unknown:
        raise ValueError(f"{scenario_path}: [compile] has unknown key(s): {sorted(unknown)}")
    if "optimize" not in compile_cfg:
        raise ValueError(
            f"{scenario_path}: [compile] requires 'optimize' ('debug' or 'release') — "
            f"the build spec never substitutes a default"
        )
    optimize = compile_cfg["optimize"]
    if optimize not in _ALLOWED_OPTIMIZE:
        raise ValueError(
            f"{scenario_path}: [compile].optimize must be 'debug' or 'release' "
            f"(got '{optimize}'). ReleaseSafe hangs in osqp_solve (Zig integration "
            f"bug) and ReleaseSmall is unvalidated — only ReleaseFast is shippable."
        )
    # The artifact stem becomes lib/<name>.so + lib/<name>.{manifest,deployment}.json;
    # a stray separator or space would silently write outside the prefix.
    if "artifact_name" not in compile_cfg:
        raise ValueError(
            f"{scenario_path}: [compile] requires 'artifact_name' (the kernel installs as "
            f"lib/<name>.so) — the build spec never substitutes a default"
        )
    artifact_name = compile_cfg["artifact_name"]
    if not isinstance(artifact_name, str) or not artifact_name or any(c in artifact_name for c in "/\\ \t"):
        raise ValueError(
            f"{scenario_path}: [compile].artifact_name must be a simple file-name stem "
            f"like 'libbase' or 'lib_neural_network' (got {artifact_name!r})"
        )
    recipe = compile_cfg.get("recipe")
    if recipe is not None and not isinstance(recipe, str):
        raise ValueError(f"{scenario_path}: [compile].recipe must be a string (got {recipe!r})")
    out = compile_cfg.get("out")
    if out is not None and (not isinstance(out, str) or not out):
        raise ValueError(f"{scenario_path}: [compile].out must be a non-empty path string (got {out!r})")
    solver = compile_cfg.get("solver")
    if solver is not None:
        if not isinstance(solver, str):
            raise ValueError(f"{scenario_path}: [compile].solver must be a string (got {solver!r})")
        if solver not in SOLVERS:
            raise ValueError(f"{scenario_path}: unknown [compile].solver '{solver}' (registered: {sorted(SOLVERS)})")
        if compile_cfg.get("solver_dir") is not None:
            raise ValueError(f"{scenario_path}: [compile].solver and [compile].solver_dir are mutually exclusive")
    # The weight encoding and compute domain belong to the emitter, so they are
    # validated against its lists rather than against a copy kept here — an
    # encoding the scenario names but the emitter cannot bake would otherwise
    # travel as far as the bake before failing.
    weight_encoding = compile_cfg.get("weight_encoding")
    if weight_encoding is not None and weight_encoding not in WEIGHT_ENCODINGS:
        raise ValueError(
            f"{scenario_path}: unknown [compile].weight_encoding {weight_encoding!r} "
            f"(expected one of {', '.join(WEIGHT_ENCODINGS)})"
        )
    compute = compile_cfg.get("compute")
    if compute is not None and compute not in COMPUTE_DOMAINS:
        raise ValueError(
            f"{scenario_path}: unknown [compile].compute {compute!r} "
            f"(expected one of {', '.join(COMPUTE_DOMAINS)})"
        )
    # The workspace element is the activation type of every non-island op, so it is
    # the knob that says what arithmetic the artifact actually runs. Validated
    # against the emitter's list for the same reason as the other two: a value the
    # emitter cannot bake should fail here, not at the bake.
    workspace = compile_cfg.get("workspace")
    if workspace is not None and workspace not in WORKSPACE_ELEMS:
        raise ValueError(
            f"{scenario_path}: unknown [compile].workspace {workspace!r} "
            f"(expected one of {', '.join(WORKSPACE_ELEMS)}; 'bf16' is refused because "
            f"Zig has no bf16 type and 'i8' because a per-tick activation scale "
            f"cannot ride in a comptime type)"
        )
    # A narrow workspace forces the contraction to multiply in the same element:
    # a contraction that rounds into another type and back pays exactly the
    # round-trip the narrow buffer exists to remove. Refused as a pair, here,
    # rather than overridden silently.
    if workspace not in (None, "f64") and compute not in (None, workspace):
        raise ValueError(
            f"{scenario_path}: [compile].workspace = {workspace!r} forces "
            f"compute = {workspace!r} (or no compute key, which inherits it) — "
            f"got compute = {compute!r}. A contraction that rounds into {compute} "
            f"and back to {workspace} pays the round-trip the narrow workspace "
            f"exists to remove."
        )
    # A narrowing knob makes the artifact disagree with the f64 interpreter on
    # purpose, and oracle B compares the two — so the drift has to be stated
    # rather than inherited from a tier default. This is the same rule as
    # 'optimize' above: the build spec never substitutes a value that changes
    # what the artifact means.
    narrows = [
        k
        for k in ("weight_encoding", "compute", "workspace")
        if compile_cfg.get(k) not in (None, "f64")
    ]
    if narrows and "oracle_tol" not in compile_cfg:
        raise ValueError(
            f"{scenario_path}: [compile].{narrows[0]} narrows the arithmetic, so "
            f"'oracle_tol' is required — oracle B compares the artifact against the "
            f"unquantized interpreter and the drift is yours to accept. Measured on "
            f"real policies: f16 ~2e-4, bf16 ~2e-3, f32-compute ~2e-7, q8/q8a ~2e-2, "
            f"q8x8 ~1e-1. A narrow 'workspace' rounds every elementwise op as well, so "
            f"its drift compounds across the graph and can exceed all of the above. "
            f"Set [compile].oracle_tol to the drift you accept."
        )
    return {
        "n_x": int(compile_cfg["n_x"]) if "n_x" in compile_cfg else None,
        "n_u": int(compile_cfg["n_u"]) if "n_u" in compile_cfg else None,
        "optimize": optimize,
        "target": compile_cfg.get("target", "native"),
        "solver_dir": compile_cfg.get("solver_dir"),
        "artifact_name": artifact_name,
        # Optional oracle-B override for QP graphs whose realistic solution
        # settles more coarsely than the tier default at this problem size
        # (two independent OSQP runs — C-baked vs Python — agree to solver
        # settling, which grows with n_vars and constraint activity).
        "oracle_tol": float(compile_cfg["oracle_tol"]) if "oracle_tol" in compile_cfg else None,
        "recipe": recipe,
        # Optional explicit output dir (per-target). When absent the CLI
        # defaults to build/<scenario-stem>/<optimize>-<target>.
        "out": out,
        # Optional solver name: bake the QP solver on demand (into <out>/emosqp)
        # rather than consuming a pre-baked solver_dir.
        "solver": solver,
        # How the weights are stored, and what type the contractions multiply in.
        # Absent means the emitter's own defaults (.f32 storage, .f64 compute),
        # which is byte-identical to the kernel that shipped before either knob.
        "weight_encoding": weight_encoding,
        "compute": compute,
        # The element type of the VM's working buffer. Absent means f64, the
        # shipped kernel; a narrow value forces compute to match it (above).
        "workspace": workspace,
    }


def load_scenario(scenario_path: str) -> dict:
    """Parse a scenario TOML into the fields the compile pipeline needs.

    Returns a dict with ``scenario_path`` / ``estimator_config`` /
    ``controller_config`` (config TOML paths), ``input_limits`` (``(lo, hi)``
    ndarray pair or ``None``), the validated ``compile`` section (with
    ``recipe`` resolved), and ``plant`` (the ``[plant]`` section or ``None``).

    The ``recipe`` defaults to ``closed_loop_tracking``, or ``policy_only``
    when ``[estimator]`` is absent; an explicit ``[compile].recipe`` wins but
    must be registered.

    Raises:
        ValueError: On a missing ``[controller]`` section, an invalid
            ``[compile]`` section, an unknown recipe, or a missing
            ``[estimator]`` on anything other than a policy-only scenario.
    """
    with open(resolve_config_path(scenario_path), "rb") as f:
        cfg = tomllib.load(f)
    if "controller" not in cfg:
        raise ValueError(f"{scenario_path}: scenario requires a [controller] section")
    controller = cfg["controller"]
    estimator = cfg.get("estimator")
    limits = None
    il = cfg.get("scenario", {}).get("input_limits")
    if il:
        limits = (np.array(il["min"], dtype=np.float64), np.array(il["max"], dtype=np.float64))

    compile_spec = _validate_compile(cfg.get("compile"), scenario_path)
    recipe = compile_spec["recipe"]
    if recipe is None:
        recipe = _POLICY_RECIPE if estimator is None else _DEFAULT_RECIPE
    if recipe not in available_graphs():
        raise ValueError(f"{scenario_path}: unknown [compile].recipe '{recipe}' (registered: {available_graphs()})")
    if estimator is None:
        # Only a policy (onnx_rl) controller can stand alone — a classical
        # controller with no [estimator] is a scenario error, not a policy.
        ctype = controller.get("type") or type_from_component_config(controller["config"])
        if recipe != _POLICY_RECIPE or ctype != "onnx_rl":
            raise ValueError(
                f"{scenario_path}: missing [estimator] section — only a policy-only 'onnx_rl' "
                f"scenario may omit it (recipe {recipe!r}, controller type {ctype!r})"
            )
    compile_spec["recipe"] = recipe

    return {
        "scenario_path": scenario_path,
        "estimator_config": estimator["config"] if estimator else None,
        "controller_config": controller["config"],
        "estimator_type": estimator.get("type") if estimator else None,
        "controller_type": controller.get("type"),
        "input_limits": limits,
        "compile": compile_spec,
        "plant": cfg.get("plant"),
    }


def _provenance(scenario_path: str, spec: dict, model_path: str | None = None) -> dict:
    """Build the provenance dict for ``lower_zig``.

    Records the sha256 of the scenario TOML itself (pinning the whole build
    spec, including ``[compile]``) plus the estimator/controller configs — the
    plant config when derivation was used, and the ``.onnx`` weights for a
    policy-only scenario — so the deployment record's config slot commits to
    every file the artifact was built from.
    """
    configs = {
        scenario_path: _sha256(scenario_path),
        spec["controller_config"]: _sha256(spec["controller_config"]),
    }
    if spec["estimator_config"]:
        configs[spec["estimator_config"]] = _sha256(spec["estimator_config"])
    plant = spec.get("plant")
    if plant and "config" in plant:
        configs[plant["config"]] = _sha256(plant["config"])
    if model_path:
        configs[model_path] = _sha256_raw(model_path)
    return {"configs": configs, **tool_versions()}


def gen_scenario(scenario_path: str, out_dir: str) -> tuple:
    """Trace + compose + lower a scenario into an isolated graph pair.

    Dispatches to the scenario's resolved ``[compile].recipe`` (a registered
    :mod:`shinro.scenarios.recipes` graph recipe), so the compose wiring is chosen
    explicitly rather than by which sections the scenario happens to declare.

    Args:
        scenario_path: Scenario TOML path.
        out_dir: Output directory for ``graph_data.zig`` + its manifest.

    Returns:
        A tuple ``(composed_graph, graph_path)``.

    Raises:
        ValueError: On a config/usage error.
        NotImplementedError: If a component uses an untraceable op.
    """
    spec = load_scenario(scenario_path)
    cg = build_recipe(spec["compile"]["recipe"], spec)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    graph_path = out / "graph_data.zig"
    compile_spec = spec["compile"]
    encoding_kwargs = {
        k: compile_spec[k]
        for k in ("weight_encoding", "compute", "workspace")
        if compile_spec.get(k) is not None
    }
    lower_zig(
        cg,
        str(graph_path),
        provenance=_provenance(scenario_path, spec, model_path=spec.get("policy_model_path")),
        **encoding_kwargs,
    )
    return cg, graph_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", help="scenario TOML path")
    parser.add_argument("--out", default="build/scenario", help="output dir (default: build/scenario)")
    args = parser.parse_args()

    try:
        cg, graph_path = gen_scenario(args.scenario, args.out)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return EXIT_USAGE
    except NotImplementedError as e:
        print(f"TRACE FAILED: {e}", file=sys.stderr)
        return EXIT_UNTRACEABLE
    except Exception as e:
        print(f"GEN FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_UNTRACEABLE

    print(f"wrote {graph_path} ({len(cg.graph.nodes)} nodes)")
    print(f"inputs: {cg.inputs}")
    print(f"outputs: {cg.outputs}")
    print(f"state outputs: {cg.state_outputs}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
