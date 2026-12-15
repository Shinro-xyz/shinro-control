# shinro-control — AGENTS.md

This is a pip-installable Python package. Source lives under `src/shinro/`.
Import code as `shinro.*` (never by top-level module path).

## Codebase Index

**No longer maintained.** The repo was previously indexed in a SQLite
`.codebase/` database, but the project has outgrown it — the index is stale
(module paths changed when the package moved under `src/shinro/`) and is not
kept current. **Do not query or re-index it.** Read the source directly with
your normal tools.

The package is small (~40 source files) and well-structured: the five abstract
base classes live in `src/shinro/components.py`, and each subpackage
(`controllers/`, `plants/`, `estimators/`, `trajectories/`, `utils/`,
`factories/`) has a public API exported from its `__init__.py`. Read those
instead of an index.

For lab notes, read `lab-notes/daily/` directly (see below).

## Overview

A modular control suite built on five ABCs — **Controller**, **Plant**,
**StateEstimator**, **TrajectoryGenerator**, **PhysicsEngine** — composed via a
registry/factory pattern from TOML configs (example configs live in the
repo's `samples/`; shinro ships none), with
numpy/torch support through the `ArrayBackend` abstraction. The full component
catalog (registered names, config files) lives in
[`docs/components.md`](./docs/components.md); architecture narrative in
[`docs/how-it-works.md`](./docs/how-it-works.md).

Key design: the arm's `step()` takes a Cartesian velocity twist
`[dx, dy, dz, droll, dpitch, dyaw]`, integrates it into a target pose, runs IK
internally, and sends joint angles to servos. The controller **never touches
joint space**.

## Commands

- `make test` — full suite, **skips** `test_very_large_horizon_mpc_times_out`.
  Per-file targets (`make test-controllers`, etc.) do **not** skip it.
- Single test: `python3 -m pytest tests/test_x.py -v -k "name"`.
- **Marker gotcha:** pytest's default `addopts` excludes the `integration` and
  `mcp` markers, so those tests silently don't run under plain pytest. Use the
  Make targets (`make test-integration`, `make test-mcp-functional`), which
  pass `--override-ini="addopts="`.
- `make lint` = `ruff check .` + pyrefly **only on** `utils/`, `components.py`,
  `controllers/`, `estimators/`, `trajectories/`, `plants/`. `codegen/`,
  `mcp/`, `simulation/` are not typechecked — code added there won't be caught
  by lint.
- Optional extras (`[mujoco]`, `[torch]`, `[lerobot]`, `[onnx-rl]`) are not
  installed by default; tests `importorskip` and silently pass over. If a
  backend test "didn't run", that's why. Requires Python ≥3.12; CI matrix is
  3.12–3.14.
- Demos: `python -m demos.demo_*`.
- **Docs** (API reference is generated, not hand-written):
  - `make docs` — install the docs toolchain (`requirements-docs.txt`).
  - `make docs-serve` — regenerate reference + serve at <http://127.0.0.1:8000>.
  - `make docs-build` — regenerate reference + build static `site/`.
  - `scripts/gen_api.py` walks each subpackage's `__all__` and emits one page
    per subpackage plus the nav — **adding an export is all it takes** for it to
    appear in the docs. Subpackages without `__all__` (`components.py`,
    `utils/`) fall back to an AST scan of their source files.
  - Generated output (`docs/reference/`, `docs/SUMMARY.md`, `site/`) is
    gitignored. Prose pages are hand-written and ordered in
    `docs/_nav_prose.md`.
  - `scripts/sphinx_compat.py` is a griffe extension that makes the Sphinx-flavored
    docstring markup (`:class:`, `:math:`, `.. math::`) render instead of leaking
    as literal text. Removing it silently breaks all math **without failing the
    build** — the key must stay under `options:` in `mkdocs.yml`.
  - `.github/workflows/docs.yml` deploys to GitHub Pages on push to `main`.
    It does **not** use `--strict`: griffe flags the many unannotated public
    parameters as warnings, so `--strict` is red out of the box.
- `make compile SCENARIO=<scenario.toml>` — e2e scenario → verified `.so`:
  `scripts/gen_scenario.py` (zig-free: trace+compose+lower to an isolated
  path) then `scripts/build_scenario.py` (zig build + oracle + stamp + verify).
  The scenario TOML's `[compile]` section (`n_x`, `n_u`, `optimize`, `target`,
  `solver_dir`, plus `weight_encoding` / `compute`) is the build spec; never
  clobbers `src/shinro/runtime/graph_data.zig`. A narrowing `weight_encoding` or
  `compute` also requires `oracle_tol`, because oracle B compares the artifact
  against the **unquantized** interpreter — see `docs/runtime-quant-codec.md`.
- `make measure-kernels` — the kernel **size metric** (`shinro/codegen/measure.py`
  plus a thin `scripts/` shim): the C-ABI host buffers, the VM's internal stack
  buffer (`buf: [buf_len]f64`), and — with `BUILD=1` — the compiled artifact
  bytes and compile cost. `DIMS=3x3x6x3,...` sweeps `D_x x D_u x N x K` rollout
  shapes (multi-input systems included); static-only by default, so no compiler.

## Zig lowering (codegen → `.so`)

- Requires `zig` on PATH. Artifacts land in `build/` (gitignored).
  `make test-zig` chains: gen → build → `zig build test` → pytest
  `tests/test_zig_lowering.py`.
- **Shared generated paths, last build wins:** `src/shinro/runtime/graph_data.zig` is
  overwritten by `scripts/gen_base.py`, `scripts/gen_mpc.py`, *and* the pytest
  fixtures in `tests/test_zig_lowering.py`; `src/shinro/runtime/codegen/emosqp/` likewise
  holds one MPC bake. After running the test suite, re-run `make zig-gen` to
  restore the shipped KF+LQR graph.
- Build an alternate graph/solver pair without clobbering the shared paths via
  `zig build -Dgraph=<path> -Dsolver_dir=<dir>`. A `.solve_qp` node whose
  output size doesn't match the bake's `n_vars` is rejected at compile time.
- `src/shinro/runtime/graph_data.zig` and the solver bake are **generated** — never
  hand-edit. `src/shinro/runtime/lower.zig` (the comptime VM) is handwritten and never
  regenerated. See `src/shinro/runtime/README.md` for the build-manifest audit trail.

## Key Files

| File | Purpose |
| ------ | --------- |
| `src/shinro/components.py` | The five ABCs |
| `src/shinro/codegen/` | Trace → compose → interpret → lower pipeline; `lower_zig.py` serializes a graph to `src/shinro/runtime/graph_data.zig` |
| `src/shinro/factories/registry.py` | Component registry + config-driven factory |
| `src/shinro/utils/array_backend.py` | NumpyBackend / TorchBackend abstraction |
| `src/shinro/mcp/server.py` | Component MCP server entry point (`shinro-mcp`, 34 tools, wired in `.mcp.json`); tool bodies in `_common.py` / `_controllers.py` / `_estimators.py` / `_trajectories.py` / `_plants.py` / `_simulation.py` / `_lifecycle.py` / `_analysis.py` |
| `src/shinro/mcp/codegen_server.py` | Codegen MCP server entry point (`shinro-mcp-codegen`, 16 tools, connect explicitly); tool bodies in `_codegen.py` / `_verification.py` |
| `src/shinro/mcp/notebook_server.py` | Notebook MCP server entry point (`shinro-mcp-notebook`, 4 tools): append-only JSONL run records in `_notebook.py` |
| `src/shinro/simulation/robotsim.py` | Config-driven robot simulation factory |
| `tests/integration/` | Full-loop physics-backed tests (MuJoCo, opt-in) |
| `src/shinro/runtime/` | Zig comptime VM + linalg kernels + generated graph |
| `src/shinro/mcp/_codegen.py`, `_verification.py` | MCP tools for the compile pipeline (on `shinro-mcp-codegen`): trace/compose/lower a graph, then gate A + `zig build` + oracle + stamp/verify |

## Lab Notebooks

Experiment logs live in `lab-notes/daily/` in the repo. Read the files directly.

Each session's lab note MUST contain a semantic summary of the changes made —
what was built, why, key design decisions, and test results. This is not a git
log; it's a narrative record of intent and outcomes. Write it when the task is
done. Nothing appends to these files automatically.

## Workflow

0. **Check tickets** — Review open GitHub issues (`gh issue list`) before starting; pick up or close anything relevant
1. **Understand** — Read the source directly (`src/shinro/**`) and `lab-notes/daily/` for relevant context
2. **Plan** — Describe the change and which files to modify
3. **Implement** — Use OpenCode or direct editing
4. **Verify** — Run tests or check the output
5. **Document** — Write a semantic summary in `lab-notes/daily/<date>.md` covering what changed, why, and key results

> **Releases:** `make release-patch/minor/major` auto-regenerates `CHANGELOG.md`
> via `git cliff` (Conventional Commits, see `cliff.toml`) and stages it. Use
> Conventional Commit prefixes (`feat:`, `fix:`, `chore:`, ...) so the
> changelog stays clean — non-conforming commits land under "Other". Version is
> the git tag via setuptools-scm.

## Porting Numpy Scripts to the Framework

See the `port-numpy-component` skill (`.opencode/skills/port-numpy-component/SKILL.md`) — it loads on-demand via the `skill` tool when porting a raw numpy implementation into the framework.

## Running and Debugging Tests

See the `shinro-testing` skill (`.opencode/skills/shinro-testing/SKILL.md`) — it loads on-demand via the `skill` tool when running the suite, debugging a test failure, or verifying a change. It encodes the marker/zig/optional-extra silent-skip gotchas and which Make target to use per change surface.

## Engine contracts and hard-won traps

Migrated out of the agent memory store on 2026-11-20. Full detail, verbatim, in
`notes/shinro-control-memory-2026-11-20.md` (platform vault) — search it before changing
codegen, the lowering, an estimator, or the measurement path.

**Behavioural directives (do not violate):**

1. **No silent fallback to defaults.** An unresolvable user config raises or
   resolves relative to the scenario file. Never substitute a packaged default,
   never invent an implicit `sim.config`. Fail loudly.
2. **The compiled `.so` is raw arithmetic on ports.** No RNG, no plant, no
   control flow, no fault policy, no I/O. The host owns sampling (epsilon port),
   plant dynamics (`f_x`/`g_x`), fault decisions and state feedback. Test for any
   new feature: if it cannot be expressed as arithmetic on ports, it belongs on
   the host.
3. **Element-loop doctrine.** Keep the outer `inline for (g.nodes)` comptime
   dispatch, de-inline inner element loops to runtime `for`. De-inlining bought
   5–11× smaller `.so`, 35–106× faster compile, 1.4–2.1× tick.
4. **ONNX scope.** Single-input MLP / LSTM / GRU / RNN action policies, plus
   CNN backbones (conv/pool, and `BatchNormalization` as a per-channel affine).
   Decoder/transformer graphs are rejected structurally: no causal mask, no
   kv-cache, no autoregressive sampling. **Encoder** (bidirectional) attention is
   supported, and a real `torch.nn.MultiheadAttention` policy exported with
   `dynamo=True, opset_version=23` imports end to end: its fused `Attention`
   node maps one-for-one onto the `attn` op, and the two idioms around it are
   rewritten rather than approximated —
   - the **packed-QKV split** (`in_proj_weight` is one matrix, so the exporter
     does `Reshape → Unsqueeze → Transpose[split,…] → Squeeze → Gather(axis=0)`)
     becomes one matmul per part against a **column slice** of that weight, since
     the split is three column blocks of one product;
   - the **head-major operand chain** (`Reshape → Transpose[1,0,2] → Reshape`,
     because opset 23 takes Q/K/V as `(batch, heads, seq, head_size)`) is a
     restatement of the layout the fused op already works in, so it is aliased
     away. `q_num_heads` is only required for the 3-D operand form; a 4-D operand
     names the head count on axis 1.

   The **port contract** has two modes. `policy` (default) keeps the seam
   described above: one observation in, one action out, ports `state` /
   `u` (+ `epsilon`). `ports.mode = "graph"` drops that seam and makes the ONNX
   graph itself the interface — every graph input becomes an input port, every
   declared output an output port (or the `ports.outputs` subset), both named
   after the ONNX tensor and flat, with no encoder, action space or noise port.
   That is the seam for a module that is not a policy, and graph mode *refuses*
   observation/action config instead of ignoring it.

   Refused by name: `is_causal=1`, an `attn_mask` operand,
   `past_key`/`past_value`, the sliding windows, `softcap`, GQA/MQA. What this
   does *not* buy: an export **decomposed** into MatMul/Softmax/Transpose
   (dynamo at opset ≤18, the legacy exporter) still dies at the head transpose,
   because without a fused node there is nothing to recognise the cluster
   against — the head axis is real data movement for a 2-D VM. Export the block
   as the fused op instead.
5. **Plug-in contract is the product.** Five ABCs + `register_*` + TOML, wired by
   the factory; experts never touch internals. `Plant.step(u)` is the expert's
   boundary (actuator-space or task-space, their choice).

**Trace-safety in `compute()`:** no raw numpy on traced values (use `self.bk`),
`Tracer` has no `__getitem__` (`bk.slice_` and `.T`), no rank-differing
broadcast, sums are `matmul` with a ones-vector, hold per-call inputs in a
non-array container, and pass the backend at call time instead of mutating
attributes.

**Oracle tolerances:** gate A (interpret vs live) is exactly `0.0`. Oracle B
(`.so` vs interpret) with finite-difference Jacobians needs
`[compile].oracle_tol ≈ 1e-9` — `1/(2*eps)` amplifies ulp differences and the
non-QP `1e-12` default is not achievable without an analytic Jacobian.
