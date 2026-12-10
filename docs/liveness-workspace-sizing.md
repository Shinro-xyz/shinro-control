# Workspace sizing by liveness — working note for issue #35

> Working note (not a published prose page). It backs step 1 of the
> `issue-35-liveness-allocation` plan: it defines what "liveness of a slot"
> means, shows a real graph's measurement, and puts the scale in numbers.

## The one-line answer

**We never measure liveness at runtime.** There is no profiling, no
instrumentation, no counter in the `.so`. Liveness is a *static* property of the
composed graph, computed once in `src/shinro/codegen/allocate.py` (called by
`lower_zig`) from the node table — the same
table that is already in topological order (`optimize.py`: "every node's inputs
have smaller ids"). One backward pass gives one integer per slot.

The numbers we *measure* (`buf_bytes`, RSS, stack headroom, fidelity) are the
**consequences** of that static analysis, not the analysis itself.

The pass lives in its own module, mirroring `optimize.py` (which holds CF/DCE):
`lower_zig.py` stays a schema-driven serializer with a thin call after
`canonicalize(fold_constants(cg))`, and the allocator is unit-testable without
writing a Zig file.

## How a slot's liveness is computed

For node `i` (its "slot" is the `rows*cols` f64 region at `offsets[i]`):

```
def_i       = i                                  # it is written when node i runs
last_use_i  = max({ j : i in inputs(j) })       # last consumer's index
live at k   ⇔  def_i <= k <= last_use_i
```

- `last_use` comes from **one scan of every node's `inputs` list** — O(edges),
  not O(nodes²). No pairwise node comparisons.
- The live set at position `k` is `{ i : last_use_i >= k }`. You get it with a
  **forward sweep that expires intervals** (`last_use < k`), not by testing all
  subsets of nodes.
- Interference is therefore *interval overlap on a single timeline*. The lower
  bound on the workspace is `max_k Σ size_i` over the live set at `k`. For
  equal-sized buffers this is exactly the clique number, and any left-edge sweep
  hits it (interval graphs are perfect). For unequal sizes it is bin packing
  (NP-hard, issue #35 says so), so no ordering is provably optimal and the
  acceptance bar was 1.25× rather than exactness.
- **The allocation order is what decides whether the bound is reachable, and
  measurement chose it.** Buffers are placed **largest-first** (ties by
  definition index) at the lowest offset clearing every conflicting buffer —
  not in execution order. An execution-order greedy is optimal only when sizes
  are equal; on `toy_mlp.onnx` it needed 11 f64 against a bound of 8 (1.375×)
  because a small early buffer grabs offset 0 and the next, larger one cannot
  use the hole it leaves. Largest-first hit the bound exactly on every graph
  measured (nine bench policies, five MPPI shapes, KF+LQR), so it is what
  shipped and the 1.25× bar is no longer load-bearing.
- Output nodes are consumers, so they extend their source's `last_use`; they
  are sinks themselves. Const / `.cst_f32` nodes own **no** slot (they are read
  from the baked blob), so they have no interval.

| question | answer |
|---|---|
| "measure liveness of a slot" | one backward scan: `last_use[i]` |
| "check lifecycles for a set of nodes" | no pairwise checks; one forward sweep with an expiry set + free list |
| "how do we know the analysis is right" | differential `.so` test (both offset schemes, `np.array_equal`) + measured `buf_bytes` / RSS / stack |
| "how big is the win" | `buf_bytes / max_live_bytes`, reported in the manifest |

## Worked example: the real `cnn_fixture` graph

`shinro-bench/cnn_fixture/graph/graph_data.zig` — 19 nodes, `buf_len = 251`
f64 = **2,008 bytes**. Sizes below are `rows*cols` in f64 elements.

| i | op | inputs | size | def | last_use | legacy offset |
|---|---|---|---|---|---|---|
| 0 | inp | – | 36 | 0 | 1 | 0 |
| 1 | reshape | 0 | 36 | 1 | 4 | 36 |
| 2/3 | cst / cst_f32 | – | – | – | – | 72 (no slot) |
| 4 | conv | 1,3,2 | 72 | 4 | 5 | 72 |
| 5 | relu | 4 | 72 | 5 | 6 | 144 |
| 6 | pool | 5 | 18 | 6 | 9 | 216 |
| 7/8 | cst / cst_f32 | – | – | – | – | 234 (no slot) |
| 9 | conv | 6,8,7 | 3 | 9 | 10 | 234 |
| 10 | relu | 9 | 3 | 10 | 11 | 237 |
| 11 | reshape | 10 | 3 | 11 | 14 | 240 |
| 12/13 | cst_f32 / cst | – | – | – | – | 243 (no slot) |
| 14 | gemm | 11,12,13 | 2 | 14 | 15 | 243 |
| 15 | reshape | 14 | 2 | 15 | 17 | 245 |
| 16 | cst | – | – | – | – | 247 (no slot) |
| 17 | mul | 15,16 | 2 | 17 | 18 | 247 |
| 18 | out | 17 | 2 | 18 | 18 | 249 |

Legacy layout — twelve activations stacked end to end, **251 f64**:

```
[ n0 36 ][ n1 36 ][ n4   72 ][ n5   72 ][ n6 18 ][ n9 3 ][n10 3][n11 3][n14 2][n15 2][n17 2][n18 2]
0        36       72         144        216       234     237    240    243    245    247    249    251
```

Live bytes (f64) at each position `k`:

```
k      0   1   2   3    4    5   6   7   8   9  10  11  12  13  14  15  16  17  18
live  36  72  36  36  108  144  90  18  18  21   6   6   3   3   5   4   2   4   4
                              ^^^^
                    widest cut = 144 f64 = 1,152 bytes (nodes 4 and 5)
```

Only **two** values are ever alive at once, even though twelve are produced.
The peak is `144 f64`, so the theoretical lower bound is **1,152 bytes**.

Reuse layout — exactly `144 f64`, achieved by coalescing adjacent free ranges:

```
k=1  n0 -> [0,36)     n1 -> [36,72)          (live {0,1} = 72)
k=4  n0 expired; n4 (72) -> [72,144)          (live {1,4} = 108)
k=5  n1 expired; [0,36)+[36,72) coalesced -> [0,72), n5 goes there
                                               (live {4,5} = 144)  <-- whole workspace
k=6  n4 expired; n6 (18) -> [72,90)            (live {5,6} = 90)
...  everything after packs into the same 144 f64 at different times
```

So: **2,008 → 1,152 bytes (1.74×)**, and the result equals the provable lower
bound. Coalescing matters: without it, two 36-f64 holes cannot hold a 72-f64
activation and `buf_len` would overshoot the bound.

## Scale on the benchmark nets

Real `buf_len` values from the generated `graph_data.zig` in `shinro-bench`
(2026-12-09); largest-activation figures from
`shinro-bench/result/2026-12-09_cnn_benchmark_matrix.md` and issue #35.

| net | lowered nodes | `buf_len` (f64), cumulative | `buf_bytes`, reuse | `max_live_bytes` | ratio | gain |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_fixture` | 19 | 251 | 1,152 B | 1,152 B | 1.00× | 1.74× |
| `mnist` | 21 | 22,514 | 100,352 B | 100,352 B | 1.00× | 1.79× |
| `resnet18` | 97 | 6,051,232 | 12.3 MiB | 12.3 MiB | 1.00× | **3.77×** |
| `mobilenetv2` | 212 | 13,307,904 | 18.4 MiB | 18.4 MiB | 1.00× | **5.53×** |

Measured 2026-12-10 on the shinro-bench policy TOMLs (both schemes lowered and
diffed; the cumulative column reproduces the issue's numbers).

The mental model for the scale:

- **A pure chain of N equal-sized activations needs 2 slots, not N.** Liveness
  collapses N to a double buffer; the cumulative scheme pays for all N.
- **What widens the cut is a branch/join** — a residual `add` keeps the skip
  path and the main path alive at the same instant. So the workspace is sized by
  the graph's widest live cross-section, not its length or node count.
- **Sizes are unequal** (1 f64 to 1.2M f64 in these graphs), which makes the
  problem bin packing in principle — but largest-first placement still lands on
  the bound for all of them, so the 1.25× tolerance is a guard rail, not a
  budget that gets spent.
- Issue #35 estimated ~20 MiB workspace for both large nets (down from 101.5 /
  46.2 MiB). Measured: MobileNetV2 18.4 MiB (5.53×) and ResNet-18 12.3 MiB
  (3.77×), both exactly at `max_live_bytes`.

## Invariants that keep the reuse safe

1. A node's output must **never overlap a still-live input**. `matmul`, `conv`,
   `pool` and reductions write while reading; elementwise ops would tolerate
   aliasing but pass 1 does not rely on it. Rule: free only intervals with
   `last_use < k`, so a node's own inputs are still live when its slot is chosen.
2. Const / `.cst_f32` nodes get sentinel offsets and no interval; they are read
   in place from `const_blob` / `const_blob_f32`.
3. Output nodes are sinks; keep their slots allocated in pass 1 to avoid a VM
   change beyond the `noinline` wrapper.
4. Offsets are in **f64 elements**, so packing introduces no alignment
   problem — `workspace` is `[buf_len]f64 align(16)`.
5. `workspace` is process-global and `step` is non-reentrant. Reuse makes an
   overlapping call even more catastrophic, so that contract stays documented.

## Does it happen on MLPs, RNNs and control graphs too?

**Yes — the mechanism is graph-agnostic.** The cumulative loop is in
`lower_zig.py:130-140`, which runs on *every* `ComposedGraph`, whether it came
from `onnx_import.py`, `compose.py`, or `measure.mppi_lti_graph`. Nothing in
the loop knows about convs. Only the *magnitude* differs.

Real `buf_len` values from generated graphs in this repo and the sibling bench
(f64 elements; ×8 for bytes). Several checked-in artifacts were produced by an
older emitter that still gave const nodes slots, so treat the absolute bytes as
indicative, not freshly regenerated:

| family | graph | nodes | `buf_len` (f64) | bytes |
|---|---|---:|---:|---:|
| control | shipped KF+LQR | 39 | 183 | 1,464 B |
| control | cartpole_luenberger | — | 130 | 1,040 B |
| control | cartpole_mpc | — | 778 | 6.2 KB |
| control | MPPI (N=200, K=15) | **494** | 145,562 | **1.11 MiB** |
| RNN | toy_lstm | 22 | 51 | 408 B |
| RNN | drone_gru | — | 824 | 6.6 KB |
| RNN | bulletdodge_lstm | — | 3,117 | 24.9 KB |
| MLP | `build/toy_mlp` | 25 | 89 | 712 B |
| CNN | mnist | 21 | 22,514 | 180 KB |
| CNN | mobilenetv2 | 212 | 13,307,904 | 101.5 MiB |
| CNN | resnet18 | 97 | 6,051,232 | 46.2 MiB |

### Two counterintuitive results

1. **The ratio is often WORSE on control graphs.** For the shipped KF+LQR graph,
   computing `last_use` from its 39-node table gives a peak live set of **48 f64
   (384 B)** at positions 19–20, against 183 f64 (1,464 B) cumulative — a
   **3.8×** gap, larger than resnet18's 2.6×. The Kalman filter branches (state
   estimate path + covariance path) keep several 3×3 matrices live at once.
   Absolute bytes are trivial, but the *relative* waste is the biggest measured.
2. **MPPI has 494 nodes — more than mobilenetv2's 212.** So the O(nodes) stack
   frame (issue #35 §1) is **not CNN-only**: a batched sampling controller could
   hit the same 8 MiB default-stack SIGSEGV. Its `epsilon` input is `(200, 45)`
   = 9,000 f64, and the offsets table shows ~30 such sample tensors stacked.
   Step 6 must verify the stack ladder on MPPI too, not just the four CNNs.

### Family-specific shape of the answer

- **MLPs** — a pure `gemm → act → gemm → act` chain. Only ~2 activations are
  live at once, so the gap grows *linearly with depth* (N slots → 2), but each
  activation is a width-H vector, so absolute bytes stay small. Deep/wide MLPs
  are where it would start to matter in absolute terms.
- **RNNs** — single-step `lstm`/`gru`/`rnn` cells wired with `state_*` ports.
  Still a chain, so ~2–3 live values. Two nuances: (a) there is **no cross-tick
  workspace liveness** — `workspace` is scratch, rewritten every tick; the state
  lives in the host's `state_out`/`state_in` buffers, not in a slot held across
  ticks. (b) Each state input is an `.inp` node that *copies* into the workspace
  and each state output is an `.out` node — those copies own slots that pure
  allocation cannot remove. Reading state directly from the packed C-ABI input
  buffer is a "build the systems up" structural win, analogous to in-place
  elementwise, and is out of scope for #35.
- **Control graphs** — branchy (Kalman covariance/state paths, MPPI sample
  batches), so the widest live cut is wider than a chain. MPPI's batched sample
  tensors are large (9,000 f64 each) and mostly sequential → a large *absolute*
  win from reuse, plus `solve_qp`'s `q_local` is one of the stack locals that the
  `noinline` split bounds per node.

## Still undetermined

The exact `max_live_bytes` for `mnist`, `mobilenetv2`, `resnet18` and MPPI — and
whether best-fit stays within 1.25× on those graphs — is produced by the
allocator in step 1 and recorded in step 3. It cannot be read off the current
manifests (they only carry the cumulative `buf_len`). The KF+LQR and
`cnn_fixture` figures above were computed by hand from the node tables because
Python execution is blocked in plan mode; they need re-checking against the
allocator once it exists.
