# The narrow workspace — decision record

Status: **design accepted, not implemented.** Scope: `src/shinro/runtime/` plus the
`[compile]` emitter surface. Companion to
[`runtime-quant-codec.md`](./runtime-quant-codec.md), which owns the weight
encoding (`weight_encoding`) and the contraction interior (`compute`). This
document owns the **third** knob: the element type of the VM's working buffer.

## The problem: a round-trip per contraction

Today the codec can store weights narrow and multiply narrow, but the value that
travels between nodes is always `f64`. `lower.zig` holds
`var workspace: [g.buf_len]f64 align(16) = undefined`, every arm reads and writes
`[]f64`, and each contraction therefore pays a conversion on **both** sides:

```text
workspace (f64) ──castInto──► qa: [k]ActT   (round DOWN into a stack scratch)
                              dotNarrow / dotInt
                              @floatCast / finishInt  ──► workspace (f64)
```

(`linalg.zig:560-567` in `dot`, `:623-640` in `gemmInto`, `:213-220` in
`matvecInto`, `conv.zig`'s `applyInto`.)

That is what the codec doc means by "islands of narrow arithmetic in an f64 sea",
and why it records that a narrow compute domain *costs* 10-20% per tick on this
host: the round-trip is paid at every node and only a target with a widening
multiply (`fmlal`, `SDOT`, `VDPBF16PS`) amortises it.

For a graph whose every node will be narrow anyway — an MLP policy whose weights
are f16 and whose activations are in [0,1] — the round-trip is pure overhead. The
fix is to keep the value narrow across the **whole** graph and convert exactly
once, at the C-ABI port.

## Three currencies, which is the thing to hold onto

These knobs are often confused because they all sound like "smaller". They are
not interchangeable, and only one of them touches the shipped file's size:

| knob | changes | shows up as | measured (go2) |
| --- | --- | --- | --- |
| `weight_encoding` | stored weight dtype | `@embedFile` sidecar bytes → **`.so` file bytes** | `.so` 776 360 → 399 656 (f16) → 211 272 B (q8) |
| `compute` | contraction arithmetic | stack scratch inside one call; **no persistent bytes** | `.text` flat at ~7.1-7.3 KB |
| `workspace` (this doc) | the VM's working buffer | `.bss` — **zero file bytes**; RAM and cache only | `buf_len` 1975 f64 = 15.8 KB (go2), `conv_scratch` up to 9.19 MiB (mobilenet) |

The `.bss` claim is not an inference. `readelf -SW build/lib/libbase.so` on the
shipped KF+LQR artifact reports:

```text
[25] .bss   NOBITS   0000000000277580 000000 001040   WA  0 0 64
```

`NOBITS` with file offset `0` — the 4160-byte workspace occupies **no bytes in the
file**. A narrow workspace therefore cannot make a `.so` smaller. It buys resident
memory and cache residency, and it removes the per-contraction round-trips. Any
claim that it shrinks the artifact is wrong.

## D1 — the knob

A new `[compile]` key, separate from `weight_encoding` and `compute`:

```toml
[compile]
workspace = "f32"      # f64 (default) | f32 | f16
```

emitted as one value per graph:

```zig
pub const Ws = enum { f64, f32, f16 };
pub const ws: Ws = .f64;
```

**Why a third knob and not a reinterpretation of `compute`.** `compute` is already
a graph-wide value, so overloading it is tempting. It is rejected because the two
answer different questions and a graph legitimately wants them to differ: a f64
workspace with a `f32` contraction interior is today's shipped behaviour and must
stay reachable (it is the byte-identical default), while a `f32` workspace forces
the contractions to `f32`. Keeping them separate is also what lets
`compute = "i8"` remain a contraction-local integer interior — see D2.

## D2 — the pairing rule

The workspace element **is** the activation type. So when the workspace is narrow,
the contraction has nothing to round into: it must multiply in the workspace
element and accumulate one notch wider. That makes the two knobs dependent:

| `workspace` | legal `compute` | result |
| --- | --- | --- |
| `f64` (default) | any of `f64, f32, f16, bf16, i8` | unchanged: contraction-local islands |
| `f32` | absent, or `f32` | activation arrives f32; products in f32; accumulate f32 |
| `f16` | absent, or `f16` | activation arrives f16; products f16; accumulate **f32** |

A mismatched pair (`workspace = "f16"`, `compute = "f64"`) is a **loud error** at
scenario validation, not a silent override: it would either re-introduce the
round-trip the knob exists to remove, or silently upgrade the arithmetic the
operator asked for. Absent `compute` inherits the workspace element.

**A scaled (integer) weight codec composes with a narrow `compute`.** The two
knobs are orthogonal in the type system already — `Quant` carries the activation
element and the accumulator as separate fields — so `weight_encoding = "q8"` with
`compute = "f16"` is legal and yields the pair a deployment actually wants: i8
storage *and* a narrow buffer, e.g. MobileNetV2 at 3.6 MiB on disk and 5.5 MiB of
`.bss`. The accumulator stays **f64** in that pairing whatever the activation
element: the scale immediate is f64, and applying it there costs one rounding per
contraction instead of one per element. The activation element only rounds the
operand, exactly as it does for a float codec.

The narrow contraction path must therefore *finish* the row: `Quant.decode`
returns the raw code for an integer element and the scale is applied once per
contraction by `finish` (`dotNarrow` / `finishNarrow`), so a narrow path that
skips it returns the answer in code units. That omission is why this pairing was
refused at first, and it is now pinned by two kernel tests.

**Refused by name, with the reason in the message:**

- `workspace = "bf16"` — Zig has no `bf16` type, so the buffer would be `[]u16` and
  every elementwise op would decode and re-encode per element; the storage codec is
  the right place for that, not the buffer every `add` touches.
- `workspace = "i8"` — a per-tick activation scale cannot ride in a comptime type
  (the codec doc's own limit), and the workspace has no per-tick scale channel. This
  is the W8A8 design that needs a second buffer or bit-packing, and it is not this
  change.

Both are `@compileError` at the kernel and a `ValueError` at the scenario, per the
no-silent-fallback directive.

## D3 — the kernel boundary

`linalg.zig`, `conv.zig` and `pool.zig` take and return `f64` operands by design
(`linalg.zig:14`, `conv.zig:256` `x: []align(1) const f64`, `pool.zig:207`). A
narrow workspace requires the boundary element to become a comptime parameter:

```zig
// weight codec — unchanged; it tags the STORED bytes, not the boundary
pub fn gemmInto(comptime C: type, comptime W: type,
                dst: []W, m: usize, k: usize, n: usize, ...,
                a: []align(1) const W,
                b: []align(1) const la.WElem(C), ...) void;
```

`C` and `W` are deliberately distinct types with distinct jobs: `C` says how the
weight blob is encoded, `W` says what the activation and destination are. `W = f64`
must reproduce today's signature exactly, so every historical positional call
(`tests/linalg.zig`'s `la.matvec(2, 3, f64, &m, &v)`) still compiles.

**The acceptance test for this decision is the absence of the round-trip.** With
`W` equal to the compute domain, the contraction arm must contain **no
`castInto`/`quantizeInto` on the way in and no widening `@floatCast` on the way
out** — the operand arrives narrow and the result leaves narrow. If a
`castInto`/`@floatCast` pair survives inside `gemmInto`/`dot`, the change has
achieved nothing and should be rejected in review.

Staging f64 at each kernel call is the alternative and it is **not** a valid
choice under this design goal: it adds conversions rather than removing them.

This decision does revisit the earlier rule that kernel signatures are uniformly
`f64`. That rule was right for the codec stage (arithmetic *is* f64 there); it is
the thing this design changes, and it is recorded here so the reversal is
deliberate rather than drift.

## D4 — the f64 islands

Not every op can run narrow, and pretending otherwise is how a graph silently
loses its arithmetic. The islands are ops whose *algorithm* is f64, not merely its
storage:

- **`inv`, `cholesky`** — Gauss-Jordan with partial pivoting and a Cholesky factor;
  pivoting decisions and cancellation are exactly what a narrow type makes
  unreliable, and these are small (2x2-4x4 innovation covariances) so they are not
  where the bytes are.
- **`.solve_qp`** — the baked OSQP solver's C entry takes `double*`. Its signature
  is external and its problem data is baked in f64.

Every other op — the elementwise family, `softmax`, `tanh`/`sigmoid`/`gelu`/`elu`,
`layernorm`, `exp`/`sqrt`/`log`/`sin`/`cos`, `pool`, `attn`, and the shape ops —
takes and writes `W`. That is the whole point: if the elementwise ops stayed f64,
the graph would be back to islands.

"Takes and writes `W`" is a statement about **operands and destination**, not about
every internal accumulator. Three ops reduce a whole row and lose most of their
precision to that one sum: `softmax` (the exp-sum), `layernorm` (the variance) and
`attn` (the score normalisation). For those the reduction accumulates in f64 (or
f32) over `W` operands and casts once on the way out — a scalar-per-row cost, not a
per-element round-trip. Narrowing their accumulation is a separate decision that
needs its own measurement, by the same rule as D4.

At an island the graph crosses a **requantization boundary**, explicitly:

```text
narrow slot ──@floatCast──► f64 island ──@floatCast──► narrow slot
```

`inv`/`cholesky`/`solve_qp` therefore keep an `f64` slot regardless of `ws`, and
the `f64` island cost is a per-element conversion on its operands and result. An op
that turns out to need this for accuracy is added to the list **with a measurement**,
not pre-emptively.

## D5 — the ports

The C-ABI is `double` and stays `double`: `shinro_step(inputs: [*]const f64,
outputs: [*]f64, state_out: [*]f64)` in `entry.zig`, and Cake ABI v1 is frozen
(`../shinro-cake/abi/lekiwi_abi_v1.h`).

The conversion therefore lives in the **two port arms** of the VM, not in a staging
pass or in `entry.zig`:

```zig
.inp => for (0..node.rows * node.cols) |j| out[j] = @floatCast(inputs[node.aux + j]);
.out => for (0..node.rows * node.cols) |j| outputs[...] = @floatCast(src[j]);
```

That is one conversion per port element per tick — the minimum a narrow workspace
can cost while the host boundary is f64 — and it keeps `entry.zig` and the ABI
untouched, which is also why there is no second buffer to size in the VM.

## What this costs in accuracy

Every elementwise op now rounds to `W` as well, so narrow error **compounds across
the graph** instead of being confined to each contraction's result. The
contraction-local measurements in the codec doc (f16/f16 `3.09e-4`, f32/f32
`1.60e-07` per tick) are a floor, not a prediction, for a narrow workspace.

Consequences, all of which are requirements rather than caveats:

1. A narrow `workspace` requires an explicit `oracle_tol`, exactly as a narrowing
   `weight_encoding`/`compute` does today.
2. Oracle B feeds 20 random inputs one tick each, so it bounds per-tick divergence
   and **not** accumulated rollout error. A rollout-level fidelity gate is needed
   alongside it; the codec doc already names this as the remaining gap.
3. f16 remains refused for a workspace unless the graph's magnitudes are known: the
   elementwise family has no guard against overflow the way the weight encoder
   does (`f16` refuses `|w| > 65504` at bake time; a per-tick activation has no
   bake time).

## Staged rollout

1. **emit + refuse** — `Ws`/`ws`, the `[compile].workspace` key, the pairing rule
   (D2), and the refusals. No VM change; `workspace = "f64"` is byte-identical.
2. **VM internals** — the buffer, `conv_scratch`, `node_input_at`, and every
   non-island arm parameterized on `W`, with the f64 default compiling to the
   identical kernel.
3. **ports** — the `.inp`/`.out` casts (D5); still byte-identical at f64.
4. **kernel boundary** — `linalg.zig`/`conv.zig`/`pool.zig` take `comptime W`, and
   the round-trip inside the contraction arms is deleted *for the narrow build*
   (D3's acceptance test).
5. **islands + gates** — requantization boundaries (D4), the rollout-level fidelity
   gate, and the fixtures.

Steps 1-3 cannot change an f64-default artifact's bytes; step 4 is the one that can,
and it is proven by the round-trip's absence plus a bit-for-bit f64 artifact.

## Verification contract

- `zig build test` — 21/21 steps, and the fixture count must not drop. The five
  frozen graph oracles (`kf_lqr`, `toy_lstm`, `go2`, `drone_gru`, `mpc`) must agree
  **bit for bit** with `workspace = "f64"` default.
- `TMPDIR=/mnt/E/tmp/pytest python3 -m pytest tests/ -q --override-ini="addopts=" -rs`
  — the **skip count must still be 25**. `_build_so` converts a Zig build failure
  into a SKIP, so a broken new arm reads as green otherwise.
- A narrow build's `.so` **sha256 must differ only through `.text`**, never through
  a `.bss`-sized change, and `buf_bytes` in the manifest must scale with `ws`.
- `make zig-gen` is the last command before any commit (it restores the shipped
  KF+LQR `graph_data.zig`, which the suite overwrites).
