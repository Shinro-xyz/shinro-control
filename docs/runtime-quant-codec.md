# Runtime quantization codec — tier 1 contract

Status: **steps 1-3 landed** (codec + kernels + cells). Steps 4-7 are blocked — see
[Blocked](#blocked-what-steps-4-7-need). Scope: `src/shinro/runtime/` only.
Tier 1 encodings: **f16, bf16, int8** (symmetric, one scale per tensor).
f32/f64 are absorbed by the same codec rather than remaining a second mechanism.

## The idea

The quantization scheme is known when the graph is generated, so it is a
**comptime value**, not a runtime tag. A struct of comptime fields becomes a
*type* (`Quant(qspec) type`), and every kernel derives its **weight** element
type from that type — the storage element, the decode, and the accumulator the
elements widen into. Each scheme present in a graph therefore produces exactly
one kernel instantiation and the rest is dead-code-eliminated.

Activations, biases, recurrent states and destinations stay `f64` (invariant 2):
tier 1 quantizes storage, not compute, and `assertF64Boundary` makes that a
compile error rather than a convention.

This mirrors the house pattern: `Conv2dConfig` → `Conv2d(cfg) type` in
`conv.zig:87`, including the `@compileError` block that refuses bad combinations.

## The struct (`linalg.zig`)

```zig
pub const QSpec = struct {
    elem:   Elem  = .f64,     // f64 f32 f16 bf16 i8 u8
    acc:    AccT  = .f64,     // pinned .f64: assertF64Boundary refuses otherwise
    scaled: bool  = false,    // one scale for the whole tensor
    scale:  f64   = 1.0,      // the per-tensor scale — rides in the TYPE
    blk:    usize = 0,        // reserved: block length (Quant refuses blk != 0)
    affine: bool  = false,    // w = scale * (q - zero), integer storage only
    zero:   f64   = 0.0,      // the quantized code for 0.0; integral, in range
};

pub fn Quant(comptime q: QSpec) type { ... }   // guards via @compileError
pub const F64  = Quant(.{});
pub const F32  = Quant(.{ .elem = .f32 });     // today's cst_f32 path
pub const F16  = Quant(.{ .elem = .f16 });
pub const BF16 = Quant(.{ .elem = .bf16 });
pub fn Q8(comptime scale: f64) type { ... }                    // symmetric i8
pub fn Q8A(comptime scale: f64, comptime zero: f64) type { ... } // affine i8
pub fn U8A(comptime scale: f64, comptime zero: f64) type { ... } // affine u8
```

**The scale rides in the type, not in an extra kernel argument.** That is a
consequence of a hard constraint, not a preference: `tests/linalg.zig` calls
`la.matvec(2, 3, f64, &m, &v)` and `la.gemm(..., f32, ...)` positionally, so a
new trailing argument would break call sites that cannot be edited here. In
exchange a distinct scale value instantiates a distinct kernel — cheap, because
a graph's weights are few and its shapes already differ. The per-channel rung
moves the scale to a runtime slice and removes the duplication — it is
implemented as `q8c` (see *Per-channel scale* below).

`codecOf(C)` normalises the comptime weight-type argument, so a **bare float
type remains valid** and every historical call site keeps working:
`codecOf(f64) == F64`, `codecOf(f32) == F32`, `codecOf(f16) == F16`, and a
`Quant(..)` type passes through. Anything else is a `@compileError`.

`Quant(q)` exposes `W` (storage element), `A` (accumulator), `scaled`, `scale`,
`affine`, `zero`, `decode(W) A`, `decodeVec(@Vector(N, W)) @Vector(N, A)` and
`finish(A, A) A` — `finish` dequantizes one *contraction result*, given that
contraction's activation sum, and is eliminated when `scaled` is false.

### Symmetric vs affine

Both integer forms are supported, because they are two different weight
encodings and one of them is also the activation form:

| spec | `w` | `q` range | scale | used for |
| --- | --- | --- | --- | --- |
| `Q8(s)` | `s·q` | `[-127, 127]` | `max\|W\|/127` | weights (near-zero-mean) |
| `Q8A(s,z)` | `s·(q−z)` | `[-128, 127]` | `(max−min)/255` | skewed rows |
| `U8A(s,z)` | `s·(q−z)` | `[0, 255]` | `(max−min)/255` | activations |

The contraction then needs the activation sum — `Σ a·(q−z) = Σ a·q − z·Σ a`:

```zig
pub inline fn finish(s: A, a_sum: A) A {
    if (!q.scaled) return s;                              // f64 / f32
    if (q.affine) return q.scale * (s - q.zero * a_sum);   // affine
    return s * q.scale;                                    // symmetric
}
```

`Σ a` is `sumVec`, called only on the affine path (comptime-pruned otherwise, so
a symmetric or plain-float graph pays nothing). `gemmInto` hoists it **once per
row** rather than once per `(row, column)` — it does not depend on the output
column, and without the hoist an `m = 1` policy matmul would double its flops.
`conv` and the cells go through `dot`, which sums its own activation.

The encoding machinery itself is `runtime/quant.zig` — what a stored weight *is*,
how a code becomes a number, and the three interiors (f64, narrow-float, int8). It
takes slices and comptime parameters and knows nothing about graphs, the VM or the
workspace, so it is testable on its own. `runtime/simd.zig` holds the lane widths both
files need, and `linalg.zig` keeps the sweeps and re-exports the codecs, so `la.F16`
still names a codec and every caller keeps one import.

### The capability surface

What the runtime can be *asked for* is a separate question from what a given policy
should use, and the two got confused while this was built: an encoding the emitter
cannot emit is not a capability, it is an unreachable branch. So every codec below is
selectable end to end through `lower_zig(..., weight_encoding=...)`, and each has been
built and scored against a real policy:

| encoding | stored as | scale | zero | reaches |
| --- | --- | --- | --- | --- |
| `f64` | f64 | - | - | everything (default, unchanged) |
| `f32` | f32 | - | - | gemm/conv/cells, lossless |
| `f16` | f16 | - | - | gemm/conv/cells |
| `bf16` | u16 | - | - | gemm/conv/cells |
| `q8` | i8 | per-tensor, comptime | - | gemm/conv/cells (weights only) |
| `q8a` | i8 | per-tensor, comptime | **yes** | gemm/conv/cells (weights only) |
| `q8x8` | i8 | per-tensor, comptime | - | gemm/conv/cells (int8 activations, `i32` interior) |

`q8a` is the affine weight form: the range is widened to contain zero, the offset is
computed in unsigned code space and stored shifted by -128, so `w = scale·(q−zero)`
still holds and `zero` stays inside `i8` for every tensor (`Quant` checks that at
comptime, and it is the check that caught the first, wrong version of the emitter).
Measured on go2, same f64 baseline: `q8` **1.91e-2**, `q8a` **1.72e-2** — affine is
worth about a tenth of the error on tensors that are not centred on zero.

`U8A` is the one kernel codec the emitter does not emit, and it is not a gap: storing
unsigned codes and storing signed codes differ by a constant 128 that the zero point
absorbs exactly (`q_u8 − zero_u8 = q_i8 − zero_i8`), so `q8a` covers every case `U8A`
would, with one blob type instead of two.

### The compute domain: storage and arithmetic are separate knobs

`weight_encoding` says how the weights are *stored*. `compute` says what type the
contraction *multiplies in* — one value per graph, because it is an arithmetic policy
rather than a packing step:

| `compute` | activation operand | accumulator | note |
| --- | --- | --- | --- |
| `f64` | f64 | f64 | default; byte-for-byte the pre-existing kernel |
| `f32` | f32 | f32 | f64 or f32 storage, products in f32 |
| `f16` | f16 | **f32** | f16×f16 widening multiply, `fmlal`-shaped on aarch64 |
| `bf16` | bf16 | **f32** | bf16×bf16 widening multiply, `vdpbf16ps`-shaped on AVX512-BF16 |
| `i8` | i8 | i32 | the integer interior, exact |

The accumulator is always **one notch wider** than the activation, and the boundary
converts once per output element. Narrowing the *accumulator* below the operands is
refused at comptime: it loses digits in a way no storage format does.

Two things this deliberately does not do. It does not narrow the **workspace** — the
activation is rounded into the compute domain at the contraction and the result comes
back as f64, so the graph is islands of narrow arithmetic in an f64 sea. And it does
not promise throughput: with the workspace still f64, a `f16` compute domain pays a
conversion per element that a target with a widening multiply amortises and a target
without one does not (see the instruction-count table in the measurements section).

Measured on go2 through the C ABI, 32-tick rollouts — the error moves with the knob,
which is how you know it is reached and not silently ignored:

| weights | compute | rel. error |
| --- | --- | --- |
| f64 | f64 | **0** |
| f64 | f32 | 1.60e-07 |
| f32 | f32 | 1.60e-07 |
| f16 | f32 | 1.93e-04 |
| f16 | f16 | 3.09e-04 |

The accuracy and tick tables further down are **guidance for choosing**, not gates on
what exists: they say which encoding suits which policy, not which ones the runtime
offers.

### Decode table

| elem | `W` | decode | error vs f64 |
| --- | --- | --- | --- |
| f64 | `f64` | identity | none |
| f32 | `f32` | `@floatCast` | none (f32-exact rule) |
| f16 | `f16` | `@floatCast` | `max\|w\|·2⁻¹¹`, needs a range proof |
| bf16 | `u16` | `@floatCast(@as(f32, @bitCast(@as(u32, b) << 16)))` | `max\|w\|·2⁻⁸` |
| int8 | `i8` | `@floatFromInt` | `max\|w\|/254` with `s = max\|w\|/127` |

All four non-identity decodes are **lossless widens into f64** (i8 is exact well
past any real contraction length). The only error in a node is the weight's own
quantization. Zig has no `bf16`, hence the `u16` bit-shift; there is no `f8`
either, so fp8 would need a 256-entry `f64` LUT (a later tier).

Measured boundary facts (`zig` 0.16, this machine): f16 represents integers
exactly only up to **2048** — `@as(f16, 2049)` rounds to 2048 and the widen back
to f64 is exact, so the round-trip is lossless *for values f16 can hold*, and
that is precisely the contract.

### Deviations from a dequantize-then-contract reference

Hoisting the scale out of the sum is exact algebra, not bit-identical
arithmetic, and the two forms differ in how much they give up:

- **Symmetric**: `s·Σ(a·q)` vs `Σ a·(s·q)`. Each `s·q` rounds, so the two sums
  accumulate different rounding — relative `≈ k·2⁻⁵³`, i.e. ~6e-14 at k = 512.
  If `s` is a power of two the hoist becomes **exactly** bit-identical, since
  scaling by a power of two is exact.
- **Affine**: adds `−z·Σa`, whose magnitude can be `≈ 128·Σa` while the answer is
  small, so the two sums cancel. The absolute error stays ~`128·Σa·2⁻⁵³` but the
  *relative* error grows with `|z·Σa| / |result|`. Note the integer-accumulator
  W8A8 kernels do not have this problem — there the correction is exact — but
  we keep f64 activations, so we do.

Measured (7-test probe against `linalg.zig`, `u8` affine, `s = 0.25`, `z = 128`,
through `rnn_cell`): **3.3e-16 / 1.1e-16 absolute** — ~4 ulp, three orders
inside oracle B's `1e-12`. Worth re-measuring on real policy weights rather than
synthetic ones before believing the margin.

## The signature

```zig
// before (linalg.zig:450): one hardcoded f64, one bare type
pub fn dot(comptime len: usize, comptime TB: type,
           a: []align(1) const f64, b: []align(1) const TB) f64;

// after: the codec names the weight's element type
pub fn dot(comptime len: usize, comptime C: type,
           a: []align(1) const f64,
           b: []align(1) const la.WElem(C)) f64;
```

`gemmInto`, `matvecInto`, `conv.forwardInto` (`conv.zig`) and
`lstm_cell`/`gru_cell`/`rnn_cell` (`linalg.zig`) take the same
`comptime C: type`. The **weight** operand's type is derived from the codec, and so
is the activation operand's *when the codec declares a compute domain* — but the
boundary is not: biases, recurrent states, destinations, the workspace and every host
port stay `f64`, and each kernel casts its result once on the way out. That cast is
what replaced `assertF64Boundary`: the invariant ("the ABI is f64") is now enforced
by construction instead of by refusing a codec.

## Comptime binding in `lower.zig` (implemented)

`lower_zig()` emits the encoding choice as **data**, and the VM turns that data
back into a **type** at comptime. Three pieces, all generated:

```zig
pub const Compute = enum { f64, f32, f16, bf16, i8 };
pub const act: Compute = .f64;                     // one value per graph
pub const QTag = enum { f64, f32, f16, bf16, q8, q8a, q8x8 };
pub const qtag     = [_]QTag{ .f64, .f32, ... };   // dense: one entry per node
pub const scale_of = [_]f64{ 1.0, 0.25, ... };     // read only for a .q8 tag
pub const zero_of  = [_]f64{ 0.0, 0.0, ... };      // read only for a .q8a tag
```

`lower.zig` maps a weight node to its codec and its blob in two helpers, so each
of the five arms collapsed to two or three lines:

```zig
fn codecAt(comptime wi: usize) type {
    return switch (comptime g.qtag[wi]) {
        .f64 => la.F64, .f32 => la.F32, .f16 => la.F16, .bf16 => la.BF16,
        .q8  => la.Q8(comptime g.scale_of[wi]),   // the scale rides in the type
    };
}

fn weightsAt(comptime wi: usize, buf: *[g.buf_len]f64) []align(1) const la.WElem(codecAt(wi))
```

The `f64` prong of `weightsAt` calls `node_input_at` rather than reading
`const_blob` directly, so a **runtime** weight (any node the lowering could not
bake) keeps working exactly as before. `node_input_at` now refuses the four
narrow const ops with `unreachable`: a narrow weight has no honest f64 result, and
falling through would return a stale workspace slot — plausible garbage instead
of an error.

`wi` is always a comptime node index, because `node` is a comptime capture inside
`execNode`. That is what lets a data table select a type, and it was verified
before the design was committed to: `comptime node.inputs[i]` folds even though
`Node.inputs` is a slice.

### The `qtag` / `op` invariant is checked at comptime

`qtag` restates what the const op already says, and the two are emitted by
different code paths — so they can disagree. A hand-edited fixture did exactly
that (all-`.f64` tags over a node table containing `.cst_f32`), and the two
readers then disagreed at runtime: the arm sliced the f32 blob while `weightsAt`
was told f64 and hit the new `unreachable`.

That is now a **compile error**, not a runtime trap:

```zig
for (g.nodes, 0..) |n, i| {
    if (tagOfOp(n.op) != g.qtag[i]) @compileError("graph_data: qtag[i] disagrees ...");
}
```

It also bounds the table length, so `qtag[wi]` can never be an out-of-bounds read.

### What the emitter decides

`_weight_tags` applies one rule: **eligibility** — only the consumer positions the
five narrow-weight arms read (`gemm`/`conv` at input 1, cells at 1/2). No other arm
can meet a non-f64 const.

Cells used to be excluded from int8 by a second, **coherence** rule: a cell read W and
R through one codec, and a per-tensor scale cannot serve two different matrices, so
both sides were forced onto the same encoding. `la.Cells(CW, CR)` gives each side its
own codec — `codecW`/`codecR` fall back to the same codec when the argument is a bare
float type or a single `Quant(..)`, so `rnn_cell(2, 3, f64, ..)` still means "f64 for
both" and no existing call moved. With that, the coherence rule and the `allow_cells`
flag are gone and int8 reaches a cell's W and R.

Encode-side guards: **f16 refuses** `|w|max > 65504` instead of baking `inf`;
**bf16** rounds half-to-even on the low 16 mantissa bits (`(u + 0x7FFF +
((u>>16)&1)) >> 16`) and keeps f32's exponent range; **int8** is symmetric
`[-127, 127]` with `s = max|w|/127` and an explicit all-zero guard (`s = 1, q = 0`),
because a dead output channel is a real case that would otherwise divide by zero.

### Measured: the pruning is real

Same graph (`go2`, 4 gemm weights), three encodings, `-Doptimize=ReleaseFast`:

| encoding | weight blob | `libbase.so` | `.text` | `Quant` types |
| -------- | ----------- | ------------ | ------- | ------------- |
| f64 (pre-existing) | — | — | — | 1 |
| f32 | 753 664 B | 776 360 B | 7 141 B | 1 |
| f16 | 376 832 B | 399 656 B | 7 253 B | 1 |
| q8  | 188 416 B | 211 272 B | 7 253 B | 4 |

The blob halves then quarters as predicted. `.text` stays flat across all three,
i.e. one codec's worth of code, not five. `q8` shows **4** `linalg.Quant`
instantiations in a Debug build — one per distinct scale, the documented cost of
the scale riding in the type (f32/f16 show 1).

Pruning was then proven directly, not inferred: replacing the `.q8` prong of
`codecAt` with `@compileError` left the **f32 and f16 builds green** (the prong is
never analysed, so no int8 code can exist in those binaries) while refusing the
q8 build. That is the property the comptime design exists for.

### Measured: accuracy and tick cost (real NN policies)

Three imported policies, one `.so` per encoding (`-Doptimize=ReleaseFast`), driven
through the C ABI and compared against **the f64 artifact of the same graph** — same
VM, same arithmetic, so the only difference is weight storage. Error is
`max|y_q − y| / max|y|` over 16 seeded inputs, 32 ticks (state fed back where the
graph has one). `f32` is exactly `0.0` on all three, which is the lossless claim
confirmed on real weights rather than argued.

| policy (arch) | f32 | f16 | bf16 | q8 (cell W/R included) |
| --- | --- | --- | --- | --- |
| go2 (MLP, 4×gemm) | 0 | 1.9e-4 | 2.3e-3 | **1.9e-2** |
| drone_gru (GRU H=128) | 0 | 4.7e-4 | 5.4e-3 | **6.7e-2** |
| toy_lstm (LSTM H=4) | 0 | 2.1e-4 | 2.8e-3 | 3.5e-3 |

The q8 column moved when cells became eligible. drone_gru's earlier 7.7e-3 covered
only its 2 outer gemms (118 KB of 709 KB) and left the cell at f64; quantizing the
cell too is what exposes a per-tensor scale as too coarse for a recurrent matrix —
see *recurrent cells* below. toy_lstm previously quantized nothing at all and now
covers its W and R.

Two conclusions the numbers force:

1. **bf16 buys nothing over f16 here** — 8-12× the error for the same bytes. Its
   only case is range: f16 refuses `|w| > 65504` and bf16 keeps f32's exponent.
2. **int8 per-tensor is too coarse as-is.** Quantization noise computed directly
   on the weights is 1.5-2.9% of RMS per-tensor, matching the 1.9% measured end to
   end, and **per-row dynamic range spans 2.8-10.3×** on these matrices. A
   per-channel scale would cut that noise to 0.6-1.1% — a 2-3.6× reduction for the
   same bytes:

   | matrix (go2) | \|w\|max | per-row spread | noise per-tensor → per-channel |
   | --- | --- | --- | --- |
   | 512×45 | 0.81 | 5.0× | 1.57% → 0.62% |
   | 256×512 | 0.52 | 3.4× | 1.49% → 0.78% |
   | 128×256 | 0.72 | 10.3× | 2.88% → 0.79% |
   | 12×128 | 0.19 | 3.2× | 1.68% → 1.09% |

Tick cost, same harness, one fixed input, 8 000 iterations after a 300-iteration
warm-up, the `.so` pre-paged (`MemAvailable` ≈ 4.6 GB):

| policy | f64 | f32 | f16 | bf16 | q8 |
| --- | --- | --- | --- | --- | --- |
| go2 | 36.0 µs | 37.1 µs | 41.8 µs | 44.6 µs | 40.7 µs |
| drone_gru | 15.7 µs | 16.7 µs | 18.8 µs | 20.2 µs | 17.0 µs |

Absolute values include Python/ctypes overhead, so only the ratios are meaningful:
**decoding costs 10-20% more per tick than reading f64 weights.** The win is
footprint (4× smaller weights at f16, 8× at int8) and cache residency, not flops.
bf16 is the slowest per element (u16 shift + bitcast + widen); q8's int→float
convert is cheaper than that, which is why it beats bf16 on time despite the scale
multiply.

### Measured: recurrent cells — int8 reaches them, and should not

`Cells(CW, CR)` makes int8 legal on a cell. Measured on the GRU policy through the C
ABI, 32-tick closed-loop rollouts, with all four matrices now quantized:

| encoding | nodes | rel. error | tick | `.so` |
| --- | --- | --- | --- | --- |
| f16 | 4 | 4.7e-4 | 0.89× | 211 944 B |
| q8 | 4 | 6.7e-2 | 0.84× | 124 232 B |
| q8x8 | 4 | 9.9e-2 | **1.30×** | 108 776 B |

The interior does reach the cell's contraction — the speedup doubled from the 1.06× it
managed when only the outer gemms were quantized. That is because `matvecInto`
quantizes the activation once per matrix: going through `dot` per row would have
re-quantized it `3H` times and eaten the win.

But 8 bits is too coarse for a cell. The cause is in the weights: `W (384,56)` and
`R (384,128)` have a **6.4–6.5× per-row spread**, so a per-tensor scale wastes 1.5–1.7
bits on a median row — twice what the MLP's uniform layers waste. A per-output-row
scale is the factorable fix (it depends on the output index, so it multiplies out at
`finish`); simulating it by quantizing each operand inside the reference interpreter:

| matrices quantized | per-tensor | per-row |
| --- | --- | --- |
| 2 outer gemms | **7.1e-3** | 1.6e-2 |
| cell W and R | 6.6e-2 | **3.5e-2** |
| all four | 7.2e-2 | **4.0e-2** |

Per-row halves the cell's error and *hurts* the gemms, so it is not a general win, and
4.0e-2 is still ~85× worse than f16's 4.7e-4 for 2× the bytes.

**Recurrent policies stay on f16.** f16 is also ~1.27× *faster* on toy_lstm (its tiny
weights stop streaming from a cold copy), so on a cell there is no trade to make — int8
loses on both axes. `Cells()` still earns its place: it removes a latent incoherence
where one codec read two different matrices, and it is the precondition for a per-row
cell codec if a policy ever needs one.

### The compute win needs int8 activations — and it is real but local

Storage quantization buys bytes and costs ~10-20% per tick (measured above). The
actual speed win needs integer arithmetic in the contraction. Measured on this
host (x86-64, naive i8→i32 widening, `-OReleaseFast`, best of 7):

| matvec 256×512 | per matvec | per MAC |
| --- | --- | --- |
| f64 | 92.1 ns | 0.18 ns |
| i8 × i8 → i32 | **26.6 ns** | **0.052 ns** |

**3.47×**, and that is a floor: the bench widened to i32 and multiplied, rather
than using `SDOT` (aarch64) or `VPMADDUBSW` (x86). go2's four gemms are 188 416
MACs ≈ 34 µs at the f64 rate — i.e. essentially the whole 36 µs tick — so a policy
tick is contraction-bound and the speedup is not diluted by the f64 elementwise
work. Projection: ~36 µs → ~12 µs.

Critically this does **not** require graph-wide narrow activations. The contained
version keeps every boundary f64 and changes only the contraction interior:

- quantize the activation into a scratch `i8` buffer at the dot product
  (`a_scale` = per-row dynamic `max|a|/127` — no calibration data needed);
- accumulate `i32` (`@Vector(16, i32)` over `@Vector(16, i8)` operands);
- `finish` becomes `y = (a_scale * w_scale) * acc`, one f64 multiply per output.

So `workspace`, the allocator, every elementwise op and the C ABI are untouched.
**`assertF64Boundary` survives, restated:** the *boundary* is f64, an *interior* may
accumulate in i32 when both operands are int8. The i32 accumulator is exact and
cannot overflow for symmetric int8 until `k ≈ 133 000` (`512 · 127 · 127 = 8.2e6`),
so no practical k limit.

### Measured: the int8 interior runs, and *which layer* decides the accuracy

`Q8x8` (int8 weights + int8 activations, `i32` interior) is implemented and driven
through the real C ABI on go2:

| policy | nodes quantized | rel. error | f64 | q8x8 | speedup |
| --- | --- | --- | --- | --- | --- |
| go2 (MLP) | 4 | 8.2e-2 | 37.4 µs | 17.9 µs | **2.09×** |
| drone_gru | 2 | 1.9e-2 | 15.8 µs | 14.9 µs | 1.06× |

The compute win is real and end-to-end. The error needed explaining, so the same
policy was simulated by overriding the interpreter's `gemm` handler — the simulation
reproduces the artifact (7.82e-2 vs 8.17e-2 measured), so its numbers are usable.

**One layer carries the whole error.** Quantizing one gemm at a time, error relative
to the f64 graph over the same inputs:

| gemm | contraction k | error alone | share of MACs |
| --- | --- | --- | --- |
| first (`state` → hidden) | 45 | **7.6e-2** | 12% |
| second | 512 | 1.4e-2 | 70% |
| third | 256 | 1.5e-2 | 17% |
| fourth | 128 | 1.9e-2 | 1% |

The first layer's input is the raw observation, and its calibrated peak sits ~4σ
above typical magnitudes, so one per-tensor scale spends ~2 of 8 bits on headroom
that is almost never used. The hidden layers are ELU outputs, already O(1) and
well-conditioned, and quantize cleanly.

**Scale strategies, measured** (all four over the same 32 held-out inputs):

| weight scale | activation scale | factors out? | rel. error |
| --- | --- | --- | --- |
| per-tensor | dynamic per-tensor (implemented) | yes | 7.8e-2 |
| per-**column**, folded from a per-feature act scale | static per-feature | yes | **1.4e-1 — worse** |
| per-output-channel | dynamic per-tensor | yes | 8.9e-2 |
| per-output-channel | static calibrated | yes | 7.3e-2 |

The per-feature idea is recorded here because it *looks* right and is not: folding a
per-feature activation scale into the weights gives every column the same absolute
weight step, so columns whose features have a small range lose weight precision. It
moves error rather than removing it. And note what *does* factor: a scale may depend
on the contraction index `k` or on the output index `j` only if `finish` can apply it
as one multiply — `j` is fine (per-output channel), `k` is not, except through the
weight fold that just failed.

**The lever is layer selection, not scaling.** Quantizing every gemm *except the
first*:

| configuration | rel. error | MACs in the int8 interior |
| --- | --- | --- |
| all four, per-channel W + calibrated act | 7.3e-2 | 100% |
| all four, per-tensor W + dynamic act (today) | 7.8e-2 | 100% |
| **all but the first, per-tensor W + dynamic act** | **2.8e-2** | **88%** |
| all but the first, per-channel W + calibrated act | 2.6e-2 | 88% |

Skipping the worst-conditioned layer costs 12% of the MACs and recovers two thirds of
the error; the remaining 0.9-point gap between the two scale strategies is not worth a
calibration pipeline. So **a per-node opt-in is the first-order feature**, and
declared/calibrated activation ranges are a later refinement on top of it.

## Invariants

1. **Accumulation stays f64 for every float storage**, reduction order unchanged →
   oracle B keeps its `1e-12` / `1e-9` tolerance with no widening
   (`verification/oracle.py`). The one exception is an int8×int8 contraction, where
   the interior accumulates `i32` (exact) and requantizes once — the *boundary* is
   still f64.
2. **Activation side stays f64.** `conv.zig:184` im2col and `pool.zig:207` are
   untouched; tier 1 quantizes *storage only*.
3. **`SIMD_VL` (`:59`) and `SIMD_MIN_K` (`:67`)** stay pinned to f64 while
   `Acc = .f64`. If `Acc` ever moves, both become properties of the codec or the
   "result never depends on the target's SIMD width" invariant silently dies.
4. **No silent fallback** (`AGENTS.md`): f16 range failures, `k % blk != 0` and
   non-contraction consumers are refused, not approximated.
5. **`inv`, `cholesky`, `.solve_qp`, estimator gains are out of scope.** The
   existing `_is_f32_weight` consumer-position rule (`lower_zig.py:690-716`)
   already excludes them; keep it.
6. **C-ABI ports stay `double`** — Cake ABI v1 is frozen (`../shinro-cake/abi/
   lekiwi_abi_v1.h:30`). No cross-repo change.

## Out of scope for this tier

### Reaching it from a build

`[compile]` in a scenario TOML now selects both knobs, so `make compile` produces a
quantized artifact with no Python:

```toml
[compile]
weight_encoding = "f16"   # f64 | f32 | f16 | bf16 | q8 | q8a | q8x8
compute         = "f32"   # f64 | f32 | f16 | bf16 | i8
oracle_tol      = 1e-6    # required whenever either knob narrows beyond f64
```

The tolerance is not optional, and that is the design: **oracle B compares the
artifact against the unquantized interpreter**, so a narrowing knob makes the two
disagree on purpose and the drift has to be stated rather than inherited from a tier
default. Measured drift on real policies — f16 ~2e-4, bf16 ~2e-3, f32-compute ~2e-7,
q8/q8a ~2e-2, q8x8 ~1e-1 — is quoted in the error message when `oracle_tol` is absent,
so the failure teaches the number instead of just refusing.

Out of scope for this tier: block decoding The graph manifest's
`float_type` field (`lower_zig.py`, `stamp.py`) stays `"f64"` on purpose: it
describes the arithmetic, and the arithmetic is still f64 — the weight encoding is
reported separately as `weight_encoding` / `nodes_quantized`.

### Per-channel scale (`q8c`)

One step per output channel instead of one per tensor. This is what makes int8
usable on a conv net: a single loud filter no longer sets the step for every quiet
one. ResNet-18's first conv has a **42 000× spread** in per-filter `max|w|`, so a
per-tensor step quantizes most filters to near-zero. A controlled cell shows the
mechanism exactly: two filters 1024× apart, both stored as all-127 codes, where the
per-tensor step erases the quiet filter (drift 3.2e-1) and the per-channel step
reproduces the f64 convolution **exactly** (1.4e-14).

On real photographs the difference is accuracy, not just drift. `shinro-bench`'s
`scripts/cnn_quant_fidelity.py` runs ImageNet-preprocessed images against
onnxruntime on the same model; over 1000 images, per-tensor `q8` gives up **0.7
top-1 points on ResNet-18 and 1.7 on MobileNetV2**, while `q8c` gives up **0.0 and
0.2** — inside the noise of the sample. MobileNetV2 is the documented worst case
(a depthwise conv is one filter per channel), and it is where per-channel buys the
most: 8 of the 12 points that per-tensor int8 loses. The same script at `f64` puts
the compiled kernel within 3.3e-07 of onnxruntime with 100.0% argmax agreement,
which is a statement about the compiler and not about the codec.

The steps are not comptime: they ride the weight blob. `q8c` is a fourth reading
of the `cst_q8` blob, and its `4 * cout` bytes of little-endian f64 are appended
after the `rows * cols` codes, so the graph schema does not grow a table. The VM
reads that tail as an `align(1)` f64 slice (`chanScalesAt`): byte storage carries
no alignment promise, so it must not be cast to `*align(8)`.

Because the scale is now data, `Quant.spec.scale` stays `1.0` on a per-channel
codec and the **caller** multiplies the contraction result by `scales[ch]` — the
multiply `finish` makes with a shared constant. `conv.forwardInto` and
`gemmInto` take the slice; a codec that is per-channel and does *not* receive one
is a named compile error, never a silently unscaled contraction. `Act`/`withAct`
carry `per_channel` through, since dropping it would rebuild the codec as
per-tensor with a unit step.

Refused by name: `q8c` with `compute = i8` (the integer interior requantizes with
one scale per tensor), with affine, and on a recurrent cell (its `Cells` codec has
no scale channel). `q8c` **does** compose with a narrow workspace — the scales
are applied after `dotNarrow` has run, so they are orthogonal to the activation
domain.

### Why quantized *activations* are not one more codec

The affine codec makes u8 activations *representable*, but not *usable* yet.
Three things stand between here and W8A8, and none of them is a codec:

1. **The scale stops being comptime.** A dynamic per-tick scale cannot ride in
   the type, so the design's central `Q8(scale)` premise does not extend to it.
   (A static calibrated scale could, but the quantize arithmetic is still
   per-tick.)
2. **The workspace is f64.** `buf: [buf_len]f64` in the VM holds every
   intermediate, so a compute domain is *contraction-local*: the activation is
   rounded into it at the dot and the result returns as f64. Narrowing the
   workspace itself — every node's slot, every elementwise op, one conversion at
   the ports — is the step that would make `compute` a throughput win on a target
   without a widening multiply. **Design accepted 2026-12-15; see
   [`runtime-narrow-vm.md`](./runtime-narrow-vm.md).** Until it lands, this
   limitation stands.
3. **Every elementwise op is involved**, not just the contraction operands:
   `add`, `mul`, `softmax`, `tanh`/`sigmoid`, the KF/MPC paths. Meanwhile `inv`,
   `cholesky` and `.solve_qp` must stay f64, so the graph splits into quantized
   and f64 regions with requantization boundaries between them.

## What is deferred

The **runtime + emitter half is done** and needs no `tests/` permission any more:

- `lower_zig(weight_encoding=...)` (`f64` / `f32` / `f16` / `bf16` / `q8`,
  default `f32` = today's behaviour) quantizes the eligible const set, writes one
  typed sidecar blob per encoding, and emits `QTag` / `qtag` / `scale_of` plus the
  manifest fields (`weight_encoding`, `nodes_quantized`, the three blob sizes).
- The six fixture `Op` mirrors carry the three new structural ops; the hand
  fixture also carries a real `.cst_q8` gemm, so the int8 path is asserted under
  plain `zig build test` with no Python and no `.so`.

Still deferred, deliberately:

1. ~~**The scenario TOML knob.**~~ **Done** — `[compile].weight_encoding` /
   `[compile].compute` are validated against the emitter's own lists, and a
   narrowing value requires `oracle_tol` (see "Reaching it from a build").
2. **Rollout-level fidelity — the residual gap.** This doc previously claimed that
   both gates compare against the dequantized graph and so cannot see accuracy loss.
   **That was wrong, and measuring it disproved it**: the interpreter runs the
   *original* f64 graph while the `.so` runs the quantized weights, so oracle B
   reports the drift directly (f16 on the toy MLP: 8.3e-9 against a 1e-12 tier
   default — it fails until the scenario states a tolerance). Gate B *is* the
   fidelity gate. What is still missing is the closed-loop form of it: gate B feeds
   20 random inputs, one tick each, so it bounds per-tick divergence but not
   accumulated rollout error — which is the number the tables in this doc report.
3. **Per-output-row scale — measured, and demoted.** The static noise table promised
   2-3.6× less reconstruction noise, but end to end it is 7.8e-2 → 7.3e-2 on the MLP
   (nothing), 6.6e-2 → 3.5e-2 on the cell, and *worse* on the outer gemms
   (7.1e-3 → 1.6e-2). Per-tensor reconstruction noise is not the metric that matters.
   If it is ever built it needs a runtime `scales: []const f64` operand indexed by
   output row and a `scales_q8.bin` sidecar — `Q8(scale)` stops being comptime there.
4. **int8 on recurrent cells — landed, measured, not adopted.** `Cells(CW, CR)` closed
   the gap, and the measurement closed the case: 6.7e-2 storage and 9.9e-2 interior
   against f16's 4.7e-4, with per-row scales recovering only to 4.0e-2.
5. **A narrow workspace** — *design accepted 2026-12-15, implementation staged; see
   [`runtime-narrow-vm.md`](./runtime-narrow-vm.md).* The one change that turns
   `compute` into a throughput win: it deletes the round-trip each contraction pays
   (`castInto` down into a narrow scratch, MAC, `@floatCast` back to f64) by keeping
   the value narrow across the whole graph and converting once at the C-ABI port.
   Every non-island arm operates on the workspace element `W`; `inv`, `cholesky` and
   `.solve_qp` stay f64 with explicit requantization boundaries. Note what it is not:
   the workspace is `.bss`, so this buys RAM and cache, never `.so` bytes — those are
   `weight_encoding`'s.
6. **Block decoding** (`blk` is still refused) and **fp8** (Zig has no `f8`; a
   256-entry LUT would be the implementation).

## Why this order

f16 establishes the 2-byte blob and the codec; int8 is the accuracy-per-byte
candidate; bf16 then shares f16's `u16` blob and drops the scale, costing about 15
lines.

Measured ranking, which corrects the guess this section used to carry:
**f16 > bf16 ≈ int8 (per-tensor)**, with f16 8-12× tighter than bf16 at the same
byte count. So the order was right for engineering reasons but wrong about the
accuracy story: f16 is the safe default, bf16 is a range fallback rather than a
peer, and int8 needs per-channel scale before it is worth adopting on an MLP.
