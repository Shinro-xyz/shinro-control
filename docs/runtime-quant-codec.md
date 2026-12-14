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
moves the scale to a runtime slice and removes the duplication.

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

`gemmInto` (`:502`), `matvecInto` (`:171`), `conv.forwardInto` (`conv.zig:292`)
and `lstm_cell`/`gru_cell`/`rnn_cell` (`linalg.zig:654/:700/:758`) take the same
`comptime C: type`. Only the **weight** operand's type is derived: activations,
biases, recurrent states and destinations stay `f64`, which is invariant 2 made
visible in the signature. `assertF64Boundary` turns an `acc = .f32` codec into a
compile error rather than a silent precision drop.

## Comptime binding in `lower.zig` (planned, blocked)

This is the step-4 design, not implemented yet — see [Blocked](#blocked-what-steps-4-7-need).
Today the five arms select `la.F32` / `la.F64` from the existing `.cst_f32` /
`.cst` op, which is the same mechanism with only two encodings available.

`graph_data.zig` would emit a dense `QTag` per node plus `scale_of`; `lower.zig`
maps the tag to a `QSpec` and instantiates once:

```zig
const wi  = comptime node.inputs[1];
const tag = comptime g.q[wi];
switch (tag) {
    inline .f16  => gemmArm(linalg.F16,  comptime g.scale_of[wi], ...),
    inline .bf16 => gemmArm(linalg.BF16, comptime g.scale_of[wi], ...),
    inline .i8   => gemmArm(linalg.Q8,   comptime g.scale_of[wi], ...),
    ...
}
```

Five arms switch on the weight source today — `.gemm` `lower.zig:732`, `.conv`
`:768`, `.lstm` `:814`, `.gru` `:841`, `.rnn` `:866`. The const-class ops join
the skip list (`:381`) and no-op arm (`:419`), and `node_input_at` (`:1081`)
must name them `unreachable`: falling through returns a stale workspace slot
with plausible garbage rather than a compile error.

## Invariants

1. **Accumulation stays f64**, reduction order unchanged → oracle B keeps its
   `1e-12` / `1e-9` tolerance with no widening (`verification/oracle.py`).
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

Python serializer / `_op_enum_names` / blob emission, the graph manifest's
`float_type` field (`lower_zig.py:563`, `stamp.py:155`), the fidelity gate
(interpret-unquantized vs interpret-lossy) and `[compile].fidelity_tol`,
block + affine **reserved**: `blk` is still refused, fp8, and any Cake ABI
change. Those are a separate plan; this one is verifiable with `zig build test`
alone.

### Why quantized *activations* are not one more codec

The affine codec makes u8 activations *representable*, but not *usable* yet.
Three things stand between here and W8A8, and none of them is a codec:

1. **The scale stops being comptime.** A dynamic per-tick scale cannot ride in
   the type, so the design's central `Q8(scale)` premise does not extend to it.
   (A static calibrated scale could, but the quantize arithmetic is still
   per-tick.)
2. **The workspace is f64.** `buf: [buf_len]f64` in the VM holds every
   intermediate; int8 activations need a second buffer (or bit-packing) plus a
   decision about which nodes read which buffer.
3. **Every elementwise op is involved**, not just the contraction operands:
   `add`, `mul`, `softmax`, `tanh`/`sigmoid`, the KF/MPC paths. Meanwhile `inv`,
   `cholesky` and `.solve_qp` must stay f64, so the graph splits into quantized
   and f64 regions with requantization boundaries between them.

## Blocked: what steps 4-7 need

Binding the new encodings in the VM needs **bytes that only the emitter can
produce**, so the runtime half stops at the kernels:

1. `graph_data.zig` is generated (`AGENTS.md`: never hand-edit). A `QTag` +
   `scale_of` table and the int8/f16/bf16 blobs are `lower_zig.py` output, so
   they arrive with the deferred Python plan.
2. Naming `.cst_f16` / `.cst_bf16` / `.cst_q8` in `lower.zig`'s switch breaks the
   **six** frozen fixture `Op` enums (`tests/lower_fixture_graph.zig` plus the
   five `tests/graphs/*_graph.zig`) — deliberately, per that fixture's own schema
   contract, and a `tests/` write is outside build mode's write scope.
3. The Python-free quantized-fixture assertion (step 5) is likewise a `tests/`
   write.

What *is* verified today: the codec, all five kernels and the three cells, plus
`codecOf` compatibility with the bare-float spelling. `zig build test` reports
**98/98** and `tests/test_zig_lowering.py` **102 passed / 2 skipped**, i.e. the
five frozen fixture oracles (go2 gemm, toy_lstm, drone_gru, kf_lqr, mpc) agree
bit-for-bit, so the refactor changed no arithmetic.

## Why this order

f16 establishes the 2-byte blob and the codec; int8 is the accuracy-per-byte
winner (≈ bf16's error at half the bytes); bf16 then shares f16's `u16` blob and
drops the scale, costing about 15 lines. Accuracy ranking to confirm: f16 ~4×
tighter than bf16 ≈ int8.
