# How Batch Processing Works — v0.3

*Version:* v0.3 — Batch Processing (Multiple Perceptrons in Parallel)

*Audience:* written for a control systems engineer transitioning from MATLAB to C++/GPU computing.

*Prerequisites:* [`v0.1/EXPLANATION.md`](../v0.1/EXPLANATION.md) (the neuron and its learning), [`v0.2/EXPLANATION.md`](../v0.2/EXPLANATION.md) (the OpenCL execution model).

---

## 1. What v0.3 adds

v0.2 computed *one* perceptron on *one* input vector. v0.3 generalizes in both directions at once:

- **Width** — many perceptrons side by side (a *layer* of m neurons sharing the same input).
- **Depth of the batch** — many input vectors processed in a single kernel launch.

These two generalizations are one and the same operation. Stacking the b input vectors as rows of a matrix **X** (b×n) and the m neurons' weights as rows of **W** (m×n), the layer computes

```
Y = X·Wᵀ + b        Y ∈ ℝ^(b×m),  b ∈ ℝ^m broadcast across rows
```

— a **general matrix multiply (GEMM)** in the exact shape that BLAS, cuBLAS, and every deep-learning framework call their most optimized primitive. "Multiple perceptrons in parallel" *is* matrix multiplication; this stage makes that identity concrete in code.

The strategic point, quantified from v0.2's measurements: the GPU paid ≈ 95 µs of fixed per-call overhead regardless of work. Batching divides that constant across b samples — the only way a GPU wins at small problems is to make the problem not-small.

---

## 2. Algebra and memory layouts

**Matrices.**

| Symbol | Shape | Content | C++ storage (row-major) |
|---|---|---|---|
| **X** | b×n | batch of input vectors | `x[i·n + k]` |
| **W** | m×n | neuron j's weights in row j | `w[j·n + k]` |
| **Wᵀ** | n×m | the same weights, transposed | `wt[k·m + j]` |
| **b** | m | per-neuron biases | `bias[j]` |
| **Y** | b×m | pre-activations | `y[i·m + j]` |

Each output element:

```
Y[i][j] = bias[j] + Σ_{k=0}^{n-1} X[i][k] · Wᵀ[k][j]
```

**Why upload Wᵀ rather than W?** In the kernel's inner loop, work-item (i, j) walks k = 0…n−1. With the transposed layout both streams advance with **unit stride**: `x[i·n + k]` along X's row i, `wt[k·m + j]` along Wᵀ's column j (contiguous in j across neighboring work-items). With the untransposed m×n layout the same loop would stride W by m floats per step. Unit stride is the precondition for every memory-system optimization (coalescing, caching) exploited later; here it costs one host-side transpose at upload time — O(mn) work performed **once**, not per launch.

**Consequence for verification:** for a fixed output element, both CPU and GPU accumulate k in ascending order, so the summation order matches; residual differences come only from fused-multiply-add contraction on the device. The 10⁻³ relative tolerance of v0.2 remains — and stays comfortably loose.

---

## 3. The kernel and its execution shape

One work-item per output element, arranged on a **2D NDRange**:

```
global size = (b, m̃),   local (work-group) size = (1, P),   m̃ = m rounded up to a multiple of P
```

- Dimension 0 indexes the batch (work-groups of one row each — no intra-row cooperation in this naive kernel).
- Dimension 1 indexes neurons in groups of P = 256 (the HD 520 maximum), padded with guarded work-items that exit immediately (`if (i >= batch || j >= m) return;`). Padding is required because OpenCL's local work-group sizes must divide the global sizes exactly.

```c
// per work-item (i, j):
acc = bias[j];
for (k = 0; k < n; ++k)
    acc += x[i*n + k] * wt[k*m + j];
y[i*m + j] = acc;
```

**Parallelism exposed:** b·m independent dot products, each of length n. For b = 1024, m = 128: 131 072 concurrent work-items across 24 EUs — finally enough occupancy for the device to hide memory latency, which was exactly what the single-work-group kernel of v0.2 could not do.

**Arithmetic intensity — the honest number.** Per output element: 2n FLOP for 8n bytes read (n floats of X + n of Wᵀ). Intensity ≈ 0.25 FLOP/byte. GPU roofs require tens of FLOP/byte to reach compute-bound operation; at 0.25, this kernel is *profoundly* memory-bound: every operand byte is fetched from memory once and used once. The fix — forcing reuse through `__local`-memory tiling (each X-tile and W-tile loaded once per work-group, reused P times) — raises intensity by a factor of P/2 ≈ 128. **That is precisely the v0.5 stage.** v0.3 ships the naive kernel deliberately: the baseline against which v0.5's optimization is measured.

---

## 4. Fixed-cost amortization — the stage's central model

Model the end-to-end batched forward pass:

```
T(b) ≈ F + c·b·m·n          F = fixed per-launch cost (≈ 95 µs measured in v0.2)
```

Per-sample cost:

```
T(b)/b = F/b + c·m·n   →   0 as b → ∞ (relative to the compute term)
```

Batching converts the regime from **latency-bound** (fixed cost dominates; more samples can't help) to **throughput-bound** (cost strictly proportional to work). Two design corollaries implemented in this stage:

1. **Resident-data API.** Like v0.2, the class separates `upload_batch()` + `forward_resident()` from the end-to-end `forward()`: the benchmark isolates transfer from compute, and a future training loop can upload the batch once and reuse it.
2. **Persistent buffers.** Input/output/weight buffers are allocated once (for a `max_batch`) and reused — allocation is part of the fixed cost being amortized away.

The remaining question the benchmark answers empirically: at what b does the GPU's compute term overtake the CPU's? (Spoiler from the measured table: between one and two orders of magnitude of speedup at b = 1024 — for the naive, un-tiled kernel.)

---

## 5. The CPU reference: one class, verified two ways

`PerceptronLayer` (CPU) is the reference for `GPUPerceptronLayer` (GPU), and is itself verified against v0.1's `Perceptron`:

1. **Hand-computed check.** A 2-input, 2-neuron layer on a 2-sample batch with integer weights — all four outputs computed by hand and pinned in the test suite.
2. **Consistency check.** A layer with m = 1 neuron must agree, sample by sample, with a standalone `Perceptron` carrying the same weights — proving "a layer is perceptrons in parallel" as an executable statement, not a slogan.
3. **GPU parity.** Random weights/inputs across (b, n, m) ∈ {(1,16,8), (4,64,16), (16,256,64), (64,4096,128)}: pre-activations agree within the tolerance of §2, both activations agree elementwise, and resident vs. end-to-end paths agree exactly.

Training is still CPU-only (the reference stays adjacent to the code it verifies); backpropagation on device is v0.4.

---

## 6. Implementation notes (v0.3, C++17 + OpenCL 1.2 API)

| Decision | Choice | Rationale |
|---|---|---|
| Weight upload layout | transposed (n×m), transposed once on host | unit-stride inner loops on the device (§2) |
| NDRange | 2D (batch, padded neurons), work-group (1, P) | one work-item per output; padding + in-kernel guard for divisibility |
| Bias | fused into the accumulator (`acc = bias[j]`) | one add per output instead of a separate pass |
| Activation | applied on the host after readback | keeps the kernel a pure GEMM; elementwise fusion deferred to v0.5 discussion |
| Buffers | persistent, sized by `max_batch` | allocation is fixed cost; §4 |
| Batch argument | `clSetKernelArg` per launch | trivial cost; keeps one compiled kernel for all batch sizes |
| Tolerance | 10⁻³ relative + 10⁻⁴ absolute | §2: same summation order; absorbs FMA contraction |

---
