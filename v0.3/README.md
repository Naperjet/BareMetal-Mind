# v0.3 — Batch Processing (Multiple Perceptrons in Parallel)

> The layer is born: m perceptrons sharing one input, processing a batch of b input vectors in a single kernel launch. The operation becomes `Y = X·Wᵀ + b` — a GEMM, the exact primitive every deep-learning framework optimizes — here written from scratch on OpenCL, verified against the CPU, and measured across batch sizes and neuron counts.
>
> This folder is **self-contained and buildable** — stage 3 of 7 of **BareMetalMind**, a neural-network framework built on the bare metal (see `../README.md`). The v0.2 single-perceptron GPU path and the v0.1 CPU path are both retained.

---

## Abstract

v0.2 ended with a diagnosis: the GPU loses to the CPU on small problems because fixed per-call overhead cannot be amortized by a single dot product. v0.3 is the cure — *make the problem bigger in both dimensions*. A batch of b inputs through a layer of m neurons is one kernel launch doing b·m dot products of length n: the fixed cost divides by b, and the parallelism multiplies by b·m.

The measured consequence: the GPU goes from losing at b=1 to winning **8.9× at b=64 and 10.1× at b=1024** (n=1024, m=128) — with the naive, un-tiled kernel. Scaling neuron count is nearly free on the device (1.6 → 33 µs end-to-end for m = 1 → 512, while the CPU grows linearly).

The full treatment — the GEMM identity, memory-layout decisions, arithmetic-intensity analysis, and the amortization model — is in **[EXPLANATION.md](EXPLANATION.md)**.

---

## Theory summary

**The operation.** Inputs stacked as **X** (b×n), weights as **W** (m×n), biases **b** (m):

```
Y[i][j] = bias[j] + Σ_{k=0}^{n-1} X[i][k] · Wᵀ[k][j]        (Y ∈ ℝ^(b×m))
```

**Layout choice.** Weights are uploaded **transposed** (n×m) so the kernel's inner loop reads both operand streams with unit stride; the host pays the O(mn) transpose once, not per launch.

**Execution shape.** A 2D NDRange with one work-item per output element: global `(b, m̃)` (m̃ = m padded to a multiple of P = 256), work-groups `(1, P)`, guarded work-items exiting immediately. Parallelism: b·m independent dot products.

**Arithmetic intensity — the honest ceiling.** Per output element: 2n FLOP for 8n bytes fetched → ≈ 0.25 FLOP/byte. This kernel is profoundly memory-bound (GPU roofs need tens of FLOP/byte); every operand byte is used exactly once. `__local`-memory tiling raises intensity by ≈ P/2 — that is v0.5's entire agenda, and v0.3's naive kernel is its baseline.

**Amortization model.** `T(b) ≈ F + c·b·m·n`, so `T(b)/b = F/b + c·m·n` → batching converts a latency-bound regime into a throughput-bound one.

---

## Architecture

```
v0.3/
├── EXPLANATION.md              GEMM framing, layouts, intensity analysis
├── README.md                   this file
├── CMakeLists.txt              CMake ≥ 3.10, C++17, find_package(OpenCL)
├── kernels/
│   ├── forward.cl              v0.2 single-perceptron kernel (retained)
│   └── batch_forward.cl        the 2D-NDRange batch kernel
├── src/
│   ├── perceptron.h/.cpp       CPU: Perceptron (v0.1) + PerceptronLayer (new)
│   ├── dataset.cpp             unchanged
│   ├── gpu_perceptron.h/.cpp   v0.2 single-perceptron GPU path (retained)
│   ├── gpu_batch_layer.h/.cpp  GPUPerceptronLayer: persistent buffers, 2D launch
│   ├── benchmark.h/.cpp        median-after-warmup timing harness
│   └── ocl/                    RAII wrappers (+ Kernel::enqueue_2d)
├── tests/perceptron_tests.cpp  11 CPU tests + GPU batch-parity tests
└── examples/perceptron_demo.cpp  device info, batch correctness, two benchmarks
```

### How it works — the batched inference pipeline

```mermaid
flowchart TD
    subgraph HOST["Host (CPU)"]
        A["build batch_forward kernel; upload Wᵀ (n×m) + bias once"] --> B["persistent buffers sized by max_batch"]
        B --> C["clEnqueueWriteBuffer: upload X (b×n)"]
        C --> D["set batch arg; clEnqueueNDRangeKernel<br/>global (b, m̃), local (1, 256)"]
        D --> E["clEnqueueReadBuffer: read Y (b×m, blocking)"]
        E --> F["apply activation on host"]
    end
    subgraph DEV["Device — one work-item per output element"]
        G["work-item (i, j): acc = bias[j]"] --> H["for k = 0 … n-1:<br/>acc += x[i·n+k] · wᵀ[k·m+j]"]
        H --> I["y[i·m+j] = acc"]
    end
    D -. "b·m work-items in flight" .-> G
    I -.-> E
```

### The 2D NDRange grid

```
                j = neuron index (m columns, padded to a multiple of P = 256)
            ┌───────────────────────────────────────────────┐
  i =       │ (0,0)   (0,1)   …   (0,m-1)  ┊   guarded      │   each cell = one work-item:
 batch      │ (1,0)   (1,1)   …            ┊   (returns     │   Y[i][j] = bias[j] + Σₖ X[i][k]·Wᵀ[k][j]
 index      │   ⋮                           ┊   immediately) │   work-group = P cells along a row
 (b rows)   └───────────────────────────────────────────────┘
```

---

## Build & Run

Requires an OpenCL runtime (see v0.2): `sudo apt-get install -y ocl-icd-opencl-dev intel-opencl-icd clinfo`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

./build/perceptron_tests     # 11 CPU tests + GPU batch parity (skips if no device)
./build/perceptron_demo
ctest --test-dir build
```

---

## Results

Measured on Intel HD Graphics 520 (24 EUs, OpenCL 3.0 NEO driver 23.43), GCC, Release build.

**Test suite.** All 11 CPU tests pass — including a hand-computed 2×2 layer on a 2-sample batch, and the executable identity *a 1-neuron layer ≡ a standalone Perceptron* over 20 random inputs. GPU batch-parity tests pass across (b, n, m) ∈ {(1,16,8), (4,64,16), (16,256,64), (64,4096,128)} for both activations, and resident vs end-to-end paths agree.

**Correctness** (b=64, n=4096, m=128 → 8192 outputs):

```
max |error|: 3.24e-05,  max tolerance budget used: 0.052  (limit 1.0)
```

**Benchmark 1 — amortizing fixed cost** (n=1024, m=128; median, µs):

```
       b          CPU     GPU e2e   GPU kernel   per-sample CPU  per-sample e2e
      1    1.05e+03      2.2e+03        2e+03        1.05e+03         2.2e+03
     64    7.21e+04     8.06e+03     4.69e+03        1.13e+03             126
     256    2.82e+05      3.3e+04     1.78e+04         1.1e+03             129
    1024    1.18e+06     1.17e+05     6.18e+04        1.15e+03             114
```

**Benchmark 2 — scaling neuron count** (n=1024, b=64; median, µs):

```
       m          CPU     GPU e2e   GPU kernel
      1         910     1.55e+03     1.16e+03
      8    4.13e+03     2.75e+03     1.44e+03
      64    3.76e+04     4.44e+03     2.29e+03
     512    2.93e+05     3.34e+04     1.94e+04
```

**Five findings:**

1. **The crossover is real and early.** At b=1 the GPU loses (2.2 µs vs 1.05 µs); from b=64 it wins 8.9×, growing to 10.1× at b=1024. Batching did exactly what the v0.2 model predicted.
2. **Per-sample cost amortizes 19×** (2 200 → 114 ns end-to-end) while the CPU's per-sample cost stays flat at ≈ 1.1 µs — the CPU is linear in b; the GPU is not, once the fixed cost is divided away.
3. **Neuron width is nearly free on the device.** 512× the neurons cost the GPU 21× in time (1.55 → 33.4 µs e2e) — parallelism absorbs most of the growth; the CPU pays linearly (322×). GPU wins from m=8 upward.
4. **"Fixed" cost is kernel-shape dependent.** v0.2's barrier-heavy reduction kernel paid ≈ 95 µs end-to-end; v0.3's barrier-free 2D kernel pays ≈ 2 µs on the same device. The fixed cost is not one number — it is a property of the kernel, which is why per-kernel event profiling exists.
5. **The naive kernel is memory-bound, as designed.** GPU kernel time scales linearly with b·m·n (0.25 FLOP/byte); vendor GEMMs beat this by forcing operand reuse through `__local` tiling. **v0.5 will quantify exactly that gain against this baseline.**

---

## Advantages & disadvantages vs. the conventional approach

"Conventional" means `nn.Linear` in PyTorch (or oneDNN/cuBLAS GEMM behind any framework), where batching, buffers, and launch strategy are managed invisibly.

### Advantages of this implementation

| Advantage | Why it matters |
|---|---|
| The amortization model is executable | you can see (and measure) exactly where the fixed cost divides by b — the core economic fact of GPU inference |
| Vendor-neutral GEMM you wrote and verified | runs on Intel/AMD/NVIDIA/CPU via OpenCL; correctness argued from error bounds, not trust |
| Resident-data API mirrors real inference engines | `upload_batch` + `forward_resident` is the pattern every production system uses to hide transfer cost |
| Per-launch profiling discipline | every design claim in the README is a measured number, not a citation |

### Disadvantages

| Disadvantage | Mitigation / roadmap hook |
|---|---|
| 0.25 FLOP/byte — orders of magnitude below MKL/cuBLAS GEMM efficiency | `__local` tiling + vectorization in v0.5 |
| No work-group autotuning across devices | P=256 heuristic; v0.5 revisits with measurements |
| Inference only — training is still CPU | backprop kernels in v0.4 |
| Fixed `max_batch` at construction | real engines use allocation pools; acceptable for the roadmap scope |
| Activation on host (separate pass over Y) | elementwise fusion into kernels, discussed in v0.5 |

---

## Limitations & next steps

- **Forward pass only on device** — training (backprop) remains CPU. → v0.4.
- **Naive GEMM** — no tiling, no reuse, 0.25 FLOP/byte. → v0.5.
- **No multi-layer structure** — one layer at a time; the full MLP composes layers. → v0.4.
- **CPU training is the bottleneck of the roadmap** — v0.4 ports the δ signal and gradient GEMMs to kernels.

---
