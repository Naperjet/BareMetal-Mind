# v0.2 — Forward Pass in OpenCL

> The same arithmetic as v0.1 (`z = wᵀx + b`), executed on a GPU: an OpenCL C reduction kernel, hand-written RAII wrappers over the raw OpenCL C API, a runtime-loaded and JIT-compiled kernel, GPU-vs-CPU correctness verification, and a three-regime benchmark harness.
>
> This folder is **self-contained and buildable** — stage 2 of 7 of **BareMetalMind**, a neural-network framework built on the bare metal (see `../README.md`). The CPU implementation of v0.1 is retained verbatim as the reference.

---

## Abstract

v0.2 introduces the execution model that every later stage builds on: work-items, work-groups, `__local` memory, barriers, buffers, and the host-side plumbing (platform → device → context → queue → program → kernel). The forward pass is computed by a single-work-group tree reduction; the CPU path remains the reference implementation, and every GPU numerical claim in the test suite is checked against it.

The headline result is deliberately honest: for a single-perceptron forward pass the GPU **loses** to the CPU at every tested size end-to-end, because fixed per-call overhead (≈ 95 µs on this driver stack) dominates one dot product. The benchmark isolates *why* — separating kernel execution time from transfer time — and thereby quantifies the design rule that shapes v0.3–v0.5: **keep data resident on the device and amortize transfers over large batches**.

The full treatment — platform model, reduction analysis, memory-movement physics, floating-point error bounds, and timing methodology — is in **[EXPLANATION.md](EXPLANATION.md)**.

---

## Theory summary

**Kernel.** One work-group of P = 256 work-items (the HD 520 maximum, rounded down to a power of two):

1. *Strided accumulation*: item `gid` sums every P-th product — `acc = Σ w[i]·x[i]` for `i = gid, gid+P, …` (O(n/P) MACs per item).
2. *Tree reduction in `__local` memory*: `log₂P = 8` barrier-separated halving steps produce the group total; item 0 adds the bias and writes `z`.

**Correctness without bitwise equality.** Floating-point addition is non-associative; CPU (sequential) and GPU (tree) summation orders round differently. The forward-error bound `|ẑ − z| ≤ γₙ·Σ|wᵢxᵢ|` with `γₙ ≈ n·u` (binary32, u ≈ 1.2×10⁻⁷) justifies the test tolerance of **10⁻³ relative to Σ|terms|** — loose enough for reordering, tight enough to catch structural bugs.

**Cost model.** `T_total(n) ≈ T_upload(n) + T_launch + T_kernel(n) + T_readback + T_sync`, with only the upload and kernel terms scaling in n. For small n the constants dominate; for large n the 2n-float transfer traffic competes with compute — the dot product is memory-bound, not compute-bound.

**Methodology.** Host wall-clock (`steady_clock`) and device event profiling (`clGetEventProfilingInfo`) both reported as **medians after warmup** — the latency distribution is right-skewed, and the median is robust to its tails.

---

## Architecture

```
v0.2/
├── EXPLANATION.md              full treatment (platform model, reduction, numerics)
├── README.md                   this file
├── CMakeLists.txt              CMake ≥ 3.10, C++17, find_package(OpenCL)
├── kernels/
│   └── forward.cl              the kernel, loaded and JIT-compiled at runtime
├── src/
│   ├── perceptron.h/.cpp       CPU reference (v0.1, + public preactivation())
│   ├── dataset.cpp             unchanged from v0.1
│   ├── gpu_perceptron.h/.cpp   GPUPerceptron: device-resident forward pass
│   ├── benchmark.h/.cpp        median-after-warmup timing harness
│   └── ocl/                    raw OpenCL C API wrapped in RAII
│       ├── ocl.h/.cpp          error decoding: cl_int → std::runtime_error
│       ├── context.h/.cpp      platform/device discovery, context + profiling queue
│       ├── buffer.h/.cpp       cl_mem RAII (non-copyable, movable)
│       └── kernel.h/.cpp       program build (with log surfacing), kernel, enqueue
├── tests/perceptron_tests.cpp  9 CPU tests + GPU-parity tests (skipped gracefully if no device)
└── examples/perceptron_demo.cpp  device info, correctness, benchmark, CPU training demo
```

**Wrapper design** (raw C API + RAII, per the project's stated approach): each class owns exactly one handle, releases it in the destructor, is non-copyable and movable. `clBuildProgram` failures surface the driver's build log verbatim. The queue is created with `CL_QUEUE_PROFILING_ENABLE` for event-based device timing.

### How it works — the host ↔ device pipeline

```mermaid
flowchart TD
    subgraph HOST["Host (CPU)"]
        A["load kernels/forward.cl"] --> B["clBuildProgram — JIT at runtime"]
        B --> C["create buffers: w (read-only), x (read-only), z (write-only)"]
        C --> D["clEnqueueWriteBuffer: upload x"]
        D --> E["clEnqueueNDRangeKernel: 1 work-group, P = 256"]
        E --> F["clEnqueueReadBuffer: read z (blocking)"]
        F --> G["apply activation on host: y = f(z)"]
    end
    subgraph DEV["Device — Intel HD Graphics 520, 24 EUs"]
        D2["work-item gid: strided accumulation<br/>acc = Σ w[gid + k·P]·x[gid + k·P]"] --> E2["barrier → tree reduction in __local memory<br/>log₂(256) = 8 halving steps"]
        E2 --> F2["item 0: z = total + bias → z buffer"]
    end
    E -. "kernel executes" .-> D2
    F2 -. "z ready" .-> F
```

Solid edges: control flow on the host. Dotted edges: the two points where host and device synchronize (kernel completion gates the readback). The benchmark separates exactly this pipeline into its three cost regimes (CPU / GPU end-to-end / GPU kernel-only).

---

## Build & Run

Requires an OpenCL runtime: `sudo apt-get install -y ocl-icd-opencl-dev intel-opencl-icd clinfo` (or any vendor ICD / PoCL as CPU fallback).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

./build/perceptron_tests     # CPU tests always run; GPU tests skip if no device
./build/perceptron_demo
ctest --test-dir build
```

---

## Results

Measured on Intel HD Graphics 520 (24 EUs, OpenCL 3.0 NEO driver 23.43), GCC, Release build.

**Test suite.** All 9 CPU tests pass (v0.1 regression: hand-computed forward passes and single updates). GPU parity tests pass across n ∈ {1, 16, 255, 256, 1000, 4096}: preactivation, activated forward, and thresholded prediction all agree with the CPU within tolerance, for both activations.

**Correctness** (n = 4096, seeded random weights/inputs):

```
z_cpu = 11.65, z_gpu = 11.65
relative error vs sum|terms|: 1.59e-08   (tolerance 1e-3)
```

The observed error is ~10⁵× tighter than the bound — the bound is worst-case; typical cancellation-free sums round far better.

**Benchmark** (median of 30 after 5 warmups, microseconds):

```
         n        CPU    GPU e2e  GPU kernel
       16       0.129        95.6        11.3
      256       0.909          99        11.6
     4096        9.72         102          18
    65536         217         287         126
  1048576    2.21e+03    4.65e+03    2.41e+03
```

**Four findings, and where they lead:**

1. **Fixed overhead dominates small n.** CPU: 0.13 µs at n=16; GPU end-to-end: 95.6 µs — a ~740× deficit entirely attributable to driver/queue/transfer constants. A single dot product can never amortize this.
2. **The kernel-only floor is ~11 µs** even for trivial n: launch latency + local-memory reduction latency on the integrated GPU. This is the per-launch cost every later kernel pays.
3. **Data residency is the lever.** At n=65536 the kernel-only time (126 µs) already beats the CPU (217 µs), yet end-to-end still loses (287 µs): transfers cost more than compute. Keeping inputs resident (as `GPUPerceptron::forward_z_resident` does) flips the comparison — the basis of the v0.3+ batch design.
4. **One work-group does not scale.** At n=1M, 256 items striding 4096 MACs each fall behind even the scalar CPU loop (2.41 ms vs 2.21 ms): the reduction width P=256 is the bottleneck on a 24-EU device. Scaling requires many work-groups — i.e., processing many inputs at once. **That is precisely v0.3 (batch processing), where the operation becomes a GEMM.**

---

## Advantages & disadvantages vs. the conventional approach

"Conventional" means delegating GPU compute to a framework — e.g. `x @ w` in PyTorch on CUDA, or a vendor-optimized GEMM — where the kernel, its launch, and its data movement are all invisible.

### Advantages of this implementation

| Advantage | Why it matters |
|---|---|
| Vendor neutrality | the same code runs on Intel, AMD, NVIDIA GPUs and CPUs via OpenCL — no CUDA lock-in |
| Measured, not assumed | the benchmark quantifies the launch overhead (≈ 11 µs) and transfer costs that frameworks hide |
| Owned plumbing | RAII wrappers over the raw C API give precise control of buffers, queue, and profiling |
| Runtime kernel compilation | edit `forward.cl` and rerun without recompiling C++; driver build logs surface verbatim |
| Honest performance narrative | understanding *why* the GPU loses at small n is worth more than an unexplained speedup |

### Disadvantages

| Disadvantage | Mitigation / roadmap hook |
|---|---|
| Kernel throughput far below vendor-tuned GEMM libraries | tiling + vectorization in v0.5 |
| Parallelism capped at one work-group (256 items) | multi-work-group batch processing in v0.3 |
| Verbose boilerplate compared to `import torch` | deliberate: the plumbing is the lesson; the RAII wrappers amortize it |
| First-launch JIT cost; driver-dependent behavior | warmup runs in the benchmark harness |
| float32 reduction reordering → bitwise comparison impossible | bound-based 10⁻³ tolerance (EXPLANATION.md §5) |

---

## Limitations & next steps

- **Single input vector per kernel** — no batching; the GPU sits idle at n ≤ 4096. → v0.3.
- **One work-group** — parallelism capped at 256 items. → v0.3 (multi-work-group GEMM shape).
- **Forward pass only on device** — training still CPU. → v0.4 (backprop kernels).
- **Naive reduction** — no vectorized loads, no work-item coalescing analysis. → v0.5 (shared-memory optimization).

---


Key sources: Khronos OpenCL 1.2/3.0 specifications; AMD APP SDK OpenCL Programming Guide (optimization chapters); Higham (2002) on summation error; Amdahl (1967).
