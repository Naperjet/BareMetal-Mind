# How the OpenCL Forward Pass Works — v0.2

*Version:* v0.2 — Forward pass in OpenCL

*Audience:* written for a control systems engineer transitioning from MATLAB to C++/GPU computing.

*Prerequisite:* [`v0.1/EXPLANATION.md`](../v0.1/EXPLANATION.md) — the arithmetic (§2, §5) is unchanged; this stage changes only *where* and *how* it executes.

---

## 1. What v0.2 adds

The forward pass `z = wᵀx + b` is computed on the GPU as an OpenCL kernel, wrapped by hand-written RAII classes over the raw OpenCL C API, and measured against the CPU reference with a benchmark harness. The CPU path remains, unchanged, as the **reference implementation** — the correctness strategy of the whole project.

Two honest expectations before the numbers:

- For a *single* perceptron with small n, the GPU will **lose** to the CPU: one dot product cannot amortize the fixed cost of reaching the device. The benchmark exists to show exactly where the crossover lies.
- The interesting physics of this stage is not compute — it is **memory movement and launch overhead**. That physics dictates the design of every later stage.

---

## 2. The OpenCL platform model

OpenCL is an industry standard for heterogeneous computing. Its runtime is layered:

```
application code (this project)
    → OpenCL C API (cl.h)                what we call
    → ICD loader (libOpenCL.so)          the dispatcher, vendor-neutral
    → vendor ICD (Intel(R) OpenCL Graphics NEO)   the actual implementation
    → GPU (Intel HD Graphics 520, 24 EUs)
```

*ICD* = Installable Client Driver: the loader discovers every installed vendor runtime through `/etc/OpenCL/vendors/*.icd` files, and `clGetPlatformIDs` enumerates them. On the development machine there is exactly one platform (Intel NEO, OpenCL 3.0 driver — which implements the OpenCL 1.2 API surface this project targets, `CL_TARGET_OPENCL_VERSION = 120`).

The object hierarchy the code manages:

| Object | Created by | Role | Lifetime owner in this project |
|---|---|---|---|
| platform / device | enumerated | identifies the hardware | `ocl::Context` (discovery) |
| context | `clCreateContext` | groups device + memory visibility | `ocl::Context` |
| command queue | `clCreateCommandQueue` | orders all work; created with `CL_QUEUE_PROFILING_ENABLE` | `ocl::Context` |
| buffer | `clCreateBuffer` | device-visible memory region | `ocl::Buffer` |
| program / kernel | `clCreateProgramWithSource` → `clBuildProgram` → `clCreateKernel` | compiled kernel code | `ocl::Kernel` |
| event | enqueues with `CL_QUEUE_PROFILING_ENABLE` | profiling / synchronization | benchmark, released manually |

Every `clCreate*`/`clRetain*` has a matching `clRelease*` — the raw C API is manual resource management, which is precisely why the wrapper classes exist.

### 2.1 Why RAII over the raw C API

Each wrapper owns exactly one OpenCL handle, releases it in the destructor, is non-copyable (two owners would double-release), and movable (ownership transfer). This is C++ **RAII**: resources tied to object lifetime, exceptions safe. `ocl::check(cl_int, const char*)` converts every non-`CL_SUCCESS` return into a `std::runtime_error` carrying the decoded error name — the C API reports errors as return codes, and silently ignoring them is the classic OpenCL failure mode.

The kernel source lives in `kernels/forward.cl`, **loaded and compiled at runtime** (`clCreateProgramWithSource`): kernels can be edited and re-run without recompiling C++, and on failure the driver's build log is fetched (`clGetProgramBuildInfo`, `CL_PROGRAM_BUILD_LOG`) and reported verbatim.

---

## 3. The execution model: NDRange, work-groups, reduction

A kernel launch defines an **NDRange** — a grid of *work-items* (the GPU's threads), partitioned into *work-groups*. The HD 520 exposes a maximum work-group of 256 items; the benchmark kernel uses exactly one work-group of 256 items, `P = 256`:

```
work-items:  [0] [1] [2] ... [255]        one work-group, P = 256
```

Computing one dot product with P workers requires two phases:

**Phase 1 — strided accumulation.** Work-item `gid` sums every P-th product:

```
acc = Σ_{i = gid, gid+P, gid+2P, …} w[i]·x[i]        (≈ n/P MACs per work-item)
```

**Phase 2 — tree reduction in `__local` memory.** The P partial sums live in per-work-group scratch (local memory — small, on-device, fast). Pairwise halving:

```
step 0:  s[l]     += s[l + 128]     for l < 128       (128 active)
step 1:  s[l]     += s[l + 64]      for l < 64        (64 active)
…
step 7:  s[0]     += s[1]                             (1 active → the total)
```

`log₂P = 8` steps; `barrier(CLK_LOCAL_MEM_FENCE)` between steps makes the partial writes visible to the whole group (work-group-scope synchronization — this is the *only* synchronization primitive a work-item has). Work-item 0 adds the bias and writes `z`.

**Cost model.** With P work-items and n inputs: compute is O(n/P) per item plus O(log P) reduction steps; hardware executes the P items in parallel across the device's execution units. The step sum: `log₂P + 1` barriers. This same pattern — data-parallel map, then local-memory tree reduction — is the atom from which GEMM (v0.3–v0.5) is composed.

Why a tree and not a serial sum by work-item 0? Serial: 255 dependent adds by one worker ≈ 255 memory round-trips. Tree: 8 parallel steps. The difference is one order of magnitude in latency for this shape — and, more importantly, the tree is the pattern that scales to thousands of work-groups in later stages.

---

## 4. The physics of this stage: memory movement and launch overhead

For a discrete GPU, every `clEnqueueWriteBuffer`/`clEnqueueReadBuffer` crosses PCIe (≈ 5–10 µs latency each way) and every kernel launch adds queue overhead (a few µs). For an **integrated GPU** such as the HD 520, "device memory" is the same physical DRAM as the host — transfers are driver-managed copies rather than PCIe transactions, but the per-call software overhead remains. Either way, three fixed costs dominate small problems:

```
T_total(n) ≈ T_upload(n) + T_launch + T_kernel(n) + T_readback + T_sync
```

with `T_upload ∝ n`, `T_kernel(n) ∝ n/P · t_MAC`, and the rest roughly constant. Consequences:

1. For small n, the constants dominate → CPU wins. This is the honest result the benchmark reports.
2. For large n, upload+readback (2n floats) competes with the compute itself → the dot product becomes **memory-bound**, not compute-bound.
3. The engineering conclusion, and the design rule for v0.3+: **keep data resident on the device** and amortize transfers over batches of work. The benchmark therefore measures three regimes: CPU, GPU end-to-end (with transfers), GPU kernel-only (data resident).

**Amdahl's shadow.** Even if the kernel were infinitely fast, the serial overhead (upload, launch, readback) would bound the speedup at `T_serial/(T_serial + 0)` — infinite, unless the parallel fraction dominates. The benchmark quantifies the parallel fraction for each n.

---

## 5. Floating-point correctness: why bitwise equality is impossible

Floating-point addition is **not associative**: `(a + b) + c ≠ a + (b + c)` in general. The CPU reference sums sequentially (n−1 dependent adds, order fixed); the GPU reduces as a tree (order entirely different). Different summation orders → different rounding → different results, *by design of IEEE-754*, not by bug.

The standard forward-error analysis bounds it. With unit roundoff u ≈ 1.19×10⁻⁷ (binary32), a sequential sum of n terms satisfies (Higham, *Accuracy and Stability of Numerical Algorithms*):

```
|ẑ − z| ≤ γₙ · Σ|wᵢxᵢ|,      γₙ = n·u / (1 − n·u)
```

and a depth-d tree reduction tightens the bound to roughly γ_d (d ≈ log₂P + n/P per worker). For n = 4096: γ₄₀₉₆ ≈ 4.9×10⁻⁴ relative to Σ|terms| — so the tests compare GPU against CPU with a **relative tolerance of 10⁻³**, which is loose enough to absorb reordering and tight enough to catch real bugs (an indexing error produces O(1) disagreement). Bitwise comparison would fail here for the right reasons; tolerance comparison is the *correct* verification methodology for floating-point parallel code.

---

## 6. Timing methodology

Two clocks, two distributions:

- **Host wall-clock** (`std::chrono::steady_clock` around enqueue + wait): measures what the *application* experiences, including all runtime overhead.
- **Device event profiling** (`clGetEventProfilingInfo`, `CL_PROFILING_COMMAND_START/END`): nanosecond timestamps taken on the device itself; isolates pure kernel execution from queue latency.

Both need **warmup** runs (driver JIT compilation, page mapping, clock ramp-up) and enough samples to be robust; the **median** is reported because the latency distribution is right-skewed with heavy tails (scheduler interruptions, driver housekeeping) — the mean chases outliers, the median does not.

---

## 7. What stays CPU (and why)

Training (the learning rules of v0.1 §5) remains on the CPU in v0.2. Only the forward pass — the embarrassingly parallel part — is ported. This is deliberate: it establishes the CPU reference *adjacent to* the GPU implementation inside the same test binary, so every GPU numerical claim is checked against a reference that never moves. Training moves to the device in v0.4, once backpropagation kernels exist.

---

## 8. Implementation notes (v0.2, C++17 + OpenCL 1.2 API)

| Decision | Choice | Rationale |
|---|---|---|
| API binding | raw OpenCL C API + own RAII wrappers (`ocl::Context/Buffer/Kernel`) | Plumbing stays visible and owned; no hidden C++ bindings layer |
| API surface | `CL_TARGET_OPENCL_VERSION = 120` | Maximum portability; 3.0 drivers implement 1.2 fully |
| Kernel source | `kernels/forward.cl`, loaded at runtime | Edit-and-rerun without C++ rebuild; build logs surfaced on failure |
| Work-group size | min(device max, 256), rounded down to a power of two | Tree reduction requires a power-of-two group; 256 = HD 520 maximum |
| Queue | `CL_QUEUE_PROFILING_ENABLE` | Enables event-based device timing |
| GPU tests | skipped gracefully if no device | `Context::available()` probes without throwing; CPU tests still run everywhere |
| Tolerance | 10⁻³ relative, GPU vs CPU | §5: absorbs reduction reordering; catches structural bugs |
| Timing | host clock + device events, median after warmup | §6 |

---

