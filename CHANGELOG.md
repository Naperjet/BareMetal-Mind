# Changelog

All notable changes to this project are documented in this file. Versions follow the project roadmap.

## [v0.1] - Single Perceptron in C++

### Added

- 'Perceptron' class ('p1::Perceptron'): 'forward' / 'predict' / 'train' / 'loss' / 'accuracy', with **Step** and **Sigmoid** activations and seeded, reproducible initialization.
- Both learning rules: classic perceptron rule (step) and gradient descent with `δ = (t − y)·y(1−y)` (sigmoid)
- Dataset generators: linearly separable Gaussian blobs ('make-blobs') and canonical non-separable XOR task ('make-xor)
- Assert based test suite with forward-pass and single update checks pinned to 1e-4
- Demo binary ('examples/perceptron_demo.cpp) with per-epoch training logs
- 'v0.1/EXPLANATION.md': ull mathematical treatment — model, empirical-risk framing, both rules derived, Novikoff convergence bound with proof sketch, SGD vs. batch-GD discussion, control-theoretic (LMS / adaptive-gain) interpretation

### Results (measured, seed-fixed)

- Sigmoid + SGD: 100% train/test accuracy on separable blobs; loss 0.0015 → 0.0001 over 20 epochs
- Step + perceptron rule: converges within epoch 1; weights freeze afterwards (Novikoff bound in action)
- XOR: plateaus at 53.25% after 50 epochs — chance level; the motivating cliff for the full MLP (v0.4)

## [v0.2] — Forward Pass in OpenCL

### Added

- OpenCL execution layer over the raw C API, wrapped in own RAII classes (`p1::ocl::Context/Buffer/Kernel`): platform/device discovery, context + profiling-enabled queue, `cl_mem` lifetime, runtime kernel compilation from `kernels/forward.cl` with driver build-log surfacing
- `forward_dot` kernel: single-work-group (P = 256) strided accumulation + `__local` tree reduction for `z = wᵀx + b`
- `GPUPerceptron`: device-resident forward pass with upload/kernel/readback phases and event-profiled kernel timing
- Benchmark harness: median-after-warmup host wall-clock + device event profiling; CPU vs GPU-end-to-end vs GPU-kernel-only across five sizes
- GPU-parity tests (n ∈ {1…4096}, both activations) against the unchanged CPU reference, with graceful skip when no device is present
- `v0.2/EXPLANATION.md`: platform/ICD model, NDRange and reduction analysis, memory-movement physics, IEEE-754 summation error bounds, timing methodology

### Results (measured on Intel HD Graphics 520, OpenCL 3.0 NEO)

- GPU-vs-CPU correctness: relative error 1.6e-08 at n = 4096 (tolerance 1e-3, per forward-error analysis)
- Fixed per-call overhead ≈ 95 µs end-to-end; kernel-only floor ≈ 11 µs — CPU wins for a single perceptron at every size (honest result)
- Kernel-only first beats CPU at n = 65536 (126 µs vs 217 µs) while end-to-end still loses to transfers → data residency is the design lever
- Single-work-group parallelism saturates at large n (2.41 ms vs CPU 2.21 ms at n = 1M) → motivates multi-work-group batch processing (v0.3)

## [v0.3] — Batch Processing (Multiple Perceptrons in Parallel)

### Added

- `PerceptronLayer` (CPU reference): m neurons sharing one input, batched forward `Y = X·Wᵀ + b`, verified against v0.1's `Perceptron` via the executable identity *a 1-neuron layer ≡ a standalone Perceptron*
- `GPUPerceptronLayer`: 2D-NDRange batch kernel (`kernels/batch_forward.cl`), one work-item per output element, work-groups (1, P=256), padded + guarded; weights uploaded transposed (n×m) for unit-stride inner loops
- Persistent device buffers sized by `max_batch`; resident-data API (`upload_batch` + `forward_resident`) separated from end-to-end `forward`
- `Kernel::enqueue_2d` RAII wrapper extension
- Batch-parity tests across (b, n, m) ∈ {(1,16,8), (4,64,16), (16,256,64), (64,4096,128)} for both activations
- Two benchmarks: fixed-cost amortization across b ∈ {1, 64, 256, 1024} and neuron scaling across m ∈ {1, 8, 64, 512}
- `v0.3/EXPLANATION.md`: GEMM identity, layout analysis, arithmetic intensity (0.25 FLOP/byte), amortization model

### Results (measured on Intel HD Graphics 520, OpenCL 3.0 NEO)

- Batch correctness: 8192 outputs, max |error| 3.2e-05, tolerance budget used 5.2%
- GPU crosses over: loses at b=1 (2.2 vs 1.05 µs), wins 8.9× at b=64, 10.1× at b=1024 (n=1024, m=128)
- Per-sample end-to-end cost amortizes 19× (2 200 → 114 ns) while CPU per-sample cost stays flat
- Neuron width nearly free on GPU: m 1→512 costs 21× (CPU pays 322×); GPU wins from m=8
- Kernel is memory-bound by design (naive GEMM baseline) → tiling is v0.5's measured target

