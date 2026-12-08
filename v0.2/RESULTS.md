# RESULTS — v0.2 — Forward Pass in OpenCL

*Measured on the author's hardware. Every number below was produced by the exact steps in §2, on the date shown. The test suite prints its hardware block at startup, so any future run can be tied to the machine that produced it.*

## 1. Test environment

- CPU: Intel(R) Core(TM) i7-6600U CPU @ 2.60GHz (2 cores / 4 threads, Skylake)
- Memory: 16 GB
- OS: Linux Mint 22.3
- Compiler: GCC 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1), CMake 3.28.3, Release build (-O3)
- GPU: Intel(R) HD Graphics 520 (24 compute units, max work-group 256)
- OpenCL runtime: Intel(R) OpenCL Graphics, OpenCL 3.0 NEO driver 23.43.027642
- Capture date: 2026-11-01

## 2. How to reproduce these numbers

```bash
sudo apt-get install -y ocl-icd-opencl-dev intel-opencl-icd clinfo   # OpenCL runtime required
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/perceptron_tests | tee results_tests.txt
./build/perceptron_demo   | tee results_demo.txt
ctest --test-dir build
```

The test suite prints its **hardware block** at startup — every result in this file can be tied to the machine that produced it by comparing that block.

## 3. Test-suite output (captured 2026-11-01)

```text
=== Hardware ===
  CPU: Intel(R) Core(TM) i7-6600U CPU @ 2.60GHz
  logical cores: 4
  OpenCL platform: Intel(R) OpenCL Graphics
  OpenCL device:   Intel(R) HD Graphics 520 (OpenCL 3.0 NEO , driver 23.43.027642)
  compute units: 24, max work-group: 256

CPU tests passed (9).
GPU tests passed (device: Intel(R) HD Graphics 520).
```

## 4. Demo output (captured 2026-11-01)

```text
v0.2 - Forward pass in OpenCL

=== OpenCL device ===
  platform: Intel(R) OpenCL Graphics
  device:   Intel(R) HD Graphics 520 (OpenCL 3.0 NEO , driver 23.43.027642)
  compute units: 24, max work-group: 256

=== GPU vs CPU correctness (n = 4096) ===
  z_cpu = 11.65, z_gpu = 11.65
  relative error vs sum|terms|: 1.58948e-08 (tolerance 1e-3)

=== CPU vs GPU forward-pass benchmark (median, microseconds) ===
         n        CPU    GPU e2e  GPU kernel
       16        0.06        93.5        11.3
      256       0.794        97.3        11.7
     4096        12.9        90.7        18.7
    65536         159         276         135
  1048576     2.7e+03    4.34e+03    2.41e+03

=== Sigmoid + gradient descent on separable blobs ===
  epoch  1  loss 0.0015  accuracy 100.00%
  epoch  2  loss 0.0007  accuracy 100.00%
  epoch  3  loss 0.0005  accuracy 100.00%
  epoch  4  loss 0.0004  accuracy 100.00%
  epoch  5  loss 0.0003  accuracy 100.00%
  epoch  6  loss 0.0002  accuracy 100.00%
  epoch  7  loss 0.0002  accuracy 100.00%
  epoch  8  loss 0.0002  accuracy 100.00%
  epoch  9  loss 0.0002  accuracy 100.00%
  epoch 10  loss 0.0001  accuracy 100.00%
  epoch 11  loss 0.0001  accuracy 100.00%
  epoch 12  loss 0.0001  accuracy 100.00%
  epoch 13  loss 0.0001  accuracy 100.00%
  epoch 14  loss 0.0001  accuracy 100.00%
  epoch 15  loss 0.0001  accuracy 100.00%
  epoch 16  loss 0.0001  accuracy 100.00%
  epoch 17  loss 0.0001  accuracy 100.00%
  epoch 18  loss 0.0001  accuracy 100.00%
  epoch 19  loss 0.0001  accuracy 100.00%
  epoch 20  loss 0.0001  accuracy 100.00%
  weights: w = (1.07, 1.38), b = -0.00
  train accuracy: 100.00%
  test  accuracy: 100.00%

=== Step + perceptron rule on separable blobs ===
  epoch  1  loss 0.0000  accuracy 100.00%
  epoch  2  loss 0.0000  accuracy 100.00%
  epoch  3  loss 0.0000  accuracy 100.00%
  epoch  4  loss 0.0000  accuracy 100.00%
  epoch  5  loss 0.0000  accuracy 100.00%
  epoch  6  loss 0.0000  accuracy 100.00%
  epoch  7  loss 0.0000  accuracy 100.00%
  epoch  8  loss 0.0000  accuracy 100.00%
  epoch  9  loss 0.0000  accuracy 100.00%
  epoch 10  loss 0.0000  accuracy 100.00%
  epoch 11  loss 0.0000  accuracy 100.00%
  epoch 12  loss 0.0000  accuracy 100.00%
  epoch 13  loss 0.0000  accuracy 100.00%
  epoch 14  loss 0.0000  accuracy 100.00%
  epoch 15  loss 0.0000  accuracy 100.00%
  epoch 16  loss 0.0000  accuracy 100.00%
  epoch 17  loss 0.0000  accuracy 100.00%
  epoch 18  loss 0.0000  accuracy 100.00%
  epoch 19  loss 0.0000  accuracy 100.00%
  epoch 20  loss 0.0000  accuracy 100.00%
  weights: w = (0.13, 0.39), b = 0.10
  train accuracy: 100.00%
  test  accuracy: 100.00%

=== XOR: the failure case (CPU training) ===
  accuracy after 50 epochs: 53.25%
  XOR is not linearly separable: a single perceptron cannot learn it.
```

## 5. Notes on variance

The GPU end-to-end column (~90–100 µs at small n) drifts with driver/system state; kernel-only times are stable to a few percent. The stage's conclusions rest on the *differential* pattern (CPU wins small, GPU wins large, transfers dominate), which reproduces on every run.

