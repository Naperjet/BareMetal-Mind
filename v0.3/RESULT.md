# RESULTS — v0.3 — Batch Processing (Multiple Perceptrons in Parallel)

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

CPU tests passed (11).
GPU tests passed (device: Intel(R) HD Graphics 520).
```

## 4. Demo output (captured 2026-11-01)

```text
v0.3 - Batch Processing (Multiple Perceptrons in Parallel)

=== OpenCL device ===
  platform: Intel(R) OpenCL Graphics
  device:   Intel(R) HD Graphics 520 (OpenCL 3.0 NEO , driver 23.43.027642)
  compute units: 24, max work-group: 256

=== GPU vs CPU batch correctness (b=64, n=4096, m=128) ===
  outputs compared: 8192, max |error|: 3.24e-05, max tolerance budget used: 0.052 (limit 1.0)

=== Benchmark 1: amortizing fixed cost (n=1024, m=128) ===
       b          CPU     GPU e2e   GPU kernel   per-sample CPU  per-sample e2e
      1    1.16e+03     2.81e+03     2.01e+03        1.16e+03        2.81e+03
     64    7.65e+04     8.56e+03     4.73e+03         1.2e+03             134
    256    3.13e+05     3.15e+04     1.77e+04        1.22e+03             123
   1024    1.24e+06     1.07e+05      5.9e+04        1.21e+03             104

=== Benchmark 2: scaling neuron count (n=1024, b=64) ===
       m          CPU     GPU e2e   GPU kernel
      1         978     1.98e+03     1.16e+03
      8    5.11e+03     2.18e+03     1.24e+03
     64    3.98e+04     3.95e+03      2.3e+03
    512    3.27e+05      3.3e+04     1.87e+04

=== CPU reference training (unchanged) ===
  blobs (sigmoid):  train 100%, test 100% after 20 epochs
  blobs (step):     train 100% after 5 epochs
  XOR (m=1):        53.3% after 50 epochs - the v0.4 motivation stands
```

## 5. Notes on variance

The amortization pattern (per-sample GPU end-to-end cost falling ~20× from b=1 to b=1024 while CPU per-sample cost stays flat) reproduces on every run; absolute medians vary about ±10% with system state.

