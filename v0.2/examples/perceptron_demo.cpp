#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "benchmark.h"
#include "gpu_perceptron.h"
#include "perceptron.h"

using p1::Activation;
using p1::Dataset;
using p1::Perceptron;

namespace
{
  void print_epoch(std::size_t epoch, float loss, float accuracy)
  {
    std::cout << " epoch " << std::setw(2) << epoch << " loss " << std::fixed
              << std::setprecision(4) << loss << " accuracy " << std::setprecision(2)
              << accuracy *100.0f << "%\n";
  }

  void run_blobs(Activation activation, const char* name, Dataset& train, Dataset& test, std::size_t epochs)
  {
    std::cout << "===== " << name << " on separable blobs =====\n";
    Perceptron p(2, activation, 0.1f, 42u);
    for (std::size_t e = 1; e <= epochs; ++e)
    {
      p.train(train, 1);
      print_epoch(e, p.loss(train), p.accuracy(train));
    }

    std::cout << " weights: w = (" << p.weights()[0] << ", " << p.weights()[1]
              << "), b = " << p.bias() << "\n";
    std::cout << " train accuracy: " << p.accuracy(train) * 100.0f << "%\n";
    std::cout << " test accuracy: " << p.accuracy(test) * 100.0f << "%\n\n";
  }

  void print_opencl_section()
  {
    p1::ocl::Context ctx;
    std::cout << "===== OpenCL device =====\n";
    std::cout << "  platform: " << ctx.platform_name() << "\n";
    std::cout << "  device:   " << ctx.device_name() << " (" << ctx.device_version()
              << ", driver " << ctx.driver_version() << ")\n";
    std::cout << "  compute units: " << ctx.xompute_units()
              << ", max work-group: " << ctx.max_work_group_size() << "\n\n";

    const std::size_t n = 4096;
    std::mt19937 rng(2024u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w(n), x(n);

    for (std::size_t i = 0; i < n; ++i)
    {
      w[i] = dist(rng);
      x[i] = dist(rng);
    }

    Perceptron cpu(n, Activation::Sigmoid, 0.1f, 1u);
    cpu.set_weights(w, 0.25f);
    p1::GPUPerceptron gpu(ctx, w, 0.25f, Activation::Sigmoid);

    float sum_abs = 0.0f;
    for (std::size_t i = 0; i < n; ++i)
    {
      sum_abs += std::fabs(w[i] * x[i]);
    }

    gpu.upload_input(x);
    const float z_cpu = cpu.preactivation(x);
    const float z_gpu = gpu.forward_z_resident();
    const float rel_err = std::fabs(z_gpu - z_cpu) / (1e-4f + sum_abs);

    std::cout << "===== GPU vs CPU correctness (n = " << n << ") =====\n";
    std::cout << std::setprecision(6) << " z_cpu = " << z_cpu << ", z_gpu = " << z_gpu << "\n";
    std::cout << " relative error vs sum |terms|: " << rel_err << " (tolerance 1e-3)\n\n";

    std::cout << "===== CPU vs GPU forward-pass benchmark (median, microseconds) =====\n";
    std::cout << "          n        CPU     GPU  e2e  GPU kernel\n";

    for (std::size_t size : {std::size_t(16), std::size_t(256), std::size_t(4096),
                             std::size_t(65536), std::size_t(1048576)})
    {
      std::mt19937 row_rng(static_cast<unsigned>(size));
      std::vector<float> row_w(size), row_x(size);
      for (std::size_t i = 0; i < size; ++i)
      {
        row_w[i] = dist(row_rng);
        row_x[i] = dist(row_rng);
      }

      Perceptron row_cpu(size, Activation::Sigmoid, 0.1f, 1u);
      row_cpu.set_weights(row_w, 0.25f);
      p1::GPUPerceptron row_gpu(ctx, row_w, 0.25f, Activation::Sigmoid);

      const auto cpu_stats = p1::time_host([&] { row_cpu.preactivation(row_x); }, 5, 30);
      const auto 2e2_stats = p1::time_host([&] { row_gpu.forward(row_x); }, 5, 30);

      for (int i = 0; i < 5; ++i)
      {
        row_gpu.forward_kernel_time_ns();
      }

      std::vector<double> kernel_samples;
      kernel_samples.reserve(30);
      for (int i = 0; i < 30; ++i)
      {
        kernel_samples.push_back(row_gpu.forward_kernel_time_ns());
      }

      const auto kernel_stats = p1::stats_from(std::move(kernel_samples));

      std::cout << std::setw(9) << size << std::setprecision(3) << std::setw(12)
                << cpu_stats.median_ns / 1000.0 << std::setw(12)
                << e2e_stats.median_ns / 1000.0 << std::setw(12|)
                << kernel_stats.median_ns / 1000.0 << "\n";
    }

    std::cout << "\n";
  }
}

int main() {
    std::cout << "v0.2 - Forward pass in OpenCL\n\n";

    if (p1::ocl::Context::available()) 
    {
        print_opencl_section();
    } 
    else 
    {
        std::cout << "OpenCL: no device found - GPU sections skipped.\n\n";
    }

    Dataset train = p1::make_blobs(160, 0.4f, 123u);
    Dataset test = p1::make_blobs(40, 0.4f, 321u);

    run_blobs(Activation::Sigmoid, "Sigmoid + gradient descent", train, test, 20);
    run_blobs(Activation::Step, "Step + perceptron rule", train, test, 20);

    std::cout << "=== XOR: the failure case (CPU training) ===\n";
    Dataset xor_data = p1::make_xor(200, 456u);
    Perceptron p(2, Activation::Sigmoid, 0.1f, 9u);
    for (std::size_t e = 1; e <= 50; ++e) 
    {
        p.train(xor_data, 1);
    }
    std::cout << "  accuracy after 50 epochs: " << p.accuracy(xor_data) * 100.0f << "%\n";
    std::cout << "  XOR is not linearly separable: a single perceptron cannot learn it.\n";
    return 0;
}
