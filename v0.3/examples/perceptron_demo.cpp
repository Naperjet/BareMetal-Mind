#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "benchmark.h"
#include "gpu_batch_layer.h"
#include "gpu_perceptron.h"
#include "perceptron.h"

using p1::Activation;
using p1::Dataset;
using p1::Perceptron;
using p1::PerceptronLayer;

namespace
{
  void print_opencl_section() 
  {
    p1::ocl::Context ctx;
    std::cout << "=== OpenCL device ===\n";
    std::cout << "  platform: " << ctx.platform_name() << "\n";
    std::cout << "  device:   " << ctx.device_name() << " (" << ctx.device_version()
              << ", driver " << ctx.driver_version() << ")\n";
    std::cout << "  compute units: " << ctx.compute_units()
              << ", max work-group: " << ctx.max_work_group_size() << "\n\n";

    const std::size_t batch = 64, n = 4096, m = 128;
    std::mt19937 rng(2024u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w(n * m), x(batch * n), biases(m);
    for (float& value : w) value = dist(rng);
    for (float& value : x) value = dist(rng);
    for (float& value : biases) value = dist(rng);

    PerceptronLayer cpu(n, m, Activation::Sigmoid, 1u);
    std::copy(w.begin(), w.end(), cpu.weights().begin());
    std::copy(biases.begin(), biases.end(), cpu.biases().begin());
    p1::GPUPerceptronLayer gpu(ctx, n, m, w, biases, Activation::Sigmoid, batch);

    std::vector<float> y_cpu, y_gpu;
    cpu.forward_preactivation(x, batch, y_cpu);
    gpu.upload_batch(x, batch);
    gpu.forward_resident(batch, y_gpu);

    float max_abs = 0.0f;
    float max_budget = 0.0f;
    for (std::size_t i = 0; i < y_cpu.size(); ++i) 
    {
      const float diff = std::fabs(y_gpu[i] - y_cpu[i]);
      max_abs = std::max(max_abs, diff);
      max_budget = std::max(max_budget, diff / (1e-4f + 1e-3f * std::fabs(y_cpu[i])));
    }

    std::cout << "=== GPU vs CPU batch correctness (b=" << batch << ", n=" << n << ", m=" << m
              << ") ===\n";
    std::cout << std::setprecision(3) << "  outputs compared: " << y_cpu.size()
              << ", max |error|: " << max_abs
              << ", max tolerance budget used: " << max_budget << " (limit 1.0)\n\n";

    std::cout << "=== Benchmark 1: amortizing fixed cost (n=1024, m=128) ===\n";
    std::cout << "       b          CPU     GPU e2e   GPU kernel   per-sample CPU  per-sample e2e\n";
    for (std::size_t b : {std::size_t(1), std::size_t(64), std::size_t(256), std::size_t(1024)}) 
    {
      std::mt19937 row_rng(static_cast<unsigned>(b));
      std::vector<float> row_w(n * m), row_x(b * n);
      for (float& value : row_w) 
      {
        value = dist(row_rng);
      }
      
      for (float& value : row_x) 
      {
        value = dist(row_rng);
      }

      PerceptronLayer row_cpu(n, m, Activation::Sigmoid, 1u);
      std::copy(row_w.begin(), row_w.end(), row_cpu.weights().begin());
      std::vector<float> biases_row(m, 0.1f);
      p1::GPUPerceptronLayer row_gpu(ctx, n, m, row_w, biases_row, Activation::Sigmoid, b);

      std::vector<float> y;
      const auto cpu_stats = p1::time_host([&] { row_cpu.forward_preactivation(row_x, b, y); }, 2, 10);
      const auto e2e_stats = p1::time_host([&] { row_gpu.forward(row_x, b); }, 2, 20);

      for (int i = 0; i < 3; ++i) 
      {
        row_gpu.forward_kernel_time_ns(b);
      }
      
      std::vector<double> kernel_samples;
      kernel_samples.reserve(20);
      for (int i = 0; i < 20; ++i) 
      {
        kernel_samples.push_back(row_gpu.forward_kernel_time_ns(b));
      }
      
      const auto kernel_stats = p1::stats_from(std::move(kernel_samples));

      std::cout << std::setw(7) << b << std::setprecision(3) << std::setw(12)
                << cpu_stats.median_ns / 1000.0 << std::setw(13)
                << e2e_stats.median_ns / 1000.0 << std::setw(13)
                << kernel_stats.median_ns / 1000.0 << std::setw(16)
                << cpu_stats.median_ns / (1000.0 * b) << std::setw(16)
                << e2e_stats.median_ns / (1000.0 * b) << "\n";
    }
    std::cout << "\n";

    std::cout << "=== Benchmark 2: scaling neuron count (n=1024, b=64) ===\n";
    std::cout << "       m          CPU     GPU e2e   GPU kernel\n";
    for (std::size_t m_row : {std::size_t(1), std::size_t(8), std::size_t(64), std::size_t(512)}) 
    {
      std::mt19937 row_rng(static_cast<unsigned>(m_row));
      const std::size_t b = 64;
      std::vector<float> row_w(n * m_row), row_x(b * n), biases_row(m_row, 0.1f);
      for (float& value : row_w) 
      {
        value = dist(row_rng);
      }
      
      for (float& value : row_x) 
      {
        value = dist(row_rng);
      }

      PerceptronLayer row_cpu(n, m_row, Activation::Sigmoid, 1u);
      std::copy(row_w.begin(), row_w.end(), row_cpu.weights().begin());
      p1::GPUPerceptronLayer row_gpu(ctx, n, m_row, row_w, biases_row, Activation::Sigmoid, b);

      std::vector<float> y;
      const auto cpu_stats = p1::time_host([&] { row_cpu.forward_preactivation(row_x, b, y); }, 2, 10);
      const auto e2e_stats = p1::time_host([&] { row_gpu.forward(row_x, b); }, 2, 20);

      for (int i = 0; i < 3; ++i) 
      {
        row_gpu.forward_kernel_time_ns(b);
      }
      
      std::vector<double> kernel_samples;
      kernel_samples.reserve(20);
      for (int i = 0; i < 20; ++i) 
      {
        kernel_samples.push_back(row_gpu.forward_kernel_time_ns(b));
      }
      
      const auto kernel_stats = p1::stats_from(std::move(kernel_samples));

      std::cout << std::setw(7) << m_row << std::setprecision(3) << std::setw(12)
                << cpu_stats.median_ns / 1000.0 << std::setw(13)
                << e2e_stats.median_ns / 1000.0 << std::setw(13)
                << kernel_stats.median_ns / 1000.0 << "\n";
    }
    std::cout << "\n";
  }

  void print_training_section() 
  {
    std::cout << "=== CPU reference training (unchanged) ===\n";
    Dataset train = p1::make_blobs(160, 0.4f, 123u);
    Dataset test = p1::make_blobs(40, 0.4f, 321u);

    Perceptron p(2, Activation::Sigmoid, 0.1f, 42u);
    for (std::size_t e = 1; e <= 20; ++e) 
    {
      p.train(train, 1);
    }
    
    std::cout << "  blobs (sigmoid):  train " << p.accuracy(train) * 100.0f << "%, test "
              << p.accuracy(test) * 100.0f << "% after 20 epochs\n";

    Perceptron s(2, Activation::Step, 0.1f, 42u);
    for (std::size_t e = 1; e <= 5; ++e) 
    {
      s.train(train, 1);
    }
    
    std::cout << "  blobs (step):     train " << s.accuracy(train) * 100.0f
              << "% after 5 epochs\n";

    Dataset xor_data = p1::make_xor(200, 456u);
    Perceptron x(2, Activation::Sigmoid, 0.1f, 9u);
    for (std::size_t e = 1; e <= 50; ++e) 
    {
      x.train(xor_data, 1);
    }
    
    std::cout << "  XOR (m=1):        " << x.accuracy(xor_data) * 100.0f
              << "% after 50 epochs - the v0.4 motivation stands\n";
  }
}

int main() 
{
  std::cout << "v0.3 - Batch Processing (Multiple Perceptrons in Parallel)\n\n";

  if (p1::ocl::Context::available()) 
  {
    print_opencl_section();
  } 
  else 
  {
    std::cout << "OpenCL: no device found - GPU sections skipped.\n\n";
  }

  print_training_section();
  return 0;
}
