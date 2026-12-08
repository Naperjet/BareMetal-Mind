#include <cassert>
#include <cmath>
#include <fstream>
#include <string>
#include <thread>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "gpu_perceptron.h"
#include "perceptron.h"

using p1::Activation;
using p1::Dataset;
using p1::Perceptron;

namespace
{
  bool approx(float a, float b, float eps)
  {
    return std::fabs(a-b)<eps;
  }

  void eun_cpu_tests()
  {
    {
      Perceptron p(2, Activation::Step, 0.1f, 42u);
      p.set_weights({0.5f, -0.5f}, 0.25f);
      assert(approx(p.forward({1.0f, 2.0f}), 0.0f, 1e-6f));
      assert(approx(p.preactivation({1.0f, 2.0f}), -0.25f, 1e-6));
    }
    
    {
      Perceptron p(2, Activation::Sigmoid, 0.1f, 42u);
      p.set_weights({0.5f, -0.5f}, 0.25f);
      assert(approx(p.forward({1.0f, 2.0f}), 0.4378235f, 1e-4f));
      assert(p.predict({1.0f, 2.0f}) == 0.0f);
    }
    
    {
      Perceptron p(2, Activation::Step, 0.1f, 42u);
      p.set_weights({0.5f, -0.5f}, 0.25f);
      Dataset d;
      d.samples.push_back({{1.0f, 2.0f}, 1.0f});
      p.train(d, 1);
      assert(approx(p.weights()[0], 0.6f, 1e-6f));
      assert(approx(p.weights()[1], -0.3f, 1e-6f));
      assert(approx(p.bias(), 0.35f, 1e-6f));
    }
    
    {
      Perceptron p(2, Activation::Sigmoid, 0.1f, 42u);
      p.set_weights({0.5f, -0.5f}, 0.25f);
      Dataset d;
      d.samples.push_back({{1.0f, 2.0f}, 1.0f});
      p.train(d, 1);
      assert(approx(p.weights()[0], 0.5138372f, 1e-4f));
      assert(approx(p.weights()[1], -0.4723257f, 1e-4f));
      assert(approx(p.bias(), 0.2638372f, 1e-4f));
    }
    
    {
      Perceptron p(2, Activation::Sigmoid, 0.1f, 7u);
      Dataset train = p1::make_blobs(160, 0.4f, 123u);
      p.train(train, 20);
      assert(p.accuracy(train) > 0.98f);
    }
    
    {
      Perceptron p(2, Activation::Sigmoid, 0.1f, 9u);
      Dataset data = p1::make_xor(200, 456u);
      p.train(data, 50);
      assert(p.accuracy(data) < 0.75f);
    }
    
    {
      Dataset d = p1::make_blobs(10, 0.4f, 1u);
      assert(d.n_features() == 2);
    }
    
    {
      Perceptron p(2, Activation::Sigmoid, 0.1f, 42u);
      bool threw = false;
      try 
      {
        p.forward({1.0f});
      } 
      catch (const std::invalid_argument&) 
      {
        threw = true;
      }
      assert(threw);
    }
  }

  void run_gpu_tests(const p1::ocl::Context& ctx)
  {
    std::mt19937 rng(77u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (std::size_t n : {std::size_t(1), std::size_t(16), std::size_t(255), std::size_t(256), std::size_t(1000), std::size_t(4096)})
    {
      std::vector<float> w(n), x(n);
      for (std::size_t i = 0; i < n; ++i)
      {
        w[i] = dist(rng);
        x[i] = dist(rng);
      }

      const float bias = 0.3f;

      Perceptron cpu(n, Activation::Sigmoid, 0.1f, 1u);
      cpu.set_weights(w, bias);
      p1::GPUPerceptron gpu(ctx, w, bias, Activation::Sigmoid);

      float sum_abs = 0.0f;
      for (std::size_t i = 0; i < n; ++i)
      {
        sum_abs += std::fabs(w[i] * x[i]);
      }

      const float z_cpu = cpu.preactivation(x);
      gpu.upload_input(x);
      const float z_gpu = gpu.forward_z_resident();
      assert(std::fabs(z_gpu - z_cpu) <= 1e-4f + 1e-3f * sum_abs);
      
      assert(approx(gpu.forward(x), cpu.forward(x), 1e-4f + 1e-3f * sum_abs));
      assert(gpu.predict(x) == cpu.predict(x));
    }

    {
      Perceptron cpu(2, Activation::Step, 0.1f, 1u);
      cpu.set_weights({0.5f, -0.5f}, 0.25f);
      p1::GPUPerceptron gpu(ctx, {0.5f, -0.5f}, 0.25f, Activation::Step);
      assert(gpu.predict({1.0f, 2.0f}) == cpu.predict({1.0f, 2.0f}));
    }

    {
      p1::GPUPerceptron gpu(ctx, {0.5f, -0.5f}, 0.25f, Activation::Sigmoid);
      gpu.upload_input({1.0f, 2.0f});
      assert(gpu.forward_kernel_time_ns() > 0.0);
    }
  }
}

void print_hardware() 
{
  std::cout << "=== Hardware ===\n";
  std::ifstream cpuinfo("/proc/cpuinfo");
  if (cpuinfo) 
  {
    std::string line;
    while (std::getline(cpuinfo, line)) 
    {
      if (line.rfind("model name", 0) == 0) 
      {
        const std::size_t pos = line.find(':');
        if (pos != std::string::npos) 
        {
          std::cout << "  CPU: " << line.substr(pos + 2) << "\n";
        }
        
        break;
      }
    }
  }
  
  std::cout << "  logical cores: " << std::thread::hardware_concurrency() << "\n";
  if (p1::ocl::Context::available()) 
  {
    p1::ocl::Context ctx;
    std::cout << "  OpenCL platform: " << ctx.platform_name() << "\n";
    std::cout << "  OpenCL device:   " << ctx.device_name() << " (" << ctx.device_version()
              << ", driver " << ctx.driver_version() << ")\n";
    std::cout << "  compute units: " << ctx.compute_units()
              << ", max work-group: " << ctx.max_work_group_size() << "\n";
  } 
  else 
  {
    std::cout << "  OpenCL: no device found\n";
  }
  
  std::cout << std::endl;
}

int main() 
{
  print_hardware();
  run_cpu_tests();
  std::cout << "CPU tests passed (9).\n";

  if (p1::ocl::Context::available()) 
  {
    p1::ocl::Context ctx;
    run_gpu_tests(ctx);
    std::cout << "GPU tests passed (device: " << ctx.device_name() << ").\n";
  } 
  
  else 
  {
    std::cout << "GPU tests skipped (no OpenCL device).\n";
  }
  
  return 0;
}
