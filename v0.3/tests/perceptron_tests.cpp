#include <cassert>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <thread>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "gpu_batch_layer.h"
#include "gpu_perceptron.h"
#include "perceptron.h"

using p1::Activation;
using p1::Dataset;
using p1::Perceptron;
using p1::PerceptronLayer;

namespace
{
  bool approx(float a, float b, float eps)
  {
    return std::fabs(a - b) < eps;
  }

  void run_cpu_tests()
  {
    {
      Perceptron p(2, Activation::Step, 0.1f, 42u);
      p.set_weights({0.5f, -0.5f}, 0.25f);
      assert(approx(p.forward({1.0f, 2.0f}), 0.0f, 1e-6f));
      assert(approx(p.preactivation({1.0f, 2.0f}), -0.25f, 1e-6f));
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
    
    {
      PerceptronLayer layer(2, 2, Activation::Sigmoid, 1u);
      layer.weights()[0] = 1.0f;
      layer.weights()[1] = 2.0f;
      layer.weights()[2] = 3.0f;
      layer.weights()[3] = 4.0f;
      layer.biases()[0] = 0.5f;
      layer.biases()[1] = -0.5f;
      std::vector<float> y;
      layer.forward_preactivation({1.0f, 2.0f, 3.0f, 4.0f}, 2, y);
      assert(y.size() == 4);
      assert(approx(y[0], 5.5f, 1e-6f));
      assert(approx(y[1], 10.5f, 1e-6f));
      assert(approx(y[2], 11.5f, 1e-6f));
      assert(approx(y[3], 24.5f, 1e-6f));
    }

    {
      Perceptron single(3, Activation::Sigmoid, 0.1f, 5u);
      PerceptronLayer layer(3, 1, Activation::Sigmoid, 1u);
      layer.weights()[0] = single.weights()[0];
      layer.weights()[1] = single.weights()[1];
      layer.weights()[2] = single.weights()[2];
      layer.biases()[0] = single.bias();
      std::mt19937 rng(9u);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (int t = 0; t < 20; ++t)
      {
        const std::vector<float> x = {dist(rng), dist(rng), dist(rng)};
        assert(approx(layer.forward(x, 1)[0], single.forward(x), 1e-6f));
      }
    }
  }

  void run_gpu_tests(const p1::ocl::Context& ctx)
  {
    {
      p1::GPUPerceptron gpu(ctx, {0.5f, -0.5f}, 0.25f, Activation::Sigmoid);
      gpu.upload_input({1.0f, 2.0f});
      assert(approx(gpu.forward_z_resident(), -0.25f, 1e-4f));
      assert(gpu.forward_kernel_time_ns() > 0.0);
    }

    std::mt19937 rng(77u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto size : {std::pair<std::size_t, std::size_t>(1, 16), std::pair<std::size_t, std::size_t>(4, 64),
                      std::pair<std::size_t, std::size_t>(16, 256), std::pair<std::size_t, std::size_t>(64, 4096)}) 
    {
      const auto [batch, n] = size;
      const std::size_t m = 16;
      std::vector<float> w(n * m), x(batch * n), biases(m);
      for (float& value : w) 
      {
        value = dist(rng);
      }
      
      for (float& value : x) 
      {
        value = dist(rng);
      }
      
      for (float& value : biases) 
      {
        value = dist(rng);
      }
      
      PerceptronLayer cpu(n, m, Activation::Sigmoid, 1u);
      std::copy(w.begin(), w.end(), cpu.weights().begin());
      std::copy(biases.begin(), biases.end(), cpu.biases().begin());
      p1::GPUPerceptronLayer gpu(ctx, n, m, w, biases, Activation::Sigmoid, batch);

      std::vector<float> y_cpu, y_gpu;
      cpu.forward_preactivation(x, batch, y_cpu);
      gpu.upload_batch(x, batch);
      gpu.forward_resident(batch, y_gpu);
      for (std::size_t i = 0; i < y_cpu.size(); ++i) 
      {
        assert(std::fabs(y_gpu[i] - y_cpu[i]) <= 1e-4f + 1e-3f * std::fabs(y_cpu[i]));
      }

      std::vector<float> y_act_gpu = gpu.forward(x, batch);
      std::vector<float> y_act_cpu;
      cpu.forward(x, batch, y_act_cpu);
      for (std::size_t i = 0; i < y_cpu.size(); ++i) 
      {
        assert(approx(y_act_gpu[i], y_act_cpu[i], 1e-5f + 1e-3f * std::fabs(y_act_cpu[i])));
      }
    }

    {
      const std::size_t n = 32, m = 8, batch = 4;
      std::vector<float> w(n * m), x(batch * n), biases(m);
      for (float& value : w) 
      {
        value = dist(rng);
      }
      
      for (float& value : x) 
      {
        value = dist(rng);
      }
      
      for (float& value : biases) 
      {
        value = dist(rng);
      }

      PerceptronLayer cpu(n, m, Activation::Step, 1u);
      std::copy(w.begin(), w.end(), cpu.weights().begin());
      std::copy(biases.begin(), biases.end(), cpu.biases().begin());
      p1::GPUPerceptronLayer gpu(ctx, n, m, w, biases, Activation::Step, batch);

      std::vector<float> y_act_gpu = gpu.forward(x, batch);
      std::vector<float> y_act_cpu;
      cpu.forward(x, batch, y_act_cpu);
      for (std::size_t i = 0; i < y_act_cpu.size(); ++i) 
      {
        assert(y_act_gpu[i] == y_act_cpu[i]);
      }
    }
  }
}

void print_hardware()
{
  std::cout << " ==== Hardware ====\n";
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
          std::cout << "   CPU:  " << line.substr(pos + 2) << "\n";
        }

        break;
      }
    }
  }

  std::cout << "    logical cores:  " << std::thread::hardware_concurrency() << "\n";
  if (p1::ocl::Context::available())
  {
    p1::ocl::Context ctx;
    std::cout << "    OpenCL platform:  " << ctx.platform_name() << "\n";
    std::cout << "    OpenCL device:    " << ctx.device_name() << "  (" << ctx.device_version()
              << ",   driver  " << ctx.driver_version() << ")\n";
    std::cout << "    compute units:    " << ctx.compute_units()
              << ",   max work-group:   " << ctx.max_work_group_size() << "\n";
  }

  else
  {
    std::cout << "    OpenCL: no device found\n";
  }

  std::cout << std::endl;
}

int main()
{
  print_hardware();
  run_cpu_tests();
  std::cout << "CPU tests passed (11).\n";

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
