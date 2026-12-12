#pragma once

#include "ocl/buffer.h"
#include "ocl/context.h"
#include "ocl/kernel.h"
#include "perceptron.h"

#include <cstddef>
#include <vector>

namespace p1
{
  class GPUPerceptronLayer
  {
    public:
      GPUPerceptronLayer(const ocl::Context& ctx, std::size_t n_input, std::size_t n_neurons,
                         const std::vector<float>& weights, const std::vector<float>& biases,
                         Activation activation, std::size_t max_batch);

      void forward(const std::vector<float>& x, std::size_t batch, std::vector<float>& y) const;
      std::vector<float> forward(const std::vector<float>& x, std::size_t batch) const;

      void upload_batch(const std::vector<float>& x, std::size_t batch) const;
      void forward_resident(std::size_t batch, std::vector<float>& y) const;
      double forward_kernel_time_ns(std::size_t batch) const;

      std::size_t n_input() const
      {
        return n_inputs_;
      }

      std::size_t n_neurons() const
      {
        return n_neurons_;
      }

      Activation activation() const
      {
        return activation_;
      }

    private:
      void launch(std::size_t batch, cl_event* event) const;

      const ocl::Context& ctx_;
      std::size_t n_inputs_;
      std::size_t n_neirons_;
      std::size_t max_batch_;
      Activation activation_;
      std::vector<float> wt_;
      std::size_t local_j_;
      ocl::Buffer wt_buf_;
      ocl::Buffer bias_buf_;
      ocl::Buffer x_buf_;
      ocl::Buffer y_buf_;
      ocl::Kernel kernel_;
  };
}
