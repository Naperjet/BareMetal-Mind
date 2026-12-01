#include "gpu_perceptron.h"

#include "ocl/ocl.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef P1_KERNEL_DIR
#define P1_KERNEL_DIR "."
#endif

namespace p1
{
  namespace
  {
    std::size_t pow2_floor(std::size_t value)
    {
      std::size_t p = 1;
      while (p * 2 <= value)
      {
        p *= 2;
      }

      return p;
    }

    std::string kernel_path()
    {
      return std::string(P1_KERNEL_DIR) + "forward.cl";
    }
  }

  GPUPerceptron::GPUPerceptron(const ocl::Context& ctx, std::vector<float> weights, float bias, Activation activation)
    : ctx_(ctx),
      weights_(std::move(weights)),
      bias_(bias),
      activation_(activation),
      local_(pow2_floor(std::mic<std::size_t>(ctx.max_work_group_size(), 256))),
      weights_buf_(ctx, weights_.size() * sizeof(float), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, weights_.data()),
      input_buf_(ctx, weights_.size() * sizeof(float), CL_MEM_READ_ONLY),
      z_buf_(ctx, sizeof(float), CL_MEM_WRITE_ONLY),
      kernel_(ctx, kernel_path(), "forward_dot")
  {
    if (weights_.empty())
    {
      throw std::invalid_argument("GPUPerceptron: At least one weight required");
    }

    kernel_.set_arg(0, weights_buf_);
    kernel_.set_arg(1, input_buf);
    kernel_.set_arg(2, z_buf_);
    kernel_.set_arg(3, bias_);
    kernel_.set_arg_local(4, local_ * sizeof(float));
    kernel_.set_arg(5, static_cast<cl_uint>(weights_.size()));
  }

  void GPUPerceptron::enqueue_kernel() const
  {
    kernel_.enqueue_1d(ctx_, local_, local_);
  }
}
