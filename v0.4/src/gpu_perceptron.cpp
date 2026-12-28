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
      return std::string(P1_KERNEL_DIR) + "/forward.cl";
    }

  }

  GPUPerceptron::GPUPerceptron(const ocl::Context& ctx, std::vector<float> weights, float bias,
                               Activation activation)
    : ctx_(ctx),
      weights_(std::move(weights)),
      bias_(bias),
      activation_(activation),
      local_(pow2_floor(std::min<std::size_t>(ctx.max_work_group_size(), 256))),
      weights_buf_(ctx, weights_.size() * sizeof(float),
                   CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, weights_.data()),
      input_buf_(ctx, weights_.size() * sizeof(float), CL_MEM_READ_ONLY),
      z_buf_(ctx, sizeof(float), CL_MEM_WRITE_ONLY),
      kernel_(ctx, kernel_path(), "forward_dot") 
  {
    if (weights_.empty()) 
    {
      throw std::invalid_argument("GPUPerceptron: at least one weight required");
    }
    
    kernel_.set_arg(0, weights_buf_);
    kernel_.set_arg(1, input_buf_);
    kernel_.set_arg(2, z_buf_);
    kernel_.set_arg(3, bias_);
    kernel_.set_arg_local(4, local_ * sizeof(float));
    kernel_.set_arg(5, static_cast<cl_uint>(weights_.size()));
  }

  void GPUPerceptron::enqueue_kernel() const 
  {
    kernel_.enqueue_1d(ctx_, local_, local_);
  }

  void GPUPerceptron::upload_input(const std::vector<float>& x) const 
  {
    if (x.size() != weights_.size()) 
    {
      throw std::invalid_argument("GPUPerceptron::upload_input: input size mismatch");
    }
    
    ocl::check(clEnqueueWriteBuffer(ctx_.queue(), input_buf_.handle(), CL_TRUE, 0,
                                    x.size() * sizeof(float), x.data(), 0, nullptr, nullptr),
               "clEnqueueWriteBuffer(input)");
  }

  float GPUPerceptron::forward_z_resident() const 
  {
    enqueue_kernel();
    float z = 0.0f;
    ocl::check(clEnqueueReadBuffer(ctx_.queue(), z_buf_.handle(), CL_TRUE, 0, sizeof(float), &z, 0,
                                   nullptr, nullptr), "clEnqueueReadBuffer(z)");
    return z;
  }

  double GPUPerceptron::forward_kernel_time_ns() const 
  {
    cl_event event = nullptr;
    kernel_.enqueue_1d(ctx_, local_, local_, &event);
    ocl::check(clWaitForEvents(1, &event), "clWaitForEvents");
    cl_ulong start = 0;
    cl_ulong end = 0;
    ocl::check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start,
                                       nullptr), "clGetEventProfilingInfo(START)");
    ocl::check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end,
                                       nullptr), "clGetEventProfilingInfo(END)");
    clReleaseEvent(event);
    return static_cast<double>(end - start);
  }

  float GPUPerceptron::forward(const std::vector<float>& x) const   
  {
    upload_input(x);
    return apply_activation(activation_, forward_z_resident());
  }

  float GPUPerceptron::predict(const std::vector<float>& x) const 
  {
    if (activation_ == Activation::Step) 
    {
      return forward(x);
    }
    
    return forward(x) >= 0.5f ? 1.0f : 0.0f;
  }

}
