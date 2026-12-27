#include "gpu_batch_layer.h"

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

    std::size_t pad_to_multiple(std::size_t value, std::size_t multiple) 
    {
      return ((value + multiple - 1) / multiple) * multiple;
    }

    std::string kernel_path() 
    {
      return std::string(P1_KERNEL_DIR) + "/batch_forward.cl";
    }

  }

  GPUPerceptronLayer::GPUPerceptronLayer(const ocl::Context& ctx, std::size_t n_inputs, std::size_t n_neurons, const std::vector<float>& weights,
                                         const std::vector<float>& biases, Activation activation, std::size_t max_batch)
    : ctx_(ctx),
      n_inputs_(n_inputs),
      n_neurons_(n_neurons),
      max_batch_(max_batch),
      activation_(activation),
      wt_(n_inputs * n_neurons),
      local_j_(pow2_floor(std::min<std::size_t>(ctx.max_work_group_size(), 256))),
      wt_buf_(ctx, wt_.size() * sizeof(float), CL_MEM_READ_ONLY),
      bias_buf_(ctx, biases.size() * sizeof(float), CL_MEM_READ_ONLY),
      x_buf_(ctx, max_batch * n_inputs * sizeof(float), CL_MEM_READ_ONLY),
      y_buf_(ctx, max_batch * n_neurons * sizeof(float), CL_MEM_WRITE_ONLY),
      kernel_(ctx, kernel_path(), "batch_forward") 
  {
    if (n_inputs == 0 || n_neurons == 0 || max_batch == 0) 
    {
      throw std::invalid_argument("GPUPerceptronLayer: dimensions must be non-zero");
    }
    
    if (weights.size() != n_inputs * n_neurons) 
    {
      throw std::invalid_argument("GPUPerceptronLayer: weight count mismatch");
    }
    
    if (biases.size() != n_neurons) 
    {
      throw std::invalid_argument("GPUPerceptronLayer: bias count mismatch");
    }
    
    for (std::size_t k = 0; k < n_inputs; ++k) 
    {
      for (std::size_t j = 0; j < n_neurons; ++j) 
      {
        wt_[k * n_neurons + j] = weights[j * n_inputs + k];
      }
    }
    
    ocl::check(clEnqueueWriteBuffer(ctx_.queue(), wt_buf_.handle(), CL_TRUE, 0,
                                    wt_.size() * sizeof(float), wt_.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer(wt)");
    ocl::check(clEnqueueWriteBuffer(ctx_.queue(), bias_buf_.handle(), CL_TRUE, 0,
                                    biases.size() * sizeof(float), biases.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer(bias)");
    kernel_.set_arg(0, x_buf_);
    kernel_.set_arg(1, wt_buf_);
    kernel_.set_arg(2, bias_buf_);
    kernel_.set_arg(3, y_buf_);
    kernel_.set_arg(5, static_cast<cl_uint>(n_inputs_));
    kernel_.set_arg(6, static_cast<cl_uint>(n_neurons_));
  }

  void GPUPerceptronLayer::launch(std::size_t batch, cl_event* event) const 
  {
    if (batch == 0 || batch > max_batch_) 
    {
      throw std::invalid_argument("GPUPerceptronLayer: batch out of range");
    }
    
    kernel_.set_arg(4, static_cast<cl_uint>(batch));
    const std::size_t global[2] = {batch, pad_to_multiple(n_neurons_, local_j_)};
    const std::size_t local[2] = {1, local_j_};
    kernel_.enqueue_2d(ctx_, global, local, event);
  }

  void GPUPerceptronLayer::upload_batch(const std::vector<float>& x, std::size_t batch) const 
  {
    if (x.size() != batch * n_inputs_) 
    {
      throw std::invalid_argument("GPUPerceptronLayer::upload_batch: input size mismatch");
    }
    
    ocl::check(clEnqueueWriteBuffer(ctx_.queue(), x_buf_.handle(), CL_TRUE, 0,
                                    x.size() * sizeof(float), x.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer(x)");
  }

  void GPUPerceptronLayer::forward_resident(std::size_t batch, std::vector<float>& y) const 
  {
    if (batch == 0 || batch > max_batch_) 
    {
      throw std::invalid_argument("GPUPerceptronLayer: batch out of range");
    }
    
    launch(batch, nullptr);
    y.resize(batch * n_neurons_);
    ocl::check(clEnqueueReadBuffer(ctx_.queue(), y_buf_.handle(), CL_TRUE, 0,
                                   y.size() * sizeof(float), y.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(y)");
  }

  double GPUPerceptronLayer::forward_kernel_time_ns(std::size_t batch) const 
  {
    cl_event event = nullptr;
    launch(batch, &event);
    ocl::check(clWaitForEvents(1, &event), "clWaitForEvents");
    cl_ulong start = 0;
    cl_ulong end = 0;
    ocl::check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start, nullptr),
               "clGetEventProfilingInfo(START)");
    ocl::check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end, nullptr),
               "clGetEventProfilingInfo(END)");
    clReleaseEvent(event);
    return static_cast<double>(end - start);
  }

  void GPUPerceptronLayer::forward(const std::vector<float>& x, std::size_t batch,
                                   std::vector<float>& y) const 
  {
    upload_batch(x, batch);
    forward_resident(batch, y);
    for (float& value : y) 
    {
      value = apply_activation(activation_, value);
    }
  }

  std::vector<float> GPUPerceptronLayer::forward(const std::vector<float>& x, std::size_t batch) const 
  {
    std::vector<float> y;
    forward(x, batch, y);
    return y;
  }

}
