#include "ocl/kernel.h"

#include <fstream>
#include <iterator>
#include <utility>

namespace p1::ocl 
{
  Kernel::Kernel(const Context& ctx, const std::string& source_path, const std::string& kernel_name) 
  {
    std::ifstream in(source_path, std::ios::binary);
    if (!in) 
    {
      throw std::runtime_error("ocl::Kernel: cannot open kernel source: " + source_path);
    }
    
    const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (source.empty()) 
    {
      throw std::runtime_error("ocl::Kernel: empty kernel source: " + source_path);
    }

    cl_int err = CL_SUCCESS;
    const char* source_ptr = source.c_str();
    const std::size_t source_length = source.size();
    program_ = clCreateProgramWithSource(ctx.handle(), 1, &source_ptr, &source_length, &err);
    check(err, "clCreateProgramWithSource");

    cl_device_id device = ctx.device();
    err = clBuildProgram(program_, 1, &device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) 
    {
      std::string log;
      std::size_t log_size = 0;
      if (clGetProgramBuildInfo(program_, ctx.device(), CL_PROGRAM_BUILD_LOG, 0, nullptr,
                                &log_size) == CL_SUCCESS &&
          log_size > 0) 
      {
        log.resize(log_size);
        clGetProgramBuildInfo(program_, ctx.device(), CL_PROGRAM_BUILD_LOG, log_size, &log[0],
                              nullptr);
      }
      
      clReleaseProgram(program_);
      program_ = nullptr;
      throw std::runtime_error("clBuildProgram failed for " + source_path + ":\n" + log);
    }

    kernel_ = clCreateKernel(program_, kernel_name.c_str(), &err);
    check(err, "clCreateKernel");
  }

  Kernel::~Kernel() 
  {
    if (kernel_ != nullptr) 
    {
      clReleaseKernel(kernel_);
    }
    
    if (program_ != nullptr) 
    {
      clReleaseProgram(program_);
    }
  }

  Kernel::Kernel(Kernel&& other) noexcept
    : program_(other.program_), kernel_(other.kernel_) 
  {
    other.program_ = nullptr;
    other.kernel_ = nullptr;
  }

  Kernel& Kernel::operator=(Kernel&& other) noexcept 
  {
    if (this != &other) 
    {
      if (kernel_ != nullptr) 
      {
        clReleaseKernel(kernel_);
      }
      
      if (program_ != nullptr) 
      {
        clReleaseProgram(program_);
      }
      
      program_ = other.program_;
      kernel_ = other.kernel_;
      other.program_ = nullptr;
      other.kernel_ = nullptr;
    }
    
    return *this;
  }

  void Kernel::set_arg(cl_uint index, const Buffer& buffer) const 
  {
    const cl_mem handle = buffer.handle();
    set_arg(index, sizeof(cl_mem), &handle);
  }

  void Kernel::set_arg_local(cl_uint index, std::size_t bytes) const 
  {
    set_arg(index, bytes, nullptr);
  }

  void Kernel::set_arg(cl_uint index, std::size_t size, const void* value) const 
  {
    check(clSetKernelArg(kernel_, index, size, value), "clSetKernelArg");
  }

  void Kernel::enqueue_1d(const Context& ctx, std::size_t global, std::size_t local,
                          cl_event* event) const 
  {
    check(clEnqueueNDRangeKernel(ctx.queue(), kernel_, 1, nullptr, &global, &local, 0, nullptr, event),
          "clEnqueueNDRangeKernel");
  }

  void Kernel::enqueue_2d(const Context& ctx, const std::size_t* global, const std::size_t* local,
                          cl_event* event) const 
  {
    check(clEnqueueNDRangeKernel(ctx.queue(), kernel_, 2, nullptr, global, local, 0, nullptr, event),
          "clEnqueueNDRangeKernel(2D)");
  }

}
