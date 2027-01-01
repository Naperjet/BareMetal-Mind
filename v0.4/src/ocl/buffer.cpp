#include "ocl/buffer.h"

namespace p1::ocl 
{
  Buffer::Buffer(const Context& ctx, std::size_t bytes, cl_mem_flags flags, void* host_ptr) 
  {
    cl_int err = CL_SUCCESS;
    mem_ = clCreateBuffer(ctx.handle(), flags, bytes, host_ptr, &err);
    check(err, "clCreateBuffer");
  }

  Buffer::~Buffer() 
  {
    if (mem_ != nullptr) 
    {
        clReleaseMemObject(mem_);
    }
  }

  Buffer::Buffer(Buffer&& other) noexcept : mem_(other.mem_) 
  {
    other.mem_ = nullptr;
  }

  Buffer& Buffer::operator=(Buffer&& other) noexcept 
  {
    if (this != &other) 
    {
      if (mem_ != nullptr) 
      {
        clReleaseMemObject(mem_);
      }
      
      mem_ = other.mem_;
      other.mem_ = nullptr;
    }
    
    return *this;
  }

}
