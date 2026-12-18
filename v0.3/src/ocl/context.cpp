#include "ocl/context.h"

namespace p1::ocl
{
  namespace
  {
    std::string device_string(cl_device_id device, cl_device_info info) 
    {
      std::size_t size = 0;
      check(clGetDeviceInfo(device, info, 0, nullptr, &size), "clGetDeviceInfo(size)");
      std::string value(size, '\0');
      if (size > 0) 
      {
        check(clGetDeviceInfo(device, info, size, &value[0], nullptr), "clGetDeviceInfo");
      }
    
      while (!value.empty() && value.back() == '\0') 
      {
        value.pop_back();
      }
      
      return value;
    }

    std::string platform_string(cl_platform_id platform, cl_platform_info info) 
    {
      std::size_t size = 0;
      check(clGetPlatformInfo(platform, info, 0, nullptr, &size), "clGetPlatformInfo(size)");
      std::string value(size, '\0');
      if (size > 0) 
      {
        check(clGetPlatformInfo(platform, info, size, &value[0], nullptr), "clGetPlatformInfo");
      }
    
      while (!value.empty() && value.back() == '\0') 
      {
        value.pop_back();
      }
    
      return value;
    }

    bool first_device_of_type(cl_platform_id platform, cl_device_type type, cl_device_id* out) 
    {
      cl_uint count = 0;
      if (clGetDeviceIDs(platform, type, 0, nullptr, &count) != CL_SUCCESS || count == 0) 
      {
        return false;
      }
      
      std::vector<cl_device_id> devices(count);
      if (clGetDeviceIDs(platform, type, count, devices.data(), nullptr) != CL_SUCCESS) 
      {
        return false;
      }
    
      *out = devices.front();
      return true;
    }
  }

  Context::Context() 
  {
    cl_uint platform_count = 0;
    check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs(count)");
    if (platform_count == 0) 
    {
      throw std::runtime_error("OpenCL: no platforms found (is an ICD installed?)");
    }
    
    std::vector<cl_platform_id> platforms(platform_count);
    check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");

    for (cl_platform_id p : platforms) 
    {
      if (first_device_of_type(p, CL_DEVICE_TYPE_GPU, &device_)) 
      {
        platform_ = p;
        break;
      }
    }
    
    if (device_ == nullptr) 
    {
      for (cl_platform_id p : platforms) 
      {
        if (first_device_of_type(p, CL_DEVICE_TYPE_ALL, &device_)) 
        {
          platform_ = p;
          break;
        }
      }
    }
    
    if (device_ == nullptr) 
    {
      throw std::runtime_error("OpenCL: no devices found on any platform");
    }

    cl_int err = CL_SUCCESS;
    context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
    check(err, "clCreateContext");
    queue_ = clCreateCommandQueue(context_, device_, CL_QUEUE_PROFILING_ENABLE, &err);
    check(err, "clCreateCommandQueue");
  }

  Context::~Context() 
  {
    if (queue_ != nullptr) 
    {
      clReleaseCommandQueue(queue_);
    }
    
    if (context_ != nullptr) 
    {
      clReleaseContext(context_);
    }
  }

  Context::Context(Context&& other) noexcept
    : platform_(other.platform_), device_(other.device_), context_(other.context_),
      queue_(other.queue_) 
  {
    other.platform_ = nullptr;
    other.device_ = nullptr;
    other.context_ = nullptr;
    other.queue_ = nullptr;
  }

  Context& Context::operator=(Context&& other) noexcept 
  {
    if (this != &other) 
    {
      if (queue_ != nullptr) 
      {
        clReleaseCommandQueue(queue_);
      }
      
      if (context_ != nullptr) 
      {
        clReleaseContext(context_);
      }
      
      platform_ = other.platform_;
      device_ = other.device_;
      context_ = other.context_;
      queue_ = other.queue_;
      other.platform_ = nullptr;
      other.device_ = nullptr;
      other.context_ = nullptr;
      other.queue_ = nullptr;
    }
    
    return *this;
  }

  bool Context::available() 
  {
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) 
    {
      return false;
    }
    
    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) != CL_SUCCESS) 
    {
      return false;
    }
    
    cl_device_id device = nullptr;
    for (cl_platform_id p : platforms) 
    {
      if (first_device_of_type(p, CL_DEVICE_TYPE_GPU, &device)) 
      {
        return true;
      }
    }
    
    for (cl_platform_id p : platforms) 
    {
      if (first_device_of_type(p, CL_DEVICE_TYPE_ALL, &device)) 
      {
        return true;
      }
    }
    
    return false;
  }

  std::string Context::platform_name() const 
  {
    return platform_string(platform_, CL_PLATFORM_NAME);
  }

  std::string Context::device_name() const 
  {
    return device_string(device_, CL_DEVICE_NAME);
  }

  std::string Context::device_version() const 
  {
    return device_string(device_, CL_DEVICE_VERSION);
  }

  std::string Context::driver_version() const 
  {
    return device_string(device_, CL_DRIVER_VERSION);
  }

  cl_uint Context::compute_units() const 
  {
    cl_uint value = 0;
    check(clGetDeviceInfo(device_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(value), &value, nullptr),
          "clGetDeviceInfo(MAX_COMPUTE_UNITS)");
    return value;
  }

  std::size_t Context::max_work_group_size() const 
  {
    std::size_t value = 0;
    check(clGetDeviceInfo(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(value), &value, nullptr),
          "clGetDeviceInfo(MAX_WORK_GROUP_SIZE)");
    return value;
  }

}
