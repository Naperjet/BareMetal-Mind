#include "gpu_mlp.h"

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

    std::string kernel_path(const char* name) 
    {
      return std::string(P1_KERNEL_DIR) + "/" + name;
    }

  }

  GPUMlp::GPUMlp(const ocl::Context& ctx, const Mlp& src, std::size_t max_batch)
    : ctx_(ctx),
      sizes_(src.sizes()),
      max_batch_(max_batch),
      local_(pow2_floor(std::min<std::size_t>(ctx.max_work_group_size(), 256))),
      input_buf_(ctx, max_batch * src.sizes().front() * sizeof(float), CL_MEM_READ_ONLY),
      target_buf_(ctx, max_batch * src.sizes().back() * sizeof(float), CL_MEM_READ_ONLY) 
  {
    if (max_batch == 0) 
    {
      throw std::invalid_argument("GPUMlp: max_batch must be non-zero");
    }

    layers_.reserve(src.n_layers());
    for (std::size_t l = 0; l < src.n_layers(); ++l) 
    {
      const std::size_t n = src.sizes()[l];
      const std::size_t m = src.sizes()[l + 1];
      LayerBuffers lb;
      lb.n = n;
      lb.m = m;
      lb.w = ocl::Buffer(ctx_, n * m * sizeof(float), CL_MEM_READ_WRITE);
      lb.b = ocl::Buffer(ctx_, m * sizeof(float), CL_MEM_READ_WRITE);
      lb.z = ocl::Buffer(ctx_, max_batch * m * sizeof(float), CL_MEM_READ_WRITE);
      lb.a = ocl::Buffer(ctx_, max_batch * m * sizeof(float), CL_MEM_READ_WRITE);
      lb.d = ocl::Buffer(ctx_, max_batch * m * sizeof(float), CL_MEM_READ_WRITE);
      lb.delta = ocl::Buffer(ctx_, max_batch * m * sizeof(float), CL_MEM_READ_WRITE);
      lb.dw = ocl::Buffer(ctx_, n * m * sizeof(float), CL_MEM_READ_WRITE);
      lb.db = ocl::Buffer(ctx_, m * sizeof(float), CL_MEM_READ_WRITE);
      ocl::check(clEnqueueWriteBuffer(ctx_.queue(), lb.w.handle(), CL_TRUE, 0,
                                      n * m * sizeof(float), src.layer_weights(l).data(), 0,
                                      nullptr, nullptr), "clEnqueueWriteBuffer(w)");
      ocl::check(clEnqueueWriteBuffer(ctx_.queue(), lb.b.handle(), CL_TRUE, 0,
                                      m * sizeof(float), src.layer_biases(l).data(), 0, nullptr,
                                      nullptr), "clEnqueueWriteBuffer(b)");
      layers_.push_back(std::move(lb));
    }

    forward_kernel_ = ocl::Kernel(ctx_, kernel_path("mlp_forward.cl"), "mlp_forward");
    activate_kernel_ = ocl::Kernel(ctx_, kernel_path("activate.cl"), "activate");
    output_delta_kernel_ = ocl::Kernel(ctx_, kernel_path("output_delta.cl"), "output_delta");
    hidden_delta_kernel_ = ocl::Kernel(ctx_, kernel_path("hidden_delta.cl"), "hidden_delta");
    weight_grad_kernel_ = ocl::Kernel(ctx_, kernel_path("weight_grad.cl"), "weight_grad");
    col_sum_kernel_ = ocl::Kernel(ctx_, kernel_path("col_sum.cl"), "col_sum");
    sgd_kernel_ = ocl::Kernel(ctx_, kernel_path("sgd_update.cl"), "sgd_update");
  }

  std::size_t GPUMlp::pad(std::size_t value) const 
  {
    return pad_to_multiple(value, local_);
  }

  void GPUMlp::gemm_forward(const ocl::Buffer& x, const ocl::Buffer& w, const ocl::Buffer& bias,
                            const ocl::Buffer& z, std::size_t batch, std::size_t n,
                            std::size_t m) const 
  {
    forward_kernel_.set_arg(0, x);
    forward_kernel_.set_arg(1, w);
    forward_kernel_.set_arg(2, bias);
    forward_kernel_.set_arg(3, z);
    forward_kernel_.set_arg(4, static_cast<cl_uint>(batch));
    forward_kernel_.set_arg(5, static_cast<cl_uint>(n));
    forward_kernel_.set_arg(6, static_cast<cl_uint>(m));
    const std::size_t global[2] = {batch, pad(m)};
    const std::size_t local[2] = {1, local_};
    forward_kernel_.enqueue_2d(ctx_, global, local);
  }

  void GPUMlp::launch_activate(const ocl::Buffer& z, const ocl::Buffer& a, const ocl::Buffer& d,
                               std::size_t count) const 
  {
    activate_kernel_.set_arg(0, z);
    activate_kernel_.set_arg(1, a);
    activate_kernel_.set_arg(2, d);
    activate_kernel_.set_arg(3, static_cast<cl_uint>(count));
    const std::size_t global = pad(count);
    activate_kernel_.enqueue_1d(ctx_, global, local_);
  }

  void GPUMlp::launch_output_delta(std::size_t batch) const 
  {
    const LayerBuffers& last = layers_.back();
    const std::size_t count = batch * last.m;
    output_delta_kernel_.set_arg(0, target_buf_);
    output_delta_kernel_.set_arg(1, last.a);
    output_delta_kernel_.set_arg(2, last.d);
    output_delta_kernel_.set_arg(3, last.delta);
    output_delta_kernel_.set_arg(4, static_cast<cl_uint>(count));
    output_delta_kernel_.enqueue_1d(ctx_, pad(count), local_);
  }

  void GPUMlp::launch_hidden_delta(std::size_t l, std::size_t batch) const 
  {
    const LayerBuffers& cur = layers_[l];
    const LayerBuffers& next = layers_[l + 1];
    hidden_delta_kernel_.set_arg(0, next.delta);
    hidden_delta_kernel_.set_arg(1, next.w);
    hidden_delta_kernel_.set_arg(2, cur.d);
    hidden_delta_kernel_.set_arg(3, cur.delta);
    hidden_delta_kernel_.set_arg(4, static_cast<cl_uint>(batch));
    hidden_delta_kernel_.set_arg(5, static_cast<cl_uint>(next.m));
    hidden_delta_kernel_.set_arg(6, static_cast<cl_uint>(cur.m));
    const std::size_t global[2] = {batch, pad(cur.m)};
    const std::size_t local[2] = {1, local_};
    hidden_delta_kernel_.enqueue_2d(ctx_, global, local);
  }

  void GPUMlp::launch_weight_grad(std::size_t l, std::size_t batch) const 
  {
    const LayerBuffers& cur = layers_[l];
    const ocl::Buffer& a_prev = (l == 0) ? input_buf_ : layers_[l - 1].a;
    weight_grad_kernel_.set_arg(0, cur.delta);
    weight_grad_kernel_.set_arg(1, a_prev);
    weight_grad_kernel_.set_arg(2, cur.dw);
    weight_grad_kernel_.set_arg(3, static_cast<cl_uint>(batch));
    weight_grad_kernel_.set_arg(4, static_cast<cl_uint>(cur.m));
    weight_grad_kernel_.set_arg(5, static_cast<cl_uint>(cur.n));
    const std::size_t global[2] = {pad(cur.m), pad(cur.n)};
    const std::size_t local[2] = {1, local_};
    weight_grad_kernel_.enqueue_2d(ctx_, global, local);
  }

  void GPUMlp::launch_col_sum(std::size_t l, std::size_t batch) const 
  {
    const LayerBuffers& cur = layers_[l];
    col_sum_kernel_.set_arg(0, cur.delta);
    col_sum_kernel_.set_arg(1, cur.db);
    col_sum_kernel_.set_arg(2, static_cast<cl_uint>(batch));
    col_sum_kernel_.set_arg(3, static_cast<cl_uint>(cur.m));
    col_sum_kernel_.enqueue_1d(ctx_, pad(cur.m), local_);
  }

  void GPUMlp::launch_sgd(const ocl::Buffer& w, const ocl::Buffer& grad, std::size_t count,
                          float scale) const 
  {
    sgd_kernel_.set_arg(0, w);
    sgd_kernel_.set_arg(1, grad);
    sgd_kernel_.set_arg(2, scale);
    sgd_kernel_.set_arg(3, static_cast<cl_uint>(count));
    sgd_kernel_.enqueue_1d(ctx_, pad(count), local_);
  }

  void GPUMlp::upload_input(const std::vector<float>& x, std::size_t batch) const 
  {
    if (x.size() != batch * sizes_.front()) 
    {
        throw std::invalid_argument("GPUMlp::upload_input: input size mismatch");
    }
    
    ocl::check(clEnqueueWriteBuffer(ctx_.queue(), input_buf_.handle(), CL_TRUE, 0,
                                    x.size() * sizeof(float), x.data(), 0, nullptr, nullptr),
               "clEnqueueWriteBuffer(x)");
  }

  void GPUMlp::forward_resident(std::size_t batch) const 
  {
    if (batch == 0 || batch > max_batch_) 
    {
        throw std::invalid_argument("GPUMlp: batch out of range");
    }
    
    for (std::size_t l = 0; l < layers_.size(); ++l) 
    {
      const ocl::Buffer& a_prev = (l == 0) ? input_buf_ : layers_[l - 1].a;
      gemm_forward(a_prev, layers_[l].w, layers_[l].b, layers_[l].z, batch, layers_[l].n,
                   layers_[l].m);
      launch_activate(layers_[l].z, layers_[l].a, layers_[l].d, batch * layers_[l].m);
    }
  }

  void GPUMlp::train_step(const std::vector<float>& x, const std::vector<float>& t,
                          std::size_t batch, float lr) 
  {
    if (t.size() != batch * sizes_.back()) 
    {
      throw std::invalid_argument("GPUMlp::train_step: target size mismatch");
    }
    
    upload_input(x, batch);
    ocl::check(clEnqueueWriteBuffer(ctx_.queue(), target_buf_.handle(), CL_TRUE, 0,
                                    t.size() * sizeof(float), t.data(), 0, nullptr, nullptr),
               "clEnqueueWriteBuffer(t)");
    forward_resident(batch);
    launch_output_delta(batch);
    for (std::size_t l = layers_.size(); l-- > 0;) 
    {
      if (l + 1 < layers_.size()) 
      {
        launch_hidden_delta(l, batch);
      }
      launch_weight_grad(l, batch);
      launch_col_sum(l, batch);
      const float scale = lr / static_cast<float>(batch);
      launch_sgd(layers_[l].w, layers_[l].dw, layers_[l].n * layers_[l].m, scale);
      launch_sgd(layers_[l].b, layers_[l].db, layers_[l].m, scale);
    }
  }

  void GPUMlp::forward(const std::vector<float>& x, std::size_t batch,
                       std::vector<float>& y) const 
  {
    upload_input(x, batch);
    forward_resident(batch);
    const LayerBuffers& last = layers_.back();
    y.resize(batch * last.m);
    ocl::check(clEnqueueReadBuffer(ctx_.queue(), last.a.handle(), CL_TRUE, 0,
                                   y.size() * sizeof(float), y.data(), 0, nullptr, nullptr),
               "clEnqueueReadBuffer(y)");
  }

  std::vector<float> GPUMlp::forward(const std::vector<float>& x, std::size_t batch) const 
  {
    std::vector<float> y;
    forward(x, batch, y);
    return y;
  }

  void GPUMlp::copy_to(Mlp& dst) const 
  {
    if (dst.sizes() != sizes_) 
    {
      throw std::invalid_argument("GPUMlp::copy_to: topology mismatch");
    }
    
    for (std::size_t l = 0; l < layers_.size(); ++l) 
    {
      std::vector<float>& w = dst.layer_weights(l);
      w.resize(layers_[l].n * layers_[l].m);
      ocl::check(clEnqueueReadBuffer(ctx_.queue(), layers_[l].w.handle(), CL_TRUE, 0,
                                     w.size() * sizeof(float), w.data(), 0, nullptr, nullptr),
                 "clEnqueueReadBuffer(w)");
      std::vector<float>& b = dst.layer_biases(l);
      b.resize(layers_[l].m);
      ocl::check(clEnqueueReadBuffer(ctx_.queue(), layers_[l].b.handle(), CL_TRUE, 0,
                                     b.size() * sizeof(float), b.data(), 0, nullptr, nullptr),
                 "clEnqueueReadBuffer(b)");
    }
  }
}
