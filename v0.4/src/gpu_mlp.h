#pragma once

#include "mlp.h"
#include "ocl/buffer.h"
#include "ocl/context.h"
#include "ocl/kernel.h"

#include <cstddef>
#include <vector>

namespace p1 
{
  class GPUMlp 
  {
    public:
      GPUMlp(const ocl::Context& ctx, const Mlp& src, std::size_t max_batch);

      void forward(const std::vector<float>& x, std::size_t batch, std::vector<float>& y) const;
      std::vector<float> forward(const std::vector<float>& x, std::size_t batch) const;

      void upload_input(const std::vector<float>& x, std::size_t batch) const;
      void forward_resident(std::size_t batch) const;
      void train_step(const std::vector<float>& x, const std::vector<float>& t, std::size_t batch, float lr);
      void copy_to(Mlp& dst) const;

      std::size_t n_layers() const { return layers_.size(); }
      std::size_t max_batch() const { return max_batch_; }
      const std::vector<std::size_t>& sizes() const { return sizes_; }

    private:
      struct LayerBuffers 
      {
        std::size_t n = 0;
        std::size_t m = 0;
        ocl::Buffer w;
        ocl::Buffer b;
        ocl::Buffer z;
        ocl::Buffer a;
        ocl::Buffer d;
        ocl::Buffer delta;
        ocl::Buffer dw;
        ocl::Buffer db;
      };

      void gemm_forward(const ocl::Buffer& x, const ocl::Buffer& w, const ocl::Buffer& bias,
                        const ocl::Buffer& z, std::size_t batch, std::size_t n, std::size_t m) const;
      void launch_activate(const ocl::Buffer& z, const ocl::Buffer& a, const ocl::Buffer& d, std::size_t count) const;
      void launch_output_delta(std::size_t batch) const;
      void launch_hidden_delta(std::size_t l, std::size_t batch) const;
      void launch_weight_grad(std::size_t l, std::size_t batch) const;
      void launch_col_sum(std::size_t l, std::size_t batch) const;
      void launch_sgd(const ocl::Buffer& w, const ocl::Buffer& grad, std::size_t count, float scale) const;
      std::size_t pad(std::size_t value) const;

      const ocl::Context& ctx_;
      std::vector<std::size_t> sizes_;
      std::size_t max_batch_;
      std::size_t local_;
      ocl::Buffer input_buf_;
      ocl::Buffer target_buf_;
      std::vector<LayerBuffers> layers_;
      ocl::Kernel forward_kernel_;
      ocl::Kernel activate_kernel_;
      ocl::Kernel output_delta_kernel_;
      ocl::Kernel hidden_delta_kernel_;
      ocl::Kernel weight_grad_kernel_;
      ocl::Kernel col_sum_kernel_;
      ocl::Kernel sgd_kernel_;
  };

}
