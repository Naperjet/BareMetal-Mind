#pragma once

#include <cstddef>
#include <random>
#include <vector>

namespace p1 
{
  struct MlpCache 
  {
    std::vector<std::vector<float>> a;
    std::vector<std::vector<float>> z;
    std::vector<std::vector<float>> d;
    std::vector<std::vector<float>> delta;
  };

  class Mlp 
  {
    public:
      explicit Mlp(std::vector<std::size_t> sizes, unsigned seed = std::random_device{}());

      void forward_batch(const std::vector<float>& x, std::size_t batch, MlpCache& cache) const;
      std::vector<float> forward(const std::vector<float>& x, std::size_t batch) const;
      void backward_batch(MlpCache& cache, const std::vector<float>& t, std::size_t batch) const;
      void gradients(const MlpCache& cache, std::size_t batch, std::vector<std::vector<float>>& dw,
                     std::vector<std::vector<float>>& db) const;
      void apply_gradients(const std::vector<std::vector<float>>& dw,
                           const std::vector<std::vector<float>>& db, float lr, std::size_t batch);
      void train_step(const std::vector<float>& x, const std::vector<float>& t, std::size_t batch, float lr);

      float loss(const std::vector<float>& y, const std::vector<float>& t, std::size_t batch) const;

      std::size_t n_layers() const 
      { 
        return sizes_.size() - 1; 
      }
      
      const std::vector<std::size_t>& sizes() const 
      { 
        return sizes_; 
      }
    
      const std::vector<float>& layer_weights(std::size_t l) const 
      { 
        return w_[l]; 
      }
    
      const std::vector<float>& layer_biases(std::size_t l) const 
      { 
        return b_[l]; 
      }

      std::vector<float>& layer_weights(std::size_t l) { return w_[l]; }
      std::vector<float>& layer_biases(std::size_t l) { return b_[l]; }

    private:
      std::vector<std::size_t> sizes_;
      std::vector<std::vector<float>> w_;
      std::vector<std::vector<float>> b_;
  };

} 
