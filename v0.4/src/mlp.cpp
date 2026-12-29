#include "mlp.h"

#include "perceptron.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace p1 
{
  Mlp::Mlp(std::vector<std::size_t> sizes, unsigned seed)
    : sizes_(std::move(sizes)), w_(sizes_.size() - 1), b_(sizes_.size() - 1) 
  {
    if (sizes_.size() < 2) 
    {
        throw std::invalid_argument("Mlp: at least two layer sizes required");
    }
    
    for (std::size_t s : sizes_) 
    {
      if (s == 0) 
      {
        throw std::invalid_argument("Mlp: layer sizes must be non-zero");
      }
    }
    
    std::mt19937 rng(seed);
    for (std::size_t l = 0; l < n_layers(); ++l) 
    {
      const std::size_t n = sizes_[l];
      const std::size_t m = sizes_[l + 1];
      const float bound = std::sqrt(6.0f / static_cast<float>(n + m));
      std::uniform_real_distribution<float> dist(-bound, bound);
      w_[l].resize(n * m);
      for (float& value : w_[l]) 
      {
        value = dist(rng);
      }
      
      b_[l].assign(m, 0.0f);
    }
  }

  void Mlp::forward_batch(const std::vector<float>& x, std::size_t batch, MlpCache& cache) const 
  {
    if (x.size() != batch * sizes_.front()) 
    {
      throw std::invalid_argument("Mlp::forward_batch: input size mismatch");
    }
    
    cache.a.assign(n_layers() + 1, {});
    cache.z.assign(n_layers(), {});
    cache.d.assign(n_layers(), {});
    cache.a[0] = x;

    for (std::size_t l = 0; l < n_layers(); ++l) 
    {
      const std::size_t n = sizes_[l];
      const std::size_t m = sizes_[l + 1];
      cache.z[l].assign(batch * m, 0.0f);
      cache.a[l + 1].assign(batch * m, 0.0f);
      cache.d[l].assign(batch * m, 0.0f);
      for (std::size_t i = 0; i < batch; ++i) 
      {
        const float* x_row = &cache.a[l][i * n];
        for (std::size_t j = 0; j < m; ++j) 
        {
          const float* w_row = &w_[l][j * n];
          float acc = b_[l][j];
          for (std::size_t k = 0; k < n; ++k) 
          {
            acc += x_row[k] * w_row[k];
          }
          
          cache.z[l][i * m + j] = acc;
          const float s = sigmoid_activation(acc);
          cache.a[l + 1][i * m + j] = s;
          cache.d[l][i * m + j] = s * (1.0f - s);
        }
      }
    }
  }

  std::vector<float> Mlp::forward(const std::vector<float>& x, std::size_t batch) const 
  {
    MlpCache cache;
    forward_batch(x, batch, cache);
    return cache.a.back();
  }

  void Mlp::backward_batch(MlpCache& cache, const std::vector<float>& t, std::size_t batch) const 
  {
    if (t.size() != batch * sizes_.back()) 
    {
      throw std::invalid_argument("Mlp::backward_batch: target size mismatch");
    }
    
    cache.delta.assign(n_layers(), {});

    const std::size_t last = n_layers() - 1;
    const std::size_t m_out = sizes_.back();
    cache.delta[last].resize(batch * m_out);
    for (std::size_t g = 0; g < batch * m_out; ++g) 
    {
      cache.delta[last][g] = (t[g] - cache.a[n_layers()][g]) * cache.d[last][g];
    }

    for (std::size_t l = n_layers() - 1; l-- > 0;) 
    {
      const std::size_t m = sizes_[l + 1];
      const std::size_t m_next = sizes_[l + 2];
      cache.delta[l].assign(batch * m, 0.0f);
      for (std::size_t i = 0; i < batch; ++i) 
      {
        for (std::size_t j = 0; j < m; ++j) 
        {
          float acc = 0.0f;
          for (std::size_t k = 0; k < m_next; ++k) 
          {
            acc += cache.delta[l + 1][i * m_next + k] * w_[l + 1][k * m + j];
          }
          
          cache.delta[l][i * m + j] = acc * cache.d[l][i * m + j];
        }
      }
    }
  }  

  void Mlp::gradients(const MlpCache& cache, std::size_t batch, std::vector<std::vector<float>>& dw,
                    std::vector<std::vector<float>>& db) const 
  {
    dw.assign(n_layers(), {});
    db.assign(n_layers(), {});
    for (std::size_t l = 0; l < n_layers(); ++l) 
    {
      const std::size_t n = sizes_[l];
      const std::size_t m = sizes_[l + 1];
      dw[l].assign(n * m, 0.0f);
      db[l].assign(m, 0.0f);
      for (std::size_t i = 0; i < m; ++i) 
      {
        for (std::size_t j = 0; j < n; ++j) 
        {
          float acc = 0.0f;
          for (std::size_t s = 0; s < batch; ++s) 
          {
            acc += cache.delta[l][s * m + i] * cache.a[l][s * n + j];
          }
          
          dw[l][i * n + j] = acc;
        }
      }
      
      for (std::size_t j = 0; j < m; ++j) 
      {
        float acc = 0.0f;
        for (std::size_t s = 0; s < batch; ++s) 
        {
          acc += cache.delta[l][s * m + j];
        }
        
        db[l][j] = acc;
      }
    }
  }

  void Mlp::apply_gradients(const std::vector<std::vector<float>>& dw, const std::vector<std::vector<float>>& db, float lr,
                          std::size_t batch) 
  {
    const float scale = lr / static_cast<float>(batch);
    for (std::size_t l = 0; l < n_layers(); ++l) 
    {
      for (std::size_t g = 0; g < w_[l].size(); ++g) 
      {
        w_[l][g] += scale * dw[l][g];
      }
      
      for (std::size_t g = 0; g < b_[l].size(); ++g) 
      {
        b_[l][g] += scale * db[l][g];
      }
    }
  }

  void Mlp::train_step(const std::vector<float>& x, const std::vector<float>& t, std::size_t batch, float lr) 
  {
    MlpCache cache;
    forward_batch(x, batch, cache);
    backward_batch(cache, t, batch);
    std::vector<std::vector<float>> dw, db;
    gradients(cache, batch, dw, db);
    apply_gradients(dw, db, lr, batch);
  }

  float Mlp::loss(const std::vector<float>& y, const std::vector<float>& t, std::size_t batch) const 
  {
    if (y.size() != t.size() || y.size() != batch * sizes_.back()) 
    {
      throw std::invalid_argument("Mlp::loss: size mismatch");
    }
    
    float sum = 0.0f;
    for (std::size_t g = 0; g < y.size(); ++g) 
    {
      const float diff = t[g] - y[g];
      sum += 0.5f * diff * diff;
    }
    
    return sum / static_cast<float>(y.size());
  }

} 
