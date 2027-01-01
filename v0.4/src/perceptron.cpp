#include "perceptron.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace p1 
{
  float step_activation(float z) 
  {
    return z >= 0.0f ? 1.0f : 0.0f;
  }

  float sigmoid_activation(float z) 
  {
    return 1.0f / (1.0f + std::exp(-z));
  }

  float apply_activation(Activation activation, float z) 
  {
    return activation == Activation::Step ? step_activation(z) : sigmoid_activation(z);
  }

  Perceptron::Perceptron(std::size_t n_inputs, Activation activation, float learning_rate,
                         unsigned seed)
    : b_(0.0f), activation_(activation), lr_(learning_rate), rng_(seed) 
  {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    w_.reserve(n_inputs);
    for (std::size_t i = 0; i < n_inputs; ++i) 
    {
      w_.push_back(dist(rng_));
    }
  }

  float Perceptron::preactivation(const std::vector<float>& x) const 
  {
    if (x.size() != w_.size()) 
    {
      throw std::invalid_argument("Perceptron::preactivation: input size mismatch");
    }
    
    float z = b_;
    for (std::size_t i = 0; i < w_.size(); ++i) 
    {
      z += w_[i] * x[i];
    }
    
    return z;
  }

  float Perceptron::forward(const std::vector<float>& x) const 
  {
    return apply_activation(activation_, preactivation(x));
  }

  float Perceptron::predict(const std::vector<float>& x) const 
  {
    if (activation_ == Activation::Step) 
    {
      return forward(x);
    }
    
    return forward(x) >= 0.5f ? 1.0f : 0.0f;
  }

  void Perceptron::update(const Sample& s, float y) 
  {
    const float error = s.label - y;
    float delta = error;
    if (activation_ == Activation::Sigmoid) 
    {
      delta = error * y * (1.0f - y);
    }
    
    for (std::size_t i = 0; i < w_.size(); ++i) 
    {
      w_[i] += lr_ * delta * s.x[i];
    }
    
    b_ += lr_ * delta;
  }

  void Perceptron::train(Dataset& data, std::size_t epochs) 
  {
    for (std::size_t e = 0; e < epochs; ++e) 
    {
      std::shuffle(data.samples.begin(), data.samples.end(), rng_);
      for (const Sample& s : data.samples) 
      {
        update(s, forward(s.x));
      }
    }
  }

  float Perceptron::loss(const Dataset& data) const 
  {
    if (data.samples.empty()) 
    {
      return 0.0f;
    }
    
    float sum = 0.0f;
    for (const Sample& s : data.samples) 
    {
      const float diff = s.label - forward(s.x);
      sum += 0.5f * diff * diff;
    }
    
    return sum / static_cast<float>(data.samples.size());
  }

  float Perceptron::accuracy(const Dataset& data) const 
  {
    if (data.samples.empty()) 
    {
      return 0.0f;
    }
    
    std::size_t correct = 0;
    for (const Sample& s : data.samples) 
    {
      if (predict(s.x) == s.label) 
      {
        ++correct;
      }
    }
    
    return static_cast<float>(correct) / static_cast<float>(data.samples.size());
  }

  void Perceptron::set_weights(const std::vector<float>& w, float b) 
  {
    if (w.size() != w_.size()) 
    {
      throw std::invalid_argument("Perceptron::set_weights: size mismatch");
    }
    
    w_ = w;
    b_ = b;
  }

  PerceptronLayer::PerceptronLayer(std::size_t n_inputs, std::size_t n_neurons,
                                   Activation activation, unsigned seed)
    : n_inputs_(n_inputs), n_neurons_(n_neurons), activation_(activation), w_(n_inputs * n_neurons),
      b_(n_neurons, 0.0f) 
  {
    if (n_inputs == 0 || n_neurons == 0) 
    {
      throw std::invalid_argument("PerceptronLayer: dimensions must be non-zero");
    }
    
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& value : w_) 
    {
      value = dist(rng);
    }
  }

  void PerceptronLayer::forward_preactivation(const std::vector<float>& x, std::size_t batch,
                                              std::vector<float>& y) const 
  {
    if (x.size() != batch * n_inputs_) 
    {
      throw std::invalid_argument("PerceptronLayer::forward_preactivation: input size mismatch");
    }
    
    y.assign(batch * n_neurons_, 0.0f);
    for (std::size_t i = 0; i < batch; ++i) 
    {
      const float* x_row = &x[i * n_inputs_];
      for (std::size_t j = 0; j < n_neurons_; ++j) 
      {
        const float* w_row = &w_[j * n_inputs_];
        float acc = b_[j];
        for (std::size_t k = 0; k < n_inputs_; ++k) 
        {
          acc += x_row[k] * w_row[k];
        }
        
        y[i * n_neurons_ + j] = acc;
      }
    }
  }

  void PerceptronLayer::forward(const std::vector<float>& x, std::size_t batch,
                                std::vector<float>& y) const 
  {
    forward_preactivation(x, batch, y);
    for (float& value : y) 
    {
      value = apply_activation(activation_, value);
    }
  }

  std::vector<float> PerceptronLayer::forward(const std::vector<float>& x,
                                              std::size_t batch) const 
  {
    std::vector<float> y;
    forward(x, batch, y);
    return y;
  }

}
