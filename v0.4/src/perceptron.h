#pragma once

#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace p1 
{
  enum class Activation { Step, Sigmoid };

  float step_activation(float z);
  float sigmoid_activation(float z);
  float apply_activation(Activation activation, float z);

  struct Sample {
    std::vector<float> x;
    float label;
  };

  class Dataset {
    public:
      std::vector<Sample> samples;

      std::size_t n_features() const 
      {
        return samples.empty() ? 0 : samples.front().x.size();
      }
  };

  Dataset make_blobs(std::size_t n_per_class, float sigma, unsigned seed);
  Dataset make_xor(std::size_t n_per_class, unsigned seed);
  bool load_mnist(const std::string& images_path, const std::string& labels_path,
                  std::vector<std::vector<float>>& images, std::vector<int>& labels, std::size_t max_count = 0);

  class Perceptron {
    public:
      Perceptron(std::size_t n_inputs, Activation activation = Activation::Sigmoid,
                 float learning_rate = 0.1f, unsigned seed = std::random_device{}());

      float preactivation(const std::vector<float>& x) const;
      float forward(const std::vector<float>& x) const;
      float predict(const std::vector<float>& x) const;
      void train(Dataset& data, std::size_t epochs);

      float loss(const Dataset& data) const;
      float accuracy(const Dataset& data) const;

      void set_weights(const std::vector<float>& w, float b);
      const std::vector<float>& weights() const 
      { 
        return w_; 
      }
      
      float bias() const 
      {
        return b_; 
      }

      Activation activation() const 
      { 
        return activation_; 
      }

    private:
      void update(const Sample& s, float y);

      std::vector<float> w_;
      float b_ = 0.0f;
      Activation activation_;
      float lr_;
      std::mt19937 rng_;
  };

  class PerceptronLayer {
    public:
      PerceptronLayer(std::size_t n_inputs, std::size_t n_neurons, Activation activation,
                      unsigned seed = std::random_device{}());

      void forward(const std::vector<float>& x, std::size_t batch, std::vector<float>& y) const;
      std::vector<float> forward(const std::vector<float>& x, std::size_t batch) const;
      void forward_preactivation(const std::vector<float>& x, std::size_t batch,
                                 std::vector<float>& y) const;

      std::size_t n_inputs() const 
      { 
        return n_inputs_; 
      }

      std::size_t n_neurons() const 
      { 
        return n_neurons_; 
      }
      
      const std::vector<float>& weights() const 
      {
        return w_; 
      }

      const std::vector<float>& biases() const 
      {
        return b_; 
      }

      std::vector<float>& weights() 
      {
        return w_; 
      }

      std::vector<float>& biases()
      {
        return b_; 
      }
      
      Activation activation() const 
      {
        return activation_; 
      }

    private:
      std::size_t n_inputs_;
      std::size_t n_neurons_;
      Activation activation_;
      std::vector<float> w_;
      std::vector<float> b_;
  };

} // namespace p1
