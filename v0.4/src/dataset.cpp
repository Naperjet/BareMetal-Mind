#include "perceptron.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <istream>
#include <random>
#include <string>

namespace p1 
{
  Dataset make_blobs(std::size_t n_per_class, float sigma, unsigned seed) 
  {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, sigma);
    const float centers[2][2] = {{-2.0f, -2.0f}, {2.0f, 2.0f}};

    Dataset d;
    d.samples.reserve(2 * n_per_class);
    for (int c = 0; c < 2; ++c) 
    {
      for (std::size_t i = 0; i < n_per_class; ++i) 
      {
        d.samples.push_back({{centers[c][0] + dist(rng), centers[c][1] + dist(rng)},
                              static_cast<float>(c)});
      }
    }
    
    return d;
  }

  Dataset make_xor(std::size_t n_per_class, unsigned seed) 
  {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    Dataset d;
    d.samples.reserve(4 * n_per_class);
    for (std::size_t i = 0; i < 2 * n_per_class; ++i) 
    {
      const float x1 = dist(rng);
      const float x2 = dist(rng);
      const float label = x1 * x2 > 0.0f ? 1.0f : 0.0f;
      d.samples.push_back({{x1, x2}, label});
    }
    
    return d;
  }

  namespace 
  {

    std::uint32_t read_be_u32(std::istream& in) 
    {
      unsigned char bytes[4] = {0, 0, 0, 0};
      in.read(reinterpret_cast<char*>(bytes), 4);
      return (static_cast<std::uint32_t>(bytes[0]) << 24) |
             (static_cast<std::uint32_t>(bytes[1]) << 16) |
             (static_cast<std::uint32_t>(bytes[2]) << 8) | static_cast<std::uint32_t>(bytes[3]);
    }

  } 

  bool load_mnist(const std::string& images_path, const std::string& labels_path,
                  std::vector<std::vector<float>>& images, std::vector<int>& labels,
                  std::size_t max_count) 
  {
    std::ifstream images_in(images_path, std::ios::binary);
    std::ifstream labels_in(labels_path, std::ios::binary);
    if (!images_in || !labels_in) 
    {
      return false;
    }

    const std::uint32_t image_magic = read_be_u32(images_in);
    const std::uint32_t image_count = read_be_u32(images_in);
    const std::uint32_t rows = read_be_u32(images_in);
    const std::uint32_t cols = read_be_u32(images_in);
    const std::uint32_t label_magic = read_be_u32(labels_in);
    const std::uint32_t label_count = read_be_u32(labels_in);

    if (image_magic != 2051u || label_magic != 2049u || image_count != label_count || rows == 0 || cols == 0) 
    {
        return false;
    }

    const std::size_t pixels = static_cast<std::size_t>(rows) * cols;
    const std::size_t count =
        (max_count == 0) ? image_count : std::min<std::size_t>(max_count, image_count);

    images.resize(count);
    labels.resize(count);
    std::vector<unsigned char> raw(pixels);
    for (std::size_t i = 0; i < count; ++i) 
    {
      images_in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(pixels));
      if (!images_in) 
      {
        return false;
      }
      
      images[i].resize(pixels);
      for (std::size_t p = 0; p < pixels; ++p) 
      {
        images[i][p] = static_cast<float>(raw[p]) / 255.0f;
      }
      
      const int label = labels_in.get();
      if (label == std::char_traits<char>::eof()) 
      {
        return false;
      }
      
      labels[i] = label;
    }
    
    return true;
  }

} // namespace p1
