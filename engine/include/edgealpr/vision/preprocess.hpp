#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgealpr/model_package/manifest.hpp"
#include "messages.hpp"

namespace edgealpr::vision {

struct CropRect {
  std::uint32_t x = 0;
  std::uint32_t y = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct PreprocessTransform {
  std::uint32_t src_width = 0;
  std::uint32_t src_height = 0;
  std::uint32_t dst_width = 0;
  std::uint32_t dst_height = 0;
  float scale_x = 1.0f;
  float scale_y = 1.0f;
  float pad_x = 0.0f;
  float pad_y = 0.0f;
};

/// Manifest-driven image/crop preprocessor.
/// All lookup scratch tables are allocated once in configure(); process() and
/// process_crop() perform zero heap allocations and never throw.
class Preprocessor {
 public:
  bool configure(const model_package::ModelInputSpec& spec,
                 std::uint32_t max_src_width,
                 std::uint32_t max_src_height,
                 std::string* error_out = nullptr);

  [[nodiscard]] bool process(const std::uint8_t* src_data,
                             std::uint32_t src_width,
                             std::uint32_t src_height,
                             std::uint32_t src_stride_bytes,
                             pipeline::PixelFormat src_format,
                             void* dst_data,
                             std::size_t dst_byte_size,
                             PreprocessTransform& out_transform) const noexcept;

  [[nodiscard]] bool process_crop(const std::uint8_t* src_data,
                                  std::uint32_t src_width,
                                  std::uint32_t src_height,
                                  std::uint32_t src_stride_bytes,
                                  pipeline::PixelFormat src_format,
                                  CropRect crop,
                                  void* dst_data,
                                  std::size_t dst_byte_size,
                                  PreprocessTransform& out_transform) const noexcept;

  [[nodiscard]] std::size_t output_byte_size() const noexcept { return output_bytes_; }
  [[nodiscard]] std::uint32_t target_width() const noexcept { return dst_width_; }
  [[nodiscard]] std::uint32_t target_height() const noexcept { return dst_height_; }
  [[nodiscard]] std::uint32_t target_channels() const noexcept { return dst_channels_; }
  [[nodiscard]] const model_package::ModelInputSpec& spec() const noexcept { return spec_; }
  [[nodiscard]] bool is_configured() const noexcept { return configured_; }

 private:
  struct BilinearTap {
    std::uint32_t idx0 = 0;
    std::uint32_t idx1 = 0;
    float w0 = 1.0f;
    float w1 = 0.0f;
  };

  bool configured_ = false;
  model_package::ModelInputSpec spec_{};
  std::uint32_t dst_width_ = 0;
  std::uint32_t dst_height_ = 0;
  std::uint32_t dst_channels_ = 0;
  std::size_t output_bytes_ = 0;

  // norm(x_c) = x_c * norm_alpha_[c] + norm_beta_[c], indexed by target color channel.
  std::array<float, 4> norm_alpha_{};
  std::array<float, 4> norm_beta_{};
  std::array<float, 4> pad_norm_{};

  // Preallocated 1D bilinear tap tables resized once in configure() to [dst_width_], [dst_height_].
  mutable std::vector<BilinearTap> x_taps_{};
  mutable std::vector<BilinearTap> y_taps_{};
};

}  // namespace edgealpr::vision
