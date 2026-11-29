#include "edgealpr/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edgealpr::vision {

namespace {

std::size_t dtype_bytes(inference::DataType dtype) noexcept {
  switch (dtype) {
    case inference::DataType::kFloat32:
      return 4u;
    case inference::DataType::kFloat16:
      return 2u;
    case inference::DataType::kUInt8:
    case inference::DataType::kInt8:
      return 1u;
    case inference::DataType::kInt32:
    case inference::DataType::kInt64:
      return 0u;
  }
  return 0u;
}

std::uint16_t float32_to_float16(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16u) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
  const std::uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint32_t>(exp) << 10u) | (mant >> 13u));
}

void write_typed_value(void* dst_base,
                       std::size_t elem_idx,
                       inference::DataType dtype,
                       float val) noexcept {
  switch (dtype) {
    case inference::DataType::kFloat32: {
      static_cast<float*>(dst_base)[elem_idx] = val;
      break;
    }
    case inference::DataType::kFloat16: {
      static_cast<std::uint16_t*>(dst_base)[elem_idx] = float32_to_float16(val);
      break;
    }
    case inference::DataType::kUInt8: {
      const float clamped = std::clamp(std::round(val), 0.0f, 255.0f);
      static_cast<std::uint8_t*>(dst_base)[elem_idx] = static_cast<std::uint8_t>(clamped);
      break;
    }
    case inference::DataType::kInt8: {
      const float clamped = std::clamp(std::round(val), -128.0f, 127.0f);
      static_cast<std::int8_t*>(dst_base)[elem_idx] = static_cast<std::int8_t>(clamped);
      break;
    }
    case inference::DataType::kInt32:
    case inference::DataType::kInt64:
      break;
  }
}

void sample_rgb(const std::uint8_t* src,
                std::uint32_t src_height,
                std::uint32_t stride,
                pipeline::PixelFormat fmt,
                std::uint32_t x,
                std::uint32_t y,
                float& r_out,
                float& g_out,
                float& b_out) noexcept {
  switch (fmt) {
    case pipeline::PixelFormat::kRGB8: {
      const std::uint8_t* p = src + static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x) * 3u;
      r_out = static_cast<float>(p[0]);
      g_out = static_cast<float>(p[1]);
      b_out = static_cast<float>(p[2]);
      return;
    }
    case pipeline::PixelFormat::kBGR8: {
      const std::uint8_t* p = src + static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x) * 3u;
      b_out = static_cast<float>(p[0]);
      g_out = static_cast<float>(p[1]);
      r_out = static_cast<float>(p[2]);
      return;
    }
    case pipeline::PixelFormat::kGray8: {
      const float g = static_cast<float>(src[static_cast<std::size_t>(y) * stride + x]);
      r_out = g;
      g_out = g;
      b_out = g;
      return;
    }
    case pipeline::PixelFormat::kNV12:
    case pipeline::PixelFormat::kYUV420: {
      const std::size_t y_plane_bytes = static_cast<std::size_t>(stride) * src_height;
      const std::uint8_t y_val = src[static_cast<std::size_t>(y) * stride + x];
      const std::uint32_t uv_x = x / 2u;
      const std::uint32_t uv_y = y / 2u;
      const std::uint32_t uv_stride = (stride + 1u) / 2u;
      std::uint8_t u_val = 128u;
      std::uint8_t v_val = 128u;
      if (fmt == pipeline::PixelFormat::kNV12) {
        const std::size_t uv_offset = y_plane_bytes + static_cast<std::size_t>(uv_y) * stride +
                                      static_cast<std::size_t>(uv_x) * 2u;
        u_val = src[uv_offset];
        v_val = src[uv_offset + 1u];
      } else {
        const std::size_t u_plane_bytes =
            static_cast<std::size_t>(uv_stride) * ((src_height + 1u) / 2u);
        const std::size_t uv_idx = static_cast<std::size_t>(uv_y) * uv_stride + uv_x;
        u_val = src[y_plane_bytes + uv_idx];
        v_val = src[y_plane_bytes + u_plane_bytes + uv_idx];
      }
      const float c = static_cast<float>(y_val) - 16.0f;
      const float d = static_cast<float>(u_val) - 128.0f;
      const float e = static_cast<float>(v_val) - 128.0f;
      r_out = std::clamp(1.164f * c + 1.596f * e, 0.0f, 255.0f);
      g_out = std::clamp(1.164f * c - 0.392f * d - 0.813f * e, 0.0f, 255.0f);
      b_out = std::clamp(1.164f * c + 2.017f * d, 0.0f, 255.0f);
      return;
    }
  }
}

}  // namespace

bool Preprocessor::configure(const model_package::ModelInputSpec& spec,
                             std::uint32_t max_src_width,
                             std::uint32_t max_src_height,
                             std::string* error_out) {
  (void)max_src_width;
  (void)max_src_height;
  configured_ = false;

  if (spec.tensor.shape.rank != 4u) {
    if (error_out != nullptr) {
      *error_out = "Preprocessor requires 4D input tensor shape";
    }
    return false;
  }

  std::int64_t c = 0;
  std::int64_t h = 0;
  std::int64_t w = 0;
  if (spec.layout == model_package::TensorLayout::kNchw) {
    c = spec.tensor.shape.dims[1];
    h = spec.tensor.shape.dims[2];
    w = spec.tensor.shape.dims[3];
  } else {
    h = spec.tensor.shape.dims[1];
    w = spec.tensor.shape.dims[2];
    c = spec.tensor.shape.dims[3];
  }

  if (c != 3 || h <= 0 || w <= 0) {
    if (error_out != nullptr) {
      *error_out = "Preprocessor requires 3 channels and positive static H/W dimensions";
    }
    return false;
  }

  const std::size_t elem_size = dtype_bytes(spec.tensor.dtype);
  if (elem_size == 0u) {
    if (error_out != nullptr) {
      *error_out = "Unsupported Preprocessor target dtype";
    }
    return false;
  }

  spec_ = spec;
  dst_channels_ = static_cast<std::uint32_t>(c);
  dst_height_ = static_cast<std::uint32_t>(h);
  dst_width_ = static_cast<std::uint32_t>(w);
  output_bytes_ = static_cast<std::size_t>(dst_channels_) * dst_height_ * dst_width_ * elem_size;

  if (spec.normalization.mode == model_package::NormalizationMode::kScale) {
    for (std::size_t ch = 0; ch < 3u; ++ch) {
      norm_alpha_[ch] = spec.normalization.scale;
      norm_beta_[ch] = 0.0f;
    }
  } else {
    const std::size_t cnt = spec.normalization.mean_std_count;
    if (cnt != 1u && cnt != 3u) {
      if (error_out != nullptr) {
        *error_out = "mean/std length must be 1 or 3 for 3-channel inputs";
      }
      return false;
    }
    for (std::size_t ch = 0; ch < 3u; ++ch) {
      const std::size_t stat_idx = (cnt == 1u) ? 0u : ch;
      const float s = spec.normalization.std[stat_idx];
      if (s <= 0.0f) {
        if (error_out != nullptr) {
          *error_out = "Normalization std must be > 0";
        }
        return false;
      }
      norm_alpha_[ch] = 1.0f / (255.0f * s);
      norm_beta_[ch] = -spec.normalization.mean[stat_idx] / s;
    }
  }

  const float pad_f = static_cast<float>(spec.resize_policy.pad_value);
  for (std::size_t ch = 0; ch < 3u; ++ch) {
    pad_norm_[ch] = pad_f * norm_alpha_[ch] + norm_beta_[ch];
  }

  x_taps_.resize(dst_width_);
  y_taps_.resize(dst_height_);
  configured_ = true;
  return true;
}

bool Preprocessor::process(const std::uint8_t* src_data,
                           std::uint32_t src_width,
                           std::uint32_t src_height,
                           std::uint32_t src_stride_bytes,
                           pipeline::PixelFormat src_format,
                           void* dst_data,
                           std::size_t dst_byte_size,
                           PreprocessTransform& out_transform) const noexcept {
  return process_crop(src_data,
                      src_width,
                      src_height,
                      src_stride_bytes,
                      src_format,
                      CropRect{0u, 0u, src_width, src_height},
                      dst_data,
                      dst_byte_size,
                      out_transform);
}

bool Preprocessor::process_crop(const std::uint8_t* src_data,
                                std::uint32_t src_width,
                                std::uint32_t src_height,
                                std::uint32_t src_stride_bytes,
                                pipeline::PixelFormat src_format,
                                CropRect crop,
                                void* dst_data,
                                std::size_t dst_byte_size,
                                PreprocessTransform& out_transform) const noexcept {
  if (!configured_ || src_data == nullptr || dst_data == nullptr) {
    return false;
  }
  if (dst_byte_size < output_bytes_ || src_width == 0u || src_height == 0u) {
    return false;
  }
  if (crop.width == 0u || crop.height == 0u ||
      crop.x + crop.width > src_width || crop.y + crop.height > src_height) {
    return false;
  }
  const std::uint32_t min_stride =
      (src_format == pipeline::PixelFormat::kRGB8 || src_format == pipeline::PixelFormat::kBGR8)
          ? src_width * 3u
          : src_width;
  if (src_stride_bytes < min_stride) {
    return false;
  }

  std::uint32_t new_w = dst_width_;
  std::uint32_t new_h = dst_height_;
  std::uint32_t pad_x = 0u;
  std::uint32_t pad_y = 0u;
  float scale_x = static_cast<float>(dst_width_) / static_cast<float>(crop.width);
  float scale_y = static_cast<float>(dst_height_) / static_cast<float>(crop.height);

  if (spec_.resize_policy.mode == model_package::ResizeMode::kLetterbox) {
    const float scale = std::min(scale_x, scale_y);
    new_w = static_cast<std::uint32_t>(
        std::max<long>(1L, std::lround(static_cast<double>(crop.width) * scale)));
    new_h = static_cast<std::uint32_t>(
        std::max<long>(1L, std::lround(static_cast<double>(crop.height) * scale)));
    new_w = std::min(new_w, dst_width_);
    new_h = std::min(new_h, dst_height_);
    pad_x = (dst_width_ - new_w) / 2u;
    pad_y = (dst_height_ - new_h) / 2u;
    scale_x = scale;
    scale_y = scale;
  }

  out_transform = PreprocessTransform{
      crop.width,
      crop.height,
      dst_width_,
      dst_height_,
      scale_x,
      scale_y,
      static_cast<float>(pad_x),
      static_cast<float>(pad_y),
  };

  auto fill_taps = [](std::uint32_t offset, std::uint32_t src_len, std::uint32_t out_len,
                      std::vector<BilinearTap>& taps) noexcept {
    const float ratio = static_cast<float>(src_len) / static_cast<float>(out_len);
    for (std::uint32_t i = 0u; i < out_len; ++i) {
      float f = (static_cast<float>(i) + 0.5f) * ratio - 0.5f;
      f = std::clamp(f, 0.0f, static_cast<float>(src_len - 1u));
      const auto i0 = static_cast<std::uint32_t>(std::floor(f));
      const std::uint32_t i1 = std::min(i0 + 1u, src_len - 1u);
      const float frac = f - static_cast<float>(i0);
      taps[i] = BilinearTap{offset + i0, offset + i1, 1.0f - frac, frac};
    }
  };
  fill_taps(crop.x, crop.width, new_w, x_taps_);
  fill_taps(crop.y, crop.height, new_h, y_taps_);

  const bool is_nchw = (spec_.layout == model_package::TensorLayout::kNchw);
  const bool is_bgr = (spec_.color_order == model_package::ColorOrder::kBgr);
  const std::size_t hw = static_cast<std::size_t>(dst_height_) * dst_width_;
  const inference::DataType dtype = spec_.tensor.dtype;

  for (std::uint32_t dy = 0u; dy < dst_height_; ++dy) {
    const bool y_in_active = (dy >= pad_y && dy < pad_y + new_h);
    const BilinearTap yt = y_in_active ? y_taps_[dy - pad_y] : BilinearTap{};

    for (std::uint32_t dx = 0u; dx < dst_width_; ++dx) {
      const bool x_in_active = (dx >= pad_x && dx < pad_x + new_w);
      std::array<float, 3> out_vals{};

      if (!y_in_active || !x_in_active) {
        out_vals[0] = pad_norm_[0];
        out_vals[1] = pad_norm_[1];
        out_vals[2] = pad_norm_[2];
      } else {
        const BilinearTap& xt = x_taps_[dx - pad_x];
        float r00 = 0.0f;
        float g00 = 0.0f;
        float b00 = 0.0f;
        float r01 = 0.0f;
        float g01 = 0.0f;
        float b01 = 0.0f;
        float r10 = 0.0f;
        float g10 = 0.0f;
        float b10 = 0.0f;
        float r11 = 0.0f;
        float g11 = 0.0f;
        float b11 = 0.0f;

        sample_rgb(src_data, src_height, src_stride_bytes, src_format,
                   xt.idx0, yt.idx0, r00, g00, b00);
        sample_rgb(src_data, src_height, src_stride_bytes, src_format,
                   xt.idx1, yt.idx0, r01, g01, b01);
        sample_rgb(src_data, src_height, src_stride_bytes, src_format,
                   xt.idx0, yt.idx1, r10, g10, b10);
        sample_rgb(src_data, src_height, src_stride_bytes, src_format,
                   xt.idx1, yt.idx1, r11, g11, b11);

        const float w00 = yt.w0 * xt.w0;
        const float w01 = yt.w0 * xt.w1;
        const float w10 = yt.w1 * xt.w0;
        const float w11 = yt.w1 * xt.w1;

        const float r = r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11;
        const float g = g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11;
        const float b = b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11;

        const float c0 = is_bgr ? b : r;
        const float c1 = g;
        const float c2 = is_bgr ? r : b;

        out_vals[0] = c0 * norm_alpha_[0] + norm_beta_[0];
        out_vals[1] = c1 * norm_alpha_[1] + norm_beta_[1];
        out_vals[2] = c2 * norm_alpha_[2] + norm_beta_[2];
      }

      const std::size_t pix_idx = static_cast<std::size_t>(dy) * dst_width_ + dx;
      if (is_nchw) {
        write_typed_value(dst_data, 0u * hw + pix_idx, dtype, out_vals[0]);
        write_typed_value(dst_data, 1u * hw + pix_idx, dtype, out_vals[1]);
        write_typed_value(dst_data, 2u * hw + pix_idx, dtype, out_vals[2]);
      } else {
        const std::size_t base = pix_idx * 3u;
        write_typed_value(dst_data, base + 0u, dtype, out_vals[0]);
        write_typed_value(dst_data, base + 1u, dtype, out_vals[1]);
        write_typed_value(dst_data, base + 2u, dtype, out_vals[2]);
      }
    }
  }

  return true;
}

}  // namespace edgealpr::vision
