#include "edgealpr/vision/ocr_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edgealpr::vision {

namespace {

float float16_to_float32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
  const std::uint32_t exp = (h >> 10u) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t f_bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      f_bits = sign;
    } else {
      std::uint32_t e = 127u - 14u;
      std::uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03FFu;
      f_bits = sign | (e << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    f_bits = sign | 0x7F800000u | (mant << 13u);
  } else {
    f_bits = sign | ((exp + 127u - 15u) << 23u) | (mant << 13u);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

float read_val(const inference::TensorView& view, std::size_t idx) noexcept {
  if (view.dtype == inference::DataType::kFloat32) {
    return static_cast<const float*>(view.data)[idx];
  }
  if (view.dtype == inference::DataType::kFloat16) {
    return float16_to_float32(static_cast<const std::uint16_t*>(view.data)[idx]);
  }
  return 0.0f;
}

}  // namespace

bool OcrPostprocessor::configure(const model_package::OcrOutputSpec& out_spec,
                                 const model_package::OcrPostprocessSpec& post_spec,
                                 std::string* error_out) {
  configured_ = false;
  if (out_spec.tensors.empty() || post_spec.charset.empty()) {
    if (error_out != nullptr) {
      *error_out = "OcrPostprocessor requires output tensors and non-empty charset";
    }
    return false;
  }
  if (post_spec.blank_token_index >= post_spec.charset.size()) {
    if (error_out != nullptr) {
      *error_out = "OCR blank_token_index exceeds charset size";
    }
    return false;
  }

  const auto& t0 = out_spec.tensors[0];
  if (t0.shape.rank < 2u || t0.shape.rank > 3u) {
    if (error_out != nullptr) {
      *error_out = "OCR output tensor must have rank 2 or 3 ([B, T, C] or [T, C])";
    }
    return false;
  }
  if (t0.dtype != inference::DataType::kFloat32 && t0.dtype != inference::DataType::kFloat16) {
    if (error_out != nullptr) {
      *error_out = "OcrPostprocessor supports float32/float16 output tensors";
    }
    return false;
  }

  const std::int64_t class_dim = t0.shape.dims[t0.shape.rank - 1u];
  if (class_dim > 0 && class_dim != static_cast<std::int64_t>(post_spec.charset.size())) {
    if (error_out != nullptr) {
      *error_out = "OCR output class dimension mismatches charset size";
    }
    return false;
  }

  out_spec_ = out_spec;
  post_spec_ = post_spec;
  num_classes_ = post_spec.charset.size();
  configured_ = true;
  return true;
}

bool OcrPostprocessor::decode(const inference::TensorViewSet& outputs,
                              std::size_t batch_idx,
                              char* out_utf8,
                              std::size_t out_capacity,
                              std::size_t& out_len,
                              float& out_confidence) const noexcept {
  out_len = 0u;
  out_confidence = 0.0f;
  if (!configured_ || outputs.count == 0u) {
    return false;
  }
  if (out_capacity > 0u && out_utf8 == nullptr) {
    return false;
  }

  const auto& view = outputs.tensors[0];
  if (view.data == nullptr || (view.dtype != inference::DataType::kFloat32 &&
                               view.dtype != inference::DataType::kFloat16)) {
    return false;
  }

  std::size_t batch_size = 1u;
  std::size_t steps = 0u;
  std::size_t classes = 0u;
  if (view.shape.rank == 3u) {
    if (view.shape.dims[0] <= 0 || view.shape.dims[1] <= 0 || view.shape.dims[2] <= 0) {
      return false;
    }
    batch_size = static_cast<std::size_t>(view.shape.dims[0]);
    steps = static_cast<std::size_t>(view.shape.dims[1]);
    classes = static_cast<std::size_t>(view.shape.dims[2]);
  } else if (view.shape.rank == 2u) {
    if (view.shape.dims[0] <= 0 || view.shape.dims[1] <= 0) {
      return false;
    }
    steps = static_cast<std::size_t>(view.shape.dims[0]);
    classes = static_cast<std::size_t>(view.shape.dims[1]);
  } else {
    return false;
  }

  if (batch_idx >= batch_size || classes != num_classes_) {
    return false;
  }

  const std::size_t batch_offset = batch_idx * steps * classes;
  const std::size_t blank_idx = post_spec_.blank_token_index;
  std::size_t prev_idx = blank_idx;
  double prob_sum = 0.0;
  std::size_t emitted_tokens = 0u;

  for (std::size_t t = 0u; t < steps; ++t) {
    const std::size_t row_off = batch_offset + t * classes;

    std::size_t best_c = 0u;
    float best_val = read_val(view, row_off);
    for (std::size_t c = 1u; c < classes; ++c) {
      const float v = read_val(view, row_off + c);
      if (v > best_val) {
        best_val = v;
        best_c = c;
      }
    }

    if (best_c == blank_idx) {
      prev_idx = blank_idx;
      continue;
    }
    if (best_c == prev_idx) {
      continue;
    }
    prev_idx = best_c;

    float step_prob = best_val;
    if (out_spec_.score_semantics == model_package::OcrScoreSemantics::kLogSoftmax) {
      step_prob = std::exp(best_val);
    } else if (out_spec_.score_semantics == model_package::OcrScoreSemantics::kLogit) {
      double denom = 0.0;
      for (std::size_t c = 0u; c < classes; ++c) {
        denom += std::exp(static_cast<double>(read_val(view, row_off + c) - best_val));
      }
      step_prob = denom > 0.0 ? static_cast<float>(1.0 / denom) : 0.0f;
    }
    step_prob = std::clamp(step_prob, 0.0f, 1.0f);
    prob_sum += static_cast<double>(step_prob);
    ++emitted_tokens;

    const std::string& token = post_spec_.charset[best_c];
    if (out_utf8 != nullptr && out_len + token.size() <= out_capacity) {
      std::memcpy(out_utf8 + out_len, token.data(), token.size());
      out_len += token.size();
    }
  }

  if (out_utf8 != nullptr && out_len < out_capacity) {
    out_utf8[out_len] = '\0';
  }
  out_confidence = emitted_tokens > 0u
                       ? static_cast<float>(prob_sum / static_cast<double>(emitted_tokens))
                       : 0.0f;
  return true;
}

}  // namespace edgealpr::vision
