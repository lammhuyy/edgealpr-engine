#include "edgealpr/vision/detector_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edgealpr::vision {

namespace {

constexpr std::size_t kDynamicCandidateCap = 8400u;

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

float read_elem_as_float(const inference::TensorView& view, std::size_t idx) noexcept {
  if (view.dtype == inference::DataType::kFloat32) {
    return static_cast<const float*>(view.data)[idx];
  }
  if (view.dtype == inference::DataType::kFloat16) {
    return float16_to_float32(static_cast<const std::uint16_t*>(view.data)[idx]);
  }
  return 0.0f;
}

float sigmoid(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

float apply_score_semantics(float raw, model_package::DetectorScoreSemantics sem) noexcept {
  if (sem == model_package::DetectorScoreSemantics::kLogit) {
    return sigmoid(raw);
  }
  return raw;
}

float compute_iou(const DetectorCandidate& a, const DetectorCandidate& b) noexcept {
  const float ix1 = std::max(a.x1, b.x1);
  const float iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2);
  const float iy2 = std::min(a.y2, b.y2);
  const float iw = std::max(0.0f, ix2 - ix1);
  const float ih = std::max(0.0f, iy2 - iy1);
  const float inter = iw * ih;
  if (inter <= 0.0f) {
    return 0.0f;
  }
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float denom = area_a + area_b - inter;
  return denom > 0.0f ? (inter / denom) : 0.0f;
}

}  // namespace

bool DetectorPostprocessor::configure(const model_package::DetectorOutputSpec& out_spec,
                                      const model_package::DetectorPostprocessSpec& post_spec,
                                      std::uint32_t model_width,
                                      std::uint32_t model_height,
                                      std::string* error_out) {
  configured_ = false;
  if (out_spec.tensors.empty() || model_width == 0u || model_height == 0u) {
    if (error_out != nullptr) {
      *error_out = "DetectorPostprocessor requires non-empty output tensors and positive model dims";
    }
    return false;
  }

  for (const auto& t : out_spec.tensors) {
    if (t.dtype != inference::DataType::kFloat32 && t.dtype != inference::DataType::kFloat16) {
      if (error_out != nullptr) {
        *error_out = "DetectorPostprocessor supports float32/float16 output tensors";
      }
      return false;
    }
  }

  const auto& t0 = out_spec.tensors[0];
  if (out_spec.tensors.size() >= 2u && t0.shape.rank == 3u && t0.shape.dims[2] == 4) {
    layout_kind_ = LayoutKind::kTwoTensorBoxesScores;
    max_candidates_ =
        t0.shape.dims[1] > 0 ? static_cast<std::size_t>(t0.shape.dims[1]) : kDynamicCandidateCap;
    channel_count_ = 4u;
  } else if (t0.shape.rank == 3u) {
    const std::int64_t d1 = t0.shape.dims[1];
    const std::int64_t d2 = t0.shape.dims[2];
    // Infer [1, C, N] vs [1, N, C]:
    // [1, N, C] when C is in [5, 16] and N < 5 or N > C, or whenever d1 < 5 and d2 >= 5.
    if ((d2 >= 5 && d2 <= 16 && d1 >= 0 && (d1 < 5 || d1 > d2)) || (d1 < 5 && d2 >= 5)) {
      layout_kind_ = LayoutKind::kBoxesFirst;
      max_candidates_ = d1 > 0 ? static_cast<std::size_t>(d1) : kDynamicCandidateCap;
      channel_count_ = static_cast<std::size_t>(d2);
    } else if (d1 >= 5) {
      layout_kind_ = LayoutKind::kChannelsFirst;
      channel_count_ = static_cast<std::size_t>(d1);
      max_candidates_ = d2 > 0 ? static_cast<std::size_t>(d2) : kDynamicCandidateCap;
    } else {
      if (error_out != nullptr) {
        *error_out = "Detector output tensor must have at least 5 fields per candidate";
      }
      return false;
    }
  } else {
    if (error_out != nullptr) {
      *error_out = "Detector output tensor must have rank 3 ([1, C, N] or [1, N, C])";
    }
    return false;
  }

  out_spec_ = out_spec;
  post_spec_ = post_spec;
  model_width_ = model_width;
  model_height_ = model_height;

  candidates_.reserve(max_candidates_);
  suppressed_.reserve(max_candidates_);
  configured_ = true;
  return true;
}

bool DetectorPostprocessor::decode(const inference::TensorViewSet& outputs,
                                   const PreprocessTransform& transform,
                                   pipeline::DetectionBox* out_boxes,
                                   std::size_t max_boxes,
                                   std::size_t& out_count) noexcept {
  out_count = 0u;
  if (!configured_ || outputs.count == 0u || transform.scale_x <= 0.0f || transform.scale_y <= 0.0f) {
    return false;
  }
  if (max_boxes > 0u && out_boxes == nullptr) {
    return false;
  }

  const auto& v0 = outputs.tensors[0];
  if (v0.data == nullptr || v0.shape.rank != 3u ||
      (v0.dtype != inference::DataType::kFloat32 && v0.dtype != inference::DataType::kFloat16)) {
    return false;
  }

  std::size_t n_cand = 0u;
  std::size_t channels = channel_count_;
  if (layout_kind_ == LayoutKind::kChannelsFirst) {
    if (v0.shape.dims[1] <= 0 || v0.shape.dims[2] <= 0) {
      return false;
    }
    channels = static_cast<std::size_t>(v0.shape.dims[1]);
    n_cand = static_cast<std::size_t>(v0.shape.dims[2]);
  } else if (layout_kind_ == LayoutKind::kBoxesFirst) {
    if (v0.shape.dims[1] <= 0 || v0.shape.dims[2] <= 0) {
      return false;
    }
    n_cand = static_cast<std::size_t>(v0.shape.dims[1]);
    channels = static_cast<std::size_t>(v0.shape.dims[2]);
  } else {
    if (outputs.count < 2u || outputs.tensors[1].data == nullptr || v0.shape.dims[1] <= 0 ||
        (outputs.tensors[1].dtype != inference::DataType::kFloat32 &&
         outputs.tensors[1].dtype != inference::DataType::kFloat16)) {
      return false;
    }
    n_cand = static_cast<std::size_t>(v0.shape.dims[1]);
  }

  const std::size_t bounded_cand = std::min(n_cand, candidates_.capacity());
  candidates_.clear();

  auto read_field = [&](std::size_t cand_idx, std::size_t ch) noexcept -> float {
    if (layout_kind_ == LayoutKind::kChannelsFirst) {
      return read_elem_as_float(v0, ch * n_cand + cand_idx);
    }
    return read_elem_as_float(v0, cand_idx * channels + ch);
  };

  for (std::size_t i = 0u; i < bounded_cand; ++i) {
    float conf = 0.0f;
    if (layout_kind_ == LayoutKind::kTwoTensorBoxesScores) {
      conf = apply_score_semantics(
          read_elem_as_float(outputs.tensors[1], i), out_spec_.score_semantics);
    } else if (out_spec_.score_semantics == model_package::DetectorScoreSemantics::kObjectnessTimesClass) {
      if (channels >= 6u) {
        const float obj = read_field(i, 4u);
        float max_cls = read_field(i, 5u);
        for (std::size_t c = 6u; c < channels; ++c) {
          max_cls = std::max(max_cls, read_field(i, c));
        }
        conf = obj * max_cls;
      } else {
        conf = read_field(i, 4u);
      }
    } else {
      float best_raw = read_field(i, 4u);
      for (std::size_t c = 5u; c < channels; ++c) {
        best_raw = std::max(best_raw, read_field(i, c));
      }
      conf = apply_score_semantics(best_raw, out_spec_.score_semantics);
    }

    if (!std::isfinite(conf) || conf < post_spec_.conf_threshold) {
      continue;
    }

    const float b0 = read_field(i, 0u);
    const float b1 = read_field(i, 1u);
    const float b2 = read_field(i, 2u);
    const float b3 = read_field(i, 3u);

    float mx1 = 0.0f;
    float my1 = 0.0f;
    float mx2 = 0.0f;
    float my2 = 0.0f;
    if (out_spec_.box_format == model_package::BoxFormat::kXywh) {
      const float half_w = b2 * 0.5f;
      const float half_h = b3 * 0.5f;
      mx1 = b0 - half_w;
      my1 = b1 - half_h;
      mx2 = b0 + half_w;
      my2 = b1 + half_h;
    } else {
      mx1 = b0;
      my1 = b1;
      mx2 = b2;
      my2 = b3;
    }

    if (out_spec_.coords_normalized) {
      const auto mw = static_cast<float>(model_width_);
      const auto mh = static_cast<float>(model_height_);
      mx1 *= mw;
      mx2 *= mw;
      my1 *= mh;
      my2 *= mh;
    }

    // Map from model input pixels back to original source-frame pixels and clamp.
    const auto src_w_f = static_cast<float>(transform.src_width);
    const auto src_h_f = static_cast<float>(transform.src_height);
    const float fx1 = std::clamp((mx1 - transform.pad_x) / transform.scale_x, 0.0f, src_w_f);
    const float fy1 = std::clamp((my1 - transform.pad_y) / transform.scale_y, 0.0f, src_h_f);
    const float fx2 = std::clamp((mx2 - transform.pad_x) / transform.scale_x, 0.0f, src_w_f);
    const float fy2 = std::clamp((my2 - transform.pad_y) / transform.scale_y, 0.0f, src_h_f);

    if (fx2 <= fx1 || fy2 <= fy1) {
      continue;
    }

    candidates_.push_back(DetectorCandidate{fx1, fy1, fx2, fy2, conf});
  }

  if (candidates_.empty()) {
    return true;
  }

  std::sort(candidates_.begin(), candidates_.end(),
            [](const DetectorCandidate& a, const DetectorCandidate& b) noexcept {
              return a.confidence > b.confidence;
            });

  if (out_spec_.nms_applied) {
    const std::size_t emit = std::min(candidates_.size(), max_boxes);
    for (std::size_t i = 0u; i < emit; ++i) {
      out_boxes[i] = pipeline::DetectionBox{
          pipeline::BoundingBox{candidates_[i].x1, candidates_[i].y1,
                                candidates_[i].x2, candidates_[i].y2},
          candidates_[i].confidence,
      };
    }
    out_count = emit;
    return true;
  }

  suppressed_.assign(candidates_.size(), 0u);
  for (std::size_t i = 0u; i < candidates_.size() && out_count < max_boxes; ++i) {
    if (suppressed_[i] != 0u) {
      continue;
    }
    const auto& keep = candidates_[i];
    out_boxes[out_count++] = pipeline::DetectionBox{
        pipeline::BoundingBox{keep.x1, keep.y1, keep.x2, keep.y2},
        keep.confidence,
    };
    for (std::size_t j = i + 1u; j < candidates_.size(); ++j) {
      if (suppressed_[j] == 0u &&
          compute_iou(keep, candidates_[j]) > post_spec_.nms_iou_threshold) {
        suppressed_[j] = 1u;
      }
    }
  }

  return true;
}

}  // namespace edgealpr::vision
