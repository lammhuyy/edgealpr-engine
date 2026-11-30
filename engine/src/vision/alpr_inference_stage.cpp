#include "edgealpr/vision/alpr_inference_stage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "edgealpr/core/result_pool.hpp"

namespace edgealpr::vision {

namespace {

std::size_t clamp_utf8_boundary(const char* data,
                                std::size_t len,
                                std::size_t max_bytes) noexcept {
  if (len <= max_bytes) {
    return len;
  }
  std::size_t cut = max_bytes;
  while (cut > 0u && (static_cast<unsigned char>(data[cut]) & 0xC0u) == 0x80u) {
    --cut;
  }
  return cut;
}

}  // namespace

bool AlprInferenceStage::initialize(const model_package::PackageModelEntry& det_entry,
                                    std::unique_ptr<inference::IInferenceBackend> det_backend,
                                    const model_package::PackageModelEntry& ocr_entry,
                                    std::unique_ptr<inference::IInferenceBackend> ocr_backend,
                                    AlprInferenceStageConfig cfg,
                                    std::string* error_out) {
  initialized_ = false;
  if (!det_backend || !ocr_backend) {
    if (error_out != nullptr) {
      *error_out = "AlprInferenceStage requires non-null detector and OCR backends";
    }
    return false;
  }
  if (!det_entry.detector_output.has_value() || !det_entry.detector_postprocess.has_value()) {
    if (error_out != nullptr) {
      *error_out = "Detector manifest entry missing output or postprocess spec";
    }
    return false;
  }
  if (!ocr_entry.ocr_output.has_value() || !ocr_entry.ocr_postprocess.has_value()) {
    if (error_out != nullptr) {
      *error_out = "OCR manifest entry missing output or postprocess spec";
    }
    return false;
  }
  if (det_backend->input_shape().rank == 0u || ocr_backend->input_shape().rank == 0u) {
    if (error_out != nullptr) {
      *error_out = "Detector and OCR backends must be loaded before initializing stage";
    }
    return false;
  }

  if (!det_pre_.configure(det_entry.input, cfg.max_src_width, cfg.max_src_height, error_out)) {
    return false;
  }
  if (!det_post_.configure(*det_entry.detector_output, *det_entry.detector_postprocess,
                           det_pre_.target_width(), det_pre_.target_height(), error_out)) {
    return false;
  }
  if (!ocr_pre_.configure(ocr_entry.input, cfg.max_src_width, cfg.max_src_height, error_out)) {
    return false;
  }
  if (!ocr_post_.configure(*ocr_entry.ocr_output, *ocr_entry.ocr_postprocess, error_out)) {
    return false;
  }

  det_input_shape_ = det_entry.input.tensor.shape;
  if (det_input_shape_.dims[0] == -1) {
    det_input_shape_.dims[0] = 1;
  }
  ocr_input_shape_ = ocr_entry.input.tensor.shape;
  if (ocr_input_shape_.dims[0] == -1) {
    ocr_input_shape_.dims[0] = 1;
  }

  det_input_dtype_ = det_entry.input.tensor.dtype;
  ocr_input_dtype_ = ocr_entry.input.tensor.dtype;
  det_input_name_ = det_entry.input.tensor.name;
  ocr_input_name_ = ocr_entry.input.tensor.name;

  det_input_buf_.assign(det_pre_.output_byte_size() * static_cast<std::size_t>(det_input_shape_.dims[0]),
                        0u);
  ocr_input_buf_.assign(ocr_pre_.output_byte_size() * static_cast<std::size_t>(ocr_input_shape_.dims[0]),
                        0u);
  det_boxes_scratch_.resize(core::ResultPool::kDefaultMaxDetectionsPerFrame);

  cfg_ = cfg;
  det_backend_ = std::move(det_backend);
  ocr_backend_ = std::move(ocr_backend);
  initialized_ = true;
  return true;
}

bool AlprInferenceStage::process(const pipeline::Frame& frame,
                                 pipeline::DetectionResult& out) noexcept {
  if (!initialized_ || frame.buffer.data == nullptr) {
    return false;
  }

  PreprocessTransform det_tf{};
  if (!det_pre_.process(frame.buffer.data, frame.width, frame.height, frame.buffer.stride_bytes,
                        frame.pixel_format, det_input_buf_.data(), det_input_buf_.size(), det_tf)) {
    return false;
  }

  const inference::TensorView det_view{
      det_input_buf_.data(),
      det_input_buf_.size(),
      det_input_shape_,
      det_input_dtype_,
      det_input_name_,
  };
  const auto det_res = det_backend_->infer(det_view);
  if (!det_res.ok() || !det_res.value.has_value()) {
    return false;
  }

  const std::size_t max_cap = std::min({
      det_boxes_scratch_.size(),
      out.boxes.capacity(),
      out.track_ids.capacity(),
      out.ocr_results.capacity(),
  });
  std::size_t box_count = 0u;
  if (!det_post_.decode(*det_res.value, det_tf, det_boxes_scratch_.data(), max_cap, box_count)) {
    return false;
  }

  std::array<char, 64> text_buf{};
  for (std::size_t i = 0u; i < box_count; ++i) {
    const auto& det_box = det_boxes_scratch_[i];
    out.boxes.push_back(det_box);
    out.track_ids.push_back(static_cast<std::uint64_t>(i + 1u));

    const std::int64_t x1 = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(det_box.bbox.x1)), 0,
        static_cast<std::int64_t>(frame.width));
    const std::int64_t y1 = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(det_box.bbox.y1)), 0,
        static_cast<std::int64_t>(frame.height));
    const std::int64_t x2 = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(det_box.bbox.x2)), 0,
        static_cast<std::int64_t>(frame.width));
    const std::int64_t y2 = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(det_box.bbox.y2)), 0,
        static_cast<std::int64_t>(frame.height));

    if (x2 <= x1 || y2 <= y1) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    const CropRect crop{
        static_cast<std::uint32_t>(x1),
        static_cast<std::uint32_t>(y1),
        static_cast<std::uint32_t>(x2 - x1),
        static_cast<std::uint32_t>(y2 - y1),
    };
    PreprocessTransform ocr_tf{};
    if (!ocr_pre_.process_crop(frame.buffer.data, frame.width, frame.height,
                               frame.buffer.stride_bytes, frame.pixel_format, crop,
                               ocr_input_buf_.data(), ocr_input_buf_.size(), ocr_tf)) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    const inference::TensorView ocr_view{
        ocr_input_buf_.data(),
        ocr_input_buf_.size(),
        ocr_input_shape_,
        ocr_input_dtype_,
        ocr_input_name_,
    };
    const auto ocr_res = ocr_backend_->infer(ocr_view);
    if (!ocr_res.ok() || !ocr_res.value.has_value()) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    std::size_t text_len = 0u;
    float ocr_conf = 0.0f;
    if (!ocr_post_.decode(*ocr_res.value, 0u, text_buf.data(), text_buf.size(), text_len, ocr_conf) ||
        text_len == 0u || ocr_conf < cfg_.ocr_conf_threshold) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    const std::size_t valid_len =
        clamp_utf8_boundary(text_buf.data(), text_len, text_buf.size());
    pipeline::OcrResult ocr_out{};
    if (valid_len > 15u && result_pool_ != nullptr) {
      if (auto pooled = result_pool_->acquire_ocr_text()) {
        ocr_out.text = std::move(*pooled);
      }
    }
    if (valid_len <= 15u || ocr_out.text.capacity() >= valid_len) {
      ocr_out.text.assign(text_buf.data(), valid_len);
    } else if (result_pool_ == nullptr) {
      try {
        ocr_out.text.assign(text_buf.data(), valid_len);
      } catch (...) {
        const std::size_t sso_len = clamp_utf8_boundary(text_buf.data(), valid_len, 15u);
        ocr_out.text.assign(text_buf.data(), sso_len);
      }
    } else {
      const std::size_t sso_len = clamp_utf8_boundary(text_buf.data(), valid_len, 15u);
      ocr_out.text.assign(text_buf.data(), sso_len);
    }
    ocr_out.confidence = ocr_conf;
    out.ocr_results.emplace_back(std::move(ocr_out));
  }

  return true;
}

}  // namespace edgealpr::vision
