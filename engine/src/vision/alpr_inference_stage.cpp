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

  if (!tracker_.configure(cfg.tracker, core::ResultPool::kDefaultMaxDetectionsPerFrame, error_out)) {
    return false;
  }
  OcrGateConfig gate_cfg{};
  gate_cfg.gating_enabled = cfg.ocr_gating_enabled;
  gate_cfg.conf_threshold = cfg.ocr_conf_threshold;
  gate_cfg.max_retries = cfg.ocr_max_retries;
  if (!ocr_gate_.configure(gate_cfg, error_out)) {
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
  tracker_.reserve_update_result(tracker_update_scratch_);
  discard_finalized_scratch_.clear();
  discard_finalized_scratch_.reserve(cfg.tracker.max_tracks);

  cfg_ = cfg;
  det_backend_ = std::move(det_backend);
  ocr_backend_ = std::move(ocr_backend);
  initialized_ = true;
  return true;
}

bool AlprInferenceStage::run_detect(const pipeline::Frame& frame,
                                    const pipeline::DetectionResult& out,
                                    std::size_t& box_count_out) noexcept {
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
  box_count_out = 0u;
  return det_post_.decode(*det_res.value, det_tf, det_boxes_scratch_.data(), max_cap, box_count_out);
}

bool AlprInferenceStage::run_crop_and_ocr(const pipeline::Frame& frame,
                                          const pipeline::DetectionBox& det_box,
                                          char* text_buf,
                                          std::size_t text_buf_cap,
                                          std::size_t& text_len_out,
                                          float& ocr_conf_out,
                                          bool& backend_called_out) noexcept {
  text_len_out = 0u;
  ocr_conf_out = 0.0f;
  backend_called_out = false;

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
    return false;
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
    return false;
  }

  const inference::TensorView ocr_view{
      ocr_input_buf_.data(),
      ocr_input_buf_.size(),
      ocr_input_shape_,
      ocr_input_dtype_,
      ocr_input_name_,
  };
  backend_called_out = true;
  const auto ocr_res = ocr_backend_->infer(ocr_view);
  if (!ocr_res.ok() || !ocr_res.value.has_value()) {
    return false;
  }

  return ocr_post_.decode(*ocr_res.value, 0u, text_buf, text_buf_cap, text_len_out, ocr_conf_out);
}

void AlprInferenceStage::push_pooled_ocr_result(const char* text_buf,
                                                std::size_t text_len,
                                                float ocr_conf,
                                                pipeline::DetectionResult& out) noexcept {
  const std::size_t valid_len = clamp_utf8_boundary(text_buf, text_len, 64u);
  pipeline::OcrResult ocr_out{};
  if (valid_len > 15u && result_pool_ != nullptr) {
    if (auto pooled = result_pool_->acquire_ocr_text()) {
      ocr_out.text = std::move(*pooled);
    }
  }
  if (valid_len <= 15u || ocr_out.text.capacity() >= valid_len) {
    ocr_out.text.assign(text_buf, valid_len);
  } else if (result_pool_ == nullptr) {
    try {
      ocr_out.text.assign(text_buf, valid_len);
    } catch (...) {
      const std::size_t sso_len = clamp_utf8_boundary(text_buf, valid_len, 15u);
      ocr_out.text.assign(text_buf, sso_len);
    }
  } else {
    const std::size_t sso_len = clamp_utf8_boundary(text_buf, valid_len, 15u);
    ocr_out.text.assign(text_buf, sso_len);
  }
  ocr_out.confidence = ocr_conf;
  out.ocr_results.emplace_back(std::move(ocr_out));
}

void AlprInferenceStage::run_ungated_ocr(const pipeline::Frame& frame,
                                         std::size_t box_count,
                                         pipeline::DetectionResult& out) noexcept {
  std::array<char, 64> text_buf{};
  for (std::size_t i = 0u; i < box_count; ++i) {
    const auto& det_box = det_boxes_scratch_[i];
    out.boxes.push_back(det_box);
    out.track_ids.push_back(static_cast<std::uint64_t>(i + 1u));

    std::size_t text_len = 0u;
    float ocr_conf = 0.0f;
    bool backend_called = false;
    const bool decoded = run_crop_and_ocr(
        frame, det_box, text_buf.data(), text_buf.size(), text_len, ocr_conf, backend_called);
    if (backend_called) {
      ocr_gate_.note_ocr_call();
    }
    if (!decoded || text_len == 0u || ocr_conf < cfg_.ocr_conf_threshold) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    push_pooled_ocr_result(text_buf.data(), text_len, ocr_conf, out);
  }
}

void AlprInferenceStage::run_tracked_gated_ocr(
    const pipeline::Frame& frame,
    std::size_t box_count,
    pipeline::DetectionResult& out,
    std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept {
  tracker_.update(det_boxes_scratch_.data(), box_count, tracker_update_scratch_);

  for (auto& expired : tracker_update_scratch_.expired_tracks) {
    core::FinalizedTrackRecord rec{};
    if (ocr_gate_.finalize_on_expiry(expired, rec) &&
        finalized_out.size() < finalized_out.capacity()) {
      finalized_out.push_back(rec);
    }
  }

  std::array<char, 64> text_buf{};
  for (std::size_t i = 0u; i < box_count; ++i) {
    const auto& det_box = det_boxes_scratch_[i];
    out.boxes.push_back(det_box);

    const std::size_t slot = i < tracker_update_scratch_.det_to_track_slot.size()
                                 ? tracker_update_scratch_.det_to_track_slot[i]
                                 : tracker::kNoTrackSlot;
    tracker::Track* track = tracker_.mutable_track_at(slot);
    if (track == nullptr) {
      out.track_ids.push_back(0u);
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    out.track_ids.push_back(track->track_id);
    if (!ocr_gate_.should_run(*track)) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    std::size_t text_len = 0u;
    float ocr_conf = 0.0f;
    bool backend_called = false;
    const bool decoded = run_crop_and_ocr(
        frame, det_box, text_buf.data(), text_buf.size(), text_len, ocr_conf, backend_called);
    if (!backend_called) {
      out.ocr_results.emplace_back(std::nullopt);
      continue;
    }

    const std::size_t valid_len = decoded ? text_len : 0u;
    core::FinalizedTrackRecord rec{};
    if (ocr_gate_.record_attempt(*track,
                                 text_buf.data(),
                                 valid_len,
                                 ocr_conf,
                                 det_box.bbox,
                                 rec) &&
        finalized_out.size() < finalized_out.capacity()) {
      finalized_out.push_back(rec);
    }

    if (decoded && text_len > 0u) {
      push_pooled_ocr_result(text_buf.data(), text_len, ocr_conf, out);
    } else {
      out.ocr_results.emplace_back(std::nullopt);
    }
  }
}

bool AlprInferenceStage::process(const pipeline::Frame& frame,
                                 pipeline::DetectionResult& out) noexcept {
  return process(frame, out, discard_finalized_scratch_);
}

bool AlprInferenceStage::process(const pipeline::Frame& frame,
                                 pipeline::DetectionResult& out,
                                 std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept {
  finalized_out.clear();
  if (!initialized_ || frame.buffer.data == nullptr) {
    return false;
  }

  std::size_t box_count = 0u;
  if (!run_detect(frame, out, box_count)) {
    return false;
  }

  if (!cfg_.ocr_gating_enabled) {
    run_ungated_ocr(frame, box_count, out);
  } else {
    run_tracked_gated_ocr(frame, box_count, out, finalized_out);
  }
  return true;
}

void AlprInferenceStage::flush_finalized(
    std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept {
  finalized_out.clear();
  if (!initialized_ || !cfg_.ocr_gating_enabled) {
    return;
  }
  const std::size_t max_slots = tracker_.config().max_tracks;
  for (std::size_t slot = 0u; slot < max_slots; ++slot) {
    tracker::Track* track = tracker_.mutable_track_at(slot);
    if (track == nullptr || !track->confirmed) {
      continue;
    }
    core::FinalizedTrackRecord rec{};
    if (ocr_gate_.finalize_on_shutdown(*track, rec) &&
        finalized_out.size() < finalized_out.capacity()) {
      finalized_out.push_back(rec);
    }
  }
}

core::InferenceStageStats AlprInferenceStage::stage_stats() const noexcept {
  core::InferenceStageStats stats{};
  stats.ocr_calls = ocr_gate_.stats().ocr_calls;
  const auto& tr = tracker_.stats();
  stats.tracks_created = tr.tracks_created;
  stats.tracks_confirmed = tr.tracks_confirmed;
  stats.tracks_expired = tr.tracks_expired;
  stats.tracks_dropped_capacity = tr.tracks_dropped_capacity;
  return stats;
}

}  // namespace edgealpr::vision
