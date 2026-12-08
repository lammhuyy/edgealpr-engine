#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/model_package/manifest.hpp"
#include "edgealpr/tracker/tracker.hpp"
#include "edgealpr/vision/detector_postprocess.hpp"
#include "edgealpr/vision/ocr_gate.hpp"
#include "edgealpr/vision/ocr_postprocess.hpp"
#include "edgealpr/vision/preprocess.hpp"
#include "inference_backend.hpp"

namespace edgealpr::vision {

struct AlprInferenceStageConfig {
  std::uint32_t max_src_width = 1920u;
  std::uint32_t max_src_height = 1080u;
  float ocr_conf_threshold = 0.0f;
  bool ocr_gating_enabled = false;
  std::uint32_t ocr_max_retries = 3u;
  tracker::TrackerConfig tracker{};
};

/// Backend-agnostic Stage 2 ALPR coordinator: detect -> track -> gate -> OCR.
/// Reuses Preprocessor, process_crop, IInferenceBackend, DetectorPostprocessor, and
/// OcrPostprocessor (CTC decode) unchanged. Preallocates all scratch, tracker, and
/// tensor input buffers in initialize(); hot-path methods perform zero heap allocations
/// and never throw.
class AlprInferenceStage final : public core::IFrameProcessor {
 public:
  bool initialize(const model_package::PackageModelEntry& det_entry,
                  std::unique_ptr<inference::IInferenceBackend> det_backend,
                  const model_package::PackageModelEntry& ocr_entry,
                  std::unique_ptr<inference::IInferenceBackend> ocr_backend,
                  AlprInferenceStageConfig cfg = {},
                  std::string* error_out = nullptr);

  void attach_result_pool(core::ResultPool* pool) noexcept override {
    result_pool_ = pool;
  }

  bool process(const pipeline::Frame& frame,
               pipeline::DetectionResult& out) noexcept override;

  bool process(const pipeline::Frame& frame,
               pipeline::DetectionResult& out,
               std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept override;

  void flush_finalized(std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept override;

  [[nodiscard]] core::InferenceStageStats stage_stats() const noexcept override;

 private:
  bool run_detect(const pipeline::Frame& frame,
                  const pipeline::DetectionResult& out,
                  std::size_t& box_count_out) noexcept;

  bool run_crop_and_ocr(const pipeline::Frame& frame,
                        const pipeline::DetectionBox& det_box,
                        char* text_buf,
                        std::size_t text_buf_cap,
                        std::size_t& text_len_out,
                        float& ocr_conf_out,
                        bool& backend_called_out) noexcept;

  void push_pooled_ocr_result(const char* text_buf,
                              std::size_t text_len,
                              float ocr_conf,
                              pipeline::DetectionResult& out) noexcept;

  void run_ungated_ocr(const pipeline::Frame& frame,
                       std::size_t box_count,
                       pipeline::DetectionResult& out) noexcept;

  void run_tracked_gated_ocr(const pipeline::Frame& frame,
                             std::size_t box_count,
                             pipeline::DetectionResult& out,
                             std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept;

  bool initialized_ = false;
  AlprInferenceStageConfig cfg_{};
  core::ResultPool* result_pool_ = nullptr;

  std::unique_ptr<inference::IInferenceBackend> det_backend_{};
  std::unique_ptr<inference::IInferenceBackend> ocr_backend_{};

  Preprocessor det_pre_{};
  DetectorPostprocessor det_post_{};
  Preprocessor ocr_pre_{};
  OcrPostprocessor ocr_post_{};
  tracker::Tracker tracker_{};
  OcrGate ocr_gate_{};

  inference::Shape det_input_shape_{};
  inference::Shape ocr_input_shape_{};
  inference::DataType det_input_dtype_ = inference::DataType::kFloat32;
  inference::DataType ocr_input_dtype_ = inference::DataType::kFloat32;
  std::string det_input_name_{};
  std::string ocr_input_name_{};

  std::vector<std::uint8_t> det_input_buf_{};
  std::vector<std::uint8_t> ocr_input_buf_{};
  std::vector<pipeline::DetectionBox> det_boxes_scratch_{};
  tracker::TrackerUpdateResult tracker_update_scratch_{};
  std::vector<tracker::Track> flush_tracks_scratch_{};
  std::vector<core::FinalizedTrackRecord> discard_finalized_scratch_{};
};

}  // namespace edgealpr::vision
