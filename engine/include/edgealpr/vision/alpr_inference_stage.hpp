#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/model_package/manifest.hpp"
#include "edgealpr/vision/detector_postprocess.hpp"
#include "edgealpr/vision/ocr_postprocess.hpp"
#include "edgealpr/vision/preprocess.hpp"
#include "inference_backend.hpp"

namespace edgealpr::vision {

struct AlprInferenceStageConfig {
  std::uint32_t max_src_width = 1920u;
  std::uint32_t max_src_height = 1080u;
  float ocr_conf_threshold = 0.0f;
};

/// Backend-agnostic Stage 2 ALPR coordinator (detector preprocess -> detector backend
/// -> detector postprocess -> OCR crop preprocess -> OCR backend -> OCR postprocess).
/// Preallocates all scratch and tensor input buffers in initialize(); process() performs
/// zero heap allocations and never throws.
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

 private:
  bool initialized_ = false;
  AlprInferenceStageConfig cfg_{};
  core::ResultPool* result_pool_ = nullptr;

  std::unique_ptr<inference::IInferenceBackend> det_backend_{};
  std::unique_ptr<inference::IInferenceBackend> ocr_backend_{};

  Preprocessor det_pre_{};
  DetectorPostprocessor det_post_{};
  Preprocessor ocr_pre_{};
  OcrPostprocessor ocr_post_{};

  inference::Shape det_input_shape_{};
  inference::Shape ocr_input_shape_{};
  inference::DataType det_input_dtype_ = inference::DataType::kFloat32;
  inference::DataType ocr_input_dtype_ = inference::DataType::kFloat32;
  std::string det_input_name_{};
  std::string ocr_input_name_{};

  std::vector<std::uint8_t> det_input_buf_{};
  std::vector<std::uint8_t> ocr_input_buf_{};
  std::vector<pipeline::DetectionBox> det_boxes_scratch_{};
};

}  // namespace edgealpr::vision
