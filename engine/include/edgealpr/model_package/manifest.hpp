#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "inference_backend.hpp"

namespace edgealpr::model_package {

enum class ModelRole : std::uint8_t {
  kDetector = 0,
  kOcr,
};

enum class TensorLayout : std::uint8_t {
  kNchw = 0,
  kNhwc,
};

enum class ColorOrder : std::uint8_t {
  kRgb = 0,
  kBgr,
};

enum class ResizeMode : std::uint8_t {
  kLetterbox = 0,
  kStretch,
};

enum class NormalizationMode : std::uint8_t {
  kMeanStd = 0,
  kScale,
};

enum class BoxFormat : std::uint8_t {
  kXyxy = 0,
  kXywh,
};

enum class DetectorScoreSemantics : std::uint8_t {
  kClassProb = 0,
  kObjectnessTimesClass,
  kLogit,
};

enum class OcrScoreSemantics : std::uint8_t {
  kSoftmaxProb = 0,
  kLogSoftmax,
  kLogit,
};

enum class OcrDecodingMode : std::uint8_t {
  kCtcGreedy = 0,
};

struct NormalizationSpec {
  NormalizationMode mode = NormalizationMode::kScale;
  std::array<float, 4> mean{};
  std::array<float, 4> std{1.0f, 1.0f, 1.0f, 1.0f};
  std::size_t mean_std_count = 0;
  float scale = 1.0f;
};

struct ResizePolicy {
  ResizeMode mode = ResizeMode::kLetterbox;
  std::uint8_t pad_value = 0;
};

struct ModelInputSpec {
  inference::TensorSpec tensor{};
  TensorLayout layout = TensorLayout::kNchw;
  ColorOrder color_order = ColorOrder::kRgb;
  NormalizationSpec normalization{};
  ResizePolicy resize_policy{};
};

struct DetectorOutputSpec {
  std::vector<inference::TensorSpec> tensors{};
  BoxFormat box_format = BoxFormat::kXywh;
  bool coords_normalized = false;
  bool nms_applied = false;
  DetectorScoreSemantics score_semantics = DetectorScoreSemantics::kClassProb;
};

struct DetectorPostprocessSpec {
  float conf_threshold = 0.0f;
  float nms_iou_threshold = 0.0f;
};

struct OcrOutputSpec {
  std::vector<inference::TensorSpec> tensors{};
  OcrScoreSemantics score_semantics = OcrScoreSemantics::kLogit;
};

struct OcrPostprocessSpec {
  std::string charset_file{};
  std::size_t blank_token_index = 0;
  OcrDecodingMode decoding = OcrDecodingMode::kCtcGreedy;
  std::vector<std::string> charset{};
};

struct PackageModelEntry {
  ModelRole role = ModelRole::kDetector;
  std::string relative_file{};
  std::string resolved_path{};
  std::string sha256{};
  inference::Precision precision = inference::Precision::kFp32;
  std::optional<std::string> calibration_dataset_hash{};
  ModelInputSpec input{};
  std::optional<DetectorOutputSpec> detector_output{};
  std::optional<DetectorPostprocessSpec> detector_postprocess{};
  std::optional<OcrOutputSpec> ocr_output{};
  std::optional<OcrPostprocessSpec> ocr_postprocess{};
};

struct PackageMetrics {
  std::string eval_dataset_hash{};
  double detector_fp32_map50 = 0.0;
  std::optional<double> detector_int8_map50{};
  double ocr_fp32_plate_exact_match = 0.0;
  double ocr_fp32_char_accuracy = 0.0;
  std::optional<double> ocr_int8_plate_exact_match{};
  std::optional<double> ocr_int8_char_accuracy{};
};

struct PackageManifest {
  std::string contract_version{};
  std::string package_name{};
  std::string package_version{};
  std::string created_utc{};
  std::string source_git_hash{};
  std::vector<PackageModelEntry> models{};
  PackageMetrics metrics{};
};

struct LoadedModelPackage {
  std::string package_dir{};
  PackageManifest manifest{};
};

struct PackageLoadResult {
  inference::Status status = inference::Status::Ok();
  std::optional<LoadedModelPackage> package{};

  [[nodiscard]] bool ok() const noexcept {
    return status.ok() && package.has_value();
  }
};

}  // namespace edgealpr::model_package
