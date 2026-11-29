#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgealpr/model_package/manifest.hpp"
#include "edgealpr/vision/preprocess.hpp"
#include "inference_backend.hpp"
#include "messages.hpp"

namespace edgealpr::vision {

struct DetectorCandidate {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float confidence = 0.0f;
};

/// Manifest-driven detector output decoder (box format, score semantics, threshold
/// filtering, host greedy NMS when !nms_applied, and inverse PreprocessTransform).
/// Preallocates scratch buffers in configure(); decode() performs zero heap allocations.
class DetectorPostprocessor {
 public:
  bool configure(const model_package::DetectorOutputSpec& out_spec,
                 const model_package::DetectorPostprocessSpec& post_spec,
                 std::uint32_t model_width,
                 std::uint32_t model_height,
                 std::string* error_out = nullptr);

  [[nodiscard]] bool decode(const inference::TensorViewSet& outputs,
                            const PreprocessTransform& transform,
                            pipeline::DetectionBox* out_boxes,
                            std::size_t max_boxes,
                            std::size_t& out_count) noexcept;

  [[nodiscard]] bool is_configured() const noexcept { return configured_; }

 private:
  enum class LayoutKind : std::uint8_t {
    kChannelsFirst = 0,  // [1, C, N]
    kBoxesFirst,         // [1, N, C]
    kTwoTensorBoxesScores,
  };

  bool configured_ = false;
  model_package::DetectorOutputSpec out_spec_{};
  model_package::DetectorPostprocessSpec post_spec_{};
  std::uint32_t model_width_ = 0;
  std::uint32_t model_height_ = 0;
  LayoutKind layout_kind_ = LayoutKind::kChannelsFirst;
  std::size_t max_candidates_ = 0;
  std::size_t channel_count_ = 0;

  std::vector<DetectorCandidate> candidates_{};
  std::vector<std::uint8_t> suppressed_{};
};

}  // namespace edgealpr::vision
