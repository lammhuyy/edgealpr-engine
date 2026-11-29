#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "inference_backend.hpp"
#include "messages.hpp"

namespace edgealpr::backends {

struct CannedDetection {
  pipeline::BoundingBox bbox{};
  float confidence = 0.0f;
  std::uint64_t track_id = 0;
  std::string plate_text{};
};

struct FaultRule {
  std::uint64_t call_index = 0;
  inference::Status status{};
};

struct RawOutputFrame {
  std::vector<std::vector<std::uint8_t>> buffers{};
};

struct FakeBackendConfig {
  std::vector<std::vector<CannedDetection>> canned_frames{};
  std::vector<RawOutputFrame> raw_frames{};
  std::vector<FaultRule> fault_rules{};
  std::chrono::microseconds simulated_latency{0};
  std::string device = "cpu";
};

/// Builds a canonical ModelSpec matching FakeBackend's two-tensor output format:
///   Output 0 ("boxes"): [1, -1, 6] kFloat32 (x1, y1, x2, y2, confidence, track_id)
///   Output 1 ("plate_texts"): [1, -1, 16] kUInt8 (null-padded ASCII plate strings)
inference::ModelSpec make_default_model_spec(
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t channels = 3,
    inference::Precision precision = inference::Precision::kFp32,
    inference::DataType input_dtype = inference::DataType::kUInt8);

/// First-class IInferenceBackend implementation for tests and synthetic pipeline runs.
/// Preallocates all output tensor buffers in load() and performs zero heap allocations
/// and zero throws in infer().
class FakeBackend final : public inference::IInferenceBackend {
 public:
  explicit FakeBackend(FakeBackendConfig config = {});
  ~FakeBackend() override = default;

  FakeBackend(const FakeBackend&) = delete;
  FakeBackend& operator=(const FakeBackend&) = delete;
  FakeBackend(FakeBackend&&) = delete;
  FakeBackend& operator=(FakeBackend&&) = delete;

  inference::Status load(const inference::ModelSpec& spec) override;
  inference::Result<inference::TensorViewSet> infer(const inference::TensorView& input) override;

  [[nodiscard]] inference::BackendInfo info() const override;
  [[nodiscard]] inference::Shape input_shape() const noexcept override;
  [[nodiscard]] std::vector<inference::Shape> output_shapes() const override;

  [[nodiscard]] std::uint64_t call_count() const noexcept;

 private:
  struct PreallocatedFrame {
    std::vector<std::vector<std::uint8_t>> storage{};
    inference::TensorViewSet view_set{};
  };

  FakeBackendConfig config_{};
  inference::ModelSpec spec_{};
  bool loaded_ = false;
  bool input_has_dynamic_dim_ = false;
  std::size_t expected_input_bytes_ = 0;
  std::vector<PreallocatedFrame> frames_{};
  std::uint64_t call_count_ = 0;
};

}  // namespace edgealpr::backends
