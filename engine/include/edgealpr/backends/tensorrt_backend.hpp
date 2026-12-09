#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "inference_backend.hpp"

namespace edgealpr::backends {

struct TensorRtBackendConfig {
  int gpu_index = 0;
  std::string cache_dir{};
  std::int64_t fixed_dynamic_batch = 1;
  std::size_t workspace_pool_bytes = std::size_t{256} * std::size_t{1024} * std::size_t{1024};
};

/// Single-threaded, non-throwing TensorRT GPU implementation of IInferenceBackend.
/// All TensorRT and CUDA headers and types are hidden behind Pimpl.
class TensorRtBackend final : public inference::IInferenceBackend {
 public:
  explicit TensorRtBackend(TensorRtBackendConfig config = {});
  ~TensorRtBackend() override;

  TensorRtBackend(const TensorRtBackend&) = delete;
  TensorRtBackend& operator=(const TensorRtBackend&) = delete;
  TensorRtBackend(TensorRtBackend&&) noexcept;
  TensorRtBackend& operator=(TensorRtBackend&&) noexcept;

  inference::Status load(const inference::ModelSpec& spec) override;
  inference::Result<inference::TensorViewSet> infer(const inference::TensorView& input) override;

  [[nodiscard]] inference::BackendInfo info() const override;
  [[nodiscard]] inference::Shape input_shape() const noexcept override;
  [[nodiscard]] std::vector<inference::Shape> output_shapes() const override;

  // Non-hot-path startup diagnostics for telemetry and cache tests.
  [[nodiscard]] bool loaded_from_cache() const noexcept;
  [[nodiscard]] double last_load_ms() const noexcept;
  [[nodiscard]] std::string resolved_cache_path() const;
  [[nodiscard]] std::string gpu_name() const;
  [[nodiscard]] std::string tensorrt_version() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgealpr::backends
