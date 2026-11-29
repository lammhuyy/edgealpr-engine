#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "inference_backend.hpp"

namespace edgealpr::backends {

struct OnnxRuntimeBackendConfig {
  int intra_op_threads = 1;
  std::size_t max_dynamic_batch = 8;
  bool enable_mem_pattern = true;
  bool enable_cpu_mem_arena = true;
};

/// Single-threaded, non-throwing ONNX Runtime CPU implementation of IInferenceBackend.
/// All ONNX Runtime C++ API types and headers are hidden behind Pimpl.
class OnnxRuntimeBackend final : public inference::IInferenceBackend {
 public:
  explicit OnnxRuntimeBackend(OnnxRuntimeBackendConfig config = {});
  ~OnnxRuntimeBackend() override;

  OnnxRuntimeBackend(const OnnxRuntimeBackend&) = delete;
  OnnxRuntimeBackend& operator=(const OnnxRuntimeBackend&) = delete;
  OnnxRuntimeBackend(OnnxRuntimeBackend&&) noexcept;
  OnnxRuntimeBackend& operator=(OnnxRuntimeBackend&&) noexcept;

  inference::Status load(const inference::ModelSpec& spec) override;
  inference::Result<inference::TensorViewSet> infer(const inference::TensorView& input) override;

  [[nodiscard]] inference::BackendInfo info() const override;
  [[nodiscard]] inference::Shape input_shape() const noexcept override;
  [[nodiscard]] std::vector<inference::Shape> output_shapes() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgealpr::backends
