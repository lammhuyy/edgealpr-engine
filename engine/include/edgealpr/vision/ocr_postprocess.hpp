#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "edgealpr/model_package/manifest.hpp"
#include "inference_backend.hpp"

namespace edgealpr::vision {

/// Manifest-driven OCR CTC greedy decoder using manifest score semantics,
/// charset tokens, and blank_token_index. Zero heap allocations in decode().
class OcrPostprocessor {
 public:
  bool configure(const model_package::OcrOutputSpec& out_spec,
                 const model_package::OcrPostprocessSpec& post_spec,
                 std::string* error_out = nullptr);

  [[nodiscard]] bool decode(const inference::TensorViewSet& outputs,
                            std::size_t batch_idx,
                            char* out_utf8,
                            std::size_t out_capacity,
                            std::size_t& out_len,
                            float& out_confidence) const noexcept;

  [[nodiscard]] bool is_configured() const noexcept { return configured_; }

 private:
  bool configured_ = false;
  model_package::OcrOutputSpec out_spec_{};
  model_package::OcrPostprocessSpec post_spec_{};
  std::size_t num_classes_ = 0;
};

}  // namespace edgealpr::vision
