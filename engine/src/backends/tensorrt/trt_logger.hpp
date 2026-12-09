#pragma once

#include <NvInferRuntimeBase.h>

#include <iostream>
#include <string>

namespace edgealpr::backends::trt_detail {

/// Non-throwing TensorRT ILogger adapter forwarding warnings/errors to stderr
/// and capturing the most recent error diagnostic for Status messages.
class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (msg == nullptr) {
      return;
    }
    try {
      if (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR) {
        last_error_ = msg;
        std::cerr << "[TensorRT ERROR] " << msg << '\n';
      } else if (severity == Severity::kWARNING) {
        std::cerr << "[TensorRT WARN] " << msg << '\n';
      }
    } catch (...) {
      // Never propagate C++ exceptions across TensorRT's C++ ABI boundary.
    }
  }

  void clear_last_error() noexcept { last_error_.clear(); }
  [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

 private:
  std::string last_error_{};
};

}  // namespace edgealpr::backends::trt_detail
