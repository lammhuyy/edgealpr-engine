#pragma once

#include <NvInferRuntime.h>

#include <iostream>
#include <mutex>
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
        {
          std::scoped_lock lock(mu_);
          last_error_ = msg;
        }
        std::cerr << "[TensorRT ERROR] " << msg << '\n';
      } else if (severity == Severity::kWARNING) {
        std::cerr << "[TensorRT WARN] " << msg << '\n';
      }
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // Never propagate C++ exceptions across TensorRT's C++ ABI boundary.
    }
  }

  void clear_last_error() {
    std::scoped_lock lock(mu_);
    last_error_.clear();
  }

  [[nodiscard]] std::string last_error() const {
    std::scoped_lock lock(mu_);
    return last_error_;
  }

 private:
  mutable std::mutex mu_{};
  std::string last_error_{};
};

/// Process-wide singleton logger shared across all TensorRtBackend instances so
/// TensorRT's global ILogger* registration remains valid across instance lifetimes.
[[nodiscard]] inline TrtLogger& shared_trt_logger() {
  static TrtLogger logger;
  return logger;
}

}  // namespace edgealpr::backends::trt_detail
