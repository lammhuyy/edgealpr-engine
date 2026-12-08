#pragma once

#include <atomic>
#include <memory>
#include <string>

#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/config.hpp"

namespace edgealpr::capture {

/// GStreamer-backed file capture source (filesrc + decodebin + videoconvert + videoscale + appsink).
/// Zero GStreamer headers are exposed publicly; Thread 1 owns all pipeline state.
class GStreamerFileSource final : public core::IFrameSource {
 public:
  explicit GStreamerFileSource(io::CaptureConfig config);
  ~GStreamerFileSource() override;

  GStreamerFileSource(const GStreamerFileSource&) = delete;
  GStreamerFileSource& operator=(const GStreamerFileSource&) = delete;
  GStreamerFileSource(GStreamerFileSource&&) = delete;
  GStreamerFileSource& operator=(GStreamerFileSource&&) = delete;

  /// Verifies that all required GStreamer element factories exist without constructing
  /// or starting a pipeline. Safe to call on the main thread at startup.
  [[nodiscard]] static bool validate_runtime_support(std::string* error_out = nullptr);

  /// Builds and starts the GStreamer file decoding pipeline on Thread 1 (called lazily
  /// on the first produce() call, or directly in unit/integration tests).
  [[nodiscard]] bool open(std::string* error_out = nullptr);

  core::FrameProduceStatus produce(core::FrameBufferPool& pool,
                                   const std::atomic<bool>& stop_requested,
                                   pipeline::Frame& out_frame) noexcept override;

  void notify_stop() noexcept override;

  void close() noexcept override;

  [[nodiscard]] core::CaptureSourceStats capture_stats() const noexcept override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgealpr::capture
