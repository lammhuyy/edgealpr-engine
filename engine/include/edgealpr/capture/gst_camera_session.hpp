#pragma once

#include <atomic>
#include <memory>

#include "edgealpr/capture/capture_session.hpp"
#include "edgealpr/io/config.hpp"

namespace edgealpr::capture {

/// GStreamer-backed live capture session for Raspberry Pi Camera Module 3 NoIR
/// (libcamerasrc + videoconvert + videoscale + capsfilter + appsink).
/// Zero GStreamer headers are exposed publicly.
class GStreamerCameraSession final : public ICaptureSession {
 public:
  explicit GStreamerCameraSession(io::CaptureConfig config);
  ~GStreamerCameraSession() override;

  GStreamerCameraSession(const GStreamerCameraSession&) = delete;
  GStreamerCameraSession& operator=(const GStreamerCameraSession&) = delete;
  GStreamerCameraSession(GStreamerCameraSession&&) = delete;
  GStreamerCameraSession& operator=(GStreamerCameraSession&&) = delete;

  [[nodiscard]] bool open(const std::atomic<bool>& stop_requested) noexcept override;

  [[nodiscard]] SessionPullStatus pull_frame(core::FrameBufferPool& pool,
                                             const std::atomic<bool>& stop_requested,
                                             std::uint64_t seq_no,
                                             pipeline::Frame& out_frame) noexcept override;

  void notify_stop() noexcept override;

  void close() noexcept override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgealpr::capture
