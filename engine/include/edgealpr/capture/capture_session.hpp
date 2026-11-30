#pragma once

#include <atomic>
#include <cstdint>

#include "edgealpr/core/frame_buffer_pool.hpp"
#include "messages.hpp"

namespace edgealpr::capture {

enum class SessionPullStatus : std::uint8_t {
  kFrame = 0,
  kPoolExhausted,
  kEndOfStream,
  kStopped,
  kError,
};

/// Abstract single-session capture interface wrapped by RetryingFrameSource.
/// Implementations are owned and operated exclusively by Thread 1 (capture).
class ICaptureSession {
 public:
  virtual ~ICaptureSession() = default;

  [[nodiscard]] virtual bool open(const std::atomic<bool>& stop_requested) noexcept = 0;

  [[nodiscard]] virtual SessionPullStatus pull_frame(core::FrameBufferPool& pool,
                                                     const std::atomic<bool>& stop_requested,
                                                     std::uint64_t seq_no,
                                                     pipeline::Frame& out_frame) noexcept = 0;

  virtual void notify_stop() noexcept = 0;

  virtual void close() noexcept = 0;
};

}  // namespace edgealpr::capture
