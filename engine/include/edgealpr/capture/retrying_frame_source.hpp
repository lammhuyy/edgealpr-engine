#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

#include "edgealpr/capture/capture_session.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/config.hpp"

namespace edgealpr::capture {

/// Wraps an ICaptureSession factory with bounded exponential backoff recovery,
/// monotonic sequence numbering across reconnects, error/retry counters, and
/// immediate wakeup when notify_stop() is called during a backoff wait.
class RetryingFrameSource final : public core::IFrameSource {
 public:
  using SessionFactory = std::function<std::unique_ptr<ICaptureSession>()>;
  using BackoffObserver = std::function<void(std::chrono::milliseconds)>;

  RetryingFrameSource(io::BackoffConfig backoff,
                      SessionFactory factory,
                      BackoffObserver on_backoff_sleep = {});
  ~RetryingFrameSource() override;

  RetryingFrameSource(const RetryingFrameSource&) = delete;
  RetryingFrameSource& operator=(const RetryingFrameSource&) = delete;
  RetryingFrameSource(RetryingFrameSource&&) = delete;
  RetryingFrameSource& operator=(RetryingFrameSource&&) = delete;

  core::FrameProduceStatus produce(core::FrameBufferPool& pool,
                                   const std::atomic<bool>& stop_requested,
                                   pipeline::Frame& out_frame) noexcept override;

  void notify_stop() noexcept override;

  void close() noexcept override;

  [[nodiscard]] core::CaptureSourceStats capture_stats() const noexcept override;

 private:
  void close_active_session() noexcept;
  [[nodiscard]] bool is_stop_notified() noexcept;
  void record_failure_and_sleep(const std::atomic<bool>& stop_requested) noexcept;
  [[nodiscard]] std::uint32_t next_delay_ms(std::uint32_t current) const noexcept;

  io::BackoffConfig backoff_{};
  SessionFactory factory_{};
  BackoffObserver on_backoff_sleep_{};

  std::unique_ptr<ICaptureSession> session_{};
  std::mutex session_mu_{};
  ICaptureSession* active_session_ = nullptr;

  std::uint32_t current_delay_ms_ = 250;
  std::uint64_t next_seq_no_ = 0;

  std::atomic<std::uint64_t> errors_{0};
  std::atomic<std::uint64_t> retries_{0};

  std::mutex wait_mu_{};
  std::condition_variable wait_cv_{};
  bool stop_notified_ = false;
};

}  // namespace edgealpr::capture
