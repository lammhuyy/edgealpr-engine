#include "edgealpr/capture/retrying_frame_source.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace edgealpr::capture {

RetryingFrameSource::RetryingFrameSource(io::BackoffConfig backoff,
                                         SessionFactory factory,
                                         BackoffObserver on_backoff_sleep)
    : backoff_(backoff),
      factory_(std::move(factory)),
      on_backoff_sleep_(std::move(on_backoff_sleep)) {
  if (!factory_) {
    throw std::invalid_argument("RetryingFrameSource requires a non-null SessionFactory");
  }
  if (backoff_.initial_ms == 0) {
    backoff_.initial_ms = 1;
  }
  if (backoff_.max_ms < backoff_.initial_ms) {
    backoff_.max_ms = backoff_.initial_ms;
  }
  if (!std::isfinite(backoff_.multiplier) || backoff_.multiplier < 1.0) {
    backoff_.multiplier = 1.0;
  }
  current_delay_ms_ = backoff_.initial_ms;
}

RetryingFrameSource::~RetryingFrameSource() {
  close();
}

void RetryingFrameSource::close_active_session() noexcept {
  {
    std::scoped_lock<std::mutex> lock(session_mu_);
    active_session_ = nullptr;
  }
  if (session_) {
    session_->close();
    session_.reset();
  }
}

bool RetryingFrameSource::is_stop_notified() noexcept {
  std::scoped_lock<std::mutex> lock(wait_mu_);
  return stop_notified_;
}

std::uint32_t RetryingFrameSource::next_delay_ms(std::uint32_t current) const noexcept {
  const double scaled = static_cast<double>(current) * backoff_.multiplier;
  if (!std::isfinite(scaled) || scaled >= static_cast<double>(backoff_.max_ms)) {
    return backoff_.max_ms;
  }
  const auto rounded = static_cast<std::uint64_t>(std::llround(scaled));
  const std::uint64_t clamped =
      std::clamp<std::uint64_t>(rounded, backoff_.initial_ms, backoff_.max_ms);
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(clamped, std::numeric_limits<std::uint32_t>::max()));
}

void RetryingFrameSource::record_failure_and_sleep(
    const std::atomic<bool>& stop_requested) noexcept {
  errors_.fetch_add(1, std::memory_order_relaxed);
  retries_.fetch_add(1, std::memory_order_relaxed);

  const auto delay = std::chrono::milliseconds(current_delay_ms_);
  if (on_backoff_sleep_) {
    try {
      on_backoff_sleep_(delay);
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // Never throw out of capture source.
    }
  }

  {
    std::unique_lock<std::mutex> lock(wait_mu_);
    if (!stop_notified_ && !stop_requested.load(std::memory_order_acquire)) {
      wait_cv_.wait_for(lock, delay, [this, &stop_requested]() {
        return stop_notified_ || stop_requested.load(std::memory_order_acquire);
      });
    }
  }

  current_delay_ms_ = next_delay_ms(current_delay_ms_);
}

core::FrameProduceStatus RetryingFrameSource::produce(core::FrameBufferPool& pool,
                                                      const std::atomic<bool>& stop_requested,
                                                      pipeline::Frame& out_frame) noexcept {
  while (!stop_requested.load(std::memory_order_acquire) && !is_stop_notified()) {
    if (!session_) {
      try {
        session_ = factory_();
      } catch (...) {
        session_.reset();
      }

      if (!session_) {
        if (stop_requested.load(std::memory_order_acquire) || is_stop_notified()) {
          return core::FrameProduceStatus::kStopped;
        }
        record_failure_and_sleep(stop_requested);
        continue;
      }

      {
        std::scoped_lock<std::mutex> lock(session_mu_);
        active_session_ = session_.get();
      }

      if (!session_->open(stop_requested)) {
        close_active_session();
        if (stop_requested.load(std::memory_order_acquire) || is_stop_notified()) {
          return core::FrameProduceStatus::kStopped;
        }
        record_failure_and_sleep(stop_requested);
        continue;
      }
    }

    const SessionPullStatus pull_status =
        session_->pull_frame(pool, stop_requested, next_seq_no_, out_frame);
    switch (pull_status) {
      case SessionPullStatus::kFrame:
        ++next_seq_no_;
        current_delay_ms_ = backoff_.initial_ms;
        return core::FrameProduceStatus::kProduced;
      case SessionPullStatus::kPoolExhausted:
        current_delay_ms_ = backoff_.initial_ms;
        return core::FrameProduceStatus::kPoolExhausted;
      case SessionPullStatus::kStopped:
        close_active_session();
        return core::FrameProduceStatus::kStopped;
      case SessionPullStatus::kEndOfStream:
      case SessionPullStatus::kError:
        close_active_session();
        if (stop_requested.load(std::memory_order_acquire) || is_stop_notified()) {
          return core::FrameProduceStatus::kStopped;
        }
        record_failure_and_sleep(stop_requested);
        break;
    }
  }

  close_active_session();
  return core::FrameProduceStatus::kStopped;
}

void RetryingFrameSource::notify_stop() noexcept {
  {
    std::scoped_lock<std::mutex> lock(wait_mu_);
    stop_notified_ = true;
  }
  wait_cv_.notify_all();

  std::scoped_lock<std::mutex> session_lock(session_mu_);
  if (active_session_ != nullptr) {
    active_session_->notify_stop();
  }
}

void RetryingFrameSource::close() noexcept {
  close_active_session();
}

core::CaptureSourceStats RetryingFrameSource::capture_stats() const noexcept {
  return core::CaptureSourceStats{
      errors_.load(std::memory_order_relaxed),
      retries_.load(std::memory_order_relaxed),
  };
}

}  // namespace edgealpr::capture
