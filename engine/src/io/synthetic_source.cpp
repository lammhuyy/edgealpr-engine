#include "edgealpr/io/synthetic_source.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace edgealpr::io {

SyntheticFrameSource::SyntheticFrameSource(std::uint32_t width,
                                           std::uint32_t height,
                                           double fps,
                                           pipeline::PixelFormat pixel_format)
    : width_(width), height_(height), pixel_format_(pixel_format) {
  if (width_ == 0 || height_ == 0) {
    throw std::invalid_argument("SyntheticFrameSource dimensions must be >= 1");
  }
  if (fps <= 0.0) {
    throw std::invalid_argument("SyntheticFrameSource fps must be > 0");
  }
  const auto period_ns = static_cast<std::int64_t>(1'000'000'000.0 / fps);
  frame_period_ = std::chrono::nanoseconds(std::max<std::int64_t>(1, period_ns));
}

core::FrameProduceStatus SyntheticFrameSource::produce(
    core::FrameBufferPool& pool,
    const std::atomic<bool>& stop_requested,
    pipeline::Frame& out_frame) noexcept {
  const auto now = std::chrono::steady_clock::now();
  if (first_frame_) {
    first_frame_ = false;
    next_deadline_ = now;
  } else {
    next_deadline_ += frame_period_;
    if (next_deadline_ < now - frame_period_) {
      // Avoid burst catch-up after OS scheduling pauses.
      next_deadline_ = now;
    }
    if (now < next_deadline_) {
      std::unique_lock<std::mutex> lock(wait_mu_);
      wait_cv_.wait_until(lock, next_deadline_, [this, &stop_requested]() {
        return stop_notified_ || stop_requested.load(std::memory_order_acquire);
      });
    }
  }

  if (stop_requested.load(std::memory_order_acquire)) {
    return core::FrameProduceStatus::kStopped;
  }

  auto handle_opt = pool.acquire();
  if (!handle_opt.has_value()) {
    return core::FrameProduceStatus::kPoolExhausted;
  }

  const auto capture_ts = std::chrono::steady_clock::now();
  const std::int64_t monotonic_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        capture_ts.time_since_epoch())
                                        .count();

  // Fill a lightweight synthetic marker pattern into the preallocated slot.
  if (handle_opt->data != nullptr && handle_opt->capacity_bytes > 0) {
    const std::size_t touch_bytes =
        std::min<std::size_t>(handle_opt->capacity_bytes, 64u);
    std::memset(handle_opt->data, static_cast<int>(next_seq_no_ & 0xFFu), touch_bytes);
  }

  out_frame.buffer = *handle_opt;
  out_frame.seq_no = next_seq_no_++;
  out_frame.capture_ts_monotonic_ns = monotonic_ns;
  out_frame.width = width_;
  out_frame.height = height_;
  out_frame.pixel_format = pixel_format_;
  ++produced_count_;
  return core::FrameProduceStatus::kProduced;
}

void SyntheticFrameSource::notify_stop() noexcept {
  {
    std::scoped_lock<std::mutex> lock(wait_mu_);
    stop_notified_ = true;
  }
  wait_cv_.notify_all();
}

std::uint64_t SyntheticFrameSource::produced_count() const noexcept {
  return produced_count_;
}

}  // namespace edgealpr::io
