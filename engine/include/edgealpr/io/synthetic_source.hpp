#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

#include "edgealpr/core/pipeline.hpp"

namespace edgealpr::io {

/// Deterministic synthetic frame source paced on std::chrono::steady_clock.
/// Generates monotonic sequence numbers starting at 0 without camera hardware.
class SyntheticFrameSource final : public core::IFrameSource {
 public:
  SyntheticFrameSource(std::uint32_t width,
                       std::uint32_t height,
                       double fps,
                       pipeline::PixelFormat pixel_format);
  ~SyntheticFrameSource() override = default;

  SyntheticFrameSource(const SyntheticFrameSource&) = delete;
  SyntheticFrameSource& operator=(const SyntheticFrameSource&) = delete;
  SyntheticFrameSource(SyntheticFrameSource&&) = delete;
  SyntheticFrameSource& operator=(SyntheticFrameSource&&) = delete;

  core::FrameProduceStatus produce(core::FrameBufferPool& pool,
                                   const std::atomic<bool>& stop_requested,
                                   pipeline::Frame& out_frame) noexcept override;

  void notify_stop() noexcept override;

  [[nodiscard]] std::uint64_t produced_count() const noexcept;

 private:
  std::uint32_t width_ = 0;
  std::uint32_t height_ = 0;
  pipeline::PixelFormat pixel_format_ = pipeline::PixelFormat::kBGR8;
  std::chrono::nanoseconds frame_period_{0};
  bool first_frame_ = true;
  std::chrono::steady_clock::time_point next_deadline_{};
  std::uint64_t next_seq_no_ = 0;
  std::uint64_t produced_count_ = 0;
  bool stop_notified_ = false;
  std::mutex wait_mu_{};
  std::condition_variable wait_cv_{};
};

}  // namespace edgealpr::io
