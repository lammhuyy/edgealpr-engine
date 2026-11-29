#include "edgealpr/core/result_pool.hpp"

#include <stdexcept>
#include <utility>

namespace edgealpr::core {

ResultPool::ResultPool(std::size_t pool_size, std::size_t max_detections_per_frame)
    : capacity_(pool_size) {
  if (pool_size == 0) {
    throw std::invalid_argument("ResultPool pool_size must be >= 1");
  }

  free_results_.reserve(capacity_);
  for (std::size_t i = 0; i < capacity_; ++i) {
    pipeline::DetectionResult item{};
    if (max_detections_per_frame > 0) {
      item.boxes.reserve(max_detections_per_frame);
      item.track_ids.reserve(max_detections_per_frame);
      item.ocr_results.reserve(max_detections_per_frame);
    }
    free_results_.push_back(std::move(item));
  }
}

std::optional<pipeline::DetectionResult> ResultPool::acquire() noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  if (free_results_.empty()) {
    return std::nullopt;
  }
  pipeline::DetectionResult result = std::move(free_results_.back());
  free_results_.pop_back();
  ++in_use_count_;
  return result;
}

void ResultPool::release(pipeline::DetectionResult&& result) noexcept {
  result.frame = pipeline::FrameBufferHandle{};
  result.seq_no = 0;
  result.capture_ts_monotonic_ns = 0;
  result.boxes.clear();
  result.track_ids.clear();
  result.ocr_results.clear();

  std::scoped_lock<std::mutex> lock(mu_);
  if (free_results_.size() < capacity_) {
    free_results_.push_back(std::move(result));
    if (in_use_count_ > 0) {
      --in_use_count_;
    }
  }
}

std::size_t ResultPool::capacity() const noexcept {
  return capacity_;
}

std::size_t ResultPool::in_use_count() const noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  return in_use_count_;
}

}  // namespace edgealpr::core
