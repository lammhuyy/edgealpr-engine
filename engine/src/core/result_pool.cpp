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
  const std::size_t total_ocr_slots = capacity_ * max_detections_per_frame;
  free_ocr_texts_.reserve(total_ocr_slots);
  for (std::size_t i = 0; i < capacity_; ++i) {
    pipeline::DetectionResult item{};
    if (max_detections_per_frame > 0) {
      item.boxes.reserve(max_detections_per_frame);
      item.track_ids.reserve(max_detections_per_frame);
      item.ocr_results.reserve(max_detections_per_frame);
      for (std::size_t j = 0; j < max_detections_per_frame; ++j) {
        std::string text;
        text.reserve(kDefaultMaxOcrTextBytes);
        free_ocr_texts_.push_back(std::move(text));
      }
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

std::optional<std::string> ResultPool::acquire_ocr_text() noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  if (free_ocr_texts_.empty()) {
    return std::nullopt;
  }
  std::string text = std::move(free_ocr_texts_.back());
  free_ocr_texts_.pop_back();
  text.clear();
  return text;
}

void ResultPool::release(pipeline::DetectionResult&& result) noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  for (auto& opt_ocr : result.ocr_results) {
    if (opt_ocr.has_value() &&
        opt_ocr->text.capacity() >= kDefaultMaxOcrTextBytes &&
        free_ocr_texts_.size() < free_ocr_texts_.capacity()) {
      opt_ocr->text.clear();
      free_ocr_texts_.push_back(std::move(opt_ocr->text));
    }
  }

  result.frame = pipeline::FrameBufferHandle{};
  result.seq_no = 0;
  result.capture_ts_monotonic_ns = 0;
  result.boxes.clear();
  result.track_ids.clear();
  result.ocr_results.clear();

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
