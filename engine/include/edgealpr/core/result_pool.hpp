#pragma once

#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "messages.hpp"

namespace edgealpr::core {

/// Fixed-capacity pool of pre-reserved DetectionResult shells allocated once at startup.
/// Recycling shells preserves vector capacities so Stage 2 and Stage 3 perform zero
/// heap allocations on the hot path while keeping Contract C messages.hpp untouched.
class ResultPool {
 public:
  static constexpr std::size_t kDefaultMaxDetectionsPerFrame = 32;
  static constexpr std::size_t kDefaultMaxOcrTextBytes = 64;

  explicit ResultPool(std::size_t pool_size,
                      std::size_t max_detections_per_frame = kDefaultMaxDetectionsPerFrame);
  ~ResultPool() = default;

  ResultPool(const ResultPool&) = delete;
  ResultPool& operator=(const ResultPool&) = delete;
  ResultPool(ResultPool&&) = delete;
  ResultPool& operator=(ResultPool&&) = delete;

  /// Non-blocking O(1) acquisition of a cleared, pre-reserved DetectionResult.
  std::optional<pipeline::DetectionResult> acquire() noexcept;

  /// Non-blocking O(1) acquisition of a cleared, pre-reserved OCR text buffer (>= 64B).
  std::optional<std::string> acquire_ocr_text() noexcept;

  /// Clears vectors (preserving capacity), reclaims OCR buffers, and returns shell to pool.
  void release(pipeline::DetectionResult&& result) noexcept;

  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] std::size_t in_use_count() const noexcept;

 private:
  std::size_t capacity_ = 0;
  std::vector<pipeline::DetectionResult> free_results_{};
  std::vector<std::string> free_ocr_texts_{};
  std::size_t in_use_count_ = 0;
  mutable std::mutex mu_{};
};

}  // namespace edgealpr::core
