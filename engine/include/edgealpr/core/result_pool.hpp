#pragma once

#include <cstddef>
#include <mutex>
#include <optional>
#include <vector>

#include "messages.hpp"

namespace edgealpr::core {

/// Fixed-capacity pool of pre-reserved DetectionResult shells allocated once at startup.
/// Recycling shells preserves vector capacities so Stage 2 and Stage 3 perform zero
/// heap allocations on the hot path while keeping Contract C messages.hpp untouched.
class ResultPool {
 public:
  static constexpr std::size_t kDefaultMaxDetectionsPerFrame = 32;

  explicit ResultPool(std::size_t pool_size,
                      std::size_t max_detections_per_frame = kDefaultMaxDetectionsPerFrame);
  ~ResultPool() = default;

  ResultPool(const ResultPool&) = delete;
  ResultPool& operator=(const ResultPool&) = delete;
  ResultPool(ResultPool&&) = delete;
  ResultPool& operator=(ResultPool&&) = delete;

  /// Non-blocking O(1) acquisition of a cleared, pre-reserved DetectionResult.
  std::optional<pipeline::DetectionResult> acquire() noexcept;

  /// Clears vectors (preserving capacity), resets handle/metadata, and returns shell to pool.
  void release(pipeline::DetectionResult&& result) noexcept;

  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] std::size_t in_use_count() const noexcept;

 private:
  std::size_t capacity_ = 0;
  std::vector<pipeline::DetectionResult> free_results_{};
  std::size_t in_use_count_ = 0;
  mutable std::mutex mu_{};
};

}  // namespace edgealpr::core
