#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "messages.hpp"

namespace edgealpr::core {

/// Fixed-capacity POD record for one confirmed track's finalized OCR output.
/// Zero heap allocations across Stage 2 -> Q2 -> Stage 3.
struct FinalizedTrackRecord {
  static constexpr std::size_t kMaxPlateTextBytes = 64;

  std::uint64_t track_id = 0;
  std::array<char, kMaxPlateTextBytes> plate_text{};
  std::uint8_t plate_text_len = 0;
  float confidence = 0.0f;
  pipeline::BoundingBox bbox{};
};

/// Pooled Stage 2 -> Stage 3 handoff packet carrying untouched Contract C
/// DetectionResult plus any per-track finalized records emitted on this step.
struct Stage2Packet {
  pipeline::DetectionResult detection{};
  std::vector<FinalizedTrackRecord> finalized_tracks{};
  bool is_flush_only = false;
};

/// Fixed-capacity pool of pre-reserved Stage2Packet shells allocated once at startup.
/// Recycling shells preserves vector capacities so Stage 2 and Stage 3 perform zero
/// heap allocations on the hot path while keeping Contract C messages.hpp untouched.
class ResultPool {
 public:
  static constexpr std::size_t kDefaultMaxDetectionsPerFrame = 64;
  static constexpr std::size_t kDefaultMaxFinalizedPerFrame = 64;
  static constexpr std::size_t kDefaultMaxOcrTextBytes = 64;

  explicit ResultPool(std::size_t pool_size,
                      std::size_t max_detections_per_frame = kDefaultMaxDetectionsPerFrame,
                      std::size_t max_finalized_per_frame = kDefaultMaxFinalizedPerFrame);
  ~ResultPool() = default;

  ResultPool(const ResultPool&) = delete;
  ResultPool& operator=(const ResultPool&) = delete;
  ResultPool(ResultPool&&) = delete;
  ResultPool& operator=(ResultPool&&) = delete;

  /// Non-blocking O(1) acquisition of a cleared, pre-reserved Stage2Packet.
  std::optional<Stage2Packet> acquire_packet() noexcept;

  /// Clears vectors (preserving capacity), reclaims OCR buffers, and returns packet to pool.
  void release_packet(Stage2Packet&& packet) noexcept;

  /// Legacy compatibility: borrows only the DetectionResult shell from a pooled packet.
  std::optional<pipeline::DetectionResult> acquire() noexcept;

  /// Non-blocking O(1) acquisition of a cleared, pre-reserved OCR text buffer (>= 64B).
  std::optional<std::string> acquire_ocr_text() noexcept;

  /// Legacy compatibility: clears vectors, reclaims OCR buffers, and returns shell to pool.
  void release(pipeline::DetectionResult&& result) noexcept;

  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] std::size_t in_use_count() const noexcept;

 private:
  void clear_packet_locked(Stage2Packet& packet) noexcept;

  std::size_t capacity_ = 0;
  std::vector<Stage2Packet> free_packets_{};
  std::vector<std::vector<FinalizedTrackRecord>> free_finalized_vecs_{};
  std::vector<std::string> free_ocr_texts_{};
  std::size_t in_use_count_ = 0;
  mutable std::mutex mu_{};
};

}  // namespace edgealpr::core
