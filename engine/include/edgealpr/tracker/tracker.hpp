#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "messages.hpp"

namespace edgealpr::tracker {

inline constexpr std::size_t kNoTrackSlot = std::numeric_limits<std::size_t>::max();

struct TrackerConfig {
  std::size_t max_tracks = 64;
  std::uint32_t min_confirm_frames = 3;
  std::uint32_t max_missed_frames = 15;
  float iou_threshold = 0.3f;
};

struct Track {
  static constexpr std::size_t kMaxPlateTextBytes = 64;

  bool active = false;
  std::uint64_t track_id = 0;
  pipeline::BoundingBox bbox{};
  float detector_confidence = 0.0f;
  bool confirmed = false;
  std::uint32_t consecutive_hits = 0;
  std::uint32_t missed_frames = 0;
  std::uint32_t ocr_attempts = 0;
  bool ocr_finalized = false;
  bool emitted = false;
  bool has_best_ocr = false;
  std::array<char, kMaxPlateTextBytes> best_ocr_text{};
  std::uint8_t best_ocr_text_len = 0;
  float best_ocr_conf = 0.0f;
  pipeline::BoundingBox best_bbox{};
};

struct TrackerStats {
  std::uint64_t tracks_created = 0;
  std::uint64_t tracks_confirmed = 0;
  std::uint64_t tracks_expired = 0;
  std::uint64_t tracks_dropped_capacity = 0;
};

struct TrackerUpdateResult {
  std::vector<std::size_t> det_to_track_slot{};
  std::vector<Track> expired_tracks{};
};

/// Computes axis-aligned Intersection-over-Union in [0.0f, 1.0f].
/// Returns 0.0f on invalid/degenerate boxes or non-finite coordinates.
[[nodiscard]] float compute_iou(const pipeline::BoundingBox& a,
                                const pipeline::BoundingBox& b) noexcept;

/// Fixed-capacity multi-frame license plate tracker with greedy one-to-one IoU matching.
/// All storage is allocated once inside configure(); update() and flush_active() perform
/// zero heap allocations.
class Tracker {
 public:
  static constexpr std::size_t kMaxAllowedTracks = 1024;

  Tracker() = default;

  bool configure(const TrackerConfig& cfg,
                 std::size_t max_detections_per_frame = 64,
                 std::string* error_out = nullptr);

  /// Pre-reserves caller-owned update result vectors once at startup.
  void reserve_update_result(TrackerUpdateResult& out) const;

  /// Associates `detections[0..det_count)` one-to-one with active tracks, updates confirmation
  /// and missed-frame counters, expires tracks at `max_missed_frames`, and births new tracks
  /// while capacity remains (counting overflow in `stats().tracks_dropped_capacity`).
  void update(const pipeline::DetectionBox* detections,
              std::size_t det_count,
              TrackerUpdateResult& out) noexcept;

  /// Snapshots active confirmed tracks into caller-owned pre-reserved `flushed_out`.
  void flush_active(std::vector<Track>& flushed_out) noexcept;

  [[nodiscard]] Track* mutable_track_at(std::size_t slot) noexcept;
  [[nodiscard]] const Track* track_at(std::size_t slot) const noexcept;
  [[nodiscard]] const TrackerStats& stats() const noexcept { return stats_; }
  [[nodiscard]] const TrackerConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::size_t active_count() const noexcept;

 private:
  struct MatchCandidate {
    float iou = 0.0f;
    std::size_t track_slot = 0;
    std::size_t det_idx = 0;
    std::uint64_t track_id = 0;
  };

  bool configured_ = false;
  TrackerConfig cfg_{};
  std::size_t max_detections_per_frame_ = 64;
  std::uint64_t next_track_id_ = 1;
  TrackerStats stats_{};

  std::vector<Track> tracks_{};
  std::vector<MatchCandidate> pairs_scratch_{};
  std::vector<std::uint8_t> det_matched_{};
  std::vector<std::uint8_t> track_matched_{};
};

}  // namespace edgealpr::tracker
