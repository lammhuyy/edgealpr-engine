#include "edgealpr/tracker/tracker.hpp"

#include <algorithm>
#include <cmath>

namespace edgealpr::tracker {

namespace {

bool is_valid_bbox(const pipeline::BoundingBox& b) noexcept {
  return std::isfinite(b.x1) && std::isfinite(b.y1) &&
         std::isfinite(b.x2) && std::isfinite(b.y2) &&
         b.x2 > b.x1 && b.y2 > b.y1;
}

}  // namespace

float compute_iou(const pipeline::BoundingBox& a,
                  const pipeline::BoundingBox& b) noexcept {
  if (!is_valid_bbox(a) || !is_valid_bbox(b)) {
    return 0.0f;
  }

  const float ix1 = std::max(a.x1, b.x1);
  const float iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2);
  const float iy2 = std::min(a.y2, b.y2);
  if (ix2 <= ix1 || iy2 <= iy1) {
    return 0.0f;
  }

  const float inter_area = (ix2 - ix1) * (iy2 - iy1);
  const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
  const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
  const float union_area = area_a + area_b - inter_area;
  if (union_area <= 0.0f || !std::isfinite(union_area)) {
    return 0.0f;
  }
  return std::clamp(inter_area / union_area, 0.0f, 1.0f);
}

bool Tracker::configure(const TrackerConfig& cfg,
                        std::size_t max_detections_per_frame,
                        std::string* error_out) {
  configured_ = false;
  if (cfg.max_tracks == 0u || cfg.max_tracks > kMaxAllowedTracks) {
    if (error_out != nullptr) {
      *error_out = "Tracker max_tracks must be in [1, 1024]";
    }
    return false;
  }
  if (cfg.min_confirm_frames == 0u) {
    if (error_out != nullptr) {
      *error_out = "Tracker min_confirm_frames must be >= 1";
    }
    return false;
  }
  if (cfg.max_missed_frames == 0u) {
    if (error_out != nullptr) {
      *error_out = "Tracker max_missed_frames must be >= 1";
    }
    return false;
  }
  if (!std::isfinite(cfg.iou_threshold) || cfg.iou_threshold < 0.0f || cfg.iou_threshold > 1.0f) {
    if (error_out != nullptr) {
      *error_out = "Tracker iou_threshold must be finite and in [0.0, 1.0]";
    }
    return false;
  }
  if (max_detections_per_frame == 0u) {
    if (error_out != nullptr) {
      *error_out = "Tracker max_detections_per_frame must be >= 1";
    }
    return false;
  }

  cfg_ = cfg;
  max_detections_per_frame_ = max_detections_per_frame;
  next_track_id_ = 1u;
  stats_ = TrackerStats{};

  tracks_.assign(cfg_.max_tracks, Track{});
  pairs_scratch_.clear();
  pairs_scratch_.reserve(cfg_.max_tracks * max_detections_per_frame_);
  det_matched_.assign(max_detections_per_frame_, 0u);
  track_matched_.assign(cfg_.max_tracks, 0u);

  configured_ = true;
  return true;
}

void Tracker::reserve_update_result(TrackerUpdateResult& out) const {
  out.det_to_track_slot.clear();
  out.det_to_track_slot.reserve(max_detections_per_frame_);
  out.expired_tracks.clear();
  out.expired_tracks.reserve(cfg_.max_tracks);
}

void Tracker::update(const pipeline::DetectionBox* detections,
                     std::size_t det_count,
                     TrackerUpdateResult& out) noexcept {
  out.det_to_track_slot.clear();
  out.expired_tracks.clear();
  if (!configured_) {
    return;
  }

  const std::size_t max_det_cap =
      std::min(det_matched_.size(), out.det_to_track_slot.capacity());
  const std::size_t count = (detections != nullptr) ? std::min(det_count, max_det_cap) : 0u;
  if (det_count > max_det_cap) {
    stats_.tracks_dropped_capacity += static_cast<std::uint64_t>(det_count - max_det_cap);
  }

  for (std::size_t i = 0u; i < count; ++i) {
    out.det_to_track_slot.push_back(kNoTrackSlot);
    det_matched_[i] = 0u;
  }
  std::fill(track_matched_.begin(), track_matched_.end(), 0u);

  pairs_scratch_.clear();
  const std::size_t max_pairs = pairs_scratch_.capacity();
  for (std::size_t t = 0u; t < tracks_.size(); ++t) {
    const Track& track = tracks_[t];
    if (!track.active) {
      continue;
    }
    for (std::size_t d = 0u; d < count; ++d) {
      const float iou = compute_iou(track.bbox, detections[d].bbox);
      if (iou >= cfg_.iou_threshold && pairs_scratch_.size() < max_pairs) {
        pairs_scratch_.push_back(MatchCandidate{iou, t, d, track.track_id});
      }
    }
  }

  std::sort(pairs_scratch_.begin(), pairs_scratch_.end(),
            [](const MatchCandidate& lhs, const MatchCandidate& rhs) noexcept {
              if (lhs.iou != rhs.iou) {
                return lhs.iou > rhs.iou;
              }
              if (lhs.track_id != rhs.track_id) {
                return lhs.track_id < rhs.track_id;
              }
              return lhs.det_idx < rhs.det_idx;
            });

  // 1. Greedy one-to-one assignment.
  for (const auto& pair : pairs_scratch_) {
    if (track_matched_[pair.track_slot] != 0u || det_matched_[pair.det_idx] != 0u) {
      continue;
    }
    track_matched_[pair.track_slot] = 1u;
    det_matched_[pair.det_idx] = 1u;
    out.det_to_track_slot[pair.det_idx] = pair.track_slot;

    Track& track = tracks_[pair.track_slot];
    track.bbox = detections[pair.det_idx].bbox;
    track.detector_confidence = detections[pair.det_idx].confidence;
    track.missed_frames = 0u;
    ++track.consecutive_hits;
    if (!track.confirmed && track.consecutive_hits >= cfg_.min_confirm_frames) {
      track.confirmed = true;
      ++stats_.tracks_confirmed;
    }
  }

  // 2. Age unmatched active tracks and release expired slots.
  for (std::size_t t = 0u; t < tracks_.size(); ++t) {
    Track& track = tracks_[t];
    if (!track.active || track_matched_[t] != 0u) {
      continue;
    }
    ++track.missed_frames;
    if (!track.confirmed) {
      track.consecutive_hits = 0u;
    }
    if (track.missed_frames >= cfg_.max_missed_frames) {
      if (out.expired_tracks.size() < out.expired_tracks.capacity()) {
        out.expired_tracks.push_back(track);
      }
      track = Track{};
      ++stats_.tracks_expired;
    }
  }

  // 3. Birth new tentative tracks for unmatched detections while capacity exists.
  std::size_t search_slot = 0u;
  for (std::size_t d = 0u; d < count; ++d) {
    if (det_matched_[d] != 0u) {
      continue;
    }
    while (search_slot < tracks_.size() && tracks_[search_slot].active) {
      ++search_slot;
    }
    if (search_slot >= tracks_.size()) {
      ++stats_.tracks_dropped_capacity;
      continue;
    }

    Track& fresh = tracks_[search_slot];
    fresh = Track{};
    fresh.active = true;
    fresh.track_id = next_track_id_++;
    fresh.bbox = detections[d].bbox;
    fresh.detector_confidence = detections[d].confidence;
    fresh.consecutive_hits = 1u;
    fresh.missed_frames = 0u;
    ++stats_.tracks_created;
    if (cfg_.min_confirm_frames <= 1u) {
      fresh.confirmed = true;
      ++stats_.tracks_confirmed;
    }
    out.det_to_track_slot[d] = search_slot;
    ++search_slot;
  }
}

void Tracker::flush_active(std::vector<Track>& flushed_out) noexcept {
  flushed_out.clear();
  if (!configured_) {
    return;
  }
  const std::size_t cap = flushed_out.capacity();
  for (const Track& track : tracks_) {
    if (track.active && track.confirmed && flushed_out.size() < cap) {
      flushed_out.push_back(track);
    }
  }
}

Track* Tracker::mutable_track_at(std::size_t slot) noexcept {
  if (slot >= tracks_.size() || !tracks_[slot].active) {
    return nullptr;
  }
  return &tracks_[slot];
}

const Track* Tracker::track_at(std::size_t slot) const noexcept {
  if (slot >= tracks_.size() || !tracks_[slot].active) {
    return nullptr;
  }
  return &tracks_[slot];
}

std::size_t Tracker::active_count() const noexcept {
  std::size_t n = 0u;
  for (const auto& t : tracks_) {
    if (t.active) {
      ++n;
    }
  }
  return n;
}

}  // namespace edgealpr::tracker
