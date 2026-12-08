#include "edgealpr/vision/ocr_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edgealpr::vision {

namespace {

std::size_t clamp_utf8_plate(const char* text,
                             std::size_t text_len,
                             std::size_t max_codepoints,
                             std::size_t max_bytes) noexcept {
  if (text == nullptr || text_len == 0u) {
    return 0u;
  }
  const std::size_t limit = std::min(text_len, max_bytes);
  std::size_t i = 0u;
  std::size_t codepoints = 0u;
  while (i < limit && codepoints < max_codepoints) {
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    std::size_t seq_len = 1u;
    if ((lead & 0x80u) == 0u) {
      seq_len = 1u;
    } else if ((lead & 0xE0u) == 0xC0u) {
      seq_len = 2u;
    } else if ((lead & 0xF0u) == 0xE0u) {
      seq_len = 3u;
    } else if ((lead & 0xF8u) == 0xF0u) {
      seq_len = 4u;
    } else {
      break;
    }
    if (i + seq_len > limit) {
      break;
    }
    i += seq_len;
    ++codepoints;
  }
  return i;
}

}  // namespace

bool OcrGate::configure(const OcrGateConfig& cfg, std::string* error_out) {
  configured_ = false;
  if (!std::isfinite(cfg.conf_threshold) || cfg.conf_threshold < 0.0f || cfg.conf_threshold > 1.0f) {
    if (error_out != nullptr) {
      *error_out = "OcrGate conf_threshold must be finite and in [0.0, 1.0]";
    }
    return false;
  }
  if (cfg.max_retries > kMaxAllowedRetries) {
    if (error_out != nullptr) {
      *error_out = "OcrGate max_retries exceeds maximum allowed (32)";
    }
    return false;
  }
  cfg_ = cfg;
  stats_ = OcrGateStats{};
  configured_ = true;
  return true;
}

bool OcrGate::should_run(const tracker::Track& track) noexcept {
  if (!configured_ || !track.active) {
    return false;
  }
  if (!cfg_.gating_enabled) {
    return true;
  }
  if (!track.confirmed) {
    ++stats_.ocr_skipped_tentative;
    return false;
  }
  const std::uint32_t max_attempts = 1u + cfg_.max_retries;
  if (track.ocr_finalized || track.ocr_attempts >= max_attempts) {
    ++stats_.ocr_skipped_finalized;
    return false;
  }
  return true;
}

bool OcrGate::emit_best_if_ready(tracker::Track& track,
                                 core::FinalizedTrackRecord& finalized_out) noexcept {
  if (!track.confirmed || track.emitted || !track.has_best_ocr || track.best_ocr_text_len == 0u) {
    return false;
  }
  track.emitted = true;
  finalized_out = core::FinalizedTrackRecord{};
  finalized_out.track_id = track.track_id;
  const std::size_t copy_len =
      std::min<std::size_t>(track.best_ocr_text_len, core::FinalizedTrackRecord::kMaxPlateTextBytes);
  std::memcpy(finalized_out.plate_text.data(), track.best_ocr_text.data(), copy_len);
  finalized_out.plate_text_len = static_cast<std::uint8_t>(copy_len);
  finalized_out.confidence = std::clamp(track.best_ocr_conf, 0.0f, 1.0f);
  finalized_out.bbox = track.best_bbox;
  return true;
}

bool OcrGate::record_attempt(tracker::Track& track,
                             const char* text,
                             std::size_t text_len,
                             float confidence,
                             const pipeline::BoundingBox& bbox,
                             core::FinalizedTrackRecord& finalized_out) noexcept {
  if (!configured_) {
    return false;
  }

  ++stats_.ocr_calls;
  if (track.ocr_attempts > 0u) {
    ++stats_.ocr_retries;
  }
  ++track.ocr_attempts;

  const float clamped_conf =
      std::isfinite(confidence) ? std::clamp(confidence, 0.0f, 1.0f) : 0.0f;
  const std::size_t clamped_len = clamp_utf8_plate(
      text, text_len, kMaxSchemaPlateCodepoints, tracker::Track::kMaxPlateTextBytes);

  if (clamped_len > 0u && (!track.has_best_ocr || clamped_conf > track.best_ocr_conf)) {
    track.has_best_ocr = true;
    std::memcpy(track.best_ocr_text.data(), text, clamped_len);
    track.best_ocr_text_len = static_cast<std::uint8_t>(clamped_len);
    track.best_ocr_conf = clamped_conf;
    track.best_bbox = bbox;
  }

  const std::uint32_t max_attempts = 1u + cfg_.max_retries;
  const bool met_threshold = (clamped_len > 0u && clamped_conf >= cfg_.conf_threshold);
  const bool retries_exhausted = (track.ocr_attempts >= max_attempts);

  if (met_threshold || retries_exhausted) {
    track.ocr_finalized = true;
    if (met_threshold) {
      ++stats_.tracks_finalized_threshold;
    } else {
      ++stats_.tracks_finalized_retries_exhausted;
    }
    return emit_best_if_ready(track, finalized_out);
  }
  return false;
}

bool OcrGate::finalize_on_expiry(tracker::Track& track,
                                 core::FinalizedTrackRecord& finalized_out) noexcept {
  if (!configured_ || !track.confirmed || track.emitted) {
    return false;
  }
  track.ocr_finalized = true;
  if (!emit_best_if_ready(track, finalized_out)) {
    return false;
  }
  ++stats_.tracks_finalized_expired;
  return true;
}

bool OcrGate::finalize_on_shutdown(tracker::Track& track,
                                   core::FinalizedTrackRecord& finalized_out) noexcept {
  if (!configured_ || !track.confirmed || track.emitted) {
    return false;
  }
  track.ocr_finalized = true;
  if (!emit_best_if_ready(track, finalized_out)) {
    return false;
  }
  ++stats_.tracks_finalized_shutdown;
  return true;
}

}  // namespace edgealpr::vision
