#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/tracker/tracker.hpp"
#include "messages.hpp"

namespace edgealpr::vision {

struct OcrGateConfig {
  bool gating_enabled = true;
  float conf_threshold = 0.6f;
  std::uint32_t max_retries = 3;
};

struct OcrGateStats {
  std::uint64_t ocr_calls = 0;
  std::uint64_t ocr_skipped_tentative = 0;
  std::uint64_t ocr_skipped_finalized = 0;
  std::uint64_t ocr_retries = 0;
  std::uint64_t tracks_finalized_threshold = 0;
  std::uint64_t tracks_finalized_retries_exhausted = 0;
  std::uint64_t tracks_finalized_expired = 0;
  std::uint64_t tracks_finalized_shutdown = 0;
};

/// Confidence-gated per-track OCR policy and single-emission finalizer.
/// Performs zero heap allocations on hot-path calls after configure().
class OcrGate {
 public:
  static constexpr std::uint32_t kMaxAllowedRetries = 32;
  static constexpr std::size_t kMaxSchemaPlateCodepoints = 32;

  bool configure(const OcrGateConfig& cfg, std::string* error_out = nullptr);

  /// Returns true iff OCR should execute on `track` in this frame.
  [[nodiscard]] bool should_run(const tracker::Track& track) noexcept;

  /// Records one OCR decode attempt on `track`, retains the best non-empty read,
  /// and populates `finalized_out` (returning true) iff this attempt finalized and
  /// emitted the track's single FinalizedTrackRecord.
  bool record_attempt(tracker::Track& track,
                      const char* text,
                      std::size_t text_len,
                      float confidence,
                      const pipeline::BoundingBox& bbox,
                      core::FinalizedTrackRecord& finalized_out) noexcept;

  /// Finalizes an expiring confirmed track, emitting its best non-empty OCR read once.
  bool finalize_on_expiry(tracker::Track& track,
                          core::FinalizedTrackRecord& finalized_out) noexcept;

  /// Finalizes an active confirmed track on EOS/shutdown, emitting its best read once.
  bool finalize_on_shutdown(tracker::Track& track,
                            core::FinalizedTrackRecord& finalized_out) noexcept;

  /// Increments `stats_.ocr_calls` when running in ungated baseline mode ("off").
  void note_ocr_call() noexcept { ++stats_.ocr_calls; }

  [[nodiscard]] const OcrGateStats& stats() const noexcept { return stats_; }
  [[nodiscard]] const OcrGateConfig& config() const noexcept { return cfg_; }

 private:
  static bool emit_best_if_ready(tracker::Track& track,
                                 core::FinalizedTrackRecord& finalized_out) noexcept;

  bool configured_ = false;
  OcrGateConfig cfg_{};
  OcrGateStats stats_{};
};

}  // namespace edgealpr::vision
