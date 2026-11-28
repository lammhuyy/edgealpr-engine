#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace edgealpr::pipeline {

inline constexpr const char* kContractVersion = "0.1.0";
inline constexpr std::uint32_t kInvalidPoolSlot = 0xFFFFFFFFu;

enum class PixelFormat : std::uint8_t {
  kRGB8 = 0,
  kBGR8,
  kNV12,
  kYUV420,
  kGray8,
};

// Handle to a slot in the preallocated fixed frame buffer pool.
// Ownership transfers by move; final consumer returns the slot to the pool.
struct FrameBufferHandle {
  std::uint32_t pool_slot = kInvalidPoolSlot;
  std::uint32_t generation = 0;
  std::uint8_t* data = nullptr;
  std::uint32_t capacity_bytes = 0;
  std::uint32_t stride_bytes = 0;
};

struct Frame {
  FrameBufferHandle buffer{};
  std::uint64_t seq_no = 0;
  std::int64_t capture_ts_monotonic_ns = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  PixelFormat pixel_format = PixelFormat::kBGR8;
};

// Axis-aligned bounding box in source frame pixel coordinates (xyxy).
struct BoundingBox {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
};

struct DetectionBox {
  BoundingBox bbox{};
  float confidence = 0.0f;
};

struct OcrResult {
  std::string text{};
  float confidence = 0.0f;
};

// Parallel arrays: boxes.size() == track_ids.size() == ocr_results.size().
// ocr_results[i] is std::nullopt unless OCR ran for track_ids[i] on this frame.
struct DetectionResult {
  FrameBufferHandle frame{};
  std::uint64_t seq_no = 0;
  std::int64_t capture_ts_monotonic_ns = 0;
  std::vector<DetectionBox> boxes{};
  std::vector<std::uint64_t> track_ids{};
  std::vector<std::optional<OcrResult>> ocr_results{};
};

// Matches contracts/external-outputs/log_record.schema.json.
struct LogRecord {
  std::string wall_ts_utc{};
  std::uint64_t track_id = 0;
  std::string plate_text{};
  float confidence = 0.0f;
  BoundingBox bbox{};
  std::string model_package_version{};
  std::string backend_name{};
};

// Monotonic per-queue observability counters.
struct QueueCounters {
  std::uint64_t enqueued = 0;
  std::uint64_t dequeued = 0;
  std::uint64_t dropped = 0;
};

}  // namespace edgealpr::pipeline
