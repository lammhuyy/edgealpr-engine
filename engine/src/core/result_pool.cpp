#include "edgealpr/core/result_pool.hpp"

#include <stdexcept>
#include <utility>

namespace edgealpr::core {

ResultPool::ResultPool(std::size_t pool_size,
                       std::size_t max_detections_per_frame,
                       std::size_t max_finalized_per_frame)
    : capacity_(pool_size) {
  if (pool_size == 0) {
    throw std::invalid_argument("ResultPool pool_size must be >= 1");
  }

  free_packets_.reserve(capacity_);
  free_finalized_vecs_.reserve(capacity_);
  const std::size_t total_ocr_slots = capacity_ * max_detections_per_frame;
  free_ocr_texts_.reserve(total_ocr_slots);

  for (std::size_t i = 0; i < capacity_; ++i) {
    Stage2Packet packet{};
    if (max_detections_per_frame > 0) {
      packet.detection.boxes.reserve(max_detections_per_frame);
      packet.detection.track_ids.reserve(max_detections_per_frame);
      packet.detection.ocr_results.reserve(max_detections_per_frame);
      for (std::size_t j = 0; j < max_detections_per_frame; ++j) {
        std::string text;
        text.reserve(kDefaultMaxOcrTextBytes);
        free_ocr_texts_.push_back(std::move(text));
      }
    }
    if (max_finalized_per_frame > 0) {
      packet.finalized_tracks.reserve(max_finalized_per_frame);
    }
    free_packets_.push_back(std::move(packet));
  }
}

void ResultPool::clear_packet_locked(Stage2Packet& packet) noexcept {
  for (auto& opt_ocr : packet.detection.ocr_results) {
    if (opt_ocr.has_value() &&
        opt_ocr->text.capacity() >= kDefaultMaxOcrTextBytes &&
        free_ocr_texts_.size() < free_ocr_texts_.capacity()) {
      opt_ocr->text.clear();
      free_ocr_texts_.push_back(std::move(opt_ocr->text));
    }
  }

  packet.detection.frame = pipeline::FrameBufferHandle{};
  packet.detection.seq_no = 0;
  packet.detection.capture_ts_monotonic_ns = 0;
  packet.detection.boxes.clear();
  packet.detection.track_ids.clear();
  packet.detection.ocr_results.clear();
  packet.finalized_tracks.clear();
  packet.is_flush_only = false;
}

std::optional<Stage2Packet> ResultPool::acquire_packet() noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  if (free_packets_.empty()) {
    return std::nullopt;
  }
  Stage2Packet packet = std::move(free_packets_.back());
  free_packets_.pop_back();
  ++in_use_count_;
  return packet;
}

void ResultPool::release_packet(Stage2Packet&& packet) noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  clear_packet_locked(packet);

  if (free_packets_.size() < capacity_) {
    free_packets_.push_back(std::move(packet));
    if (in_use_count_ > 0) {
      --in_use_count_;
    }
  }
}

std::optional<pipeline::DetectionResult> ResultPool::acquire() noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  if (free_packets_.empty()) {
    return std::nullopt;
  }
  Stage2Packet packet = std::move(free_packets_.back());
  free_packets_.pop_back();
  if (free_finalized_vecs_.size() < capacity_) {
    packet.finalized_tracks.clear();
    free_finalized_vecs_.push_back(std::move(packet.finalized_tracks));
  }
  ++in_use_count_;
  return std::move(packet.detection);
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
  Stage2Packet packet{};
  packet.detection = std::move(result);
  if (!free_finalized_vecs_.empty()) {
    packet.finalized_tracks = std::move(free_finalized_vecs_.back());
    free_finalized_vecs_.pop_back();
  }
  clear_packet_locked(packet);

  if (free_packets_.size() < capacity_) {
    free_packets_.push_back(std::move(packet));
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
