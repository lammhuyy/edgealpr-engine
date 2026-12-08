#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

#include "edgealpr/core/bounded_spsc_queue.hpp"
#include "messages.hpp"

namespace edgealpr::io::log_writer {

/// Zero-allocation POD log record pushed from T3 to T3_helper over LogRecordQueue.
struct FixedLogRecord {
  static constexpr std::size_t kMaxPlateTextBytes = 64;

  std::int64_t wall_ts_epoch_us = 0;
  std::uint64_t track_id = 0;
  std::array<char, kMaxPlateTextBytes> plate_text{};
  std::uint8_t plate_text_len = 0;
  float confidence = 0.0f;
  pipeline::BoundingBox bbox{};
};

/// Preallocated fixed-capacity SPSC ring queue with drop-newest overflow policy.
/// Never blocks T3 on slow/full disk I/O; counts every dropped record accurately.
class LogRecordQueue {
 public:
  explicit LogRecordQueue(std::size_t capacity) : capacity_(capacity) {
    if (capacity_ == 0u) {
      throw std::invalid_argument("LogRecordQueue capacity must be >= 1");
    }
    ring_.resize(capacity_);
  }

  ~LogRecordQueue() = default;

  LogRecordQueue(const LogRecordQueue&) = delete;
  LogRecordQueue& operator=(const LogRecordQueue&) = delete;
  LogRecordQueue(LogRecordQueue&&) = delete;
  LogRecordQueue& operator=(LogRecordQueue&&) = delete;

  /// Non-blocking O(1) push with drop-newest overflow semantics.
  /// Returns false when closed or full (incrementing counters_.dropped when full).
  bool try_push_drop_newest(const FixedLogRecord& record) noexcept {
    {
      std::scoped_lock<std::mutex> lock(mu_);
      if (closed_) {
        return false;
      }
      if (size_ == capacity_) {
        ++counters_.dropped;
        return false;
      }
      ring_[tail_] = record;
      tail_ = (tail_ + 1u) % capacity_;
      ++size_;
      ++counters_.enqueued;
      peak_depth_ = std::max(peak_depth_, size_);
    }
    cv_.notify_one();
    return true;
  }

  /// Blocks until a record is available or the queue is closed and empty.
  std::optional<FixedLogRecord> pop_wait() {
    std::optional<FixedLogRecord> item{};
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this]() { return size_ > 0u || closed_; });
      if (size_ > 0u) {
        item = ring_[head_];
        head_ = (head_ + 1u) % capacity_;
        --size_;
        ++counters_.dequeued;
      }
    }
    return item;
  }

  void close() noexcept {
    {
      std::scoped_lock<std::mutex> lock(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  [[nodiscard]] core::QueueSnapshot snapshot() const {
    std::scoped_lock<std::mutex> lock(mu_);
    return core::QueueSnapshot{counters_, size_, peak_depth_, capacity_};
  }

 private:
  std::size_t capacity_ = 0;
  std::vector<FixedLogRecord> ring_{};
  std::size_t head_ = 0;
  std::size_t tail_ = 0;
  std::size_t size_ = 0;
  pipeline::QueueCounters counters_{};
  std::size_t peak_depth_ = 0;
  bool closed_ = false;
  mutable std::mutex mu_{};
  std::condition_variable cv_{};
};

}  // namespace edgealpr::io::log_writer
