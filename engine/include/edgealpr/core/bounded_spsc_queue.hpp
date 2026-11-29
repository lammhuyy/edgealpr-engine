#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "messages.hpp"

namespace edgealpr::core {

struct QueueSnapshot {
  pipeline::QueueCounters counters{};
  std::size_t current_depth = 0;
  std::size_t peak_depth = 0;
  std::size_t capacity = 0;
};

/// Fixed-capacity single-producer, single-consumer bounded queue with drop-oldest
/// eviction on overflow. Preallocates its ring buffer at construction and uses an
/// O(1) critical section so the producer never blocks on downstream stages and any
/// evicted item is returned for outside-lock buffer pool release.
template <typename T>
class BoundedSpscQueue {
 public:
  explicit BoundedSpscQueue(std::size_t capacity) : capacity_(capacity) {
    if (capacity_ == 0) {
      throw std::invalid_argument("BoundedSpscQueue capacity must be >= 1");
    }
    ring_.resize(capacity_);
  }

  ~BoundedSpscQueue() = default;

  BoundedSpscQueue(const BoundedSpscQueue&) = delete;
  BoundedSpscQueue& operator=(const BoundedSpscQueue&) = delete;
  BoundedSpscQueue(BoundedSpscQueue&&) = delete;
  BoundedSpscQueue& operator=(BoundedSpscQueue&&) = delete;

  /// Non-blocking push. If full, evicts and returns the oldest item so the caller
  /// can release its owned handles outside the queue mutex.
  /// If the queue is already closed, returns the un-enqueued `item`.
  std::optional<T> push_drop_oldest(T item) {
    std::optional<T> evicted{};
    {
      std::scoped_lock<std::mutex> lock(mu_);
      if (closed_) {
        evicted.emplace(std::move(item));
        return evicted;
      }

      if (size_ == capacity_) {
        auto& slot = ring_[head_];
        if (slot.has_value()) {
          evicted.emplace(std::move(*slot));
        }
        slot.reset();
        head_ = (head_ + 1) % capacity_;
        --size_;
        ++counters_.dropped;
      }

      ring_[tail_].emplace(std::move(item));
      tail_ = (tail_ + 1) % capacity_;
      ++size_;
      ++counters_.enqueued;
      peak_depth_ = std::max(peak_depth_, size_);
    }
    cv_.notify_one();
    return evicted;
  }

  /// Blocks until an item is available or the queue is closed and empty.
  std::optional<T> pop_wait() {
    std::optional<T> item{};
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this]() { return size_ > 0 || closed_; });
      if (size_ > 0) {
        auto& slot = ring_[head_];
        if (slot.has_value()) {
          item.emplace(std::move(*slot));
        }
        slot.reset();
        head_ = (head_ + 1) % capacity_;
        --size_;
        ++counters_.dequeued;
      }
    }
    return item;
  }

  /// Non-blocking pop. Returns std::nullopt when empty.
  std::optional<T> try_pop() {
    std::optional<T> item{};
    {
      std::scoped_lock<std::mutex> lock(mu_);
      if (size_ > 0) {
        auto& slot = ring_[head_];
        if (slot.has_value()) {
          item.emplace(std::move(*slot));
        }
        slot.reset();
        head_ = (head_ + 1) % capacity_;
        --size_;
        ++counters_.dequeued;
      }
    }
    return item;
  }

  /// Marks the queue closed and wakes any waiting consumer.
  void close() {
    {
      std::scoped_lock<std::mutex> lock(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  /// Pops and passes every remaining item to `on_evict` strictly outside the queue
  /// mutex without allocating. Does not alter `counters_.dropped` (overflow drops)
  /// so callers can track shutdown evictions separately without double-counting.
  template <typename Fn>
  std::size_t drain_evict(Fn&& on_evict) {
    std::size_t evicted_count = 0;
    while (true) {
      std::optional<T> item{};
      {
        std::scoped_lock<std::mutex> lock(mu_);
        if (size_ == 0) {
          break;
        }
        auto& slot = ring_[head_];
        if (slot.has_value()) {
          item.emplace(std::move(*slot));
        }
        slot.reset();
        head_ = (head_ + 1) % capacity_;
        --size_;
      }
      if (item.has_value()) {
        on_evict(std::move(*item));
        ++evicted_count;
      }
    }
    return evicted_count;
  }

  [[nodiscard]] QueueSnapshot snapshot() const {
    std::scoped_lock<std::mutex> lock(mu_);
    return QueueSnapshot{counters_, size_, peak_depth_, capacity_};
  }

  [[nodiscard]] bool is_closed() const {
    std::scoped_lock<std::mutex> lock(mu_);
    return closed_;
  }

 private:
  std::size_t capacity_ = 0;
  std::vector<std::optional<T>> ring_{};
  std::size_t head_ = 0;
  std::size_t tail_ = 0;
  std::size_t size_ = 0;
  pipeline::QueueCounters counters_{};
  std::size_t peak_depth_ = 0;
  bool closed_ = false;
  mutable std::mutex mu_{};
  std::condition_variable cv_{};
};

}  // namespace edgealpr::core
