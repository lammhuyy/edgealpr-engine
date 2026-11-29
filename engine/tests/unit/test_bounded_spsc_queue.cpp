#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include "edgealpr/core/bounded_spsc_queue.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"

namespace edgealpr::core::testing {

TEST(BoundedSpscQueueTest, RejectsZeroCapacity) {
  EXPECT_THROW(BoundedSpscQueue<int>(0), std::invalid_argument);
}

TEST(BoundedSpscQueueTest, DropOldestEvictsOldestAndTracksCountersAndPeakDepth) {
  BoundedSpscQueue<int> q(2);

  EXPECT_FALSE(q.push_drop_oldest(10).has_value());
  EXPECT_FALSE(q.push_drop_oldest(20).has_value());

  auto ev1 = q.push_drop_oldest(30);
  ASSERT_TRUE(ev1.has_value());
  EXPECT_EQ(*ev1, 10);

  auto ev2 = q.push_drop_oldest(40);
  ASSERT_TRUE(ev2.has_value());
  EXPECT_EQ(*ev2, 20);

  auto snap = q.snapshot();
  EXPECT_EQ(snap.capacity, 2u);
  EXPECT_EQ(snap.current_depth, 2u);
  EXPECT_EQ(snap.peak_depth, 2u);
  EXPECT_EQ(snap.counters.enqueued, 4u);
  EXPECT_EQ(snap.counters.dropped, 2u);
  EXPECT_EQ(snap.counters.dequeued, 0u);

  auto p1 = q.try_pop();
  ASSERT_TRUE(p1.has_value());
  EXPECT_EQ(*p1, 30);

  auto p2 = q.try_pop();
  ASSERT_TRUE(p2.has_value());
  EXPECT_EQ(*p2, 40);

  EXPECT_FALSE(q.try_pop().has_value());
  snap = q.snapshot();
  EXPECT_EQ(snap.current_depth, 0u);
  EXPECT_EQ(snap.counters.dequeued, 2u);
}

TEST(BoundedSpscQueueTest, EvictedFramesReleaseHandlesOutsideLock) {
  FrameBufferPool pool(4, 16, 16, pipeline::PixelFormat::kGray8);
  BoundedSpscQueue<pipeline::Frame> q(2);

  for (std::uint64_t seq = 0; seq < 6; ++seq) {
    auto handle = pool.acquire();
    ASSERT_TRUE(handle.has_value());
    pipeline::Frame f{std::move(*handle), seq, 1000, 16, 16, pipeline::PixelFormat::kGray8};
    if (auto evicted = q.push_drop_oldest(std::move(f))) {
      EXPECT_TRUE(pool.release(evicted->buffer));
    }
  }

  EXPECT_EQ(pool.in_use_count(), 2u);
  const std::size_t drained = q.drain_evict([&](pipeline::Frame&& f) {
    EXPECT_TRUE(pool.release(f.buffer));
  });
  EXPECT_EQ(drained, 2u);
  EXPECT_EQ(pool.in_use_count(), 0u);

  // drain_evict does not alter overflow drop counter (6 pushed into cap 2 -> 4 overflow drops).
  const auto snap = q.snapshot();
  EXPECT_EQ(snap.current_depth, 0u);
  EXPECT_EQ(snap.counters.dropped, 4u);
}

TEST(BoundedSpscQueueTest, CloseWakesWaitingConsumerAndRejectsNewPushes) {
  BoundedSpscQueue<int> q(4);
  std::atomic<bool> consumer_exited{false};

  std::thread consumer([&]() {
    while (auto val = q.pop_wait()) {
      (void)val;
    }
    consumer_exited.store(true, std::memory_order_release);
  });

  EXPECT_FALSE(q.push_drop_oldest(1).has_value());
  q.close();
  consumer.join();
  EXPECT_TRUE(consumer_exited.load(std::memory_order_acquire));
  EXPECT_TRUE(q.is_closed());

  auto rejected = q.push_drop_oldest(99);
  ASSERT_TRUE(rejected.has_value());
  EXPECT_EQ(*rejected, 99);
}

}  // namespace edgealpr::core::testing
