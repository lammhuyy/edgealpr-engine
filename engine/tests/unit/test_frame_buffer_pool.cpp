#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/result_pool.hpp"

namespace edgealpr::core::testing {

TEST(FrameBufferPoolTest, RejectsInvalidStartupParameters) {
  EXPECT_THROW(
      FrameBufferPool(1, 640, 480, pipeline::PixelFormat::kBGR8),
      std::invalid_argument);
  EXPECT_THROW(
      FrameBufferPool(4, 0, 480, pipeline::PixelFormat::kBGR8),
      std::invalid_argument);
  EXPECT_THROW(
      FrameBufferPool(4, 640, 0, pipeline::PixelFormat::kBGR8),
      std::invalid_argument);
  EXPECT_THROW(
      ResultPool(0),
      std::invalid_argument);
}

TEST(FrameBufferPoolTest, ComputesExpectedLayoutsAcrossPixelFormats) {
  EXPECT_EQ(FrameBufferPool::compute_stride_bytes(640, pipeline::PixelFormat::kBGR8), 1920u);
  EXPECT_EQ(FrameBufferPool::compute_frame_bytes(640, 480, pipeline::PixelFormat::kBGR8), 921600u);

  EXPECT_EQ(FrameBufferPool::compute_stride_bytes(640, pipeline::PixelFormat::kRGB8), 1920u);
  EXPECT_EQ(FrameBufferPool::compute_frame_bytes(640, 480, pipeline::PixelFormat::kRGB8), 921600u);

  EXPECT_EQ(FrameBufferPool::compute_stride_bytes(640, pipeline::PixelFormat::kGray8), 640u);
  EXPECT_EQ(FrameBufferPool::compute_frame_bytes(640, 480, pipeline::PixelFormat::kGray8), 307200u);

  EXPECT_EQ(FrameBufferPool::compute_stride_bytes(641, pipeline::PixelFormat::kNV12), 641u);
  EXPECT_EQ(FrameBufferPool::compute_frame_bytes(641, 481, pipeline::PixelFormat::kNV12),
            (641u * 481u) + (2u * 321u * 241u));

  EXPECT_EQ(FrameBufferPool::compute_stride_bytes(640, pipeline::PixelFormat::kYUV420), 640u);
  EXPECT_EQ(FrameBufferPool::compute_frame_bytes(640, 480, pipeline::PixelFormat::kYUV420),
            (640u * 480u * 3u) / 2u);
}

TEST(FrameBufferPoolTest, SlotsAreCacheLineAlignedAndNonOverlapping) {
  constexpr std::size_t kPoolSize = 8;
  FrameBufferPool pool(kPoolSize, 17, 13, pipeline::PixelFormat::kBGR8);

  EXPECT_EQ(pool.capacity(), kPoolSize);
  EXPECT_EQ(pool.in_use_count(), 0u);
  EXPECT_EQ(pool.slot_capacity_bytes() % FrameBufferPool::kCacheLineBytes, 0u);
  EXPECT_GE(pool.slot_capacity_bytes(), 17u * 13u * 3u);
  EXPECT_EQ(pool.stride_bytes(), 17u * 3u);

  std::vector<pipeline::FrameBufferHandle> handles;
  std::vector<std::uintptr_t> addresses;
  std::set<std::uint32_t> seen_slots;

  for (std::size_t i = 0; i < kPoolSize; ++i) {
    auto handle = pool.acquire();
    ASSERT_TRUE(handle.has_value());
    EXPECT_NE(handle->data, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(handle->data) % FrameBufferPool::kCacheLineBytes,
              0u);
    EXPECT_EQ(handle->capacity_bytes, pool.slot_capacity_bytes());
    EXPECT_EQ(handle->stride_bytes, pool.stride_bytes());
    EXPECT_EQ(handle->generation, 1u);
    seen_slots.insert(handle->pool_slot);
    addresses.push_back(reinterpret_cast<std::uintptr_t>(handle->data));
    handles.push_back(*handle);
  }

  EXPECT_EQ(seen_slots.size(), kPoolSize);
  EXPECT_EQ(pool.in_use_count(), kPoolSize);
  // Exhausted pool returns nullopt without blocking.
  EXPECT_FALSE(pool.acquire().has_value());

  std::sort(addresses.begin(), addresses.end());
  for (std::size_t i = 1; i < addresses.size(); ++i) {
    EXPECT_GE(addresses[i] - addresses[i - 1], pool.slot_capacity_bytes());
  }

  for (auto& handle : handles) {
    EXPECT_TRUE(pool.release(handle));
    EXPECT_EQ(handle.pool_slot, pipeline::kInvalidPoolSlot);
    EXPECT_EQ(handle.data, nullptr);
  }
  EXPECT_EQ(pool.in_use_count(), 0u);
}

TEST(FrameBufferPoolTest, ZeroCopyMovePreservesPointerAndGenerationAdvances) {
  FrameBufferPool pool(2, 32, 32, pipeline::PixelFormat::kGray8);

  auto h1 = pool.acquire();
  ASSERT_TRUE(h1.has_value());
  const std::uint8_t* original_ptr = h1->data;
  const std::uint32_t first_slot = h1->pool_slot;
  const std::uint32_t first_gen = h1->generation;
  h1->data[0] = 0xAB;

  pipeline::Frame frame{};
  frame.buffer = std::move(*h1);
  EXPECT_EQ(frame.buffer.data, original_ptr);
  EXPECT_EQ(frame.buffer.data[0], 0xAB);

  EXPECT_TRUE(pool.release(frame.buffer));
  EXPECT_EQ(pool.in_use_count(), 0u);

  auto h2 = pool.acquire();
  ASSERT_TRUE(h2.has_value());
  EXPECT_EQ(h2->pool_slot, first_slot);
  EXPECT_EQ(h2->data, original_ptr);
  EXPECT_EQ(h2->generation, first_gen + 1u);
  EXPECT_TRUE(pool.release(*h2));
}

TEST(FrameBufferPoolTest, RejectsInvalidDoubleAndStaleReleases) {
  FrameBufferPool pool(2, 16, 16, pipeline::PixelFormat::kBGR8);

  auto acquired = pool.acquire();
  ASSERT_TRUE(acquired.has_value());
  pipeline::FrameBufferHandle stale_copy = *acquired;

  // Corrupted data pointer must fail without releasing the slot.
  pipeline::FrameBufferHandle bad_ptr = *acquired;
  bad_ptr.data = nullptr;
  EXPECT_FALSE(pool.release(bad_ptr));
  EXPECT_EQ(pool.in_use_count(), 1u);

  // Out-of-range slot must fail.
  pipeline::FrameBufferHandle out_of_range = *acquired;
  out_of_range.pool_slot = 99u;
  EXPECT_FALSE(pool.release(out_of_range));
  EXPECT_EQ(pool.in_use_count(), 1u);

  // Valid release succeeds and invalidates handle.
  EXPECT_TRUE(pool.release(*acquired));
  EXPECT_EQ(pool.in_use_count(), 0u);

  // Double release on already-invalidated handle or stale copy must fail.
  EXPECT_FALSE(pool.release(*acquired));
  EXPECT_FALSE(pool.release(stale_copy));

  // Even after reacquiring the same slot, the old generation copy must be rejected.
  auto reacquired = pool.acquire();
  ASSERT_TRUE(reacquired.has_value());
  EXPECT_EQ(reacquired->pool_slot, stale_copy.pool_slot);
  EXPECT_GT(reacquired->generation, stale_copy.generation);
  EXPECT_FALSE(pool.release(stale_copy));
  EXPECT_EQ(pool.in_use_count(), 1u);

  EXPECT_TRUE(pool.release(*reacquired));
  EXPECT_EQ(pool.in_use_count(), 0u);
}

TEST(ResultPoolTest, PreservesVectorCapacityAcrossRecycle) {
  constexpr std::size_t kPoolSize = 4;
  constexpr std::size_t kReservePerVector = 16;
  ResultPool pool(kPoolSize, kReservePerVector);

  EXPECT_EQ(pool.capacity(), kPoolSize);
  EXPECT_EQ(pool.in_use_count(), 0u);

  auto res = pool.acquire();
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(pool.in_use_count(), 1u);
  EXPECT_GE(res->boxes.capacity(), kReservePerVector);
  EXPECT_GE(res->track_ids.capacity(), kReservePerVector);
  EXPECT_GE(res->ocr_results.capacity(), kReservePerVector);

  const void* boxes_buf = res->boxes.data();
  res->seq_no = 42;
  res->capture_ts_monotonic_ns = 123456;
  res->boxes.push_back(pipeline::DetectionBox{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.9f});
  res->track_ids.push_back(7);
  res->ocr_results.push_back(pipeline::OcrResult{"51A-12345", 0.95f});

  pool.release(std::move(*res));
  EXPECT_EQ(pool.in_use_count(), 0u);

  auto recycled = pool.acquire();
  ASSERT_TRUE(recycled.has_value());
  EXPECT_EQ(recycled->seq_no, 0u);
  EXPECT_EQ(recycled->capture_ts_monotonic_ns, 0);
  EXPECT_TRUE(recycled->boxes.empty());
  EXPECT_TRUE(recycled->track_ids.empty());
  EXPECT_TRUE(recycled->ocr_results.empty());
  EXPECT_GE(recycled->boxes.capacity(), kReservePerVector);
  EXPECT_EQ(recycled->boxes.data(), boxes_buf);

  pool.release(std::move(*recycled));
  EXPECT_EQ(pool.in_use_count(), 0u);
}

}  // namespace edgealpr::core::testing
