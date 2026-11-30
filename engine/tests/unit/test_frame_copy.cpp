#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

#include "edgealpr/capture/frame_copy.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/process_memory.hpp"

#if defined(EDGEALPR_ENABLE_ALLOC_TRAP) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define EDGEALPR_ACTIVE_ALLOC_TRAP 1
#endif

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
namespace {
std::atomic<bool> g_trap_allocs{false};
std::atomic<std::uint64_t> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t size) {
  if (g_trap_allocs.load(std::memory_order_relaxed)) {
    g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
  }
  void* ptr = std::malloc(size);
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}
#endif

namespace edgealpr::capture::testing {

TEST(FrameCopyTest, CopiesContiguousAndPaddedBGR8WithZeroHeapAllocs) {
  constexpr std::uint32_t kW = 5;
  constexpr std::uint32_t kH = 4;
  constexpr std::uint32_t kSrcStride = 20;  // padded beyond 5 * 3 = 15

  core::FrameBufferPool pool(2, kW, kH, pipeline::PixelFormat::kBGR8);
  auto handle = pool.acquire();
  ASSERT_TRUE(handle.has_value());

  std::vector<std::uint8_t> src(static_cast<std::size_t>(kSrcStride) * kH, 0xEEu);
  for (std::uint32_t y = 0; y < kH; ++y) {
    for (std::uint32_t x = 0; x < kW * 3u; ++x) {
      src[static_cast<std::size_t>(y) * kSrcStride + x] =
          static_cast<std::uint8_t>((y * 16u + x) & 0xFFu);
    }
  }

  const RawPlaneView plane{src.data(), kSrcStride, kH, kW * 3u};

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  const bool ok = copy_video_planes_to_pool(
      kW, kH, pipeline::PixelFormat::kBGR8, &plane, 1u, *handle);
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif

  ASSERT_TRUE(ok);
  EXPECT_EQ(handle->stride_bytes, kW * 3u);
  for (std::uint32_t y = 0; y < kH; ++y) {
    for (std::uint32_t x = 0; x < kW * 3u; ++x) {
      const std::uint8_t expected = static_cast<std::uint8_t>((y * 16u + x) & 0xFFu);
      EXPECT_EQ(handle->data[static_cast<std::size_t>(y) * (kW * 3u) + x], expected);
    }
  }
  EXPECT_TRUE(pool.release(*handle));
}

TEST(FrameCopyTest, CopiesNV12AndYUV420PlanesWithOddDimensionsAndPadding) {
  constexpr std::uint32_t kW = 5;
  constexpr std::uint32_t kH = 3;
  // chroma_w = 3, chroma_h = 2

  // NV12 (2 planes)
  {
    core::FrameBufferPool pool(2, kW, kH, pipeline::PixelFormat::kNV12);
    auto handle = pool.acquire();
    ASSERT_TRUE(handle.has_value());

    std::vector<std::uint8_t> y_plane(8u * kH, 0xCCu);
    std::vector<std::uint8_t> uv_plane(10u * 2u, 0xDDu);
    for (std::uint32_t r = 0; r < kH; ++r) {
      for (std::uint32_t c = 0; c < kW; ++c) {
        y_plane[r * 8u + c] = static_cast<std::uint8_t>(10u + r * 5u + c);
      }
    }
    for (std::uint32_t r = 0; r < 2u; ++r) {
      for (std::uint32_t c = 0; c < 6u; ++c) {
        uv_plane[r * 10u + c] = static_cast<std::uint8_t>(100u + r * 6u + c);
      }
    }

    const RawPlaneView planes[2] = {
        {y_plane.data(), 8u, kH, kW},
        {uv_plane.data(), 10u, 2u, 6u},
    };
    ASSERT_TRUE(copy_video_planes_to_pool(
        kW, kH, pipeline::PixelFormat::kNV12, planes, 2u, *handle));

    for (std::uint32_t r = 0; r < kH; ++r) {
      for (std::uint32_t c = 0; c < kW; ++c) {
        EXPECT_EQ(handle->data[r * kW + c], static_cast<std::uint8_t>(10u + r * 5u + c));
      }
    }
    const std::size_t uv_offset = static_cast<std::size_t>(kW) * kH;
    for (std::uint32_t r = 0; r < 2u; ++r) {
      for (std::uint32_t c = 0; c < 6u; ++c) {
        EXPECT_EQ(handle->data[uv_offset + r * 6u + c],
                  static_cast<std::uint8_t>(100u + r * 6u + c));
      }
    }
    EXPECT_TRUE(pool.release(*handle));
  }

  // YUV420 (3 planes)
  {
    core::FrameBufferPool pool(2, kW, kH, pipeline::PixelFormat::kYUV420);
    auto handle = pool.acquire();
    ASSERT_TRUE(handle.has_value());

    std::vector<std::uint8_t> y_plane(kW * kH, 1u);
    std::vector<std::uint8_t> u_plane(3u * 2u, 2u);
    std::vector<std::uint8_t> v_plane(3u * 2u, 3u);
    const RawPlaneView planes[3] = {
        {y_plane.data(), kW, kH, kW},
        {u_plane.data(), 3u, 2u, 3u},
        {v_plane.data(), 3u, 2u, 3u},
    };
    ASSERT_TRUE(copy_video_planes_to_pool(
        kW, kH, pipeline::PixelFormat::kYUV420, planes, 3u, *handle));
    EXPECT_EQ(handle->data[0], 1u);
    EXPECT_EQ(handle->data[kW * kH], 2u);
    EXPECT_EQ(handle->data[kW * kH + 6u], 3u);
    EXPECT_TRUE(pool.release(*handle));
  }
}

TEST(FrameCopyTest, RejectsInvalidPlaneCountsStridesAndInsufficientCapacity) {
  core::FrameBufferPool pool(2, 4, 4, pipeline::PixelFormat::kBGR8);
  auto handle = pool.acquire();
  ASSERT_TRUE(handle.has_value());

  std::vector<std::uint8_t> buf(64, 0u);
  const RawPlaneView bad_plane{buf.data(), 8u, 4u, 12u};  // stride < row_bytes
  EXPECT_FALSE(copy_video_planes_to_pool(
      4, 4, pipeline::PixelFormat::kBGR8, &bad_plane, 1u, *handle));

  const RawPlaneView good_plane{buf.data(), 12u, 4u, 12u};
  EXPECT_FALSE(copy_video_planes_to_pool(
      4, 4, pipeline::PixelFormat::kBGR8, &good_plane, 2u, *handle));

  handle->capacity_bytes = 8u;
  EXPECT_FALSE(copy_video_planes_to_pool(
      4, 4, pipeline::PixelFormat::kBGR8, &good_plane, 1u, *handle));

  handle->capacity_bytes = pool.slot_capacity_bytes();
  EXPECT_TRUE(pool.release(*handle));
}

TEST(ProcessMemoryTest, ReadsPositiveResidentSetSizeOnLinux) {
  const std::uint64_t rss = core::read_process_rss_bytes();
  EXPECT_GT(rss, 0u);
}

}  // namespace edgealpr::capture::testing
