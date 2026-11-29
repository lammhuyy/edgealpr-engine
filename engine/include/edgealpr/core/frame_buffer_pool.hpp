#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "messages.hpp"

namespace edgealpr::core {

/// Fixed-capacity frame buffer pool allocated once at startup.
/// All slots are 64-byte cache-line aligned inside a single contiguous buffer.
/// Ownership transfers via pipeline::FrameBufferHandle with generation checking.
class FrameBufferPool {
 public:
  static constexpr std::size_t kCacheLineBytes = 64;

  FrameBufferPool(std::size_t pool_size,
                  std::uint32_t width,
                  std::uint32_t height,
                  pipeline::PixelFormat pixel_format);
  ~FrameBufferPool() = default;

  FrameBufferPool(const FrameBufferPool&) = delete;
  FrameBufferPool& operator=(const FrameBufferPool&) = delete;
  FrameBufferPool(FrameBufferPool&&) = delete;
  FrameBufferPool& operator=(FrameBufferPool&&) = delete;

  /// Non-blocking O(1) slot acquisition. Returns std::nullopt when exhausted.
  std::optional<pipeline::FrameBufferHandle> acquire() noexcept;

  /// Returns an owned handle back to the pool and invalidates it.
  /// Returns false on invalid, out-of-range, stale-generation, or double release.
  bool release(pipeline::FrameBufferHandle& handle) noexcept;

  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] std::size_t in_use_count() const noexcept;
  [[nodiscard]] std::uint32_t slot_capacity_bytes() const noexcept;
  [[nodiscard]] std::uint32_t stride_bytes() const noexcept;

  /// Computes unaligned payload byte size for the given geometry and pixel format.
  static std::size_t compute_frame_bytes(std::uint32_t width,
                                         std::uint32_t height,
                                         pipeline::PixelFormat pixel_format);

  /// Computes primary plane row stride in bytes.
  static std::uint32_t compute_stride_bytes(std::uint32_t width,
                                            pipeline::PixelFormat pixel_format);

 private:
  struct SlotState {
    std::uint32_t generation = 0;
    bool in_use = false;
  };

  [[nodiscard]] std::uint8_t* slot_ptr(std::uint32_t slot) const noexcept;

  std::size_t capacity_ = 0;
  std::uint32_t stride_bytes_ = 0;
  std::uint32_t slot_bytes_aligned_ = 0;
  std::vector<std::uint8_t> storage_{};
  std::uint8_t* base_ptr_ = nullptr;
  std::vector<SlotState> slots_{};
  std::vector<std::uint32_t> free_slots_{};
  std::size_t in_use_count_ = 0;
  mutable std::mutex mu_{};
};

}  // namespace edgealpr::core
