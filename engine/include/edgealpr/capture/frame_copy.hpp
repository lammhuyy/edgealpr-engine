#pragma once

#include <cstddef>
#include <cstdint>

#include "messages.hpp"

namespace edgealpr::capture {

struct RawPlaneView {
  const std::uint8_t* data = nullptr;
  std::uint32_t stride_bytes = 0;
  std::uint32_t height = 0;
  std::uint32_t row_bytes = 0;
};

/// Performs ONE stride-aware copy of 1/2/3-plane video frames into a preallocated
/// FrameBufferHandle slot without heap allocations or exceptions.
[[nodiscard]] bool copy_video_planes_to_pool(std::uint32_t width,
                                             std::uint32_t height,
                                             pipeline::PixelFormat fmt,
                                             const RawPlaneView* planes,
                                             std::size_t plane_count,
                                             pipeline::FrameBufferHandle& dst) noexcept;

}  // namespace edgealpr::capture
