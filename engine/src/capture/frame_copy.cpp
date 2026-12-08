#include "edgealpr/capture/frame_copy.hpp"

#include <array>
#include <cstring>

#include "edgealpr/core/frame_buffer_pool.hpp"

namespace edgealpr::capture {

namespace {

struct ExpectedPlaneLayout {
  std::uint32_t row_bytes = 0;
  std::uint32_t height = 0;
};

std::size_t expected_planes(std::uint32_t width,
                            std::uint32_t height,
                            pipeline::PixelFormat fmt,
                            std::array<ExpectedPlaneLayout, 3>& out) noexcept {
  switch (fmt) {
    case pipeline::PixelFormat::kRGB8:
    case pipeline::PixelFormat::kBGR8:
      if (width > (UINT32_MAX / 3u)) {
        return 0u;
      }
      out[0] = ExpectedPlaneLayout{width * 3u, height};
      return 1u;
    case pipeline::PixelFormat::kGray8:
      out[0] = ExpectedPlaneLayout{width, height};
      return 1u;
    case pipeline::PixelFormat::kNV12: {
      const std::uint32_t chroma_w = (width + 1u) / 2u;
      const std::uint32_t chroma_h = (height + 1u) / 2u;
      out[0] = ExpectedPlaneLayout{width, height};
      out[1] = ExpectedPlaneLayout{chroma_w * 2u, chroma_h};
      return 2u;
    }
    case pipeline::PixelFormat::kYUV420: {
      const std::uint32_t chroma_w = (width + 1u) / 2u;
      const std::uint32_t chroma_h = (height + 1u) / 2u;
      out[0] = ExpectedPlaneLayout{width, height};
      out[1] = ExpectedPlaneLayout{chroma_w, chroma_h};
      out[2] = ExpectedPlaneLayout{chroma_w, chroma_h};
      return 3u;
    }
  }
  return 0u;
}

}  // namespace

bool copy_video_planes_to_pool(std::uint32_t width,
                               std::uint32_t height,
                               pipeline::PixelFormat fmt,
                               const RawPlaneView* planes,
                               std::size_t plane_count,
                               pipeline::FrameBufferHandle& dst) noexcept {
  if (width == 0 || height == 0 || planes == nullptr || dst.data == nullptr) {
    return false;
  }

  std::array<ExpectedPlaneLayout, 3> layout{};
  const std::size_t expected_count = expected_planes(width, height, fmt, layout);
  if (expected_count == 0u || plane_count != expected_count) {
    return false;
  }

  std::size_t total_required = 0;
  for (std::size_t i = 0; i < expected_count; ++i) {
    const RawPlaneView& p = planes[i];
    const ExpectedPlaneLayout& exp = layout[i];
    if (p.data == nullptr || p.height != exp.height || p.row_bytes < exp.row_bytes ||
        p.stride_bytes < exp.row_bytes) {
      return false;
    }
    total_required += static_cast<std::size_t>(exp.row_bytes) * exp.height;
  }

  if (dst.capacity_bytes < total_required) {
    return false;
  }

  std::uint8_t* write_ptr = dst.data;
  for (std::size_t i = 0; i < expected_count; ++i) {
    const RawPlaneView& p = planes[i];
    const ExpectedPlaneLayout& exp = layout[i];
    if (p.stride_bytes == exp.row_bytes) {
      const std::size_t bytes = static_cast<std::size_t>(exp.row_bytes) * exp.height;
      std::memcpy(write_ptr, p.data, bytes);
      write_ptr += bytes;
    } else {
      for (std::uint32_t row = 0; row < exp.height; ++row) {
        std::memcpy(write_ptr, p.data + (static_cast<std::size_t>(row) * p.stride_bytes),
                    exp.row_bytes);
        write_ptr += exp.row_bytes;
      }
    }
  }

  try {
    dst.stride_bytes = core::FrameBufferPool::compute_stride_bytes(width, fmt);
  } catch (...) {
    return false;
  }
  return true;
}

}  // namespace edgealpr::capture
