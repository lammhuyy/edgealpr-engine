#include "edgealpr/core/frame_buffer_pool.hpp"

#include <limits>
#include <memory>
#include <stdexcept>

namespace edgealpr::core {

namespace {

std::size_t align_up(std::size_t value, std::size_t alignment) {
  if (value == 0) {
    return alignment;
  }
  const std::size_t rem = value % alignment;
  if (rem == 0) {
    return value;
  }
  const std::size_t add = alignment - rem;
  if (value > std::numeric_limits<std::size_t>::max() - add) {
    throw std::overflow_error("FrameBufferPool alignment overflow");
  }
  return value + add;
}

}  // namespace

std::uint32_t FrameBufferPool::compute_stride_bytes(
    std::uint32_t width, pipeline::PixelFormat pixel_format) {
  if (width == 0) {
    throw std::invalid_argument("Frame width must be >= 1");
  }
  const std::uint64_t w = width;
  std::uint64_t stride = 0;
  switch (pixel_format) {
    case pipeline::PixelFormat::kRGB8:
    case pipeline::PixelFormat::kBGR8:
      stride = w * 3u;
      break;
    case pipeline::PixelFormat::kNV12:
    case pipeline::PixelFormat::kYUV420:
    case pipeline::PixelFormat::kGray8:
      stride = w;
      break;
  }
  if (stride > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("Frame stride_bytes exceeds uint32_t limit");
  }
  return static_cast<std::uint32_t>(stride);
}

std::size_t FrameBufferPool::compute_frame_bytes(
    std::uint32_t width,
    std::uint32_t height,
    pipeline::PixelFormat pixel_format) {
  if (width == 0 || height == 0) {
    throw std::invalid_argument("Frame width and height must be >= 1");
  }
  const std::uint64_t w = width;
  const std::uint64_t h = height;
  std::uint64_t bytes = 0;
  switch (pixel_format) {
    case pipeline::PixelFormat::kRGB8:
    case pipeline::PixelFormat::kBGR8:
      bytes = w * h * 3u;
      break;
    case pipeline::PixelFormat::kGray8:
      bytes = w * h;
      break;
    case pipeline::PixelFormat::kNV12:
    case pipeline::PixelFormat::kYUV420: {
      const std::uint64_t chroma_w = (w + 1u) / 2u;
      const std::uint64_t chroma_h = (h + 1u) / 2u;
      bytes = (w * h) + (2u * chroma_w * chroma_h);
      break;
    }
  }
  if (bytes > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("Frame payload size exceeds uint32_t limit");
  }
  return static_cast<std::size_t>(bytes);
}

FrameBufferPool::FrameBufferPool(std::size_t pool_size,
                                 std::uint32_t width,
                                 std::uint32_t height,
                                 pipeline::PixelFormat pixel_format)
    : capacity_(pool_size) {
  if (pool_size < 2) {
    throw std::invalid_argument("FrameBufferPool pool_size must be >= 2");
  }
  if (pool_size >= pipeline::kInvalidPoolSlot) {
    throw std::invalid_argument("FrameBufferPool pool_size exceeds slot limit");
  }

  stride_bytes_ = compute_stride_bytes(width, pixel_format);
  const std::size_t frame_bytes = compute_frame_bytes(width, height, pixel_format);
  const std::size_t aligned_slot_bytes = align_up(frame_bytes, kCacheLineBytes);
  if (aligned_slot_bytes > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("Aligned slot size exceeds uint32_t limit");
  }
  slot_bytes_aligned_ = static_cast<std::uint32_t>(aligned_slot_bytes);

  if (capacity_ >
      (std::numeric_limits<std::size_t>::max() - kCacheLineBytes) / aligned_slot_bytes) {
    throw std::overflow_error("FrameBufferPool total byte allocation overflow");
  }
  const std::size_t total_payload_bytes = capacity_ * aligned_slot_bytes;
  storage_.resize(total_payload_bytes + kCacheLineBytes, 0);

  void* aligned_ptr = storage_.data();
  std::size_t available_space = storage_.size();
  if (std::align(kCacheLineBytes, total_payload_bytes, aligned_ptr, available_space) == nullptr) {
    throw std::runtime_error("Failed to align FrameBufferPool storage to cache line");
  }
  base_ptr_ = static_cast<std::uint8_t*>(aligned_ptr);

  slots_.resize(capacity_);
  free_slots_.reserve(capacity_);
  // Push in reverse so slot 0 is acquired first.
  for (std::size_t i = capacity_; i > 0; --i) {
    free_slots_.push_back(static_cast<std::uint32_t>(i - 1));
  }
}

std::uint8_t* FrameBufferPool::slot_ptr(std::uint32_t slot) const noexcept {
  return base_ptr_ + (static_cast<std::size_t>(slot) * slot_bytes_aligned_);
}

std::optional<pipeline::FrameBufferHandle> FrameBufferPool::acquire() noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  if (free_slots_.empty()) {
    return std::nullopt;
  }

  const std::uint32_t slot = free_slots_.back();
  free_slots_.pop_back();

  SlotState& state = slots_[slot];
  ++state.generation;
  if (state.generation == 0) {
    ++state.generation;
  }
  state.in_use = true;
  ++in_use_count_;

  pipeline::FrameBufferHandle handle{};
  handle.pool_slot = slot;
  handle.generation = state.generation;
  handle.data = slot_ptr(slot);
  handle.capacity_bytes = slot_bytes_aligned_;
  handle.stride_bytes = stride_bytes_;
  return handle;
}

bool FrameBufferPool::release(pipeline::FrameBufferHandle& handle) noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  const std::uint32_t slot = handle.pool_slot;
  if (slot >= capacity_) {
    return false;
  }
  SlotState& state = slots_[slot];
  if (!state.in_use || state.generation != handle.generation || handle.data != slot_ptr(slot)) {
    return false;
  }

  state.in_use = false;
  free_slots_.push_back(slot);
  --in_use_count_;

  handle.pool_slot = pipeline::kInvalidPoolSlot;
  handle.generation = 0;
  handle.data = nullptr;
  handle.capacity_bytes = 0;
  handle.stride_bytes = 0;
  return true;
}

std::size_t FrameBufferPool::capacity() const noexcept {
  return capacity_;
}

std::size_t FrameBufferPool::in_use_count() const noexcept {
  std::scoped_lock<std::mutex> lock(mu_);
  return in_use_count_;
}

std::uint32_t FrameBufferPool::slot_capacity_bytes() const noexcept {
  return slot_bytes_aligned_;
}

std::uint32_t FrameBufferPool::stride_bytes() const noexcept {
  return stride_bytes_;
}

}  // namespace edgealpr::core
