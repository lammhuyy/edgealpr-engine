#pragma once

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <memory>
#include <mutex>

#include "messages.hpp"

namespace edgealpr::capture::detail {

inline void ensure_gstreamer_initialized() noexcept {
  static std::once_flag init_flag;
  std::call_once(init_flag, []() {
    gst_init(nullptr, nullptr);
  });
}

struct GstElementDeleter {
  void operator()(GstElement* elem) const noexcept {
    if (elem != nullptr) {
      gst_object_unref(elem);
    }
  }
};

struct GstElementFactoryDeleter {
  void operator()(GstElementFactory* factory) const noexcept {
    if (factory != nullptr) {
      gst_object_unref(factory);
    }
  }
};

struct GstBusDeleter {
  void operator()(GstBus* bus) const noexcept {
    if (bus != nullptr) {
      gst_object_unref(bus);
    }
  }
};

struct GstPadDeleter {
  void operator()(GstPad* pad) const noexcept {
    if (pad != nullptr) {
      gst_object_unref(pad);
    }
  }
};

struct GstCapsDeleter {
  void operator()(GstCaps* caps) const noexcept {
    if (caps != nullptr) {
      gst_caps_unref(caps);
    }
  }
};

struct GstSampleDeleter {
  void operator()(GstSample* sample) const noexcept {
    if (sample != nullptr) {
      gst_sample_unref(sample);
    }
  }
};

struct GstMessageDeleter {
  void operator()(GstMessage* msg) const noexcept {
    if (msg != nullptr) {
      gst_message_unref(msg);
    }
  }
};

struct GErrorDeleter {
  void operator()(GError* err) const noexcept {
    if (err != nullptr) {
      g_error_free(err);
    }
  }
};

struct GCharDeleter {
  void operator()(gchar* str) const noexcept {
    if (str != nullptr) {
      g_free(str);
    }
  }
};

using GstElementPtr = std::unique_ptr<GstElement, GstElementDeleter>;
using GstElementFactoryPtr = std::unique_ptr<GstElementFactory, GstElementFactoryDeleter>;
using GstBusPtr = std::unique_ptr<GstBus, GstBusDeleter>;
using GstPadPtr = std::unique_ptr<GstPad, GstPadDeleter>;
using GstCapsPtr = std::unique_ptr<GstCaps, GstCapsDeleter>;
using GstSamplePtr = std::unique_ptr<GstSample, GstSampleDeleter>;
using GstMessagePtr = std::unique_ptr<GstMessage, GstMessageDeleter>;
using GErrorPtr = std::unique_ptr<GError, GErrorDeleter>;
using GCharPtr = std::unique_ptr<gchar, GCharDeleter>;

class ScopedGstVideoFrame {
 public:
  ScopedGstVideoFrame() = default;
  ~ScopedGstVideoFrame() {
    if (mapped_) {
      gst_video_frame_unmap(&frame_);
      mapped_ = false;
    }
  }

  ScopedGstVideoFrame(const ScopedGstVideoFrame&) = delete;
  ScopedGstVideoFrame& operator=(const ScopedGstVideoFrame&) = delete;
  ScopedGstVideoFrame(ScopedGstVideoFrame&&) = delete;
  ScopedGstVideoFrame& operator=(ScopedGstVideoFrame&&) = delete;

  bool map(GstSample* sample) noexcept {
    if (sample == nullptr) {
      return false;
    }
    GstCaps* caps = gst_sample_get_caps(sample);
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    if (caps == nullptr || buffer == nullptr) {
      return false;
    }
    GstVideoInfo info{};
    if (!gst_video_info_from_caps(&info, caps)) {
      return false;
    }
    if (!gst_video_frame_map(&frame_, &info, buffer, GST_MAP_READ)) {
      return false;
    }
    mapped_ = true;
    return true;
  }

  [[nodiscard]] const GstVideoFrame& frame() const noexcept { return frame_; }

 private:
  GstVideoFrame frame_{};
  bool mapped_ = false;
};

[[nodiscard]] inline const char* pixel_format_to_gst_format(pipeline::PixelFormat fmt) noexcept {
  switch (fmt) {
    case pipeline::PixelFormat::kRGB8:
      return "RGB";
    case pipeline::PixelFormat::kBGR8:
      return "BGR";
    case pipeline::PixelFormat::kNV12:
      return "NV12";
    case pipeline::PixelFormat::kYUV420:
      return "I420";
    case pipeline::PixelFormat::kGray8:
      return "GRAY8";
  }
  return "BGR";
}

}  // namespace edgealpr::capture::detail
