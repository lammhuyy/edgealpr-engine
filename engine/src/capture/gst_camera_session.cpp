#include "edgealpr/capture/gst_camera_session.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <utility>

#include "edgealpr/capture/frame_copy.hpp"
#include "gst_raii.hpp"

namespace edgealpr::capture {

namespace {

std::int64_t steady_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void fps_to_fraction(double fps, int& num_out, int& den_out) noexcept {
  if (!std::isfinite(fps) || fps <= 0.0) {
    num_out = 30;
    den_out = 1;
    return;
  }
  const double rounded = std::round(fps);
  if (std::abs(fps - rounded) < 1e-3 && rounded >= 1.0 && rounded <= 1000.0) {
    num_out = static_cast<int>(rounded);
    den_out = 1;
    return;
  }
  num_out = std::max(1, static_cast<int>(std::llround(fps * 1000.0)));
  den_out = 1000;
}

}  // namespace

struct GStreamerCameraSession::Impl {
  explicit Impl(io::CaptureConfig config) : cfg(std::move(config)) {}

  io::CaptureConfig cfg;
  detail::GstElementPtr pipeline;
  GstElement* appsink = nullptr;
  detail::GstBusPtr bus;
  std::atomic<bool> stop_notified{false};
  std::chrono::steady_clock::time_point last_frame_tp{};
  std::chrono::milliseconds stall_timeout{3000};
};

GStreamerCameraSession::GStreamerCameraSession(io::CaptureConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

GStreamerCameraSession::~GStreamerCameraSession() {
  close();
}

bool GStreamerCameraSession::open(const std::atomic<bool>& stop_requested) noexcept {
  if (stop_requested.load(std::memory_order_acquire) ||
      impl_->stop_notified.load(std::memory_order_acquire)) {
    return false;
  }

  close();

  try {
    detail::ensure_gstreamer_initialized();

    detail::GstElementPtr pipeline(gst_pipeline_new("edgealpr-camera-source"));
    detail::GstElementPtr camerasrc(gst_element_factory_make("libcamerasrc", "camera-src"));
    detail::GstElementPtr videoconvert(gst_element_factory_make("videoconvert", "converter"));
    detail::GstElementPtr videoscale(gst_element_factory_make("videoscale", "scaler"));
    detail::GstElementPtr capsfilter(gst_element_factory_make("capsfilter", "caps"));
    detail::GstElementPtr appsink(gst_element_factory_make("appsink", "sink"));

    if (!pipeline || !camerasrc || !videoconvert || !videoscale || !capsfilter || !appsink) {
      return false;
    }

    if (impl_->cfg.camera_name.has_value() && !impl_->cfg.camera_name->empty()) {
      g_object_set(G_OBJECT(camerasrc.get()), "camera-name", impl_->cfg.camera_name->c_str(),
                   static_cast<void*>(nullptr));
    }

    int fps_num = 30;
    int fps_den = 1;
    fps_to_fraction(impl_->cfg.fps, fps_num, fps_den);
    std::ostringstream caps_ss;
    caps_ss << "video/x-raw,format=" << detail::pixel_format_to_gst_format(impl_->cfg.pixel_format)
            << ",width=" << impl_->cfg.width << ",height=" << impl_->cfg.height
            << ",framerate=" << fps_num << "/" << fps_den;
    detail::GstCapsPtr caps(gst_caps_from_string(caps_ss.str().c_str()));
    if (!caps) {
      return false;
    }
    g_object_set(G_OBJECT(capsfilter.get()), "caps", caps.get(), static_cast<void*>(nullptr));

    g_object_set(G_OBJECT(appsink.get()), "emit-signals", FALSE, "max-buffers", 2, "drop", TRUE,
                 "sync", FALSE, static_cast<void*>(nullptr));

    GstElement* camerasrc_raw = camerasrc.get();
    GstElement* videoconvert_raw = videoconvert.get();
    GstElement* videoscale_raw = videoscale.get();
    GstElement* capsfilter_raw = capsfilter.get();
    GstElement* appsink_raw = appsink.get();

    gst_bin_add_many(GST_BIN(pipeline.get()), camerasrc.release(), videoconvert.release(),
                     videoscale.release(), capsfilter.release(), appsink.release(),
                     static_cast<void*>(nullptr));

    if (!gst_element_link_many(camerasrc_raw, videoconvert_raw, videoscale_raw, capsfilter_raw,
                               appsink_raw, static_cast<void*>(nullptr))) {
      gst_element_set_state(pipeline.get(), GST_STATE_NULL);
      return false;
    }

    detail::GstBusPtr bus(gst_element_get_bus(pipeline.get()));
    const GstStateChangeReturn rc = gst_element_set_state(pipeline.get(), GST_STATE_PLAYING);
    if (rc == GST_STATE_CHANGE_FAILURE) {
      gst_element_set_state(pipeline.get(), GST_STATE_NULL);
      return false;
    }

    if (stop_requested.load(std::memory_order_acquire) ||
        impl_->stop_notified.load(std::memory_order_acquire)) {
      gst_element_set_state(pipeline.get(), GST_STATE_NULL);
      return false;
    }

    if (rc == GST_STATE_CHANGE_ASYNC) {
      constexpr auto kStartupTimeout = std::chrono::milliseconds(3000);
      constexpr GstClockTime kStepTimeoutNs = 50 * GST_MSECOND;
      const auto deadline = std::chrono::steady_clock::now() + kStartupTimeout;
      GstStateChangeReturn wait_rc = GST_STATE_CHANGE_ASYNC;
      while (wait_rc == GST_STATE_CHANGE_ASYNC) {
        if (stop_requested.load(std::memory_order_acquire) ||
            impl_->stop_notified.load(std::memory_order_acquire)) {
          gst_element_set_state(pipeline.get(), GST_STATE_NULL);
          return false;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
          gst_element_set_state(pipeline.get(), GST_STATE_NULL);
          return false;
        }
        wait_rc = gst_element_get_state(pipeline.get(), nullptr, nullptr, kStepTimeoutNs);
      }
      if (wait_rc == GST_STATE_CHANGE_FAILURE) {
        gst_element_set_state(pipeline.get(), GST_STATE_NULL);
        return false;
      }
    }

    const double frame_ms =
        impl_->cfg.fps > 0.0 ? (1000.0 / impl_->cfg.fps) : 33.3;
    const auto stall_ms = std::max<std::int64_t>(
        2000, static_cast<std::int64_t>(std::llround(frame_ms * 10.0)));
    impl_->stall_timeout = std::chrono::milliseconds(stall_ms);
    impl_->last_frame_tp = std::chrono::steady_clock::now();
    impl_->pipeline = std::move(pipeline);
    impl_->appsink = appsink_raw;
    impl_->bus = std::move(bus);
    return true;
  } catch (...) {
    close();
    return false;
  }
}

SessionPullStatus GStreamerCameraSession::pull_frame(core::FrameBufferPool& pool,
                                                     const std::atomic<bool>& stop_requested,
                                                     std::uint64_t seq_no,
                                                     pipeline::Frame& out_frame) noexcept {
  if (!impl_->pipeline || impl_->appsink == nullptr) {
    return SessionPullStatus::kError;
  }

  constexpr GstClockTime kPollTimeoutNs = 50 * GST_MSECOND;
  while (!stop_requested.load(std::memory_order_acquire) &&
         !impl_->stop_notified.load(std::memory_order_acquire)) {
    detail::GstSamplePtr sample(
        gst_app_sink_try_pull_sample(GST_APP_SINK(impl_->appsink), kPollTimeoutNs));
    if (sample) {
      impl_->last_frame_tp = std::chrono::steady_clock::now();
      const std::int64_t capture_ts_ns = steady_now_ns();

      auto handle_opt = pool.acquire();
      if (!handle_opt.has_value()) {
        sample.reset();
        return SessionPullStatus::kPoolExhausted;
      }

      detail::ScopedGstVideoFrame vframe;
      if (!vframe.map(sample.get())) {
        pool.release(*handle_opt);
        return SessionPullStatus::kError;
      }

      const GstVideoFrame& gf = vframe.frame();
      const guint n_planes = GST_VIDEO_FRAME_N_PLANES(&gf);
      const auto width = static_cast<std::uint32_t>(GST_VIDEO_FRAME_WIDTH(&gf));
      const auto height = static_cast<std::uint32_t>(GST_VIDEO_FRAME_HEIGHT(&gf));
      if (width != impl_->cfg.width || height != impl_->cfg.height || n_planes == 0 ||
          n_planes > 3) {
        pool.release(*handle_opt);
        return SessionPullStatus::kError;
      }

      std::array<RawPlaneView, 3> planes{};
      for (guint p = 0; p < n_planes; ++p) {
        const gint stride = GST_VIDEO_FRAME_PLANE_STRIDE(&gf, p);
        const gint comp_h = GST_VIDEO_FRAME_COMP_HEIGHT(&gf, p);
        const gint pstride = GST_VIDEO_FRAME_COMP_PSTRIDE(&gf, p);
        const gint comp_w = GST_VIDEO_FRAME_COMP_WIDTH(&gf, p);
        if (stride < 0 || comp_h <= 0 || pstride <= 0 || comp_w <= 0) {
          pool.release(*handle_opt);
          return SessionPullStatus::kError;
        }
        planes[p].data = static_cast<const std::uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&gf, p));
        planes[p].stride_bytes = static_cast<std::uint32_t>(stride);
        planes[p].height = static_cast<std::uint32_t>(comp_h);
        const std::uint32_t packed_row =
            (impl_->cfg.pixel_format == pipeline::PixelFormat::kNV12 && p == 1)
                ? static_cast<std::uint32_t>(comp_w) * 2u
                : static_cast<std::uint32_t>(comp_w) * static_cast<std::uint32_t>(pstride);
        planes[p].row_bytes = packed_row;
      }

      if (!copy_video_planes_to_pool(impl_->cfg.width, impl_->cfg.height, impl_->cfg.pixel_format,
                                     planes.data(), static_cast<std::size_t>(n_planes),
                                     *handle_opt)) {
        pool.release(*handle_opt);
        return SessionPullStatus::kError;
      }

      out_frame.buffer = *handle_opt;
      out_frame.seq_no = seq_no;
      out_frame.capture_ts_monotonic_ns = capture_ts_ns;
      out_frame.width = impl_->cfg.width;
      out_frame.height = impl_->cfg.height;
      out_frame.pixel_format = impl_->cfg.pixel_format;
      return SessionPullStatus::kFrame;
    }

    if (impl_->bus) {
      while (true) {
        detail::GstMessagePtr msg(gst_bus_pop(impl_->bus.get()));
        if (!msg) {
          break;
        }
        const GstMessageType type = GST_MESSAGE_TYPE(msg.get());
        if (type == GST_MESSAGE_ERROR || type == GST_MESSAGE_EOS) {
          return SessionPullStatus::kError;
        }
      }
    }

    if (gst_app_sink_is_eos(GST_APP_SINK(impl_->appsink)) == TRUE) {
      return SessionPullStatus::kError;
    }

    if (std::chrono::steady_clock::now() - impl_->last_frame_tp >= impl_->stall_timeout) {
      return SessionPullStatus::kError;
    }
  }

  return SessionPullStatus::kStopped;
}

void GStreamerCameraSession::notify_stop() noexcept {
  impl_->stop_notified.store(true, std::memory_order_release);
}

void GStreamerCameraSession::close() noexcept {
  if (impl_ && impl_->pipeline) {
    gst_element_set_state(impl_->pipeline.get(), GST_STATE_NULL);
    impl_->bus.reset();
    impl_->appsink = nullptr;
    impl_->pipeline.reset();
  }
}

}  // namespace edgealpr::capture
