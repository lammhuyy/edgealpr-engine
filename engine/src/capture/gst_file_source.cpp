#include "edgealpr/capture/gst_file_source.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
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

void on_decodebin_pad_added(GstElement* /*decodebin*/, GstPad* pad, gpointer user_data) noexcept {
  auto* videoconvert = static_cast<GstElement*>(user_data);
  if (pad == nullptr || videoconvert == nullptr) {
    return;
  }

  detail::GstPadPtr sink_pad(gst_element_get_static_pad(videoconvert, "sink"));
  if (!sink_pad || gst_pad_is_linked(sink_pad.get())) {
    return;
  }

  detail::GstCapsPtr caps(gst_pad_get_current_caps(pad));
  if (!caps) {
    caps.reset(gst_pad_query_caps(pad, nullptr));
  }
  if (!caps || gst_caps_is_empty(caps.get())) {
    return;
  }

  const GstStructure* structure = gst_caps_get_structure(caps.get(), 0);
  if (structure == nullptr) {
    return;
  }
  const gchar* media_type = gst_structure_get_name(structure);
  if (media_type == nullptr || !g_str_has_prefix(media_type, "video/")) {
    return;
  }

  (void)gst_pad_link(pad, sink_pad.get());
}

}  // namespace

struct GStreamerFileSource::Impl {
  explicit Impl(io::CaptureConfig config) : cfg(std::move(config)) {}

  io::CaptureConfig cfg;
  detail::GstElementPtr pipeline;
  GstElement* appsink = nullptr;
  detail::GstBusPtr bus;
  std::uint64_t next_seq_no = 0;
  std::atomic<bool> stop_notified{false};
  std::atomic<std::uint64_t> errors{0};

  bool restart_or_seek_to_start() noexcept {
    if (!pipeline) {
      return false;
    }
    const auto seek_flags = static_cast<GstSeekFlags>(  // NOLINT(clang-analyzer-optin.core.EnumCastOutOfRange)
        GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT);
    if (gst_element_seek_simple(pipeline.get(), GST_FORMAT_TIME, seek_flags, 0)) {
      return true;
    }
    // Fallback if demuxer/decoder rejects flushing seek: reset READY -> PLAYING.
    if (gst_element_set_state(pipeline.get(), GST_STATE_READY) == GST_STATE_CHANGE_FAILURE) {
      return false;
    }
    return gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE;
  }
};

GStreamerFileSource::GStreamerFileSource(io::CaptureConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

GStreamerFileSource::~GStreamerFileSource() {
  close();
}

bool GStreamerFileSource::validate_runtime_support(std::string* error_out) {
  detail::ensure_gstreamer_initialized();
  constexpr std::array<const char*, 6> kRequiredFactories = {
      "filesrc", "decodebin", "videoconvert", "videoscale", "capsfilter", "appsink",
  };
  for (const char* name : kRequiredFactories) {
    detail::GstElementFactoryPtr factory(gst_element_factory_find(name));
    if (!factory) {
      if (error_out != nullptr) {
        *error_out = std::string("Missing required GStreamer element factory: ") + name;
      }
      return false;
    }
  }
  return true;
}

bool GStreamerFileSource::open(std::string* error_out) {
  if (impl_->pipeline) {
    return true;
  }

  detail::ensure_gstreamer_initialized();

  auto set_err = [error_out](const std::string& msg) -> bool {
    if (error_out != nullptr) {
      *error_out = msg;
    }
    return false;
  };

  detail::GstElementPtr pipeline(gst_pipeline_new("edgealpr-file-source"));
  detail::GstElementPtr filesrc(gst_element_factory_make("filesrc", "file-src"));
  detail::GstElementPtr decodebin(gst_element_factory_make("decodebin", "decoder"));
  detail::GstElementPtr videoconvert(gst_element_factory_make("videoconvert", "converter"));
  detail::GstElementPtr videoscale(gst_element_factory_make("videoscale", "scaler"));
  detail::GstElementPtr capsfilter(gst_element_factory_make("capsfilter", "caps"));
  detail::GstElementPtr appsink(gst_element_factory_make("appsink", "sink"));

  if (!pipeline || !filesrc || !decodebin || !videoconvert || !videoscale || !capsfilter ||
      !appsink) {
    return set_err(
        "Failed to create required GStreamer elements (filesrc/decodebin/videoconvert/videoscale/"
        "capsfilter/appsink)");
  }

  g_object_set(G_OBJECT(filesrc.get()), "location", impl_->cfg.file_path.c_str(),
               static_cast<void*>(nullptr));

  std::ostringstream caps_ss;
  caps_ss << "video/x-raw,format=" << detail::pixel_format_to_gst_format(impl_->cfg.pixel_format)
          << ",width=" << impl_->cfg.width << ",height=" << impl_->cfg.height;
  detail::GstCapsPtr caps(gst_caps_from_string(caps_ss.str().c_str()));
  if (!caps) {
    return set_err("Failed to build GStreamer target video caps: " + caps_ss.str());
  }
  g_object_set(G_OBJECT(capsfilter.get()), "caps", caps.get(), static_cast<void*>(nullptr));

  const gboolean sync_native =
      (impl_->cfg.playback_mode == io::PlaybackMode::kNative) ? TRUE : FALSE;
  g_object_set(G_OBJECT(appsink.get()), "emit-signals", FALSE, "max-buffers", 2, "drop", FALSE,
               "sync", sync_native, static_cast<void*>(nullptr));

  GstElement* filesrc_raw = filesrc.get();
  GstElement* decodebin_raw = decodebin.get();
  GstElement* videoconvert_raw = videoconvert.get();
  GstElement* videoscale_raw = videoscale.get();
  GstElement* capsfilter_raw = capsfilter.get();
  GstElement* appsink_raw = appsink.get();

  gst_bin_add_many(GST_BIN(pipeline.get()), filesrc.release(), decodebin.release(),
                   videoconvert.release(), videoscale.release(), capsfilter.release(),
                   appsink.release(), static_cast<void*>(nullptr));

  if (!gst_element_link(filesrc_raw, decodebin_raw)) {
    gst_element_set_state(pipeline.get(), GST_STATE_NULL);
    return set_err("Failed to link filesrc -> decodebin");
  }
  if (!gst_element_link_many(videoconvert_raw, videoscale_raw, capsfilter_raw, appsink_raw,
                             static_cast<void*>(nullptr))) {
    gst_element_set_state(pipeline.get(), GST_STATE_NULL);
    return set_err("Failed to link videoconvert -> videoscale -> capsfilter -> appsink");
  }

  g_signal_connect(decodebin_raw, "pad-added", G_CALLBACK(on_decodebin_pad_added),
                   videoconvert_raw);

  detail::GstBusPtr bus(gst_element_get_bus(pipeline.get()));
  const GstStateChangeReturn rc = gst_element_set_state(pipeline.get(), GST_STATE_PLAYING);
  if (rc == GST_STATE_CHANGE_FAILURE) {
    gst_element_set_state(pipeline.get(), GST_STATE_NULL);
    return set_err("GStreamer failed transitioning file pipeline to PLAYING: " +
                   impl_->cfg.file_path);
  }

  impl_->pipeline = std::move(pipeline);
  impl_->appsink = appsink_raw;
  impl_->bus = std::move(bus);
  return true;
}

core::FrameProduceStatus GStreamerFileSource::produce(core::FrameBufferPool& pool,
                                                      const std::atomic<bool>& stop_requested,
                                                      pipeline::Frame& out_frame) noexcept {
  if (stop_requested.load(std::memory_order_acquire) ||
      impl_->stop_notified.load(std::memory_order_acquire)) {
    return core::FrameProduceStatus::kStopped;
  }

  if (!impl_->pipeline) {
    try {
      if (!open(nullptr)) {
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        return core::FrameProduceStatus::kEndOfStream;
      }
    } catch (...) {
      impl_->errors.fetch_add(1, std::memory_order_relaxed);
      return core::FrameProduceStatus::kEndOfStream;
    }
  }

  constexpr GstClockTime kPollTimeoutNs = 50 * GST_MSECOND;
  while (!stop_requested.load(std::memory_order_acquire) &&
         !impl_->stop_notified.load(std::memory_order_acquire)) {
    detail::GstSamplePtr sample(
        gst_app_sink_try_pull_sample(GST_APP_SINK(impl_->appsink), kPollTimeoutNs));
    if (sample) {
      const std::int64_t capture_ts_ns = steady_now_ns();
      auto handle_opt = pool.acquire();
      if (!handle_opt.has_value()) {
        // Release sample immediately without blocking capture.
        sample.reset();
        return core::FrameProduceStatus::kPoolExhausted;
      }

      detail::ScopedGstVideoFrame vframe;
      if (!vframe.map(sample.get())) {
        pool.release(*handle_opt);
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        close();
        return core::FrameProduceStatus::kEndOfStream;
      }

      const GstVideoFrame& gf = vframe.frame();
      const guint n_planes = GST_VIDEO_FRAME_N_PLANES(&gf);
      const auto width = static_cast<std::uint32_t>(GST_VIDEO_FRAME_WIDTH(&gf));
      const auto height = static_cast<std::uint32_t>(GST_VIDEO_FRAME_HEIGHT(&gf));
      if (width != impl_->cfg.width || height != impl_->cfg.height || n_planes == 0 ||
          n_planes > 3) {
        pool.release(*handle_opt);
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        close();
        return core::FrameProduceStatus::kEndOfStream;
      }

      std::array<RawPlaneView, 3> planes{};
      for (guint p = 0; p < n_planes; ++p) {
        const gint stride = GST_VIDEO_FRAME_PLANE_STRIDE(&gf, p);
        const gint comp_h = GST_VIDEO_FRAME_COMP_HEIGHT(&gf, p);
        const gint pstride = GST_VIDEO_FRAME_COMP_PSTRIDE(&gf, p);
        const gint comp_w = GST_VIDEO_FRAME_COMP_WIDTH(&gf, p);
        if (stride < 0 || comp_h <= 0 || pstride <= 0 || comp_w <= 0) {
          pool.release(*handle_opt);
          impl_->errors.fetch_add(1, std::memory_order_relaxed);
          close();
          return core::FrameProduceStatus::kEndOfStream;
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
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        close();
        return core::FrameProduceStatus::kEndOfStream;
      }

      out_frame.buffer = *handle_opt;
      out_frame.seq_no = impl_->next_seq_no++;
      out_frame.capture_ts_monotonic_ns = capture_ts_ns;
      out_frame.width = impl_->cfg.width;
      out_frame.height = impl_->cfg.height;
      out_frame.pixel_format = impl_->cfg.pixel_format;
      return core::FrameProduceStatus::kProduced;
    }

    bool saw_eos = gst_app_sink_is_eos(GST_APP_SINK(impl_->appsink)) == TRUE;
    if (impl_->bus) {
      while (true) {
        detail::GstMessagePtr msg(gst_bus_pop(impl_->bus.get()));
        if (!msg) {
          break;
        }
        const GstMessageType type = GST_MESSAGE_TYPE(msg.get());
        if (type == GST_MESSAGE_ERROR) {
          impl_->errors.fetch_add(1, std::memory_order_relaxed);
          close();
          return core::FrameProduceStatus::kEndOfStream;
        }
        if (type == GST_MESSAGE_EOS) {
          saw_eos = true;
        }
      }
    }

    if (saw_eos) {
      if (!impl_->cfg.loop) {
        return core::FrameProduceStatus::kEndOfStream;
      }
      if (!impl_->restart_or_seek_to_start()) {
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        close();
        return core::FrameProduceStatus::kEndOfStream;
      }
    }
  }

  return core::FrameProduceStatus::kStopped;
}

void GStreamerFileSource::notify_stop() noexcept {
  impl_->stop_notified.store(true, std::memory_order_release);
}

void GStreamerFileSource::close() noexcept {
  if (impl_ && impl_->pipeline) {
    gst_element_set_state(impl_->pipeline.get(), GST_STATE_NULL);
    impl_->bus.reset();
    impl_->appsink = nullptr;
    impl_->pipeline.reset();
  }
}

core::CaptureSourceStats GStreamerFileSource::capture_stats() const noexcept {
  return core::CaptureSourceStats{impl_->errors.load(std::memory_order_relaxed), 0u};
}

}  // namespace edgealpr::capture
