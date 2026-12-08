#include "edgealpr/capture/source_factory.hpp"

#include <memory>
#include <string>

#include "edgealpr/capture/retrying_frame_source.hpp"
#include "edgealpr/io/synthetic_source.hpp"

#ifdef EDGEALPR_HAS_GSTREAMER
#include "edgealpr/capture/gst_camera_session.hpp"
#include "edgealpr/capture/gst_file_source.hpp"
#endif

namespace edgealpr::capture {

SourceCreateResult create_frame_source(const io::RuntimeConfig& config) {
  const auto& cap = config.capture;

  switch (cap.source_type) {
    case io::CaptureSourceType::kSynthetic: {
      return SourceCreateResult{
          true,
          std::make_unique<io::SyntheticFrameSource>(cap.width, cap.height, cap.fps,
                                                     cap.pixel_format),
          {},
      };
    }
    case io::CaptureSourceType::kFile: {
#ifdef EDGEALPR_HAS_GSTREAMER
      std::string err;
      if (!GStreamerFileSource::validate_runtime_support(&err)) {
        return SourceCreateResult{false, nullptr, err};
      }
      return SourceCreateResult{true, std::make_unique<GStreamerFileSource>(cap), {}};
#else
      return SourceCreateResult{
          false,
          nullptr,
          "capture.source='file' requires building with EDGEALPR_ENABLE_GSTREAMER=ON",
      };
#endif
    }
    case io::CaptureSourceType::kCamera: {
#ifdef EDGEALPR_HAS_GSTREAMER
      auto src = std::make_unique<RetryingFrameSource>(
          cap.backoff, [cap]() -> std::unique_ptr<ICaptureSession> {
            return std::make_unique<GStreamerCameraSession>(cap);
          });
      return SourceCreateResult{true, std::move(src), {}};
#else
      return SourceCreateResult{
          false,
          nullptr,
          "capture.source='camera' requires building with EDGEALPR_ENABLE_GSTREAMER=ON",
      };
#endif
    }
  }

  return SourceCreateResult{false, nullptr, "Unsupported capture.source_type"};
}

}  // namespace edgealpr::capture
