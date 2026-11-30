#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/capture/source_factory.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/thread_pinning.hpp"
#include "edgealpr/io/config.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/signal_handler.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"

#ifdef EDGEALPR_HAS_ONNXRUNTIME
#include "edgealpr/backends/onnxruntime_backend.hpp"
#endif

namespace {

void print_usage() {
  std::cerr << "Usage: edgealpr_engine --config <path/to/config.json> "
               "[--intra-op-threads <N>] [--duration-sec <seconds>] "
               "[--fake-latency-ms <ms>] [--help]\n";
}

bool parse_non_negative_int64(const char* text, std::int64_t& out) noexcept {
  if (text == nullptr || text[0] == '\0') {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const long long val = std::strtoll(text, &end, 10);
  if (errno == ERANGE || end == text || *end != '\0' || val < 0) {
    return false;
  }
  out = static_cast<std::int64_t>(val);
  return true;
}

edgealpr::inference::ModelSpec build_skeleton_model_spec(
    const edgealpr::core::PipelineOptions& opts,
    edgealpr::inference::Precision precision) {
  if (opts.pixel_format == edgealpr::pipeline::PixelFormat::kBGR8 ||
      opts.pixel_format == edgealpr::pipeline::PixelFormat::kRGB8) {
    return edgealpr::backends::make_default_model_spec(
        opts.width, opts.height, 3u, precision, edgealpr::inference::DataType::kUInt8);
  }
  if (opts.pixel_format == edgealpr::pipeline::PixelFormat::kGray8) {
    return edgealpr::backends::make_default_model_spec(
        opts.width, opts.height, 1u, precision, edgealpr::inference::DataType::kUInt8);
  }
  // Planar formats (NV12 / YUV420): match exact byte count as a 2D [1, bytes] input view.
  auto spec = edgealpr::backends::make_default_model_spec(
      opts.width, opts.height, 1u, precision, edgealpr::inference::DataType::kUInt8);
  const auto total_bytes = edgealpr::core::FrameBufferPool::compute_frame_bytes(
      opts.width, opts.height, opts.pixel_format);
  spec.input.shape = edgealpr::inference::Shape{{1, static_cast<std::int64_t>(total_bytes)}, 2};
  return spec;
}

}  // namespace

int main(int argc, char* argv[]) {
  std::string config_path;
  std::int64_t intra_op_threads = 1;
  std::int64_t duration_sec = 0;
  std::int64_t fake_latency_ms = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    }
    if (arg == "--config") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --config requires a file path\n";
        return 1;
      }
      config_path = argv[++i];
    } else if (arg == "--intra-op-threads") {
      if (i + 1 >= argc || !parse_non_negative_int64(argv[i + 1], intra_op_threads) ||
          intra_op_threads <= 0 ||
          intra_op_threads > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        std::cerr << "Error: --intra-op-threads must be a positive integer within int range\n";
        return 1;
      }
      ++i;
    } else if (arg == "--duration-sec") {
      if (i + 1 >= argc || !parse_non_negative_int64(argv[i + 1], duration_sec) ||
          duration_sec <= 0) {
        std::cerr << "Error: --duration-sec must be a positive integer\n";
        return 1;
      }
      ++i;
    } else if (arg == "--fake-latency-ms") {
      if (i + 1 >= argc || !parse_non_negative_int64(argv[i + 1], fake_latency_ms)) {
        std::cerr << "Error: --fake-latency-ms must be a non-negative integer\n";
        return 1;
      }
      ++i;
    } else {
      std::cerr << "Error: unknown argument '" << arg << "'\n";
      print_usage();
      return 1;
    }
  }

  if (config_path.empty()) {
    std::cerr << "Error: --config is required\n";
    print_usage();
    return 1;
  }

  const auto load_res = edgealpr::io::load_runtime_config_from_file(config_path);
  if (!load_res.ok) {
    std::cerr << "Configuration error: " << load_res.error << '\n';
    return 1;
  }

  const auto& cfg = load_res.config;
  auto opts = edgealpr::io::to_pipeline_options(cfg);

  std::string pin_err;
  if (!edgealpr::core::validate_pipeline_cpu_cores(
          opts.capture_core, opts.inference_core, opts.output_core, &pin_err)) {
    std::cerr << "CPU pinning error: " << pin_err << '\n';
    return 2;
  }

  std::unique_ptr<edgealpr::backends::FakeBackend> fake_backend;
  std::unique_ptr<edgealpr::vision::AlprInferenceStage> ort_stage;

  if (cfg.backend.type == "fake") {
    edgealpr::backends::FakeBackendConfig backend_cfg{};
    backend_cfg.canned_frames = {
        {edgealpr::backends::CannedDetection{
            edgealpr::pipeline::BoundingBox{120.0f, 200.0f, 280.0f, 250.0f},
            0.95f,
            1u,
            "51A-12345",
        }},
    };
    backend_cfg.simulated_latency = std::chrono::milliseconds(fake_latency_ms);

    fake_backend = std::make_unique<edgealpr::backends::FakeBackend>(std::move(backend_cfg));
    const auto model_spec = build_skeleton_model_spec(opts, cfg.backend.precision);
    const auto load_status = fake_backend->load(model_spec);
    if (!load_status.ok()) {
      std::cerr << "Backend load error: " << load_status.message << '\n';
      return 2;
    }
  } else if (cfg.backend.type == "onnxruntime") {
#ifndef EDGEALPR_HAS_ONNXRUNTIME
    std::cerr << "Backend error: config selects backend.type='onnxruntime' "
                 "but engine was built with EDGEALPR_ENABLE_ONNXRUNTIME=OFF\n";
    return 2;
#else
    const auto pkg_res = edgealpr::model_package::load_model_package(cfg.model_package_path, true);
    if (!pkg_res.ok() || !pkg_res.package.has_value()) {
      std::cerr << "Model package error: " << pkg_res.status.message << '\n';
      return 2;
    }
    const auto& pkg = *pkg_res.package;
    const auto* det_entry = edgealpr::model_package::find_model_entry(
        pkg, edgealpr::model_package::ModelRole::kDetector, cfg.backend.precision);
    if (det_entry == nullptr) {
      std::cerr << "Model package error: missing detector entry for configured precision\n";
      return 2;
    }
    const auto* ocr_entry = edgealpr::model_package::find_model_entry(
        pkg, edgealpr::model_package::ModelRole::kOcr, cfg.backend.precision);
    if (ocr_entry == nullptr) {
      std::cerr << "Model package error: missing ocr entry for configured precision\n";
      return 2;
    }

    edgealpr::backends::OnnxRuntimeBackendConfig ort_cfg{};
    ort_cfg.intra_op_threads = static_cast<int>(intra_op_threads);

    auto det_backend = std::make_unique<edgealpr::backends::OnnxRuntimeBackend>(ort_cfg);
    const auto det_status = det_backend->load(edgealpr::model_package::to_model_spec(*det_entry));
    if (!det_status.ok()) {
      std::cerr << "Detector ONNX Runtime load error: " << det_status.message << '\n';
      return 2;
    }

    auto ocr_backend = std::make_unique<edgealpr::backends::OnnxRuntimeBackend>(ort_cfg);
    const auto ocr_status = ocr_backend->load(edgealpr::model_package::to_model_spec(*ocr_entry));
    if (!ocr_status.ok()) {
      std::cerr << "OCR ONNX Runtime load error: " << ocr_status.message << '\n';
      return 2;
    }

    ort_stage = std::make_unique<edgealpr::vision::AlprInferenceStage>();
    edgealpr::vision::AlprInferenceStageConfig stage_cfg{};
    stage_cfg.max_src_width = opts.width;
    stage_cfg.max_src_height = opts.height;
    stage_cfg.ocr_conf_threshold = static_cast<float>(cfg.thresholds.ocr_conf);
    std::string stage_err;
    if (!ort_stage->initialize(*det_entry, std::move(det_backend),
                               *ocr_entry, std::move(ocr_backend),
                               stage_cfg, &stage_err)) {
      std::cerr << "Inference stage initialization error: " << stage_err << '\n';
      return 2;
    }
    opts.model_package_version = pkg.manifest.package_version;
#endif
  } else {
    std::cerr << "Backend error: unsupported backend.type '" << cfg.backend.type << "'\n";
    return 2;
  }

  std::unique_ptr<edgealpr::io::JsonlWriter> sink;
  try {
    sink = std::make_unique<edgealpr::io::JsonlWriter>(cfg.logging.path);
  } catch (const std::exception& e) {
    std::cerr << "Output initialization error: " << e.what() << '\n';
    return 2;
  }

  std::unique_ptr<edgealpr::io::SignalHandler> signal_handler;
  try {
    signal_handler = std::make_unique<edgealpr::io::SignalHandler>();
  } catch (const std::exception& e) {
    std::cerr << "Signal handler initialization error: " << e.what() << '\n';
    return 2;
  }

  auto source_res = edgealpr::capture::create_frame_source(cfg);
  if (!source_res.ok || !source_res.source) {
    std::cerr << "Capture source initialization error: " << source_res.error << '\n';
    return 2;
  }

  opts.on_capture_eos = [&signal_handler]() {
    if (signal_handler != nullptr) {
      signal_handler->notify_wakeup();
    }
  };

  std::unique_ptr<edgealpr::core::Pipeline> pipeline;
  try {
    if (ort_stage != nullptr) {
      pipeline = std::make_unique<edgealpr::core::Pipeline>(
          opts, std::move(source_res.source), std::move(ort_stage), std::move(sink));
    } else {
      pipeline = std::make_unique<edgealpr::core::Pipeline>(
          opts, std::move(source_res.source), std::move(fake_backend), std::move(sink));
    }
    pipeline->start();
  } catch (const edgealpr::core::PinningError& e) {
    std::cerr << "CPU pinning error: " << e.what() << '\n';
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "Pipeline startup error: " << e.what() << '\n';
    return 2;
  }

  const auto wait_timeout = duration_sec > 0
                                ? std::chrono::milliseconds(duration_sec * 1000)
                                : std::chrono::milliseconds(-1);
  (void)signal_handler->wait_for_sigint(wait_timeout);

  pipeline->stop();
  const auto metrics = pipeline->collect_metrics();
  std::cerr << metrics.format_shutdown_report();

  if (!metrics.accounting_ok() || metrics.pool_in_use_at_shutdown != 0) {
    std::cerr << "Shutdown invariant check failed\n";
    return 2;
  }
  return 0;
}
