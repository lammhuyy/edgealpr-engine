#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/thread_pinning.hpp"
#include "edgealpr/io/config.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/signal_handler.hpp"
#include "edgealpr/io/synthetic_source.hpp"

namespace {

void print_usage() {
  std::cerr << "Usage: edgealpr_engine --config <path/to/config.json> "
               "[--duration-sec <seconds>] [--fake-latency-ms <ms>] [--help]\n";
}

bool parse_non_negative_int64(const char* text, std::int64_t& out) noexcept {
  if (text == nullptr || text[0] == '\0') {
    return false;
  }
  char* end = nullptr;
  const long long val = std::strtoll(text, &end, 10);
  if (end == text || *end != '\0' || val < 0) {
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
  const auto opts = edgealpr::io::to_pipeline_options(cfg);

  std::string pin_err;
  if (!edgealpr::core::validate_pipeline_cpu_cores(
          opts.capture_core, opts.inference_core, opts.output_core, &pin_err)) {
    std::cerr << "CPU pinning error: " << pin_err << '\n';
    return 2;
  }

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

  auto backend = std::make_unique<edgealpr::backends::FakeBackend>(std::move(backend_cfg));
  const auto model_spec = build_skeleton_model_spec(opts, cfg.backend.precision);
  const auto load_status = backend->load(model_spec);
  if (!load_status.ok()) {
    std::cerr << "Backend load error: " << load_status.message << '\n';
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

  auto source = std::make_unique<edgealpr::io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);

  std::unique_ptr<edgealpr::core::Pipeline> pipeline;
  try {
    pipeline = std::make_unique<edgealpr::core::Pipeline>(
        opts, std::move(source), std::move(backend), std::move(sink));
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
