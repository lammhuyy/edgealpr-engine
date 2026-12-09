#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/capture/source_factory.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/thread_pinning.hpp"
#include "edgealpr/io/config.hpp"
#include "edgealpr/io/log_writer/async_log_writer.hpp"
#include "edgealpr/io/signal_handler.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"

#ifdef EDGEALPR_HAS_ONNXRUNTIME
#include "edgealpr/backends/onnxruntime_backend.hpp"
#endif

#ifdef EDGEALPR_HAS_TENSORRT
#include "edgealpr/backends/tensorrt_backend.hpp"
#endif

namespace {

void print_usage() {
  std::cerr << "Usage: edgealpr_engine --config <path/to/config.json> "
               "[--intra-op-threads <N>] [--duration-sec <seconds>] "
               "[--fake-latency-ms <ms>] [--benchmark-out <path.json>] "
               "[--metrics-json <path.json>] [--help]\n";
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
  auto spec = edgealpr::backends::make_default_model_spec(
      opts.width, opts.height, 1u, precision, edgealpr::inference::DataType::kUInt8);
  const auto total_bytes = edgealpr::core::FrameBufferPool::compute_frame_bytes(
      opts.width, opts.height, opts.pixel_format);
  spec.input.shape = edgealpr::inference::Shape{{1, static_cast<std::int64_t>(total_bytes)}, 2};
  return spec;
}

bool write_benchmark_json(const std::string& out_path,
                          const edgealpr::io::RuntimeConfig& cfg,
                          const edgealpr::core::PipelineMetrics& metrics) {
  try {
    const double ocr_ratio =
        metrics.frames_processed > 0
            ? static_cast<double>(metrics.ocr_calls) /
                  static_cast<double>(metrics.frames_processed)
            : 0.0;
    const double cpu_util_pct =
        metrics.wall_time_sec > 0.0
            ? (metrics.cpu_time_sec / metrics.wall_time_sec) * 100.0
            : 0.0;
    const auto s2 = metrics.stage2_inference.summarize();

    nlohmann::json bench = {
        {"mode", cfg.ocr.gating_enabled ? "on" : "off"},
        {"video_path", cfg.capture.source_type == edgealpr::io::CaptureSourceType::kFile
                           ? nlohmann::json(cfg.capture.file_path)
                           : nlohmann::json(cfg.capture.source)},
        {"ocr_calls", metrics.ocr_calls},
        {"frames_produced", metrics.frames_produced},
        {"frames_processed", metrics.frames_processed},
        {"ocr_calls_per_frame", ocr_ratio},
        {"cpu_time_sec", metrics.cpu_time_sec},
        {"wall_time_sec", metrics.wall_time_sec},
        {"cpu_utilization_pct", cpu_util_pct},
        {"accuracy", nullptr},
        {"tracks_confirmed", metrics.tracks_confirmed},
        {"tracks_dropped_capacity", metrics.tracks_dropped_capacity},
        {"log_records_written", metrics.log_records_written},
        {"log_records_dropped", metrics.log_queue.counters.dropped},
        {"stage2_latency_us", {{"p50", s2.p50_us}, {"p95", s2.p95_us}, {"p99", s2.p99_us}}},
        {"rss_kb",
         {{"start", metrics.rss_start_bytes / 1024u}, {"end", metrics.rss_end_bytes / 1024u}}},
    };
    std::ofstream ofs(out_path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
      return false;
    }
    ofs << bench.dump(2) << '\n';
    return ofs.good();
  } catch (...) {
    return false;
  }
}

nlohmann::json serialize_percentile_summary(const edgealpr::core::PercentileSummary& s) {
  return nlohmann::json{
      {"count", s.count},
      {"min_us", s.min_us},
      {"p50_us", s.p50_us},
      {"p95_us", s.p95_us},
      {"p99_us", s.p99_us},
      {"max_us", s.max_us},
  };
}

nlohmann::json serialize_queue_snapshot(const edgealpr::core::QueueSnapshot& q) {
  return nlohmann::json{
      {"enqueued", q.counters.enqueued},
      {"dequeued", q.counters.dequeued},
      {"dropped", q.counters.dropped},
      {"depth_final", q.current_depth},
      {"depth_peak", q.peak_depth},
      {"capacity", q.capacity},
  };
}

bool write_metrics_json(const std::string& out_path,
                        const edgealpr::io::RuntimeConfig& cfg,
                        const edgealpr::core::PipelineMetrics& metrics) {
  try {
    const double ocr_ratio =
        metrics.frames_processed > 0
            ? static_cast<double>(metrics.ocr_calls) /
                  static_cast<double>(metrics.frames_processed)
            : 0.0;
    const std::uint64_t rss_start_kb = metrics.rss_start_bytes / 1024u;
    const std::uint64_t rss_end_kb = metrics.rss_end_bytes / 1024u;
    const std::int64_t rss_delta_kb =
        static_cast<std::int64_t>(rss_end_kb) - static_cast<std::int64_t>(rss_start_kb);

    nlohmann::json doc = {
        {"run_context",
         {
             {"mode", cfg.ocr.gating_enabled ? "on" : "off"},
             {"backend", cfg.backend.type},
             {"video_path", cfg.capture.source_type == edgealpr::io::CaptureSourceType::kFile
                                ? nlohmann::json(cfg.capture.file_path)
                                : nlohmann::json(cfg.capture.source)},
         }},
        {"frames",
         {
             {"produced", metrics.frames_produced},
             {"processed", metrics.frames_processed},
             {"dropped_total", metrics.total_dropped()},
             {"dropped_pool_exhausted", metrics.dropped_pool_exhausted},
             {"dropped_q1_overflow", metrics.dropped_q1_overflow},
             {"dropped_infer_error", metrics.dropped_infer_error},
             {"dropped_q2_overflow", metrics.dropped_q2_overflow},
             {"dropped_output_error", metrics.dropped_output_error},
             {"dropped_shutdown", metrics.dropped_shutdown},
             {"accounting_ok", metrics.accounting_ok()},
         }},
        {"buffer_pool",
         {
             {"capacity", metrics.pool_capacity},
             {"in_use_at_shutdown", metrics.pool_in_use_at_shutdown},
         }},
        {"capture",
         {
             {"errors", metrics.capture_errors},
             {"retries", metrics.capture_retries},
         }},
        {"memory_rss_kb",
         {
             {"start_kb", rss_start_kb},
             {"end_kb", rss_end_kb},
             {"delta_kb", rss_delta_kb},
         }},
        {"queues",
         {
             {"q1_cap_to_infer", serialize_queue_snapshot(metrics.q1)},
             {"q2_infer_to_out", serialize_queue_snapshot(metrics.q2)},
             {"q_log_writer", serialize_queue_snapshot(metrics.log_queue)},
         }},
        {"alpr",
         {
             {"ocr_calls", metrics.ocr_calls},
             {"ocr_calls_per_frame", ocr_ratio},
             {"tracks_created", metrics.tracks_created},
             {"tracks_confirmed", metrics.tracks_confirmed},
             {"tracks_expired", metrics.tracks_expired},
             {"tracks_dropped_capacity", metrics.tracks_dropped_capacity},
         }},
        {"log_writer",
         {
             {"records_written", metrics.log_records_written},
             {"records_dropped", metrics.log_queue.counters.dropped},
             {"write_errors", metrics.log_write_errors},
         }},
        {"process_timing",
         {
             {"cpu_time_sec", metrics.cpu_time_sec},
             {"wall_time_sec", metrics.wall_time_sec},
         }},
        {"latency_us",
         {
             {"stage1_capture", serialize_percentile_summary(metrics.stage1_capture.summarize())},
             {"stage2_inference",
              serialize_percentile_summary(metrics.stage2_inference.summarize())},
             {"stage3_output", serialize_percentile_summary(metrics.stage3_output.summarize())},
             {"end_to_end", serialize_percentile_summary(metrics.end_to_end.summarize())},
         }},
    };

    std::ofstream ofs(out_path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
      return false;
    }
    ofs << doc.dump(2) << '\n';
    return ofs.good();
  } catch (...) {
    return false;
  }
}

#ifdef EDGEALPR_HAS_TENSORRT
class DeferredTensorRtStage final : public edgealpr::core::IFrameProcessor {
 public:
  DeferredTensorRtStage(edgealpr::model_package::PackageModelEntry det_entry,
                        edgealpr::model_package::PackageModelEntry ocr_entry,
                        edgealpr::inference::Precision precision,
                        edgealpr::backends::TensorRtBackendConfig trt_cfg,
                        edgealpr::vision::AlprInferenceStageConfig stage_cfg)
      : det_entry_(std::move(det_entry)),
        ocr_entry_(std::move(ocr_entry)),
        precision_(precision),
        trt_cfg_(std::move(trt_cfg)),
        stage_cfg_(stage_cfg) {}

  void attach_result_pool(edgealpr::core::ResultPool* pool) noexcept override {
    result_pool_ = pool;
    if (stage_ != nullptr) {
      stage_->attach_result_pool(pool);
    }
  }

  bool on_thread_start(std::string* error_out) override {
    auto det_backend = std::make_unique<edgealpr::backends::TensorRtBackend>(trt_cfg_);
    auto det_spec = edgealpr::model_package::to_model_spec(det_entry_);
    det_spec.precision = precision_;
    det_spec.cache_dir = trt_cfg_.cache_dir;
    const auto det_st = det_backend->load(det_spec);
    if (!det_st.ok()) {
      if (error_out != nullptr) {
        *error_out = "Detector TensorRT load error: " + det_st.message;
      }
      return false;
    }

    auto ocr_backend = std::make_unique<edgealpr::backends::TensorRtBackend>(trt_cfg_);
    auto ocr_spec = edgealpr::model_package::to_model_spec(ocr_entry_);
    ocr_spec.precision = precision_;
    ocr_spec.cache_dir = trt_cfg_.cache_dir;
    const auto ocr_st = ocr_backend->load(ocr_spec);
    if (!ocr_st.ok()) {
      if (error_out != nullptr) {
        *error_out = "OCR TensorRT load error: " + ocr_st.message;
      }
      return false;
    }

    std::cerr << "[TensorRT] detector gpu=" << trt_cfg_.gpu_index
              << " cache_hit=" << (det_backend->loaded_from_cache() ? "true" : "false")
              << " load_ms=" << det_backend->last_load_ms() << " | ocr gpu=" << trt_cfg_.gpu_index
              << " cache_hit=" << (ocr_backend->loaded_from_cache() ? "true" : "false")
              << " load_ms=" << ocr_backend->last_load_ms() << '\n';

    auto stage = std::make_unique<edgealpr::vision::AlprInferenceStage>();
    if (!stage->initialize(det_entry_, std::move(det_backend),
                           ocr_entry_, std::move(ocr_backend),
                           stage_cfg_, error_out)) {
      return false;
    }
    stage->attach_result_pool(result_pool_);
    stage_ = std::move(stage);
    return true;
  }

  void on_thread_stop() noexcept override {
    if (stage_ != nullptr) {
      final_stats_ = stage_->stage_stats();
      stage_.reset();
    }
  }

  bool process(const edgealpr::pipeline::Frame& frame,
               edgealpr::pipeline::DetectionResult& out) noexcept override {
    return stage_ != nullptr && stage_->process(frame, out);
  }

  bool process(const edgealpr::pipeline::Frame& frame,
               edgealpr::pipeline::DetectionResult& out,
               std::vector<edgealpr::core::FinalizedTrackRecord>& finalized_out) noexcept override {
    if (stage_ == nullptr) {
      finalized_out.clear();
      return false;
    }
    return stage_->process(frame, out, finalized_out);
  }

  void flush_finalized(
      std::vector<edgealpr::core::FinalizedTrackRecord>& finalized_out) noexcept override {
    if (stage_ != nullptr) {
      stage_->flush_finalized(finalized_out);
    } else {
      finalized_out.clear();
    }
  }

  [[nodiscard]] edgealpr::core::InferenceStageStats stage_stats() const noexcept override {
    return stage_ != nullptr ? stage_->stage_stats() : final_stats_;
  }

 private:
  edgealpr::model_package::PackageModelEntry det_entry_;
  edgealpr::model_package::PackageModelEntry ocr_entry_;
  edgealpr::inference::Precision precision_;
  edgealpr::backends::TensorRtBackendConfig trt_cfg_;
  edgealpr::vision::AlprInferenceStageConfig stage_cfg_;
  edgealpr::core::ResultPool* result_pool_ = nullptr;
  std::unique_ptr<edgealpr::vision::AlprInferenceStage> stage_{};
  edgealpr::core::InferenceStageStats final_stats_{};
};
#endif

}  // namespace

int main(int argc, char* argv[]) {
  std::string config_path;
  std::string benchmark_out_path;
  std::string metrics_json_path;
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
    } else if (arg == "--benchmark-out") {
      if (i + 1 >= argc || argv[i + 1][0] == '\0') {
        std::cerr << "Error: --benchmark-out requires a non-empty file path\n";
        return 1;
      }
      benchmark_out_path = argv[++i];
    } else if (arg == "--metrics-json") {
      if (i + 1 >= argc || argv[i + 1][0] == '\0') {
        std::cerr << "Error: --metrics-json requires a non-empty file path\n";
        return 1;
      }
      metrics_json_path = argv[++i];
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
          opts.capture_core, opts.inference_core, opts.output_core, opts.log_writer_core,
          &pin_err)) {
    std::cerr << "CPU pinning error: " << pin_err << '\n';
    return 2;
  }

  std::unique_ptr<edgealpr::backends::FakeBackend> fake_backend;
  std::unique_ptr<edgealpr::core::IFrameProcessor> alpr_processor;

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

    auto ort_stage = std::make_unique<edgealpr::vision::AlprInferenceStage>();
    edgealpr::vision::AlprInferenceStageConfig stage_cfg{};
    stage_cfg.max_src_width = opts.width;
    stage_cfg.max_src_height = opts.height;
    stage_cfg.ocr_conf_threshold = static_cast<float>(cfg.thresholds.ocr_conf);
    stage_cfg.ocr_gating_enabled = cfg.ocr.gating_enabled;
    stage_cfg.ocr_max_retries = cfg.ocr.max_retries;
    stage_cfg.tracker.max_tracks = cfg.tracker.max_tracks;
    stage_cfg.tracker.min_confirm_frames = cfg.tracker.min_confirm_frames;
    stage_cfg.tracker.max_missed_frames = cfg.tracker.max_missed_frames;
    stage_cfg.tracker.iou_threshold = static_cast<float>(cfg.tracker.iou_threshold);

    std::string stage_err;
    if (!ort_stage->initialize(*det_entry, std::move(det_backend),
                               *ocr_entry, std::move(ocr_backend),
                               stage_cfg, &stage_err)) {
      std::cerr << "Inference stage initialization error: " << stage_err << '\n';
      return 2;
    }
    alpr_processor = std::move(ort_stage);
    opts.model_package_version = pkg.manifest.package_version;
#endif
  } else if (cfg.backend.type == "tensorrt") {
#ifndef EDGEALPR_HAS_TENSORRT
    std::cerr << "Backend error: config selects backend.type='tensorrt' "
                 "but TensorRT support was not compiled in\n";
    return 2;
#else
    const auto pkg_res = edgealpr::model_package::load_model_package(cfg.model_package_path, true);
    if (!pkg_res.ok() || !pkg_res.package.has_value()) {
      std::cerr << "Model package error: " << pkg_res.status.message << '\n';
      return 2;
    }
    const auto& pkg = *pkg_res.package;
    const auto* det_entry = edgealpr::model_package::find_model_entry(
        pkg, edgealpr::model_package::ModelRole::kDetector, edgealpr::inference::Precision::kFp32);
    if (det_entry == nullptr) {
      std::cerr << "Model package error: missing fp32 detector ONNX entry for TensorRT build\n";
      return 2;
    }
    const auto* ocr_entry = edgealpr::model_package::find_model_entry(
        pkg, edgealpr::model_package::ModelRole::kOcr, edgealpr::inference::Precision::kFp32);
    if (ocr_entry == nullptr) {
      std::cerr << "Model package error: missing fp32 ocr ONNX entry for TensorRT build\n";
      return 2;
    }

    edgealpr::backends::TensorRtBackendConfig trt_cfg{};
    trt_cfg.gpu_index = static_cast<int>(cfg.backend.gpu_index);
    trt_cfg.fixed_dynamic_batch = 1;
    if (cfg.backend.tensorrt_cache_dir.has_value()) {
      trt_cfg.cache_dir = *cfg.backend.tensorrt_cache_dir;
    }

    edgealpr::vision::AlprInferenceStageConfig stage_cfg{};
    stage_cfg.max_src_width = opts.width;
    stage_cfg.max_src_height = opts.height;
    stage_cfg.ocr_conf_threshold = static_cast<float>(cfg.thresholds.ocr_conf);
    stage_cfg.ocr_gating_enabled = cfg.ocr.gating_enabled;
    stage_cfg.ocr_max_retries = cfg.ocr.max_retries;
    stage_cfg.tracker.max_tracks = cfg.tracker.max_tracks;
    stage_cfg.tracker.min_confirm_frames = cfg.tracker.min_confirm_frames;
    stage_cfg.tracker.max_missed_frames = cfg.tracker.max_missed_frames;
    stage_cfg.tracker.iou_threshold = static_cast<float>(cfg.tracker.iou_threshold);

    alpr_processor = std::make_unique<DeferredTensorRtStage>(
        *det_entry, *ocr_entry, cfg.backend.precision, std::move(trt_cfg), stage_cfg);
    opts.model_package_version = pkg.manifest.package_version;
#endif
  } else {
    std::cerr << "Backend error: unsupported backend.type '" << cfg.backend.type << "'\n";
    return 2;
  }

  std::unique_ptr<edgealpr::io::log_writer::AsyncLogWriter> sink;
  try {
    edgealpr::io::log_writer::AsyncLogWriterConfig lw_cfg{};
    lw_cfg.file.path = cfg.logging.path;
    lw_cfg.file.max_file_size_bytes =
        static_cast<std::uint64_t>(cfg.logging.max_file_size_mb) * 1024ULL * 1024ULL;
    lw_cfg.file.max_rotated_files = cfg.logging.max_rotated_files;
    lw_cfg.queue_capacity = cfg.logging.queue_capacity;
    lw_cfg.gated_mode =
        (cfg.backend.type == "onnxruntime" || cfg.backend.type == "tensorrt") &&
        cfg.ocr.gating_enabled;
    lw_cfg.pin_thread = true;
    lw_cfg.log_writer_core = opts.log_writer_core;
    lw_cfg.model_package_version = opts.model_package_version;
    lw_cfg.backend_name = opts.backend_name;
    sink = std::make_unique<edgealpr::io::log_writer::AsyncLogWriter>(std::move(lw_cfg));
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
    if (alpr_processor != nullptr) {
      pipeline = std::make_unique<edgealpr::core::Pipeline>(
          opts, std::move(source_res.source), std::move(alpr_processor), std::move(sink));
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

  if (!benchmark_out_path.empty() && !write_benchmark_json(benchmark_out_path, cfg, metrics)) {
    std::cerr << "Failed to write benchmark output JSON: " << benchmark_out_path << '\n';
    return 2;
  }
  if (!metrics_json_path.empty() && !write_metrics_json(metrics_json_path, cfg, metrics)) {
    std::cerr << "Failed to write metrics JSON: " << metrics_json_path << '\n';
    return 2;
  }

  if (!metrics.accounting_ok() || metrics.pool_in_use_at_shutdown != 0) {
    std::cerr << "Shutdown invariant check failed\n";
    return 2;
  }
  return 0;
}
