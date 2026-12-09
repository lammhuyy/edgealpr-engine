#include <gtest/gtest.h>
#include <sys/wait.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "edgealpr/backends/tensorrt_backend.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/synthetic_source.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"
#include "../unit/log_record_schema_validator.hpp"

#ifdef EDGEALPR_HAS_ONNXRUNTIME
#include "edgealpr/backends/onnxruntime_backend.hpp"
#endif

namespace edgealpr::integration::testing {

namespace {

std::string resolve_golden_fixture_dir() {
  if (const char* env_dir = std::getenv("EDGEALPR_GOLDEN_FIXTURE_DIR")) {
    if (env_dir[0] != '\0') {
      return env_dir;
    }
  }
#ifdef EDGEALPR_GOLDEN_FIXTURE_DIR
  return EDGEALPR_GOLDEN_FIXTURE_DIR;
#else
  return {};
#endif
}

struct SubprocessResult {
  int exit_code = -1;
  std::string stderr_output{};
};

SubprocessResult run_cli(const std::string& args) {
#ifdef EDGEALPR_ENGINE_BIN
  const std::filesystem::path err_file =
      std::filesystem::temp_directory_path() / "edgealpr_trt_cli_stderr.txt";
  const std::string cmd =
      std::string("\"") + EDGEALPR_ENGINE_BIN + "\" " + args + " > /dev/null 2> \"" +
      err_file.string() + "\"";
  const int raw_rc = std::system(cmd.c_str());
  SubprocessResult out{};
  if (raw_rc != -1 && WIFEXITED(raw_rc)) {
    out.exit_code = WEXITSTATUS(raw_rc);
  }
  std::ifstream ifs(err_file);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  out.stderr_output = oss.str();
  std::error_code ec;
  std::filesystem::remove(err_file, ec);
  return out;
#else
  (void)args;
  return SubprocessResult{-1, "EDGEALPR_ENGINE_BIN not defined"};
#endif
}

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(ts));
    std::filesystem::create_directories(path_);
  }
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_{};
};

void write_trt_config(const std::filesystem::path& cfg_path,
                      const std::string& pkg_dir,
                      const std::string& cache_dir,
                      const std::string& log_path,
                      const std::string& precision,
                      int gpu_index) {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"contract_version\": \"0.4.0\",\n"
      << "  \"capture\": {\n"
      << "    \"source\": \"synthetic\",\n"
      << "    \"width\": 160,\n"
      << "    \"height\": 120,\n"
      << "    \"fps\": 30.0,\n"
      << "    \"pixel_format\": \"BGR8\",\n"
      << "    \"buffer_pool_size\": 16\n"
      << "  },\n"
      << "  \"backend\": {\n"
      << "    \"type\": \"tensorrt\",\n"
      << "    \"precision\": \"" << precision << "\",\n"
      << "    \"gpu_index\": " << gpu_index << ",\n"
      << "    \"tensorrt_cache_dir\": \"" << cache_dir << "\"\n"
      << "  },\n"
      << "  \"thread_cpu_pinning\": { \"capture\": 0, \"detector\": 0, \"logger\": 0 },\n"
      << "  \"thresholds\": { \"detector_conf\": 0.1, \"detector_nms_iou\": 0.45, \"ocr_conf\": 0.0 },\n"
      << "  \"model_package_path\": \"" << pkg_dir << "\",\n"
      << "  \"logging\": { \"path\": \"" << log_path << "\", \"max_file_size_mb\": 10, \"max_rotated_files\": 3, \"queue_capacity\": 4 },\n"
      << "  \"rtsp\": { \"enabled\": false }\n"
      << "}\n";
  std::ofstream ofs(cfg_path, std::ios::binary | std::ios::trunc);
  const std::string s = oss.str();
  ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

class T2TensorRtStage final : public core::IFrameProcessor {
 public:
  T2TensorRtStage(model_package::PackageModelEntry det_entry,
                  model_package::PackageModelEntry ocr_entry,
                  inference::Precision precision,
                  backends::TensorRtBackendConfig trt_cfg,
                  vision::AlprInferenceStageConfig stage_cfg)
      : det_entry_(std::move(det_entry)),
        ocr_entry_(std::move(ocr_entry)),
        precision_(precision),
        trt_cfg_(std::move(trt_cfg)),
        stage_cfg_(stage_cfg) {}

  void attach_result_pool(core::ResultPool* pool) noexcept override {
    result_pool_ = pool;
    if (stage_ != nullptr) {
      stage_->attach_result_pool(pool);
    }
  }

  bool on_thread_start(std::string* error_out) override {
    auto det_be = std::make_unique<backends::TensorRtBackend>(trt_cfg_);
    auto det_spec = model_package::to_model_spec(det_entry_);
    det_spec.precision = precision_;
    const auto det_st = det_be->load(det_spec);
    if (!det_st.ok()) {
      if (error_out != nullptr) {
        *error_out = det_st.message;
      }
      return false;
    }
    det_from_cache = det_be->loaded_from_cache();
    det_load_ms = det_be->last_load_ms();

    auto ocr_be = std::make_unique<backends::TensorRtBackend>(trt_cfg_);
    auto ocr_spec = model_package::to_model_spec(ocr_entry_);
    ocr_spec.precision = precision_;
    const auto ocr_st = ocr_be->load(ocr_spec);
    if (!ocr_st.ok()) {
      if (error_out != nullptr) {
        *error_out = ocr_st.message;
      }
      return false;
    }
    ocr_from_cache = ocr_be->loaded_from_cache();
    ocr_load_ms = ocr_be->last_load_ms();

    auto stg = std::make_unique<vision::AlprInferenceStage>();
    if (!stg->initialize(det_entry_, std::move(det_be), ocr_entry_, std::move(ocr_be),
                         stage_cfg_, error_out)) {
      return false;
    }
    stg->attach_result_pool(result_pool_);
    stage_ = std::move(stg);
    return true;
  }

  void on_thread_stop() noexcept override { stage_.reset(); }

  bool process(const pipeline::Frame& frame, pipeline::DetectionResult& out) noexcept override {
    return stage_ != nullptr && stage_->process(frame, out);
  }

  bool process(const pipeline::Frame& frame,
               pipeline::DetectionResult& out,
               std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept override {
    if (stage_ == nullptr) {
      finalized_out.clear();
      return false;
    }
    return stage_->process(frame, out, finalized_out);
  }

  void flush_finalized(std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept override {
    if (stage_ != nullptr) {
      stage_->flush_finalized(finalized_out);
    } else {
      finalized_out.clear();
    }
  }

  [[nodiscard]] core::InferenceStageStats stage_stats() const noexcept override {
    return stage_ != nullptr ? stage_->stage_stats() : core::InferenceStageStats{};
  }

  bool det_from_cache = false;
  bool ocr_from_cache = false;
  double det_load_ms = 0.0;
  double ocr_load_ms = 0.0;

 private:
  model_package::PackageModelEntry det_entry_;
  model_package::PackageModelEntry ocr_entry_;
  inference::Precision precision_;
  backends::TensorRtBackendConfig trt_cfg_;
  vision::AlprInferenceStageConfig stage_cfg_;
  core::ResultPool* result_pool_ = nullptr;
  std::unique_ptr<vision::AlprInferenceStage> stage_{};
};

}  // namespace

TEST(TensorRtStartupAndPipelineTest, RunsThreeThreadPipelineOnT2WithColdAndWarmCacheTiming) {
  const std::string pkg_dir = resolve_golden_fixture_dir();
  if (pkg_dir.empty() || !std::filesystem::exists(pkg_dir)) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }

  const auto pkg_res = model_package::load_model_package(pkg_dir, true);
  ASSERT_TRUE(pkg_res.ok()) << pkg_res.status.message;
  const auto& pkg = *pkg_res.package;

  const auto* det_entry = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  const auto* ocr_entry = model_package::find_model_entry(
      pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(det_entry, nullptr);
  ASSERT_NE(ocr_entry, nullptr);

  TempDirGuard tmp_root("trt_e2e_cache");
  const std::filesystem::path cache_dir = tmp_root.path() / "trt_cache";
  const std::filesystem::path log1 = tmp_root.path() / "run1.jsonl";
  const std::filesystem::path log2 = tmp_root.path() / "run2.jsonl";

  auto run_once = [&](const std::filesystem::path& log_path,
                      bool& det_hit,
                      bool& ocr_hit,
                      double& total_load_ms) {
    backends::TensorRtBackendConfig trt_cfg{};
    trt_cfg.gpu_index = 0;
    trt_cfg.cache_dir = cache_dir.string();
    vision::AlprInferenceStageConfig stage_cfg{160u, 120u, 0.0f};

    auto stage = std::make_unique<T2TensorRtStage>(
        *det_entry, *ocr_entry, inference::Precision::kFp32, trt_cfg, stage_cfg);
    auto* stage_ptr = stage.get();

    core::PipelineOptions opts{};
    opts.width = 160u;
    opts.height = 120u;
    opts.fps = 30.0;
    opts.pixel_format = pipeline::PixelFormat::kBGR8;
    opts.buffer_pool_size = 16u;
    opts.q1_capacity = 4u;
    opts.q2_capacity = 4u;
    opts.pin_threads = false;
    opts.model_package_version = pkg.manifest.package_version;
    opts.backend_name = "tensorrt";

    auto source = std::make_unique<io::SyntheticFrameSource>(
        opts.width, opts.height, opts.fps, opts.pixel_format);
    auto sink = std::make_unique<io::JsonlWriter>(log_path.string());

    core::Pipeline pipeline(opts, std::move(source), std::move(stage), std::move(sink));
    pipeline.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    pipeline.stop();

    const auto metrics = pipeline.collect_metrics();
    EXPECT_GT(metrics.frames_produced, 0u);
    EXPECT_GT(metrics.frames_processed, 0u);
    EXPECT_TRUE(metrics.accounting_ok());
    EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);

    det_hit = stage_ptr->det_from_cache;
    ocr_hit = stage_ptr->ocr_from_cache;
    total_load_ms = stage_ptr->det_load_ms + stage_ptr->ocr_load_ms;
  };

  bool cold_det = true;
  bool cold_ocr = true;
  double cold_ms = 0.0;
  run_once(log1, cold_det, cold_ocr, cold_ms);
  EXPECT_FALSE(cold_det);
  EXPECT_FALSE(cold_ocr);

  bool warm_det = false;
  bool warm_ocr = false;
  double warm_ms = 0.0;
  run_once(log2, warm_det, warm_ocr, warm_ms);
  EXPECT_TRUE(warm_det);
  EXPECT_TRUE(warm_ocr);
  EXPECT_LT(warm_ms, cold_ms);
}

TEST(TensorRtStartupAndPipelineTest, CliAbortsOnInvalidGpuIndexPrecisionAndTamperedPackage) {
  const std::string golden_dir = resolve_golden_fixture_dir();
  if (golden_dir.empty() || !std::filesystem::exists(golden_dir)) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }

  TempDirGuard tmp("trt_cli_neg");
  const std::filesystem::path pkg_copy = tmp.path() / "pkg";
  const std::filesystem::path cache_dir = tmp.path() / "cache";
  const std::filesystem::path log_path = tmp.path() / "plates.jsonl";
  std::filesystem::copy(golden_dir, pkg_copy, std::filesystem::copy_options::recursive);

  // 1. Out-of-range gpu_index fails loudly.
  {
    const std::filesystem::path cfg = tmp.path() / "bad_gpu.json";
    write_trt_config(cfg, pkg_copy.string(), cache_dir.string(), log_path.string(), "fp32", 99);
    const auto res = run_cli("--config \"" + cfg.string() + "\" --duration-sec 1");
    EXPECT_NE(res.exit_code, 0);
    EXPECT_NE(res.stderr_output.find("gpu_index"), std::string::npos);
  }

  // 2. Unsupported int8 & bf16 fail loudly.
  for (const char* bad_prec : {"int8", "bf16"}) {
    const std::filesystem::path cfg = tmp.path() / (std::string("bad_") + bad_prec + ".json");
    write_trt_config(cfg, pkg_copy.string(), cache_dir.string(), log_path.string(), bad_prec, 0);
    const auto res = run_cli("--config \"" + cfg.string() + "\" --duration-sec 1");
    EXPECT_NE(res.exit_code, 0);
  }

  // 3. Tampered ONNX file aborts before any engine cache is created.
  {
    const std::filesystem::path det_onnx = pkg_copy / "detector.onnx";
    std::ofstream ofs(det_onnx, std::ios::binary | std::ios::app);
    ofs.put('X');
    ofs.close();

    const std::filesystem::path cfg = tmp.path() / "tampered.json";
    write_trt_config(cfg, pkg_copy.string(), cache_dir.string(), log_path.string(), "fp32", 0);
    const auto res = run_cli("--config \"" + cfg.string() + "\" --duration-sec 1");
    EXPECT_NE(res.exit_code, 0);
    EXPECT_FALSE(std::filesystem::exists(cache_dir));
  }
}

TEST(TensorRtStartupAndPipelineTest, StageOutputsMatchAcrossTensorRtPrecisionsAndOnnxRuntime) {
  const std::string golden_dir = resolve_golden_fixture_dir();
  if (golden_dir.empty() || !std::filesystem::exists(golden_dir)) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }

  const auto pkg_res = model_package::load_model_package(golden_dir, true);
  ASSERT_TRUE(pkg_res.ok()) << pkg_res.status.message;
  const auto& pkg = *pkg_res.package;

  const auto* det_entry = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  const auto* ocr_entry = model_package::find_model_entry(
      pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(det_entry, nullptr);
  ASSERT_NE(ocr_entry, nullptr);

  TempDirGuard tmp("trt_stage_parity");

  core::FrameBufferPool pool(4u, 64u, 48u, pipeline::PixelFormat::kBGR8);
  auto handle = pool.acquire();
  ASSERT_TRUE(handle.has_value());
  const std::size_t frame_bytes =
      core::FrameBufferPool::compute_frame_bytes(64u, 48u, pipeline::PixelFormat::kBGR8);
  for (std::size_t i = 0u; i < frame_bytes; ++i) {
    handle->data[i] = static_cast<std::uint8_t>((i * 17u) % 251u);
  }

  pipeline::Frame frame{};
  frame.buffer = *handle;
  frame.seq_no = 1u;
  frame.capture_ts_monotonic_ns = 1000;
  frame.width = 64u;
  frame.height = 48u;
  frame.pixel_format = pipeline::PixelFormat::kBGR8;

  auto run_trt_stage = [&](inference::Precision prec) {
    backends::TensorRtBackendConfig cfg{};
    cfg.gpu_index = 0;
    cfg.cache_dir = (tmp.path() / "cache").string();

    auto det_be = std::make_unique<backends::TensorRtBackend>(cfg);
    auto det_spec = model_package::to_model_spec(*det_entry);
    det_spec.precision = prec;
    EXPECT_TRUE(det_be->load(det_spec).ok());

    auto ocr_be = std::make_unique<backends::TensorRtBackend>(cfg);
    auto ocr_spec = model_package::to_model_spec(*ocr_entry);
    ocr_spec.precision = prec;
    EXPECT_TRUE(ocr_be->load(ocr_spec).ok());

    core::ResultPool res_pool(4u, core::ResultPool::kDefaultMaxDetectionsPerFrame, 8u);
    auto pkt = res_pool.acquire_packet();
    EXPECT_TRUE(pkt.has_value());

    vision::AlprInferenceStage stage;
    stage.attach_result_pool(&res_pool);
    vision::AlprInferenceStageConfig stg_cfg{64u, 48u, 0.0f};
    std::string err;
    EXPECT_TRUE(stage.initialize(*det_entry, std::move(det_be),
                                 *ocr_entry, std::move(ocr_be), stg_cfg, &err))
        << err;
    EXPECT_TRUE(stage.process(frame, pkt->detection));

    std::vector<std::string> plates;
    for (const auto& o : pkt->detection.ocr_results) {
      plates.push_back(o.has_value() ? o->text : std::string{});
    }
    const std::size_t boxes_cnt = pkt->detection.boxes.size();
    res_pool.release_packet(std::move(*pkt));
    return std::make_pair(boxes_cnt, plates);
  };

  const auto fp32_res = run_trt_stage(inference::Precision::kFp32);
  const auto fp16_res = run_trt_stage(inference::Precision::kFp16);
  EXPECT_EQ(fp32_res.first, fp16_res.first);
  EXPECT_EQ(fp32_res.second, fp16_res.second);

#ifdef EDGEALPR_HAS_ONNXRUNTIME
  backends::OnnxRuntimeBackendConfig ort_cfg{};
  ort_cfg.intra_op_threads = 1;
  auto det_ort = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
  ASSERT_TRUE(det_ort->load(model_package::to_model_spec(*det_entry)).ok());
  auto ocr_ort = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
  ASSERT_TRUE(ocr_ort->load(model_package::to_model_spec(*ocr_entry)).ok());

  core::ResultPool ort_pool(4u, core::ResultPool::kDefaultMaxDetectionsPerFrame, 8u);
  auto ort_pkt = ort_pool.acquire_packet();
  ASSERT_TRUE(ort_pkt.has_value());
  vision::AlprInferenceStage ort_stage;
  ort_stage.attach_result_pool(&ort_pool);
  std::string ort_err;
  ASSERT_TRUE(ort_stage.initialize(*det_entry, std::move(det_ort),
                                   *ocr_entry, std::move(ocr_ort),
                                   vision::AlprInferenceStageConfig{64u, 48u, 0.0f}, &ort_err))
      << ort_err;
  ASSERT_TRUE(ort_stage.process(frame, ort_pkt->detection));
  std::vector<std::string> ort_plates;
  for (const auto& o : ort_pkt->detection.ocr_results) {
    ort_plates.push_back(o.has_value() ? o->text : std::string{});
  }
  EXPECT_EQ(fp32_res.first, ort_pkt->detection.boxes.size());
  EXPECT_EQ(fp32_res.second, ort_plates);
  ort_pool.release_packet(std::move(*ort_pkt));
#endif

  pool.release(*handle);
}

}  // namespace edgealpr::integration::testing
