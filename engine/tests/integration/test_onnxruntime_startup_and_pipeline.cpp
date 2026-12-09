#include <gtest/gtest.h>
#include <sys/wait.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <new>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/backends/onnxruntime_backend.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/log_writer/async_log_writer.hpp"
#include "edgealpr/io/synthetic_source.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/model_package/sha256.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"
#include "../unit/log_record_schema_validator.hpp"

#if defined(EDGEALPR_ENABLE_ALLOC_TRAP) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define EDGEALPR_ACTIVE_ALLOC_TRAP 1
#endif

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
#include <dlfcn.h>
#include <execinfo.h>

namespace {
std::atomic<bool> g_trap_allocs{false};
std::atomic<std::uint64_t> g_hot_allocs{0};
std::atomic<std::uint64_t> g_ort_internal_allocs{0};

void warmup_backtrace() {
  void* frames[4]{};
  (void)::backtrace(frames, 4);
}
}  // namespace

void* operator new(std::size_t size) {
  if (g_trap_allocs.load(std::memory_order_relaxed)) {
    thread_local bool in_trap = false;
    if (!in_trap) {
      in_trap = true;
      void* frames[12]{};
      const int n = ::backtrace(frames, 12);
      bool from_ort = false;
      for (int i = 1; i < n; ++i) {
        Dl_info info{};
        if (::dladdr(frames[i], &info) != 0 && info.dli_fname != nullptr &&
            std::strstr(info.dli_fname, "libonnxruntime") != nullptr) {
          from_ort = true;
          break;
        }
      }
      if (from_ort) {
        g_ort_internal_allocs.fetch_add(1, std::memory_order_relaxed);
      } else {
        g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
      }
      in_trap = false;
    }
  }
  void* ptr = std::malloc(size);
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}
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
      std::filesystem::temp_directory_path() / "edgealpr_cli_stderr.txt";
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

std::string read_file_str(const std::filesystem::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

void write_file_str(const std::filesystem::path& p, const std::string& content) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_runtime_config(const std::filesystem::path& cfg_path,
                          const std::string& pkg_dir,
                          const std::string& log_path) {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"contract_version\": \"0.1.0\",\n"
      << "  \"camera\": {\n"
      << "    \"source\": \"synthetic\",\n"
      << "    \"width\": 160,\n"
      << "    \"height\": 120,\n"
      << "    \"fps\": 30.0,\n"
      << "    \"pixel_format\": \"BGR8\",\n"
      << "    \"buffer_pool_size\": 16\n"
      << "  },\n"
      << "  \"backend\": { \"type\": \"onnxruntime\", \"precision\": \"fp32\" },\n"
      << "  \"thread_cpu_pinning\": { \"capture\": 0, \"detector\": 0, \"logger\": 0 },\n"
      << "  \"thresholds\": { \"detector_conf\": 0.1, \"detector_nms_iou\": 0.45, \"ocr_conf\": 0.0 },\n"
      << "  \"model_package_path\": \"" << pkg_dir << "\",\n"
      << "  \"logging\": { \"path\": \"" << log_path << "\", \"max_file_size_mb\": 10, \"max_rotated_files\": 3, \"queue_capacity\": 4 },\n"
      << "  \"rtsp\": { \"enabled\": false }\n"
      << "}\n";
  write_file_str(cfg_path, oss.str());
}

}  // namespace

TEST(OnnxRuntimeStartupAndPipelineTest, RunsEndToEndThreeThreadPipelineWithGoldenPackage) {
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

  backends::OnnxRuntimeBackendConfig ort_cfg{};
  ort_cfg.intra_op_threads = 2;
  auto det_be = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
  ASSERT_TRUE(det_be->load(model_package::to_model_spec(*det_entry)).ok());
  auto ocr_be = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
  ASSERT_TRUE(ocr_be->load(model_package::to_model_spec(*ocr_entry)).ok());

  auto stage = std::make_unique<vision::AlprInferenceStage>();
  vision::AlprInferenceStageConfig stage_cfg{160u, 120u, 0.0f};
  std::string err;
  ASSERT_TRUE(stage->initialize(*det_entry, std::move(det_be),
                                *ocr_entry, std::move(ocr_be),
                                stage_cfg, &err)) << err;

  const std::filesystem::path log_path =
      std::filesystem::temp_directory_path() / "edgealpr_ort_pipeline_out.jsonl";
  std::error_code ec;
  std::filesystem::remove(log_path, ec);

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
  opts.backend_name = "onnxruntime";

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(log_path.string());

  core::Pipeline pipeline(opts, std::move(source), std::move(stage), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(350));
  pipeline.stop();

  const auto metrics = pipeline.collect_metrics();
  EXPECT_GT(metrics.frames_produced, 0u);
  EXPECT_GT(metrics.frames_processed, 0u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);

  std::filesystem::remove(log_path, ec);
}

TEST(OnnxRuntimeStartupAndPipelineTest, CliValidatesThreadsAndAbortsOnTamperedPackageOrManifest) {
  const std::string golden_dir = resolve_golden_fixture_dir();
  if (golden_dir.empty() || !std::filesystem::exists(golden_dir)) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
#ifndef EDGEALPR_ENGINE_BIN
  GTEST_SKIP() << "EDGEALPR_ENGINE_BIN not defined";
#endif

  const std::filesystem::path tmp_root =
      std::filesystem::temp_directory_path() / "edgealpr_cli_ort_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  const std::filesystem::path pkg_copy = tmp_root / "pkg";
  std::filesystem::copy(golden_dir, pkg_copy, std::filesystem::copy_options::recursive);
  const std::filesystem::path cfg_path = tmp_root / "config.json";
  const std::filesystem::path log_path = tmp_root / "out.jsonl";
  write_runtime_config(cfg_path, pkg_copy.string(), log_path.string());

  // 1. Valid CLI run with --intra-op-threads 2 and --benchmark-out.
  {
    const std::filesystem::path bench_path = tmp_root / "bench.json";
    const auto res = run_cli("--config \"" + cfg_path.string() +
                             "\" --intra-op-threads 2 --duration-sec 1 --benchmark-out \"" +
                             bench_path.string() + "\"");
    EXPECT_EQ(res.exit_code, 0) << res.stderr_output;
    ASSERT_TRUE(std::filesystem::exists(bench_path));
    const auto bench = nlohmann::json::parse(read_file_str(bench_path));
    EXPECT_EQ(bench.at("mode").get<std::string>(), "on");
    EXPECT_TRUE(bench.contains("ocr_calls"));
    EXPECT_TRUE(bench.contains("frames_processed"));
    EXPECT_TRUE(bench.contains("ocr_calls_per_frame"));
    EXPECT_TRUE(bench.contains("cpu_time_sec"));
    EXPECT_TRUE(bench.contains("wall_time_sec"));
    EXPECT_TRUE(bench.contains("stage2_latency_us"));
    EXPECT_TRUE(bench.contains("rss_kb"));
  }

  // 1b. Valid CLI run with --metrics-json and invalid empty --metrics-json.
  {
    const std::filesystem::path metrics_path = tmp_root / "metrics.json";
    const auto res = run_cli("--config \"" + cfg_path.string() +
                             "\" --intra-op-threads 2 --duration-sec 1 --metrics-json \"" +
                             metrics_path.string() + "\"");
    EXPECT_EQ(res.exit_code, 0) << res.stderr_output;
    ASSERT_TRUE(std::filesystem::exists(metrics_path));
    const auto doc = nlohmann::json::parse(read_file_str(metrics_path));

    const auto& run_ctx = doc.at("run_context");
    EXPECT_EQ(run_ctx.at("mode").get<std::string>(), "on");
    EXPECT_EQ(run_ctx.at("backend").get<std::string>(), "onnxruntime");
    EXPECT_TRUE(run_ctx.contains("video_path"));

    const auto& frames = doc.at("frames");
    for (const char* key : {"produced", "processed", "dropped_total", "dropped_pool_exhausted",
                            "dropped_q1_overflow", "dropped_infer_error", "dropped_q2_overflow",
                            "dropped_output_error", "dropped_shutdown"}) {
      EXPECT_TRUE(frames.contains(key)) << "Missing frames." << key;
    }
    EXPECT_TRUE(frames.at("accounting_ok").get<bool>());

    const auto& pool = doc.at("buffer_pool");
    EXPECT_TRUE(pool.contains("capacity"));
    EXPECT_EQ(pool.at("in_use_at_shutdown").get<std::uint64_t>(), 0u);

    EXPECT_TRUE(doc.at("capture").contains("errors"));
    EXPECT_TRUE(doc.at("capture").contains("retries"));

    const auto& rss = doc.at("memory_rss_kb");
    EXPECT_TRUE(rss.contains("start_kb"));
    EXPECT_TRUE(rss.contains("end_kb"));
    EXPECT_TRUE(rss.contains("delta_kb"));

    const auto& queues = doc.at("queues");
    for (const char* qname : {"q1_cap_to_infer", "q2_infer_to_out", "q_log_writer"}) {
      ASSERT_TRUE(queues.contains(qname)) << "Missing queues." << qname;
      const auto& q = queues.at(qname);
      for (const char* qk :
           {"enqueued", "dequeued", "dropped", "depth_final", "depth_peak", "capacity"}) {
        EXPECT_TRUE(q.contains(qk)) << "Missing queues." << qname << "." << qk;
      }
    }

    const auto& alpr = doc.at("alpr");
    for (const char* ak : {"ocr_calls", "ocr_calls_per_frame", "tracks_created",
                           "tracks_confirmed", "tracks_expired", "tracks_dropped_capacity"}) {
      EXPECT_TRUE(alpr.contains(ak)) << "Missing alpr." << ak;
    }

    const auto& lw = doc.at("log_writer");
    for (const char* lk : {"records_written", "records_dropped", "write_errors"}) {
      EXPECT_TRUE(lw.contains(lk)) << "Missing log_writer." << lk;
    }

    EXPECT_TRUE(doc.at("process_timing").contains("cpu_time_sec"));
    EXPECT_TRUE(doc.at("process_timing").contains("wall_time_sec"));

    const auto& lat = doc.at("latency_us");
    for (const char* stage : {"stage1_capture", "stage2_inference", "stage3_output", "end_to_end"}) {
      ASSERT_TRUE(lat.contains(stage)) << "Missing latency_us." << stage;
      const auto& s = lat.at(stage);
      for (const char* sk : {"count", "min_us", "p50_us", "p95_us", "p99_us", "max_us"}) {
        EXPECT_TRUE(s.contains(sk)) << "Missing latency_us." << stage << "." << sk;
      }
    }

    const auto empty_res = run_cli("--config \"" + cfg_path.string() + "\" --metrics-json \"\"");
    EXPECT_EQ(empty_res.exit_code, 1);
    EXPECT_NE(empty_res.stderr_output.find("metrics-json"), std::string::npos);
  }

  // 2. Invalid --intra-op-threads 0 and > INT_MAX fail with exit code 1.
  {
    const auto res = run_cli("--config \"" + cfg_path.string() +
                             "\" --intra-op-threads 0 --duration-sec 1");
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.stderr_output.find("intra-op-threads"), std::string::npos);

    const auto over_res = run_cli("--config \"" + cfg_path.string() +
                                  "\" --intra-op-threads 99999999999 --duration-sec 1");
    EXPECT_EQ(over_res.exit_code, 1);
    EXPECT_NE(over_res.stderr_output.find("intra-op-threads"), std::string::npos);
  }

  // 3. Tamper single byte of detector.onnx -> exit code 2 with checksum error.
  {
    const auto det_path = pkg_copy / "detector.onnx";
    std::string det_bytes = read_file_str(det_path);
    ASSERT_FALSE(det_bytes.empty());
    det_bytes.back() ^= 0x01;
    write_file_str(det_path, det_bytes);

    const auto res = run_cli("--config \"" + cfg_path.string() + "\" --duration-sec 1");
    EXPECT_EQ(res.exit_code, 2);
    EXPECT_NE(res.stderr_output.find("SHA-256"), std::string::npos);
  }

  // Restore clean package copy for manifest tampering checks.
  std::filesystem::remove_all(pkg_copy);
  std::filesystem::copy(golden_dir, pkg_copy, std::filesystem::copy_options::recursive);
  const std::string orig_manifest = read_file_str(pkg_copy / "manifest.json");

  // 4. Unsupported contract major version -> exit code 2.
  {
    std::string bad_ver = orig_manifest;
    const std::string target_ver = "\"contract_version\": \"0.1.0\"";
    const auto pos = bad_ver.find(target_ver);
    ASSERT_NE(pos, std::string::npos);
    bad_ver.replace(pos, target_ver.size(), "\"contract_version\": \"1.0.0\"");
    write_file_str(pkg_copy / "manifest.json", bad_ver);

    const auto res = run_cli("--config \"" + cfg_path.string() + "\" --duration-sec 1");
    EXPECT_EQ(res.exit_code, 2);
    EXPECT_NE(res.stderr_output.find("major"), std::string::npos);
  }

  // 5. Mutated input.shape in manifest.json -> exit code 2 with ONNX graph mismatch.
  {
    std::string bad_shape = orig_manifest;
    const auto pos = bad_shape.find("16");
    ASSERT_NE(pos, std::string::npos);
    // Replace first occurrence of input shape dim [1, 3, 16, 16] safely via exact match.
    const std::string target = "16,\n          16";
    const auto sp_pos = bad_shape.find(target);
    if (sp_pos != std::string::npos) {
      bad_shape.replace(sp_pos, target.size(), "32,\n          16");
    } else {
      // Fallback compact array match.
      const auto arr_pos = bad_shape.find("[1, 3, 16, 16]");
      ASSERT_NE(arr_pos, std::string::npos);
      bad_shape.replace(arr_pos, 14, "[1, 3, 32, 16]");
    }
    write_file_str(pkg_copy / "manifest.json", bad_shape);

    const auto res = run_cli("--config \"" + cfg_path.string() + "\" --duration-sec 1");
    EXPECT_EQ(res.exit_code, 2);
    EXPECT_NE(res.stderr_output.find("mismatch"), std::string::npos);
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(OnnxRuntimeStartupAndPipelineTest,
     AlprInferenceStagePreservesLongUtf8PlateAndZeroHotPathAllocations) {
  // Part A: >15-byte multi-byte UTF-8 plate via FakeBackend + ResultPool with 0 heap allocs.
  {
    model_package::PackageModelEntry det_entry{};
    det_entry.role = model_package::ModelRole::kDetector;
    det_entry.input.tensor = inference::TensorSpec{
        "images", inference::Shape{{1, 3, 16, 16}, 4}, inference::DataType::kFloat32};
    det_entry.input.layout = model_package::TensorLayout::kNchw;
    det_entry.input.color_order = model_package::ColorOrder::kRgb;
    det_entry.input.normalization.mode = model_package::NormalizationMode::kScale;
    det_entry.input.normalization.scale = 1.0f / 255.0f;
    det_entry.input.resize_policy =
        model_package::ResizePolicy{model_package::ResizeMode::kLetterbox, 114u};
    model_package::DetectorOutputSpec det_out{};
    det_out.tensors.push_back(inference::TensorSpec{
        "output0", inference::Shape{{1, 5, 1}, 3}, inference::DataType::kFloat32});
    det_out.box_format = model_package::BoxFormat::kXywh;
    det_out.coords_normalized = true;
    det_out.nms_applied = false;
    det_out.score_semantics = model_package::DetectorScoreSemantics::kClassProb;
    det_entry.detector_output = det_out;
    det_entry.detector_postprocess = model_package::DetectorPostprocessSpec{0.5f, 0.45f};

    model_package::PackageModelEntry ocr_entry{};
    ocr_entry.role = model_package::ModelRole::kOcr;
    ocr_entry.input.tensor = inference::TensorSpec{
        "plate_crop", inference::Shape{{1, 3, 8, 16}, 4}, inference::DataType::kFloat32};
    ocr_entry.input.layout = model_package::TensorLayout::kNchw;
    ocr_entry.input.color_order = model_package::ColorOrder::kRgb;
    ocr_entry.input.normalization.mode = model_package::NormalizationMode::kScale;
    ocr_entry.input.normalization.scale = 1.0f / 255.0f;
    ocr_entry.input.resize_policy =
        model_package::ResizePolicy{model_package::ResizeMode::kStretch, 0u};
    model_package::OcrOutputSpec ocr_out{};
    // Charset indices: 0=<blank>, 1=5, 2=1, 3=Đ, 4=-, 5=2, 6=3, 7=4, 8=V, 9=N, 10=À (11 classes)
    ocr_out.tensors.push_back(inference::TensorSpec{
        "logits", inference::Shape{{1, 16, 11}, 3}, inference::DataType::kFloat32});
    ocr_out.score_semantics = model_package::OcrScoreSemantics::kLogit;
    ocr_entry.ocr_output = ocr_out;
    model_package::OcrPostprocessSpec ocr_post{};
    ocr_post.charset_file = "charset.txt";
    ocr_post.blank_token_index = 0u;
    ocr_post.decoding = model_package::OcrDecodingMode::kCtcGreedy;
    ocr_post.charset = {"<blank>", "5", "1", "Đ", "-", "2", "3", "4", "V", "N", "À"};
    ocr_entry.ocr_postprocess = ocr_post;

    const std::vector<float> det_tensor = {0.5f, 0.5f, 0.5f, 0.4f, 0.95f};
    std::vector<std::uint8_t> det_bytes(det_tensor.size() * sizeof(float));
    std::memcpy(det_bytes.data(), det_tensor.data(), det_bytes.size());
    backends::FakeBackendConfig det_cfg{};
    det_cfg.raw_frames = {{ {det_bytes} }};
    auto det_be = std::make_unique<backends::FakeBackend>(std::move(det_cfg));
    inference::ModelSpec det_spec{};
    det_spec.model_path = "fake://0.1.0";
    det_spec.input = det_entry.input.tensor;
    det_spec.outputs = det_entry.detector_output->tensors;
    ASSERT_TRUE(det_be->load(det_spec).ok());

    // Target sequence: "51Đ-12345-VN-ĐÀ" (15 chars, 18 UTF-8 bytes > 15B SSO threshold).
    const std::size_t seq[16] = {1, 2, 3, 4, 2, 5, 6, 7, 1, 4, 8, 9, 4, 3, 10, 0};
    std::vector<float> ocr_tensor(16u * 11u, -5.0f);
    for (std::size_t t = 0; t < 16u; ++t) {
      ocr_tensor[t * 11u + seq[t]] = 8.0f;
    }
    std::vector<std::uint8_t> ocr_bytes(ocr_tensor.size() * sizeof(float));
    std::memcpy(ocr_bytes.data(), ocr_tensor.data(), ocr_bytes.size());
    backends::FakeBackendConfig ocr_cfg{};
    ocr_cfg.raw_frames = {{ {ocr_bytes} }};
    auto ocr_be = std::make_unique<backends::FakeBackend>(std::move(ocr_cfg));
    inference::ModelSpec ocr_spec{};
    ocr_spec.model_path = "fake://0.1.0";
    ocr_spec.input = ocr_entry.input.tensor;
    ocr_spec.outputs = ocr_entry.ocr_output->tensors;
    ASSERT_TRUE(ocr_be->load(ocr_spec).ok());

    vision::AlprInferenceStage stage;
    std::string err;
    ASSERT_TRUE(stage.initialize(det_entry, std::move(det_be),
                                 ocr_entry, std::move(ocr_be),
                                 vision::AlprInferenceStageConfig{64u, 64u, 0.0f}, &err)) << err;

    core::FrameBufferPool frame_pool(2u, 64u, 64u, pipeline::PixelFormat::kBGR8);
    core::ResultPool result_pool(2u, 4u);
    stage.attach_result_pool(&result_pool);

    auto fb = frame_pool.acquire();
    ASSERT_TRUE(fb.has_value());
    pipeline::Frame frame{};
    frame.buffer = *fb;
    frame.width = 64u;
    frame.height = 64u;
    frame.pixel_format = pipeline::PixelFormat::kBGR8;

    // Warm call + release.
    {
      auto res = result_pool.acquire();
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(stage.process(frame, *res));
      ASSERT_EQ(res->ocr_results.size(), 1u);
      ASSERT_TRUE(res->ocr_results[0].has_value());
      EXPECT_EQ(res->ocr_results[0]->text, "51Đ-12345-VN-ĐÀ");
      EXPECT_EQ(res->ocr_results[0]->text.size(), 18u);
      result_pool.release(std::move(*res));
    }

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
    warmup_backtrace();
    g_hot_allocs.store(0, std::memory_order_relaxed);
    g_ort_internal_allocs.store(0, std::memory_order_relaxed);
    g_trap_allocs.store(true, std::memory_order_release);
#endif
    bool all_ok = true;
    for (int i = 0; i < 20; ++i) {
      auto res = result_pool.acquire();
      if (!res.has_value() || !stage.process(frame, *res) ||
          res->ocr_results.size() != 1u || !res->ocr_results[0].has_value() ||
          res->ocr_results[0]->text != "51Đ-12345-VN-ĐÀ") {
        all_ok = false;
      }
      if (res.has_value()) {
        result_pool.release(std::move(*res));
      }
    }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
    g_trap_allocs.store(false, std::memory_order_release);
    EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
    EXPECT_EQ(g_ort_internal_allocs.load(std::memory_order_relaxed), 0u);
#endif
    EXPECT_TRUE(all_ok);
    EXPECT_TRUE(frame_pool.release(frame.buffer));
  }

  // Part B: Verify 0 engine/vision/backend allocations in AlprInferenceStage::process() with real ORT.
  const std::string pkg_dir = resolve_golden_fixture_dir();
  if (!pkg_dir.empty() && std::filesystem::exists(pkg_dir)) {
    const auto pkg_res = model_package::load_model_package(pkg_dir, true);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.status.message;
    const auto& pkg = *pkg_res.package;
    const auto* det_entry = model_package::find_model_entry(
        pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
    const auto* ocr_entry = model_package::find_model_entry(
        pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
    ASSERT_NE(det_entry, nullptr);
    ASSERT_NE(ocr_entry, nullptr);

    backends::OnnxRuntimeBackendConfig ort_cfg{};
    ort_cfg.intra_op_threads = 1;
    auto det_be = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
    ASSERT_TRUE(det_be->load(model_package::to_model_spec(*det_entry)).ok());
    auto ocr_be = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
    ASSERT_TRUE(ocr_be->load(model_package::to_model_spec(*ocr_entry)).ok());

    vision::AlprInferenceStage stage;
    std::string err;
    ASSERT_TRUE(stage.initialize(*det_entry, std::move(det_be),
                                 *ocr_entry, std::move(ocr_be),
                                 vision::AlprInferenceStageConfig{160u, 120u, 0.0f}, &err)) << err;

    core::FrameBufferPool frame_pool(2u, 160u, 120u, pipeline::PixelFormat::kBGR8);
    core::ResultPool result_pool(2u, core::ResultPool::kDefaultMaxDetectionsPerFrame);
    stage.attach_result_pool(&result_pool);

    auto fb = frame_pool.acquire();
    ASSERT_TRUE(fb.has_value());
    pipeline::Frame frame{};
    frame.buffer = *fb;
    frame.width = 160u;
    frame.height = 120u;
    frame.pixel_format = pipeline::PixelFormat::kBGR8;

    // Warm call.
    {
      auto res = result_pool.acquire();
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(stage.process(frame, *res));
      result_pool.release(std::move(*res));
    }

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
    warmup_backtrace();
    g_hot_allocs.store(0, std::memory_order_relaxed);
    g_ort_internal_allocs.store(0, std::memory_order_relaxed);
    g_trap_allocs.store(true, std::memory_order_release);
#endif
    bool all_ok = true;
    for (int i = 0; i < 10; ++i) {
      auto res = result_pool.acquire();
      if (!res.has_value() || !stage.process(frame, *res)) {
        all_ok = false;
      }
      if (res.has_value()) {
        result_pool.release(std::move(*res));
      }
    }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
    g_trap_allocs.store(false, std::memory_order_release);
    EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
    EXPECT_TRUE(all_ok);
    EXPECT_TRUE(frame_pool.release(frame.buffer));
  }
}

namespace {

class FiniteTestSource final : public core::IFrameSource {
 public:
  FiniteTestSource(std::uint64_t total_frames, std::uint32_t width, std::uint32_t height)
      : total_frames_(total_frames), width_(width), height_(height) {}

  core::FrameProduceStatus produce(core::FrameBufferPool& pool,
                                     const std::atomic<bool>& stop_requested,
                                     pipeline::Frame& out_frame) noexcept override {
    if (stop_requested.load(std::memory_order_acquire)) {
      return core::FrameProduceStatus::kStopped;
    }
    if (seq_ >= total_frames_) {
      return core::FrameProduceStatus::kEndOfStream;
    }
    auto handle = pool.acquire();
    if (!handle.has_value()) {
      return core::FrameProduceStatus::kPoolExhausted;
    }
    out_frame.buffer = *handle;
    out_frame.seq_no = seq_++;
    out_frame.capture_ts_monotonic_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    out_frame.width = width_;
    out_frame.height = height_;
    out_frame.pixel_format = pipeline::PixelFormat::kBGR8;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return core::FrameProduceStatus::kProduced;
  }

  void notify_stop() noexcept override {}

 private:
  std::uint64_t total_frames_;
  std::uint32_t width_;
  std::uint32_t height_;
  std::uint64_t seq_ = 0;
};

}  // namespace

TEST(OnnxRuntimeStartupAndPipelineTest,
     GatedVsUngatedModesPreserveOffParityDeduplicateTracksAndEmitSchemaValidJsonl) {
  model_package::PackageModelEntry det_entry{};
  det_entry.role = model_package::ModelRole::kDetector;
  det_entry.input.tensor = inference::TensorSpec{
      "images", inference::Shape{{1, 3, 16, 16}, 4}, inference::DataType::kFloat32};
  det_entry.input.layout = model_package::TensorLayout::kNchw;
  det_entry.input.color_order = model_package::ColorOrder::kRgb;
  det_entry.input.normalization.mode = model_package::NormalizationMode::kScale;
  det_entry.input.normalization.scale = 1.0f / 255.0f;
  det_entry.input.resize_policy =
      model_package::ResizePolicy{model_package::ResizeMode::kLetterbox, 114u};
  model_package::DetectorOutputSpec det_out{};
  det_out.tensors.push_back(inference::TensorSpec{
      "output0", inference::Shape{{1, 5, 1}, 3}, inference::DataType::kFloat32});
  det_out.box_format = model_package::BoxFormat::kXywh;
  det_out.coords_normalized = true;
  det_out.nms_applied = false;
  det_out.score_semantics = model_package::DetectorScoreSemantics::kClassProb;
  det_entry.detector_output = det_out;
  det_entry.detector_postprocess = model_package::DetectorPostprocessSpec{0.5f, 0.45f};

  model_package::PackageModelEntry ocr_entry{};
  ocr_entry.role = model_package::ModelRole::kOcr;
  ocr_entry.input.tensor = inference::TensorSpec{
      "plate_crop", inference::Shape{{1, 3, 8, 16}, 4}, inference::DataType::kFloat32};
  ocr_entry.input.layout = model_package::TensorLayout::kNchw;
  ocr_entry.input.color_order = model_package::ColorOrder::kRgb;
  ocr_entry.input.normalization.mode = model_package::NormalizationMode::kScale;
  ocr_entry.input.normalization.scale = 1.0f / 255.0f;
  ocr_entry.input.resize_policy =
      model_package::ResizePolicy{model_package::ResizeMode::kStretch, 0u};
  model_package::OcrOutputSpec ocr_out{};
  ocr_out.tensors.push_back(inference::TensorSpec{
      "logits", inference::Shape{{1, 8, 7}, 3}, inference::DataType::kFloat32});
  ocr_out.score_semantics = model_package::OcrScoreSemantics::kLogit;
  ocr_entry.ocr_output = ocr_out;
  model_package::OcrPostprocessSpec ocr_post{};
  ocr_post.charset_file = "charset.txt";
  ocr_post.blank_token_index = 0u;
  ocr_post.decoding = model_package::OcrDecodingMode::kCtcGreedy;
  ocr_post.charset = {"<blank>", "5", "1", "A", "-", "2", "3"};
  ocr_entry.ocr_postprocess = ocr_post;

  const std::vector<float> det_vals = {0.5f, 0.5f, 0.5f, 0.4f, 0.95f};
  std::vector<std::uint8_t> det_bytes(det_vals.size() * sizeof(float));
  std::memcpy(det_bytes.data(), det_vals.data(), det_bytes.size());

  const std::size_t seq[8] = {1, 2, 3, 4, 2, 5, 6, 0};
  std::vector<float> ocr_logits(8u * 7u, -5.0f);
  for (std::size_t t = 0; t < 8u; ++t) {
    ocr_logits[t * 7u + seq[t]] = 8.0f;
  }
  std::vector<std::uint8_t> ocr_bytes(ocr_logits.size() * sizeof(float));
  std::memcpy(ocr_bytes.data(), ocr_logits.data(), ocr_bytes.size());

  auto run_pipeline_mode = [&](bool gating_on, const std::filesystem::path& log_path) {
    backends::FakeBackendConfig det_cfg{};
    det_cfg.raw_frames = {{{det_bytes}}};
    auto det_be = std::make_unique<backends::FakeBackend>(std::move(det_cfg));
    inference::ModelSpec det_spec{};
    det_spec.model_path = "fake://0.1.0";
    det_spec.input = det_entry.input.tensor;
    det_spec.outputs = det_entry.detector_output->tensors;
    EXPECT_TRUE(det_be->load(det_spec).ok());

    backends::FakeBackendConfig ocr_cfg{};
    ocr_cfg.raw_frames = {{{ocr_bytes}}};
    auto ocr_be = std::make_unique<backends::FakeBackend>(std::move(ocr_cfg));
    inference::ModelSpec ocr_spec{};
    ocr_spec.model_path = "fake://0.1.0";
    ocr_spec.input = ocr_entry.input.tensor;
    ocr_spec.outputs = ocr_entry.ocr_output->tensors;
    EXPECT_TRUE(ocr_be->load(ocr_spec).ok());

    auto stage = std::make_unique<vision::AlprInferenceStage>();
    vision::AlprInferenceStageConfig scfg{};
    scfg.max_src_width = 64u;
    scfg.max_src_height = 64u;
    scfg.ocr_conf_threshold = 0.6f;
    scfg.ocr_gating_enabled = gating_on;
    scfg.ocr_max_retries = 3u;
    scfg.tracker = tracker::TrackerConfig{64, 3, 15, 0.3f};
    EXPECT_TRUE(stage->initialize(det_entry, std::move(det_be), ocr_entry, std::move(ocr_be), scfg));

    std::remove(log_path.c_str());
    io::log_writer::AsyncLogWriterConfig lw_cfg{};
    lw_cfg.file.path = log_path.string();
    lw_cfg.queue_capacity = 32u;
    lw_cfg.gated_mode = gating_on;
    lw_cfg.pin_thread = false;
    lw_cfg.model_package_version = "0.1.0";
    lw_cfg.backend_name = "fake";
    auto sink = std::make_unique<io::log_writer::AsyncLogWriter>(std::move(lw_cfg));

    std::promise<void> eos_promise;
    auto eos_future = eos_promise.get_future();

    core::PipelineOptions opts{};
    opts.width = 64u;
    opts.height = 64u;
    opts.fps = 30.0;
    opts.pixel_format = pipeline::PixelFormat::kBGR8;
    opts.buffer_pool_size = 16u;
    opts.q1_capacity = 4u;
    opts.q2_capacity = 4u;
    opts.pin_threads = false;
    opts.model_package_version = "0.1.0";
    opts.backend_name = "fake";
    opts.on_capture_eos = [&eos_promise]() { eos_promise.set_value(); };

    auto src = std::make_unique<FiniteTestSource>(20u, 64u, 64u);
    core::Pipeline pipeline(opts, std::move(src), std::move(stage), std::move(sink));
    pipeline.start();
    EXPECT_EQ(eos_future.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    pipeline.stop();
    return pipeline.collect_metrics();
  };

  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_gating_parity";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const std::filesystem::path off_log = tmp_dir / "off.jsonl";
  const std::filesystem::path on_log = tmp_dir / "on.jsonl";
  const auto off_metrics = run_pipeline_mode(false, off_log);
  const auto on_metrics = run_pipeline_mode(true, on_log);

  EXPECT_EQ(off_metrics.frames_produced, 20u);
  EXPECT_EQ(off_metrics.frames_processed, 20u);
  EXPECT_EQ(off_metrics.ocr_calls, 20u);
  EXPECT_EQ(off_metrics.log_records_written, 20u);
  EXPECT_TRUE(off_metrics.accounting_ok());
  EXPECT_EQ(off_metrics.pool_in_use_at_shutdown, 0u);

  EXPECT_EQ(on_metrics.frames_produced, 20u);
  EXPECT_EQ(on_metrics.frames_processed, 20u);
  EXPECT_EQ(on_metrics.ocr_calls, 1u);
  EXPECT_LT(static_cast<double>(on_metrics.ocr_calls) /
                static_cast<double>(on_metrics.frames_processed),
            0.1);
  EXPECT_EQ(on_metrics.log_records_written, 1u);
  EXPECT_TRUE(on_metrics.accounting_ok());
  EXPECT_EQ(on_metrics.pool_in_use_at_shutdown, 0u);

#ifdef EDGEALPR_SOURCE_DIR
  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));
  for (const auto& p : {off_log, on_log}) {
    std::ifstream ifs(p);
    std::string line;
    std::size_t count = 0;
    while (std::getline(ifs, line)) {
      if (line.empty()) {
        continue;
      }
      std::string err;
      EXPECT_TRUE(validator.validate_line(line, &err)) << err << " file=" << p;
      ++count;
    }
    EXPECT_EQ(count, p == off_log ? 20u : 1u);
  }
#endif

  std::filesystem::remove_all(tmp_dir);
}

}  // namespace edgealpr::integration::testing
