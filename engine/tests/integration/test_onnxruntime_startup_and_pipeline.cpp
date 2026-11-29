#include <gtest/gtest.h>
#include <sys/wait.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

#include "edgealpr/backends/onnxruntime_backend.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/synthetic_source.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/model_package/sha256.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"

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

  // 1. Valid CLI run with --intra-op-threads 2.
  {
    const auto res = run_cli("--config \"" + cfg_path.string() +
                             "\" --intra-op-threads 2 --duration-sec 1");
    EXPECT_EQ(res.exit_code, 0) << res.stderr_output;
  }

  // 2. Invalid --intra-op-threads 0 fails with exit code 1.
  {
    const auto res = run_cli("--config \"" + cfg_path.string() +
                             "\" --intra-op-threads 0 --duration-sec 1");
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.stderr_output.find("intra-op-threads"), std::string::npos);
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

}  // namespace edgealpr::integration::testing
