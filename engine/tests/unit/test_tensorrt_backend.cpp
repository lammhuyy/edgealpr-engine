#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "edgealpr/backends/tensorrt_backend.hpp"
#include "edgealpr/model_package/package_loader.hpp"

namespace edgealpr::backends::testing {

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

model_package::LoadedModelPackage load_golden_or_skip() {
  const std::string dir = resolve_golden_fixture_dir();
  if (dir.empty() || !std::filesystem::exists(dir)) {
    return {};
  }
  auto res = model_package::load_model_package(dir);
  EXPECT_TRUE(res.ok()) << res.status.message;
  if (!res.ok()) {
    return {};
  }
  return std::move(*res.package);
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

}  // namespace

TEST(TensorRtBackendTest, RejectsInvalidConfigGpuIndexAndPreLoadInfer) {
  {
    TensorRtBackendConfig cfg{};
    cfg.gpu_index = -1;
    TensorRtBackend backend(cfg);
    inference::ModelSpec spec{};
    spec.model_path = "/tmp/does_not_matter.onnx";
    const auto st = backend.load(spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kInvalidArgument);
  }
  {
    TensorRtBackendConfig cfg{};
    cfg.fixed_dynamic_batch = 0;
    TensorRtBackend backend(cfg);
    inference::ModelSpec spec{};
    spec.model_path = "/tmp/does_not_matter.onnx";
    const auto st = backend.load(spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kInvalidArgument);
  }
  {
    TensorRtBackend backend;
    std::vector<float> dummy(16, 0.0f);
    inference::TensorView view{
        dummy.data(), dummy.size() * sizeof(float),
        inference::Shape{{1, 3, 16, 16}, 4}, inference::DataType::kFloat32, "images"};
    const auto res = backend.infer(view);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kNotLoaded);
  }
}

TEST(TensorRtBackendTest, RejectsOutOfRangeGpuIndexAndUnsupportedInt8Precision) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);

  TempDirGuard cache_dir("trt_unit_bad_gpu");

  {
    TensorRtBackendConfig cfg{};
    cfg.gpu_index = 99;
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    const auto st = backend.load(spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kInvalidArgument);
    EXPECT_NE(st.message.find("gpu_index"), std::string::npos);
  }

  {
    TensorRtBackendConfig cfg{};
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.precision = inference::Precision::kInt8;
    const auto st = backend.load(spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kUnsupported);
  }
}

TEST(TensorRtBackendTest, RejectsMissingFileChecksumAndOnnxGraphMismatches) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);

  TempDirGuard cache_dir("trt_unit_neg");
  TensorRtBackendConfig cfg{};
  cfg.cache_dir = cache_dir.path().string();

  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.model_path = pkg.package_dir + "/missing.onnx";
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kFileNotFound);
  }

  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.expected_sha256[0] = (spec.expected_sha256[0] == '0') ? '1' : '0';
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kChecksumMismatch);

    std::vector<float> buf(3u * 16u * 16u, 0.5f);
    const auto infer_res = backend.infer(inference::TensorView{
        buf.data(), buf.size() * sizeof(float), det->input.tensor.shape,
        inference::DataType::kFloat32, "images"});
    EXPECT_EQ(infer_res.status.code, inference::StatusCode::kNotLoaded);
  }

  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.input.name = "wrong_input";
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kShapeMismatch);
  }
  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.outputs[0].name = "wrong_output";
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kShapeMismatch);
  }
  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.input.shape.dims[2] = 32;
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kShapeMismatch);
  }
  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.input.dtype = inference::DataType::kUInt8;
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kDTypeMismatch);
  }
  {
    TensorRtBackend backend(cfg);
    auto spec = model_package::to_model_spec(*det);
    spec.outputs[0].dtype = inference::DataType::kInt32;
    EXPECT_EQ(backend.load(spec).code, inference::StatusCode::kDTypeMismatch);
  }
}

TEST(TensorRtBackendTest, ExecutesFp32Fp16FixedDynamicBatchAndSingleThreadAffinity) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  const auto* ocr = model_package::find_model_entry(
      pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);
  ASSERT_NE(ocr, nullptr);

  TempDirGuard cache_dir("trt_unit_exec");

  for (const auto prec : {inference::Precision::kFp32, inference::Precision::kFp16}) {
    std::thread worker([&]() {
      TensorRtBackendConfig cfg{};
      cfg.gpu_index = 0;
      cfg.cache_dir = cache_dir.path().string();
      TensorRtBackend backend(cfg);

      auto spec = model_package::to_model_spec(*det);
      spec.precision = prec;
      const auto st = backend.load(spec);
      ASSERT_TRUE(st.ok()) << st.message;

      const auto info = backend.info();
      EXPECT_EQ(info.backend_name, "tensorrt");
      EXPECT_EQ(info.device, "cuda:0");
      EXPECT_EQ(info.precision, prec);

      std::vector<float> buf(1u * 3u * 16u * 16u, 0.25f);
      const inference::TensorView input{
          buf.data(), buf.size() * sizeof(float), spec.input.shape,
          inference::DataType::kFloat32, "images"};
      const auto r1 = backend.infer(input);
      ASSERT_TRUE(r1.ok()) << r1.status.message;
      ASSERT_EQ(r1.value->count, 1u);
      EXPECT_EQ(r1.value->tensors[0].shape.dims[0], 1);
      EXPECT_EQ(r1.value->tensors[0].shape.dims[1], 5);
      EXPECT_EQ(r1.value->tensors[0].shape.dims[2], 16);

      const std::vector<std::uint8_t> first(
          static_cast<const std::uint8_t*>(r1.value->tensors[0].data),
          static_cast<const std::uint8_t*>(r1.value->tensors[0].data) +
              r1.value->tensors[0].byte_size);
      const auto r2 = backend.infer(input);
      ASSERT_TRUE(r2.ok()) << r2.status.message;
      EXPECT_EQ(std::memcmp(r2.value->tensors[0].data, first.data(), first.size()), 0);
    });
    worker.join();
  }

  // OCR dynamic batch axis fixed to configured size (batch=2) rejects mismatched batch (batch=1).
  {
    TensorRtBackendConfig cfg{};
    cfg.gpu_index = 0;
    cfg.cache_dir = cache_dir.path().string();
    cfg.fixed_dynamic_batch = 2;
    TensorRtBackend ocr_backend(cfg);

    const auto ocr_spec = model_package::to_model_spec(*ocr);
    const auto st = ocr_backend.load(ocr_spec);
    ASSERT_TRUE(st.ok()) << st.message;

    std::vector<float> ok_buf(2u * 3u * 8u * 16u, 0.1f);
    const inference::Shape ok_shape{{2, 3, 8, 16}, 4};
    const auto ok_res = ocr_backend.infer(inference::TensorView{
        ok_buf.data(), ok_buf.size() * sizeof(float), ok_shape,
        inference::DataType::kFloat32, "plate_crop"});
    ASSERT_TRUE(ok_res.ok()) << ok_res.status.message;
    EXPECT_EQ(ok_res.value->tensors[0].shape.dims[0], 2);
    EXPECT_EQ(ok_res.value->tensors[0].shape.dims[1], 4);
    EXPECT_EQ(ok_res.value->tensors[0].shape.dims[2], 12);

    std::vector<float> bad_buf(1u * 3u * 8u * 16u, 0.1f);
    const inference::Shape bad_shape{{1, 3, 8, 16}, 4};
    const auto bad_res = ocr_backend.infer(inference::TensorView{
        bad_buf.data(), bad_buf.size() * sizeof(float), bad_shape,
        inference::DataType::kFloat32, "plate_crop"});
    EXPECT_FALSE(bad_res.ok());
    EXPECT_EQ(bad_res.status.code, inference::StatusCode::kShapeMismatch);
  }
}

TEST(TensorRtBackendTest, EngineCacheHitMissCorruptStaleAndPackageIsolation) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  const auto* ocr = model_package::find_model_entry(
      pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);
  ASSERT_NE(ocr, nullptr);

  TempDirGuard cache_dir("trt_unit_cache");
  const auto det_spec = model_package::to_model_spec(*det);

  std::vector<float> in_buf(1u * 3u * 16u * 16u, 0.35f);
  const inference::TensorView input{
      in_buf.data(), in_buf.size() * sizeof(float), det_spec.input.shape,
      inference::DataType::kFloat32, "images"};

  std::string fp32_cache_file;
  std::vector<std::uint8_t> cold_output;

  // 1. Cold build populates local cache outside model package.
  {
    TensorRtBackendConfig cfg{};
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend backend(cfg);
    ASSERT_TRUE(backend.load(det_spec).ok());
    EXPECT_FALSE(backend.loaded_from_cache());
    fp32_cache_file = backend.resolved_cache_path();
    ASSERT_FALSE(fp32_cache_file.empty());
    EXPECT_TRUE(std::filesystem::exists(fp32_cache_file));

    const auto res = backend.infer(input);
    ASSERT_TRUE(res.ok());
    const auto* ptr = static_cast<const std::uint8_t*>(res.value->tensors[0].data);
    cold_output.assign(ptr, ptr + res.value->tensors[0].byte_size);
  }

  // Confirm zero .engine/.plan files were created inside model package directory.
  for (const auto& entry : std::filesystem::recursive_directory_iterator(pkg.package_dir)) {
    const auto ext = entry.path().extension().string();
    EXPECT_NE(ext, ".engine");
    EXPECT_NE(ext, ".plan");
  }

  // 2. Warm hit skips build and yields identical output bytes.
  {
    TensorRtBackendConfig cfg{};
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend backend(cfg);
    ASSERT_TRUE(backend.load(det_spec).ok());
    EXPECT_TRUE(backend.loaded_from_cache());
    EXPECT_EQ(backend.resolved_cache_path(), fp32_cache_file);

    const auto res = backend.infer(input);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value->tensors[0].byte_size, cold_output.size());
    EXPECT_EQ(std::memcmp(res.value->tensors[0].data, cold_output.data(), cold_output.size()), 0);
  }

  // 3. FP16 uses distinct cache key/file in same cache_dir.
  {
    TensorRtBackendConfig cfg{};
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend backend(cfg);
    auto fp16_spec = det_spec;
    fp16_spec.precision = inference::Precision::kFp16;
    ASSERT_TRUE(backend.load(fp16_spec).ok());
    EXPECT_FALSE(backend.loaded_from_cache());
    EXPECT_NE(backend.resolved_cache_path(), fp32_cache_file);
  }

  // 4. Corrupt payload byte -> self-healing rebuild -> subsequent hit succeeds.
  {
    std::ifstream ifs(fp32_cache_file, std::ios::in | std::ios::binary);
    ASSERT_TRUE(ifs.is_open());
    std::vector<char> raw((std::istreambuf_iterator<char>(ifs)),
                          std::istreambuf_iterator<char>());
    ifs.close();
    ASSERT_GT(raw.size(), 100u);
    raw[raw.size() - 10u] ^= static_cast<char>(0xFF);
    std::ofstream ofs(fp32_cache_file, std::ios::out | std::ios::binary | std::ios::trunc);
    ofs.write(raw.data(), static_cast<std::streamsize>(raw.size()));
    ofs.close();

    TensorRtBackendConfig cfg{};
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend rebuild_backend(cfg);
    ASSERT_TRUE(rebuild_backend.load(det_spec).ok());
    EXPECT_FALSE(rebuild_backend.loaded_from_cache());

    TensorRtBackend hit_backend(cfg);
    ASSERT_TRUE(hit_backend.load(det_spec).ok());
    EXPECT_TRUE(hit_backend.loaded_from_cache());
  }

  // 5. Truncated cache file -> self-healing rebuild.
  {
    std::ofstream ofs(fp32_cache_file, std::ios::out | std::ios::binary | std::ios::trunc);
    ofs << "EALPRTRT";
    ofs.close();

    TensorRtBackendConfig cfg{};
    cfg.cache_dir = cache_dir.path().string();
    TensorRtBackend backend(cfg);
    ASSERT_TRUE(backend.load(det_spec).ok());
    EXPECT_FALSE(backend.loaded_from_cache());
  }

  // 6. Stale key mismatch (e.g. OCR fixed_dynamic_batch=1 vs 2) -> separate cache key, no collision.
  {
    const auto ocr_spec = model_package::to_model_spec(*ocr);
    TensorRtBackendConfig cfg1{};
    cfg1.cache_dir = cache_dir.path().string();
    cfg1.fixed_dynamic_batch = 1;
    TensorRtBackend b1(cfg1);
    ASSERT_TRUE(b1.load(ocr_spec).ok());

    TensorRtBackendConfig cfg2{};
    cfg2.cache_dir = cache_dir.path().string();
    cfg2.fixed_dynamic_batch = 2;
    TensorRtBackend b2(cfg2);
    ASSERT_TRUE(b2.load(ocr_spec).ok());
    EXPECT_FALSE(b2.loaded_from_cache());
    EXPECT_NE(b1.resolved_cache_path(), b2.resolved_cache_path());
  }

  // 7. Reject cache_dir inside model package directory.
  {
    TensorRtBackendConfig cfg{};
    cfg.cache_dir = pkg.package_dir + "/trt_cache";
    TensorRtBackend backend(cfg);
    const auto st = backend.load(det_spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kInvalidArgument);
    EXPECT_FALSE(std::filesystem::exists(cfg.cache_dir));
  }
}

}  // namespace edgealpr::backends::testing
