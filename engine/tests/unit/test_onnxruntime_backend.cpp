#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "edgealpr/backends/onnxruntime_backend.hpp"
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

}  // namespace

TEST(OnnxRuntimeBackendTest, RejectsInvalidConfigAndPreLoadInfer) {
  {
    OnnxRuntimeBackendConfig cfg{};
    cfg.intra_op_threads = 0;
    OnnxRuntimeBackend backend(cfg);
    inference::ModelSpec spec{};
    spec.model_path = "/tmp/does_not_matter.onnx";
    const auto st = backend.load(spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kInvalidArgument);
  }
  {
    OnnxRuntimeBackendConfig cfg{};
    cfg.max_dynamic_batch = 0;
    OnnxRuntimeBackend backend(cfg);
    inference::ModelSpec spec{};
    spec.model_path = "/tmp/does_not_matter.onnx";
    const auto st = backend.load(spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kInvalidArgument);
  }
  {
    OnnxRuntimeBackend backend;
    std::vector<float> dummy(16, 0.0f);
    inference::TensorView view{
        dummy.data(), dummy.size() * sizeof(float),
        inference::Shape{{1, 3, 16, 16}, 4}, inference::DataType::kFloat32, "images"};
    const auto res = backend.infer(view);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kNotLoaded);
  }
}

TEST(OnnxRuntimeBackendTest, RejectsMissingFileAndChecksumMismatchLeavingUnloaded) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det =
      model_package::find_model_entry(pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);

  {
    OnnxRuntimeBackend backend;
    auto missing_spec = model_package::to_model_spec(*det);
    missing_spec.model_path = pkg.package_dir + "/non_existent_model.onnx";
    const auto st = backend.load(missing_spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kFileNotFound);
  }

  {
    OnnxRuntimeBackend backend;
    auto bad_sha_spec = model_package::to_model_spec(*det);
    bad_sha_spec.expected_sha256[0] = (bad_sha_spec.expected_sha256[0] == '0') ? '1' : '0';
    const auto st = backend.load(bad_sha_spec);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.code, inference::StatusCode::kChecksumMismatch);

    std::vector<float> buf(3u * 16u * 16u, 0.5f);
    const auto res = backend.infer(inference::TensorView{
        buf.data(), buf.size() * sizeof(float), det->input.tensor.shape,
        inference::DataType::kFloat32, "images"});
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kNotLoaded);
  }
}

TEST(OnnxRuntimeBackendTest, RejectsOnnxGraphNameShapeAndDTypeMismatches) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det =
      model_package::find_model_entry(pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);

  // Wrong input tensor name.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.input.name = "wrong_input";
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kShapeMismatch);
  }
  // Wrong output tensor name.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.outputs[0].name = "wrong_output";
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kShapeMismatch);
  }
  // Wrong input static dim.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.input.shape.dims[2] = 32;
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kShapeMismatch);
  }
  // Wrong input rank.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.input.shape = inference::Shape{{1, 3, 256}, 3};
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kShapeMismatch);
  }
  // Wrong output static dim.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.outputs[0].shape.dims[2] = 32;
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kShapeMismatch);
  }
  // Wrong input dtype.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.input.dtype = inference::DataType::kUInt8;
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kDTypeMismatch);
  }
  // Wrong output dtype.
  {
    OnnxRuntimeBackend backend;
    auto spec = model_package::to_model_spec(*det);
    spec.outputs[0].dtype = inference::DataType::kInt32;
    const auto st = backend.load(spec);
    EXPECT_EQ(st.code, inference::StatusCode::kDTypeMismatch);
  }
}

TEST(OnnxRuntimeBackendTest, ExecutesDetectorAndDynamicBatchOcrWithConfigurableThreads) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }

  const auto* det =
      model_package::find_model_entry(pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  const auto* ocr =
      model_package::find_model_entry(pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);
  ASSERT_NE(ocr, nullptr);

  // Test configurable intra_op_threads values on detector.
  for (const int threads : {1, 2, 4}) {
    OnnxRuntimeBackendConfig cfg{};
    cfg.intra_op_threads = threads;
    OnnxRuntimeBackend backend(cfg);
    const auto det_spec = model_package::to_model_spec(*det);
    ASSERT_TRUE(backend.load(det_spec).ok());

    const auto info = backend.info();
    EXPECT_EQ(info.backend_name, "onnxruntime");
    EXPECT_EQ(info.device, "cpu");
    EXPECT_EQ(info.precision, inference::Precision::kFp32);

    std::vector<float> input_data(1u * 3u * 16u * 16u, 0.25f);
    const inference::TensorView input_view{
        input_data.data(), input_data.size() * sizeof(float),
        det_spec.input.shape, inference::DataType::kFloat32, "images"};
    const auto r1 = backend.infer(input_view);
    ASSERT_TRUE(r1.ok()) << r1.status.message;
    ASSERT_EQ(r1.value->count, 1u);
    EXPECT_EQ(r1.value->tensors[0].shape.rank, 3u);
    EXPECT_EQ(r1.value->tensors[0].shape.dims[0], 1);
    EXPECT_EQ(r1.value->tensors[0].shape.dims[1], 5);
    EXPECT_EQ(r1.value->tensors[0].shape.dims[2], 16);

    const std::vector<std::uint8_t> first_bytes(
        static_cast<const std::uint8_t*>(r1.value->tensors[0].data),
        static_cast<const std::uint8_t*>(r1.value->tensors[0].data) +
            r1.value->tensors[0].byte_size);

    const auto r2 = backend.infer(input_view);
    ASSERT_TRUE(r2.ok()) << r2.status.message;
    EXPECT_EQ(std::memcmp(r2.value->tensors[0].data, first_bytes.data(), first_bytes.size()), 0);
  }

  // Dynamic batch OCR: supports batch=1 and batch=2, rejects batch > max_dynamic_batch.
  OnnxRuntimeBackendConfig ocr_cfg{};
  ocr_cfg.max_dynamic_batch = 4;
  OnnxRuntimeBackend ocr_backend(ocr_cfg);
  const auto ocr_spec = model_package::to_model_spec(*ocr);
  ASSERT_TRUE(ocr_backend.load(ocr_spec).ok());
  EXPECT_EQ(ocr_backend.input_shape().dims[0], -1);

  for (const std::int64_t batch : {1, 2}) {
    const std::size_t elems = static_cast<std::size_t>(batch) * 3u * 8u * 16u;
    std::vector<float> buf(elems, 0.1f);
    const inference::Shape concrete{{batch, 3, 8, 16}, 4};
    const auto res = ocr_backend.infer(inference::TensorView{
        buf.data(), buf.size() * sizeof(float), concrete,
        inference::DataType::kFloat32, "plate_crop"});
    ASSERT_TRUE(res.ok()) << res.status.message;
    ASSERT_EQ(res.value->count, 1u);
    EXPECT_EQ(res.value->tensors[0].shape.dims[0], batch);
    EXPECT_EQ(res.value->tensors[0].shape.dims[1], 4);
    EXPECT_EQ(res.value->tensors[0].shape.dims[2], 12);
  }

  // Exceeding max_dynamic_batch fails cleanly with kShapeMismatch.
  {
    const std::int64_t over_batch = 5;
    std::vector<float> buf(static_cast<std::size_t>(over_batch) * 3u * 8u * 16u, 0.1f);
    const inference::Shape concrete{{over_batch, 3, 8, 16}, 4};
    const auto res = ocr_backend.infer(inference::TensorView{
        buf.data(), buf.size() * sizeof(float), concrete,
        inference::DataType::kFloat32, "plate_crop"});
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kShapeMismatch);
  }
}

TEST(OnnxRuntimeBackendTest, ValidatesRuntimeInputArgumentsWithoutThrowing) {
  const auto pkg = load_golden_or_skip();
  if (pkg.package_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }
  const auto* det =
      model_package::find_model_entry(pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);

  OnnxRuntimeBackend backend;
  const auto spec = model_package::to_model_spec(*det);
  ASSERT_TRUE(backend.load(spec).ok());

  std::vector<float> buf(3u * 16u * 16u, 0.0f);

  const auto null_res = backend.infer(inference::TensorView{
      nullptr, buf.size() * sizeof(float), spec.input.shape, inference::DataType::kFloat32, "images"});
  EXPECT_EQ(null_res.status.code, inference::StatusCode::kInvalidArgument);

  const auto bad_bytes_res = backend.infer(inference::TensorView{
      buf.data(), 16u, spec.input.shape, inference::DataType::kFloat32, "images"});
  EXPECT_EQ(bad_bytes_res.status.code, inference::StatusCode::kInvalidArgument);

  const auto bad_dtype_res = backend.infer(inference::TensorView{
      buf.data(), buf.size() * sizeof(float), spec.input.shape, inference::DataType::kUInt8, "images"});
  EXPECT_EQ(bad_dtype_res.status.code, inference::StatusCode::kDTypeMismatch);

  const inference::Shape bad_shape{{1, 3, 32, 16}, 4};
  std::vector<float> big_buf(3u * 32u * 16u, 0.0f);
  const auto bad_shape_res = backend.infer(inference::TensorView{
      big_buf.data(), big_buf.size() * sizeof(float), bad_shape, inference::DataType::kFloat32, "images"});
  EXPECT_EQ(bad_shape_res.status.code, inference::StatusCode::kShapeMismatch);
}

}  // namespace edgealpr::backends::testing
