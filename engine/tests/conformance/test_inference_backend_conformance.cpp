#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <new>
#include <ostream>
#include <string>
#include <vector>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "inference_backend.hpp"
#include "npy_reader.hpp"

#ifdef EDGEALPR_HAS_ONNXRUNTIME
#include "edgealpr/backends/onnxruntime_backend.hpp"
#endif

#ifdef EDGEALPR_HAS_TENSORRT
#include "edgealpr/backends/tensorrt_backend.hpp"
#endif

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
      bool from_vendor_rt = false;
      for (int i = 1; i < n; ++i) {
        Dl_info info{};
        if (::dladdr(frames[i], &info) != 0 && info.dli_fname != nullptr &&
            (std::strstr(info.dli_fname, "libonnxruntime") != nullptr ||
             std::strstr(info.dli_fname, "libnvinfer") != nullptr ||
             std::strstr(info.dli_fname, "libnvonnxparser") != nullptr ||
             std::strstr(info.dli_fname, "libcudart") != nullptr ||
             std::strstr(info.dli_fname, "libcuda") != nullptr)) {
          from_vendor_rt = true;
          break;
        }
      }
      if (from_vendor_rt) {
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

namespace edgealpr::backends::testing {

namespace {

bool allow_missing_golden_fixture() noexcept {
  const char* allow = std::getenv("EDGEALPR_ALLOW_MISSING_GOLDEN");
  return allow != nullptr && std::strcmp(allow, "1") == 0;
}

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

void verify_hot_path_allocations(inference::IInferenceBackend& backend,
                                 const inference::TensorView& input,
                                 bool is_real_backend,
                                 const std::string& label) {
  // Warm call before arming trap.
  ASSERT_TRUE(backend.infer(input).ok()) << label;

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  warmup_backtrace();
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_ort_internal_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
  const auto base_res = backend.infer(input);
  g_trap_allocs.store(false, std::memory_order_release);
  ASSERT_TRUE(base_res.ok()) << label;
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u)
      << "Hot-path allocations detected in engine/backend code for " << label;
  const std::uint64_t single_call_ort_allocs =
      g_ort_internal_allocs.load(std::memory_order_relaxed);

  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_ort_internal_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
  for (int i = 0; i < 50; ++i) {
    const auto res = backend.infer(input);
    ASSERT_TRUE(res.ok()) << label;
  }
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u)
      << "Hot-path allocations detected in engine/backend code for " << label;
  const std::uint64_t fifty_call_ort_allocs =
      g_ort_internal_allocs.load(std::memory_order_relaxed);
  if (!is_real_backend) {
    EXPECT_EQ(single_call_ort_allocs, 0u) << label;
    EXPECT_EQ(fifty_call_ort_allocs, 0u) << label;
  } else {
    EXPECT_LE(single_call_ort_allocs, 64u)
        << "Unexpectedly high per-call ORT-internal allocations for " << label;
    EXPECT_LE(fifty_call_ort_allocs, single_call_ort_allocs * 50u + 2u)
        << "Non-linear ORT-internal allocation growth across 50 runs for " << label;
  }
#else
  (void)is_real_backend;
  for (int i = 0; i < 50; ++i) {
    const auto res = backend.infer(input);
    ASSERT_TRUE(res.ok()) << label;
  }
#endif
}

#define EDGEALPR_REQUIRE_VALID_SPEC(param, spec)                                            \
  do {                                                                                      \
    if (!(param).make_valid_spec(spec)) {                                                   \
      if (allow_missing_golden_fixture()) {                                                 \
        GTEST_SKIP() << "Golden fixture not available for backend " << (param).name;        \
      }                                                                                     \
      FAIL() << "EDGEALPR_GOLDEN_FIXTURE_DIR is unset or invalid ('"                        \
             << resolve_golden_fixture_dir()                                                \
             << "'). Generate the golden fixture via edgealpr-export golden or set "        \
                "EDGEALPR_ALLOW_MISSING_GOLDEN=1 to opt out.";                              \
      return;                                                                               \
    }                                                                                       \
  } while (false)

std::size_t dtype_bytes(inference::DataType dtype) noexcept {
  switch (dtype) {
    case inference::DataType::kFloat32:
      return 4u;
    case inference::DataType::kFloat16:
      return 2u;
    case inference::DataType::kUInt8:
    case inference::DataType::kInt8:
      return 1u;
    case inference::DataType::kInt32:
      return 4u;
    case inference::DataType::kInt64:
      return 8u;
  }
  return 0u;
}

std::size_t shape_byte_size(const inference::Shape& shape, inference::DataType dtype) noexcept {
  std::size_t bytes = dtype_bytes(dtype);
  for (std::size_t i = 0; i < shape.rank; ++i) {
    bytes *= static_cast<std::size_t>(shape.dims[i]);
  }
  return bytes;
}

std::vector<std::uint8_t> make_dummy_input(const inference::Shape& shape, inference::DataType dtype) {
  return std::vector<std::uint8_t>(shape_byte_size(shape, dtype), 0x2Au);
}

struct BackendConformanceParam {
  std::string name{};
  bool is_real_backend = false;
  std::function<std::unique_ptr<inference::IInferenceBackend>()> create{};
  std::function<bool(inference::ModelSpec& out_spec)> make_valid_spec{};
};

void PrintTo(const BackendConformanceParam& param, std::ostream* os) {
  *os << param.name;
}

std::vector<BackendConformanceParam> build_conformance_params() {
  std::vector<BackendConformanceParam> params;

  BackendConformanceParam fake{};
  fake.name = "FakeBackend";
  fake.is_real_backend = false;
  fake.create = []() {
    FakeBackendConfig cfg{};
    cfg.canned_frames = {{CannedDetection{
        pipeline::BoundingBox{10.0f, 20.0f, 80.0f, 50.0f}, 0.95f, 1u, "51A-12345"}}};
    return std::make_unique<FakeBackend>(std::move(cfg));
  };
  fake.make_valid_spec = [](inference::ModelSpec& out_spec) {
    out_spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32,
                                       inference::DataType::kUInt8);
    return true;
  };
  params.push_back(std::move(fake));

#ifdef EDGEALPR_HAS_ONNXRUNTIME
  BackendConformanceParam ort{};
  ort.name = "OnnxRuntimeBackend";
  ort.is_real_backend = true;
  ort.create = []() {
    OnnxRuntimeBackendConfig cfg{};
    cfg.intra_op_threads = 1;
    return std::make_unique<OnnxRuntimeBackend>(cfg);
  };
  ort.make_valid_spec = [](inference::ModelSpec& out_spec) {
    const std::string dir = resolve_golden_fixture_dir();
    if (dir.empty() || !std::filesystem::exists(dir)) {
      return false;
    }
    const auto pkg_res = model_package::load_model_package(dir, true);
    if (!pkg_res.ok()) {
      return false;
    }
    const auto* det = model_package::find_model_entry(
        *pkg_res.package, model_package::ModelRole::kDetector, inference::Precision::kFp32);
    if (det == nullptr) {
      return false;
    }
    out_spec = model_package::to_model_spec(*det);
    return true;
  };
  params.push_back(std::move(ort));
#endif

#ifdef EDGEALPR_HAS_TENSORRT
  auto add_trt_param = [&](const std::string& label, inference::Precision prec) {
    BackendConformanceParam trt{};
    trt.name = label;
    trt.is_real_backend = true;
    trt.create = []() {
      TensorRtBackendConfig cfg{};
      cfg.gpu_index = 0;
      cfg.cache_dir = "/tmp/edgealpr_conformance_trt_cache";
      return std::make_unique<TensorRtBackend>(cfg);
    };
    trt.make_valid_spec = [prec](inference::ModelSpec& out_spec) {
      const std::string dir = resolve_golden_fixture_dir();
      if (dir.empty() || !std::filesystem::exists(dir)) {
        return false;
      }
      const auto pkg_res = model_package::load_model_package(dir, true);
      if (!pkg_res.ok()) {
        return false;
      }
      const auto* det = model_package::find_model_entry(
          *pkg_res.package, model_package::ModelRole::kDetector, inference::Precision::kFp32);
      if (det == nullptr) {
        return false;
      }
      out_spec = model_package::to_model_spec(*det);
      out_spec.precision = prec;
      return true;
    };
    params.push_back(std::move(trt));
  };
  add_trt_param("TensorRtBackendFp32", inference::Precision::kFp32);
  add_trt_param("TensorRtBackendFp16", inference::Precision::kFp16);
#endif

  return params;
}

}  // namespace

class InferenceBackendConformanceTest
    : public ::testing::TestWithParam<BackendConformanceParam> {};

// CONF-01: Calling infer() before load() returns StatusCode::kNotLoaded without throwing.
TEST_P(InferenceBackendConformanceTest, Conf01InferBeforeLoadReturnsNotLoaded) {
  auto backend = GetParam().create();
  std::vector<std::uint8_t> input_buf(64 * 64 * 3 * sizeof(float), 0x2Au);
  const inference::Shape shape{{1, 3, 64, 64}, 4};
  const inference::TensorView view{
      input_buf.data(), input_buf.size(), shape, inference::DataType::kFloat32, "images"};

  const auto res = backend->infer(view);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status.code, inference::StatusCode::kNotLoaded);
}

// CONF-05: Query info(), input_shape(), output_shapes() after valid load().
TEST_P(InferenceBackendConformanceTest, Conf05MetadataMatchesModelSpecAfterLoad) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  const auto status = backend->load(spec);
  ASSERT_TRUE(status.ok()) << status.message;

  const auto info = backend->info();
  EXPECT_FALSE(info.backend_name.empty());
  EXPECT_FALSE(info.device.empty());
  EXPECT_EQ(info.precision, spec.precision);

  const auto in_shape = backend->input_shape();
  EXPECT_EQ(in_shape.rank, spec.input.shape.rank);
  for (std::size_t i = 0; i < in_shape.rank; ++i) {
    EXPECT_EQ(in_shape.dims[i], spec.input.shape.dims[i]);
  }

  const auto out_shapes = backend->output_shapes();
  ASSERT_EQ(out_shapes.size(), spec.outputs.size());
  for (std::size_t o = 0; o < out_shapes.size(); ++o) {
    EXPECT_EQ(out_shapes[o].rank, spec.outputs[o].shape.rank);
    for (std::size_t d = 0; d < out_shapes[o].rank; ++d) {
      EXPECT_EQ(out_shapes[o].dims[d], spec.outputs[o].shape.dims[d]);
    }
  }
}

// CONF-06: infer() with nullptr or mismatched byte_size returns kInvalidArgument.
TEST_P(InferenceBackendConformanceTest, Conf06InvalidInputPointerOrByteSize) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  ASSERT_TRUE(backend->load(spec).ok());

  const inference::Shape shape = spec.input.shape;
  const std::size_t valid_bytes = shape_byte_size(shape, spec.input.dtype);
  const inference::TensorView null_view{
      nullptr, valid_bytes, shape, spec.input.dtype, spec.input.name};
  const auto null_res = backend->infer(null_view);
  EXPECT_FALSE(null_res.ok());
  EXPECT_EQ(null_res.status.code, inference::StatusCode::kInvalidArgument);

  std::vector<std::uint8_t> wrong_bytes(16, 0);
  const inference::TensorView bad_size_view{
      wrong_bytes.data(), wrong_bytes.size(), shape, spec.input.dtype, spec.input.name};
  const auto size_res = backend->infer(bad_size_view);
  EXPECT_FALSE(size_res.ok());
  EXPECT_EQ(size_res.status.code, inference::StatusCode::kInvalidArgument);
}

// CONF-07: infer() with wrong rank or static dim returns kShapeMismatch.
TEST_P(InferenceBackendConformanceTest, Conf07WrongRankOrStaticDimReturnsShapeMismatch) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(spec.input.shape, spec.input.dtype);
  const inference::Shape wrong_rank{{32, 32, 3}, 3};
  const auto rank_res = backend->infer(
      inference::TensorView{buf.data(), buf.size(), wrong_rank, spec.input.dtype, spec.input.name});
  EXPECT_FALSE(rank_res.ok());
  EXPECT_EQ(rank_res.status.code, inference::StatusCode::kShapeMismatch);

  inference::Shape wrong_dim = spec.input.shape;
  wrong_dim.dims[wrong_dim.rank - 1u] += 1;
  const auto dim_res = backend->infer(
      inference::TensorView{buf.data(), buf.size(), wrong_dim, spec.input.dtype, spec.input.name});
  EXPECT_FALSE(dim_res.ok());
  EXPECT_EQ(dim_res.status.code, inference::StatusCode::kShapeMismatch);
}

// CONF-08: infer() with wrong DataType returns kDTypeMismatch.
TEST_P(InferenceBackendConformanceTest, Conf08WrongDataTypeReturnsDTypeMismatch) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(spec.input.shape, spec.input.dtype);
  const inference::DataType wrong_dtype =
      (spec.input.dtype == inference::DataType::kFloat32) ? inference::DataType::kUInt8
                                                          : inference::DataType::kFloat32;
  const inference::TensorView bad_dtype{
      buf.data(), buf.size(), spec.input.shape, wrong_dtype, spec.input.name};
  const auto res = backend->infer(bad_dtype);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status.code, inference::StatusCode::kDTypeMismatch);
}

// CONF-11: Identical input produces bit-for-bit identical output across 10 invocations.
TEST_P(InferenceBackendConformanceTest, Conf11DeterministicOutputsAcrossRepeatedCalls) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(spec.input.shape, spec.input.dtype);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, spec.input.name};

  std::vector<std::vector<std::uint8_t>> baseline;
  for (int i = 0; i < 10; ++i) {
    const auto res = backend->infer(input);
    ASSERT_TRUE(res.ok()) << res.status.message;
    ASSERT_GT(res.value->count, 0u);
    if (i == 0) {
      baseline.resize(res.value->count);
      for (std::size_t t = 0; t < res.value->count; ++t) {
        const auto& tv = res.value->tensors[t];
        const auto* bytes = static_cast<const std::uint8_t*>(tv.data);
        baseline[t].assign(bytes, bytes + tv.byte_size);
      }
    } else {
      ASSERT_EQ(res.value->count, baseline.size());
      for (std::size_t t = 0; t < res.value->count; ++t) {
        const auto& tv = res.value->tensors[t];
        ASSERT_EQ(tv.byte_size, baseline[t].size());
        if (tv.byte_size > 0) {
          EXPECT_EQ(std::memcmp(tv.data, baseline[t].data(), tv.byte_size), 0);
        }
      }
    }
  }
}

// CONF-12: Output memory remains valid and unaltered until the next infer() call across 100 iterations.
TEST_P(InferenceBackendConformanceTest, Conf12OutputBufferLifetimeAcross100Calls) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(spec.input.shape, spec.input.dtype);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, spec.input.name};

  for (int i = 0; i < 100; ++i) {
    const auto res = backend->infer(input);
    ASSERT_TRUE(res.ok()) << res.status.message;
    ASSERT_GE(res.value->count, 1u);

    std::vector<std::vector<std::uint8_t>> snapshot(res.value->count);
    for (std::size_t t = 0; t < res.value->count; ++t) {
      const auto& tv = res.value->tensors[t];
      const auto* bytes = static_cast<const std::uint8_t*>(tv.data);
      snapshot[t].assign(bytes, bytes + tv.byte_size);
    }

    for (std::size_t t = 0; t < res.value->count; ++t) {
      const auto& tv = res.value->tensors[t];
      if (tv.byte_size > 0) {
        EXPECT_EQ(std::memcmp(tv.data, snapshot[t].data(), tv.byte_size), 0);
      }
    }
  }
}

// CONF-13: 50 warm infer() calls perform zero heap allocations in engine/backend code
// and strictly bounded, non-growing ORT-internal control allocations for real ORT backend.
TEST_P(InferenceBackendConformanceTest, Conf13ZeroHeapAllocationsOnHotPath) {
  inference::ModelSpec spec{};
  EDGEALPR_REQUIRE_VALID_SPEC(GetParam(), spec);

  auto backend = GetParam().create();
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(spec.input.shape, spec.input.dtype);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, spec.input.name};

  verify_hot_path_allocations(*backend, input, GetParam().is_real_backend, GetParam().name);
}

INSTANTIATE_TEST_SUITE_P(
    BackendConformance,
    InferenceBackendConformanceTest,
    ::testing::ValuesIn(build_conformance_params()),
    [](const ::testing::TestParamInfo<BackendConformanceParam>& info) {
      return info.param.name;
    });

// CONF-14: Canned detection sequence returns outputs deterministically in order and wraps cleanly.
TEST(FakeBackendSpecificTest, Conf14CannedDetectionSequenceWrapsDeterministically) {
  FakeBackendConfig cfg{};
  cfg.canned_frames = {
      {CannedDetection{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.90f, 10u, "29A-11111"}},
      {},
      {CannedDetection{pipeline::BoundingBox{5.0f, 6.0f, 7.0f, 8.0f}, 0.85f, 20u, "30F-22222"},
       CannedDetection{pipeline::BoundingBox{9.0f, 10.0f, 11.0f, 12.0f}, 0.80f, 21u, "43A-33333"}},
  };

  FakeBackend backend(std::move(cfg));
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend.load(spec).ok());

  std::vector<std::uint8_t> buf(32u * 32u * 3u, 1u);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, "images"};

  // Call 0 -> 1 detection ("29A-11111")
  auto r0 = backend.infer(input);
  ASSERT_TRUE(r0.ok());
  ASSERT_EQ(r0.value->count, 2u);
  EXPECT_EQ(r0.value->tensors[0].shape.dims[1], 1);
  EXPECT_STREQ(static_cast<const char*>(r0.value->tensors[1].data), "29A-11111");

  // Call 1 -> 0 detections
  auto r1 = backend.infer(input);
  ASSERT_TRUE(r1.ok());
  EXPECT_EQ(r1.value->tensors[0].shape.dims[1], 0);
  EXPECT_EQ(r1.value->tensors[0].byte_size, 0u);

  // Call 2 -> 2 detections
  auto r2 = backend.infer(input);
  ASSERT_TRUE(r2.ok());
  EXPECT_EQ(r2.value->tensors[0].shape.dims[1], 2);
  const auto* texts2 = static_cast<const char*>(r2.value->tensors[1].data);
  EXPECT_STREQ(texts2, "30F-22222");
  EXPECT_STREQ(texts2 + 16, "43A-33333");

  // Call 3 -> wraps to call 0
  auto r3 = backend.infer(input);
  ASSERT_TRUE(r3.ok());
  EXPECT_EQ(r3.value->tensors[0].shape.dims[1], 1);
  EXPECT_STREQ(static_cast<const char*>(r3.value->tensors[1].data), "29A-11111");
}

// CONF-15: Fault injection returns configured Status on call k and resumes normally afterward.
TEST(FakeBackendSpecificTest, Conf15FaultInjectionReturnsConfiguredStatusAndRecovers) {
  FakeBackendConfig cfg{};
  cfg.canned_frames = {
      {CannedDetection{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.95f, 1u, "51A-12345"}}};
  cfg.fault_rules = {
      FaultRule{1u, inference::Status::Error(inference::StatusCode::kBackendError, "injected")},
  };

  FakeBackend backend(std::move(cfg));
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend.load(spec).ok());

  std::vector<std::uint8_t> buf(32u * 32u * 3u, 1u);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, "images"};

  EXPECT_TRUE(backend.infer(input).ok());
  const auto fault_res = backend.infer(input);
  EXPECT_FALSE(fault_res.ok());
  EXPECT_EQ(fault_res.status.code, inference::StatusCode::kBackendError);
  EXPECT_EQ(fault_res.status.message, "injected");
  EXPECT_TRUE(backend.infer(input).ok());
}

// CONF-06 (dynamic input shape): concrete byte_size must match actual shape * dtype bytes.
TEST(FakeBackendSpecificTest, Conf06DynamicInputShapeValidatesConcreteByteSize) {
  FakeBackendConfig cfg{};
  cfg.canned_frames = {
      {CannedDetection{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.95f, 1u, "51A-12345"}}};

  FakeBackend backend(std::move(cfg));
  auto spec = make_default_model_spec(16, 16, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  spec.input.shape.dims[0] = -1;
  ASSERT_TRUE(backend.load(spec).ok());

  const inference::Shape concrete_shape{{2, 3, 16, 16}, 4};
  const std::size_t expected_bytes = 2u * 3u * 16u * 16u;
  std::vector<std::uint8_t> buf(expected_bytes, 1u);

  const inference::TensorView bad_size{
      buf.data(), expected_bytes / 2u, concrete_shape, inference::DataType::kUInt8, "images"};
  const auto bad_res = backend.infer(bad_size);
  EXPECT_FALSE(bad_res.ok());
  EXPECT_EQ(bad_res.status.code, inference::StatusCode::kInvalidArgument);

  const inference::TensorView good_size{
      buf.data(), expected_bytes, concrete_shape, inference::DataType::kUInt8, "images"};
  EXPECT_TRUE(backend.infer(good_size).ok());
}

#if defined(EDGEALPR_HAS_ONNXRUNTIME) || defined(EDGEALPR_HAS_TENSORRT)

// Documented Turing (SM 7.5, RTX 5000) FP16 tensor-core tolerance when comparing
// against FP32 golden outputs (looser than FP32 atol=1e-4, rtol=1e-3).
inline constexpr edgealpr::testing::GoldenTolerance kDefaultTuringFp16Tolerance{1e-2, 1e-2};

struct RealBackendGoldenParam {
  std::string name{};
  inference::Precision precision = inference::Precision::kFp32;
  bool run_int8_cases = false;
  std::function<std::unique_ptr<inference::IInferenceBackend>(std::int64_t fixed_batch)> create{};
};

void PrintTo(const RealBackendGoldenParam& param, std::ostream* os) {
  *os << param.name;
}

std::vector<RealBackendGoldenParam> build_real_golden_params() {
  std::vector<RealBackendGoldenParam> params;
#ifdef EDGEALPR_HAS_ONNXRUNTIME
  RealBackendGoldenParam ort{};
  ort.name = "OnnxRuntimeBackend";
  ort.precision = inference::Precision::kFp32;
  ort.run_int8_cases = true;
  ort.create = [](std::int64_t fixed_batch) {
    OnnxRuntimeBackendConfig cfg{};
    cfg.intra_op_threads = 1;
    cfg.max_dynamic_batch = static_cast<std::size_t>(std::max<std::int64_t>(8, fixed_batch));
    return std::make_unique<OnnxRuntimeBackend>(cfg);
  };
  params.push_back(std::move(ort));
#endif
#ifdef EDGEALPR_HAS_TENSORRT
  auto add_trt_golden = [&](const std::string& name, inference::Precision prec) {
    RealBackendGoldenParam p{};
    p.name = name;
    p.precision = prec;
    p.run_int8_cases = false;
    p.create = [](std::int64_t fixed_batch) {
      TensorRtBackendConfig cfg{};
      cfg.gpu_index = 0;
      cfg.cache_dir = "/tmp/edgealpr_conformance_trt_cache";
      cfg.fixed_dynamic_batch = std::max<std::int64_t>(1, fixed_batch);
      return std::make_unique<TensorRtBackend>(cfg);
    };
    params.push_back(std::move(p));
  };
  add_trt_golden("TensorRtBackendFp32", inference::Precision::kFp32);
  add_trt_golden("TensorRtBackendFp16", inference::Precision::kFp16);
#endif
  return params;
}

class RealBackendGoldenConformanceTest
    : public ::testing::TestWithParam<RealBackendGoldenParam> {};

// CONF-02, CONF-03, CONF-04: Negative startup validation against real ONNX models.
TEST_P(RealBackendGoldenConformanceTest,
       Conf02To04StartupValidationRejectsMissingTamperedAndMismatched) {
  const std::string dir = resolve_golden_fixture_dir();
  if (dir.empty() || !std::filesystem::exists(dir)) {
    if (allow_missing_golden_fixture()) {
      GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
    }
    FAIL() << "EDGEALPR_GOLDEN_FIXTURE_DIR is unset or invalid ('" << dir
           << "'). Generate the golden fixture via edgealpr-export golden or set "
              "EDGEALPR_ALLOW_MISSING_GOLDEN=1 to opt out.";
    return;
  }

  const auto pkg_res = model_package::load_model_package(dir, true);
  ASSERT_TRUE(pkg_res.ok()) << pkg_res.status.message;
  const auto* det = model_package::find_model_entry(
      *pkg_res.package, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det, nullptr);

  auto make_spec = [&]() {
    auto s = model_package::to_model_spec(*det);
    s.precision = GetParam().precision;
    return s;
  };

  // CONF-02: Non-existent model_path -> kFileNotFound.
  {
    auto backend = GetParam().create(1);
    auto spec = make_spec();
    spec.model_path = dir + "/missing_model.onnx";
    EXPECT_EQ(backend->load(spec).code, inference::StatusCode::kFileNotFound);
  }

  // CONF-03: Tampered expected_sha256 -> kChecksumMismatch and backend stays unloaded.
  {
    auto backend = GetParam().create(1);
    auto spec = make_spec();
    spec.expected_sha256[0] = (spec.expected_sha256[0] == '0') ? '1' : '0';
    EXPECT_EQ(backend->load(spec).code, inference::StatusCode::kChecksumMismatch);

    std::vector<std::uint8_t> buf = make_dummy_input(spec.input.shape, spec.input.dtype);
    const auto infer_res = backend->infer(inference::TensorView{
        buf.data(), buf.size(), spec.input.shape, spec.input.dtype, spec.input.name});
    EXPECT_EQ(infer_res.status.code, inference::StatusCode::kNotLoaded);
  }

  // CONF-04: Wrong tensor name, shape, and dtype vs ONNX graph.
  {
    auto backend = GetParam().create(1);
    auto spec = make_spec();
    spec.input.name = "bad_input_name";
    EXPECT_EQ(backend->load(spec).code, inference::StatusCode::kShapeMismatch);
  }
  {
    auto backend = GetParam().create(1);
    auto spec = make_spec();
    spec.input.shape.dims[2] += 1;
    EXPECT_EQ(backend->load(spec).code, inference::StatusCode::kShapeMismatch);
  }
  {
    auto backend = GetParam().create(1);
    auto spec = make_spec();
    spec.outputs[0].dtype = inference::DataType::kInt64;
    EXPECT_EQ(backend->load(spec).code, inference::StatusCode::kDTypeMismatch);
  }
}

// CONF-09, CONF-10, and dynamic-batch CONF-13: Golden Package Numerical Conformance.
TEST_P(RealBackendGoldenConformanceTest, Conf09And10GoldenPackageMatchesReferenceWithinTolerance) {
  const std::string dir = resolve_golden_fixture_dir();
  if (dir.empty() || !std::filesystem::exists(dir)) {
    if (allow_missing_golden_fixture()) {
      GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
    }
    FAIL() << "EDGEALPR_GOLDEN_FIXTURE_DIR is unset or invalid ('" << dir
           << "'). Generate the golden fixture via edgealpr-export golden or set "
              "EDGEALPR_ALLOW_MISSING_GOLDEN=1 to opt out.";
    return;
  }

  const auto pkg_res = model_package::load_model_package(dir, true);
  ASSERT_TRUE(pkg_res.ok()) << pkg_res.status.message;
  const auto& pkg = *pkg_res.package;

  const auto suite_res =
      edgealpr::testing::load_golden_suite(pkg.package_dir + "/golden/suite.json");
  ASSERT_TRUE(suite_res.ok()) << suite_res.status.message;
  const auto& suite = *suite_res.value;
  ASSERT_FALSE(suite.cases.empty());

  for (const auto& gc : suite.cases) {
    if (!GetParam().run_int8_cases && gc.precision == inference::Precision::kInt8) {
      continue;
    }
    SCOPED_TRACE("Backend: " + GetParam().name + " | Golden case: " + gc.id);

    const inference::Precision lookup_precision =
        (GetParam().precision == inference::Precision::kFp16) ? inference::Precision::kFp32
                                                              : gc.precision;
    const auto* entry = model_package::find_model_entry(pkg, gc.role, lookup_precision);
    ASSERT_NE(entry, nullptr);

    const auto in_res =
        edgealpr::testing::load_npy_file(pkg.package_dir + "/golden/" + gc.input_path);
    ASSERT_TRUE(in_res.ok()) << in_res.status.message;
    const auto& in_npy = *in_res.value;
    const std::int64_t fixed_batch =
        in_npy.shape.rank > 0u ? std::max<std::int64_t>(1, in_npy.shape.dims[0]) : 1;

    auto backend = GetParam().create(fixed_batch);
    auto spec = model_package::to_model_spec(*entry);
    if (GetParam().precision == inference::Precision::kFp16) {
      spec.precision = inference::Precision::kFp16;
    }

    const auto load_st = backend->load(spec);
    ASSERT_TRUE(load_st.ok()) << load_st.message;

    const inference::TensorView input_view{
        in_npy.bytes.data(),
        in_npy.bytes.size(),
        in_npy.shape,
        in_npy.dtype,
        spec.input.name,
    };

    const auto infer_res = backend->infer(input_view);
    ASSERT_TRUE(infer_res.ok()) << infer_res.status.message;
    ASSERT_EQ(infer_res.value->count, gc.output_paths.size());

    edgealpr::testing::GoldenTolerance tol = suite.fp32_tolerance;
    if (GetParam().precision == inference::Precision::kFp16) {
      tol = suite.fp16_tolerance.value_or(kDefaultTuringFp16Tolerance);
    } else if (gc.precision == inference::Precision::kInt8 && suite.int8_tolerance.has_value()) {
      tol = *suite.int8_tolerance;
    }

    for (std::size_t out_idx = 0u; out_idx < gc.output_paths.size(); ++out_idx) {
      const auto exp_res = edgealpr::testing::load_npy_file(
          pkg.package_dir + "/golden/" + gc.output_paths[out_idx]);
      ASSERT_TRUE(exp_res.ok()) << exp_res.status.message;
      const auto& exp_npy = *exp_res.value;
      const auto& act = infer_res.value->tensors[out_idx];

      EXPECT_EQ(act.dtype, exp_npy.dtype);
      ASSERT_EQ(act.shape.rank, exp_npy.shape.rank);
      std::size_t elem_count = 1u;
      for (std::size_t d = 0u; d < act.shape.rank; ++d) {
        EXPECT_EQ(act.shape.dims[d], exp_npy.shape.dims[d]);
        elem_count *= static_cast<std::size_t>(act.shape.dims[d]);
      }
      ASSERT_EQ(act.byte_size, exp_npy.bytes.size());

      if (act.dtype == inference::DataType::kFloat32) {
        const auto* act_f = static_cast<const float*>(act.data);
        const auto* exp_f = reinterpret_cast<const float*>(exp_npy.bytes.data());
        for (std::size_t i = 0u; i < elem_count; ++i) {
          ASSERT_FALSE(std::isnan(act_f[i]) || std::isinf(act_f[i]))
              << "Unexpected NaN/Inf at index " << i;
          const double diff = std::abs(static_cast<double>(act_f[i]) - static_cast<double>(exp_f[i]));
          const double bound = tol.atol + tol.rtol * std::abs(static_cast<double>(exp_f[i]));
          EXPECT_LE(diff, bound) << "Mismatch at element " << i;
        }
      } else if (act.dtype == inference::DataType::kFloat16) {
        const auto* act_h = static_cast<const std::uint16_t*>(act.data);
        const auto* exp_h = reinterpret_cast<const std::uint16_t*>(exp_npy.bytes.data());
        for (std::size_t i = 0u; i < elem_count; ++i) {
          const float av = edgealpr::testing::float16_to_float32(act_h[i]);
          const float ev = edgealpr::testing::float16_to_float32(exp_h[i]);
          ASSERT_FALSE(std::isnan(av) || std::isinf(av));
          const double diff = std::abs(static_cast<double>(av) - static_cast<double>(ev));
          const double bound = tol.atol + tol.rtol * std::abs(static_cast<double>(ev));
          EXPECT_LE(diff, bound) << "Mismatch at element " << i;
        }
      } else {
        EXPECT_EQ(std::memcmp(act.data, exp_npy.bytes.data(), act.byte_size), 0);
      }
    }

    // Also verify CONF-13 zero-allocation hot path on golden detector and dynamic-batch OCR inputs.
    verify_hot_path_allocations(*backend, input_view, true, GetParam().name + "/" + gc.id);
  }
}

INSTANTIATE_TEST_SUITE_P(
    RealBackendGoldenConformance,
    RealBackendGoldenConformanceTest,
    ::testing::ValuesIn(build_real_golden_params()),
    [](const ::testing::TestParamInfo<RealBackendGoldenParam>& info) {
      return info.param.name;
    });

#endif  // EDGEALPR_HAS_ONNXRUNTIME || EDGEALPR_HAS_TENSORRT

}  // namespace edgealpr::backends::testing
