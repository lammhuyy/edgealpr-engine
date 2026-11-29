#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <vector>

#include "edgealpr/backends/fake_backend.hpp"
#include "inference_backend.hpp"

#if defined(EDGEALPR_ENABLE_ALLOC_TRAP) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define EDGEALPR_ACTIVE_ALLOC_TRAP 1
#endif

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
namespace {
std::atomic<bool> g_trap_allocs{false};
std::atomic<std::uint64_t> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t size) {
  if (g_trap_allocs.load(std::memory_order_relaxed)) {
    g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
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

using BackendFactory = std::function<std::unique_ptr<inference::IInferenceBackend>()>;

class InferenceBackendConformanceTest : public ::testing::TestWithParam<BackendFactory> {
 protected:
  static std::vector<std::uint8_t> make_dummy_input(std::size_t byte_size) {
    std::vector<std::uint8_t> buf(byte_size, 0x2Au);
    return buf;
  }
};

// CONF-01: Calling infer() before load() returns StatusCode::kNotLoaded without throwing.
TEST_P(InferenceBackendConformanceTest, Conf01InferBeforeLoadReturnsNotLoaded) {
  auto backend = GetParam()();
  std::vector<std::uint8_t> input_buf = make_dummy_input(64 * 64 * 3 * sizeof(float));
  const inference::Shape shape{{1, 3, 64, 64}, 4};
  const inference::TensorView view{
      input_buf.data(), input_buf.size(), shape, inference::DataType::kFloat32, "images"};

  const auto res = backend->infer(view);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status.code, inference::StatusCode::kNotLoaded);
}

// CONF-05: Query info(), input_shape(), output_shapes() after valid load().
TEST_P(InferenceBackendConformanceTest, Conf05MetadataMatchesModelSpecAfterLoad) {
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(64, 64, 3, inference::Precision::kFp32);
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
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend->load(spec).ok());

  const inference::Shape shape = spec.input.shape;
  const inference::TensorView null_view{
      nullptr, 32u * 32u * 3u, shape, inference::DataType::kUInt8, "images"};
  const auto null_res = backend->infer(null_view);
  EXPECT_FALSE(null_res.ok());
  EXPECT_EQ(null_res.status.code, inference::StatusCode::kInvalidArgument);

  std::vector<std::uint8_t> wrong_bytes(16, 0);
  const inference::TensorView bad_size_view{
      wrong_bytes.data(), wrong_bytes.size(), shape, inference::DataType::kUInt8, "images"};
  const auto size_res = backend->infer(bad_size_view);
  EXPECT_FALSE(size_res.ok());
  EXPECT_EQ(size_res.status.code, inference::StatusCode::kInvalidArgument);
}

// CONF-07: infer() with wrong rank or static dim returns kShapeMismatch.
TEST_P(InferenceBackendConformanceTest, Conf07WrongRankOrStaticDimReturnsShapeMismatch) {
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(32u * 32u * 3u);
  const inference::Shape wrong_rank{{32, 32, 3}, 3};
  const auto rank_res = backend->infer(
      inference::TensorView{buf.data(), buf.size(), wrong_rank, inference::DataType::kUInt8, "images"});
  EXPECT_FALSE(rank_res.ok());
  EXPECT_EQ(rank_res.status.code, inference::StatusCode::kShapeMismatch);

  const inference::Shape wrong_dim{{1, 3, 64, 32}, 4};
  const auto dim_res = backend->infer(
      inference::TensorView{buf.data(), buf.size(), wrong_dim, inference::DataType::kUInt8, "images"});
  EXPECT_FALSE(dim_res.ok());
  EXPECT_EQ(dim_res.status.code, inference::StatusCode::kShapeMismatch);
}

// CONF-08: infer() with wrong DataType returns kDTypeMismatch.
TEST_P(InferenceBackendConformanceTest, Conf08WrongDataTypeReturnsDTypeMismatch) {
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(32u * 32u * 3u);
  const inference::TensorView bad_dtype{
      buf.data(), buf.size(), spec.input.shape, inference::DataType::kFloat32, "images"};
  const auto res = backend->infer(bad_dtype);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status.code, inference::StatusCode::kDTypeMismatch);
}

// CONF-11: Identical input produces bit-for-bit identical output across 10 invocations.
TEST_P(InferenceBackendConformanceTest, Conf11DeterministicOutputsAcrossRepeatedCalls) {
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(32u * 32u * 3u);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, "images"};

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
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(32u * 32u * 3u);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, "images"};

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

// CONF-13: 50 warm infer() calls perform zero heap allocations.
TEST_P(InferenceBackendConformanceTest, Conf13ZeroHeapAllocationsOnHotPath) {
  auto backend = GetParam()();
  const auto spec = make_default_model_spec(32, 32, 3, inference::Precision::kFp32, inference::DataType::kUInt8);
  ASSERT_TRUE(backend->load(spec).ok());

  std::vector<std::uint8_t> buf = make_dummy_input(32u * 32u * 3u);
  const inference::TensorView input{
      buf.data(), buf.size(), spec.input.shape, spec.input.dtype, "images"};

  // Warm call.
  ASSERT_TRUE(backend->infer(input).ok());

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (int i = 0; i < 50; ++i) {
    const auto res = backend->infer(input);
    ASSERT_TRUE(res.ok());
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    FakeBackendConformance,
    InferenceBackendConformanceTest,
    ::testing::Values(BackendFactory([]() {
      FakeBackendConfig cfg{};
      cfg.canned_frames = {{CannedDetection{
          pipeline::BoundingBox{10.0f, 20.0f, 80.0f, 50.0f}, 0.95f, 1u, "51A-12345"}}};
      return std::make_unique<FakeBackend>(std::move(cfg));
    })));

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

}  // namespace edgealpr::backends::testing
