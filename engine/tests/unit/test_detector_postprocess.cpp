#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

#include "edgealpr/vision/detector_postprocess.hpp"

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

namespace edgealpr::vision::testing {

namespace {

inference::TensorViewSet make_tensor_view_set(const std::vector<float>& data,
                                            const inference::Shape& shape) {
  inference::TensorViewSet set{};
  set.count = 1u;
  set.tensors[0] = inference::TensorView{
      data.data(), data.size() * sizeof(float), shape, inference::DataType::kFloat32, "output0"};
  return set;
}

}  // namespace

TEST(DetectorPostprocessTest, DecodesChannelsFirstXywhNormalizedWithHostNmsAndInverseTransform) {
  // Layout [1, 5, 4], xywh, normalized, !nms_applied, class_prob.
  model_package::DetectorOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "output0", inference::Shape{{1, 5, 4}, 3}, inference::DataType::kFloat32});
  out_spec.box_format = model_package::BoxFormat::kXywh;
  out_spec.coords_normalized = true;
  out_spec.nms_applied = false;
  out_spec.score_semantics = model_package::DetectorScoreSemantics::kClassProb;

  model_package::DetectorPostprocessSpec post_spec{0.4f, 0.5f};

  DetectorPostprocessor post;
  ASSERT_TRUE(post.configure(out_spec, post_spec, 100u, 100u));

  // Transform: 200x100 source letterboxed to 100x100 -> scale=0.5, pad_x=0, pad_y=25.
  const PreprocessTransform tf{200u, 100u, 100u, 100u, 0.5f, 0.5f, 0.0f, 25.0f};

  // Candidate 0: cx=0.5, cy=0.5, w=0.2, h=0.2, conf=0.9 -> model [40..60, 40..60] -> frame [80..120, 30..70]
  // Candidate 1: heavily overlaps Candidate 0 with lower conf=0.8 -> suppressed by NMS
  // Candidate 2: below threshold conf=0.2 -> filtered
  // Candidate 3: distinct box extending slightly past top/right border -> clamped to [0..200, 0..100]
  std::vector<float> raw(5u * 4u, 0.0f);
  // row 0: cx
  raw[0 * 4 + 0] = 0.5f;  raw[0 * 4 + 1] = 0.51f; raw[0 * 4 + 2] = 0.2f; raw[0 * 4 + 3] = 0.95f;
  // row 1: cy
  raw[1 * 4 + 0] = 0.5f;  raw[1 * 4 + 1] = 0.50f; raw[1 * 4 + 2] = 0.2f; raw[1 * 4 + 3] = 0.20f;
  // row 2: w
  raw[2 * 4 + 0] = 0.2f;  raw[2 * 4 + 1] = 0.20f; raw[2 * 4 + 2] = 0.1f; raw[2 * 4 + 3] = 0.30f;
  // row 3: h
  raw[3 * 4 + 0] = 0.2f;  raw[3 * 4 + 1] = 0.20f; raw[3 * 4 + 2] = 0.1f; raw[3 * 4 + 3] = 0.20f;
  // row 4: conf
  raw[4 * 4 + 0] = 0.9f;  raw[4 * 4 + 1] = 0.80f; raw[4 * 4 + 2] = 0.2f; raw[4 * 4 + 3] = 0.60f;

  std::vector<pipeline::DetectionBox> boxes(8);
  std::size_t count = 0;
  ASSERT_TRUE(post.decode(make_tensor_view_set(raw, inference::Shape{{1, 5, 4}, 3}),
                          tf, boxes.data(), boxes.size(), count));

  ASSERT_EQ(count, 2u);
  EXPECT_FLOAT_EQ(boxes[0].confidence, 0.9f);
  EXPECT_NEAR(boxes[0].bbox.x1, 80.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].bbox.y1, 30.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].bbox.x2, 120.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].bbox.y2, 70.0f, 1e-3f);

  EXPECT_FLOAT_EQ(boxes[1].confidence, 0.6f);
  EXPECT_NEAR(boxes[1].bbox.x1, 160.0f, 1e-3f);
  EXPECT_NEAR(boxes[1].bbox.y1, 0.0f, 1e-3f);
  EXPECT_NEAR(boxes[1].bbox.x2, 200.0f, 1e-3f);
  EXPECT_NEAR(boxes[1].bbox.y2, 10.0f, 1e-3f);
}

TEST(DetectorPostprocessTest, SupportsBoxesFirstXyxyInGraphNmsLogitAndObjectnessSemantics) {
  // Layout [1, 2, 6], xyxy pixel coords, nms_applied=true (keeps overlapping boxes), objectness*class.
  model_package::DetectorOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "output0", inference::Shape{{1, 2, 6}, 3}, inference::DataType::kFloat32});
  out_spec.box_format = model_package::BoxFormat::kXyxy;
  out_spec.coords_normalized = false;
  out_spec.nms_applied = true;
  out_spec.score_semantics = model_package::DetectorScoreSemantics::kObjectnessTimesClass;

  model_package::DetectorPostprocessSpec post_spec{0.4f, 0.1f};
  DetectorPostprocessor post;
  ASSERT_TRUE(post.configure(out_spec, post_spec, 100u, 100u));

  const PreprocessTransform tf{100u, 100u, 100u, 100u, 1.0f, 1.0f, 0.0f, 0.0f};
  // Two identical boxes: obj=0.8 * cls=0.7 = 0.56 and obj=0.9 * cls=0.5 = 0.45.
  // Because nms_applied == true, both survive even though IoU == 1.0 > 0.1.
  const std::vector<float> raw = {
      10.0f, 20.0f, 50.0f, 60.0f, 0.8f, 0.7f,
      10.0f, 20.0f, 50.0f, 60.0f, 0.9f, 0.5f,
  };
  std::vector<pipeline::DetectionBox> boxes(4);
  std::size_t count = 0;
  ASSERT_TRUE(post.decode(make_tensor_view_set(raw, inference::Shape{{1, 2, 6}, 3}),
                          tf, boxes.data(), boxes.size(), count));
  ASSERT_EQ(count, 2u);
  EXPECT_NEAR(boxes[0].confidence, 0.56f, 1e-4f);
  EXPECT_NEAR(boxes[1].confidence, 0.45f, 1e-4f);

  // Also check logit semantics: logit = 2.0 -> sigmoid(2.0) ~ 0.8808.
  out_spec.tensors[0].shape = inference::Shape{{1, 1, 5}, 3};
  out_spec.score_semantics = model_package::DetectorScoreSemantics::kLogit;
  ASSERT_TRUE(post.configure(out_spec, post_spec, 100u, 100u));
  const std::vector<float> logit_raw = {10.0f, 20.0f, 40.0f, 50.0f, 2.0f};
  ASSERT_TRUE(post.decode(make_tensor_view_set(logit_raw, inference::Shape{{1, 1, 5}, 3}),
                          tf, boxes.data(), boxes.size(), count));
  ASSERT_EQ(count, 1u);
  EXPECT_NEAR(boxes[0].confidence, 1.0f / (1.0f + std::exp(-2.0f)), 1e-5f);
}

TEST(DetectorPostprocessTest, ZeroDetectionsAndHotPathZeroAllocations) {
  model_package::DetectorOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "output0", inference::Shape{{1, 5, 16}, 3}, inference::DataType::kFloat32});
  out_spec.box_format = model_package::BoxFormat::kXywh;
  out_spec.coords_normalized = true;
  out_spec.nms_applied = false;
  out_spec.score_semantics = model_package::DetectorScoreSemantics::kClassProb;

  model_package::DetectorPostprocessSpec post_spec{0.9f, 0.45f};
  DetectorPostprocessor post;
  ASSERT_TRUE(post.configure(out_spec, post_spec, 16u, 16u));

  const PreprocessTransform tf{64u, 64u, 16u, 16u, 0.25f, 0.25f, 0.0f, 0.0f};
  std::vector<float> raw(5u * 16u, 0.1f);
  std::vector<pipeline::DetectionBox> boxes(8);
  std::size_t count = 99u;
  ASSERT_TRUE(post.decode(make_tensor_view_set(raw, inference::Shape{{1, 5, 16}, 3}),
                          tf, boxes.data(), boxes.size(), count));
  EXPECT_EQ(count, 0u);

  // Add 3 candidates above threshold and trap allocations.
  raw[4 * 16 + 0] = 0.95f;
  raw[4 * 16 + 1] = 0.96f;
  raw[4 * 16 + 2] = 0.92f;
  ASSERT_TRUE(post.decode(make_tensor_view_set(raw, inference::Shape{{1, 5, 16}, 3}),
                          tf, boxes.data(), boxes.size(), count));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (int i = 0; i < 50; ++i) {
    ASSERT_TRUE(post.decode(make_tensor_view_set(raw, inference::Shape{{1, 5, 16}, 3}),
                            tf, boxes.data(), boxes.size(), count));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
}

TEST(DetectorPostprocessTest, RejectsUnsupportedOutputDtypeAndSupportsFloat16) {
  model_package::DetectorOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "output0", inference::Shape{{1, 1, 5}, 3}, inference::DataType::kFloat16});
  out_spec.box_format = model_package::BoxFormat::kXyxy;
  out_spec.coords_normalized = false;
  out_spec.nms_applied = true;
  out_spec.score_semantics = model_package::DetectorScoreSemantics::kClassProb;

  model_package::DetectorPostprocessSpec post_spec{0.4f, 0.45f};
  DetectorPostprocessor post;
  ASSERT_TRUE(post.configure(out_spec, post_spec, 100u, 100u));

  const PreprocessTransform tf{100u, 100u, 100u, 100u, 1.0f, 1.0f, 0.0f, 0.0f};
  std::vector<pipeline::DetectionBox> boxes(4);
  std::size_t count = 0;

  // Unsupported runtime output dtype (kUInt8) must be rejected cleanly.
  std::vector<std::uint8_t> u8_raw(5u, 1u);
  inference::TensorViewSet bad_set{};
  bad_set.count = 1u;
  bad_set.tensors[0] = inference::TensorView{
      u8_raw.data(), u8_raw.size(), inference::Shape{{1, 1, 5}, 3},
      inference::DataType::kUInt8, "output0"};
  EXPECT_FALSE(post.decode(bad_set, tf, boxes.data(), boxes.size(), count));
  EXPECT_EQ(count, 0u);

  // Valid float16 output tensor: [10.0, 20.0, 50.0, 60.0, 0.75] in IEEE-754 binary16.
  // 10.0=0x4900, 20.0=0x4D00, 50.0=0x5240, 60.0=0x5380, 0.75=0x3A00.
  const std::vector<std::uint16_t> fp16_raw = {0x4900u, 0x4D00u, 0x5240u, 0x5380u, 0x3A00u};
  inference::TensorViewSet fp16_set{};
  fp16_set.count = 1u;
  fp16_set.tensors[0] = inference::TensorView{
      fp16_raw.data(), fp16_raw.size() * sizeof(std::uint16_t),
      inference::Shape{{1, 1, 5}, 3}, inference::DataType::kFloat16, "output0"};
  ASSERT_TRUE(post.decode(fp16_set, tf, boxes.data(), boxes.size(), count));
  ASSERT_EQ(count, 1u);
  EXPECT_NEAR(boxes[0].bbox.x1, 10.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].bbox.y1, 20.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].bbox.x2, 50.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].bbox.y2, 60.0f, 1e-3f);
  EXPECT_NEAR(boxes[0].confidence, 0.75f, 1e-3f);
}

}  // namespace edgealpr::vision::testing
