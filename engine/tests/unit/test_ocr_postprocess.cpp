#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "edgealpr/vision/ocr_postprocess.hpp"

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

inference::TensorViewSet make_ocr_view_set(const std::vector<float>& data,
                                           std::int64_t batch,
                                           std::int64_t steps,
                                           std::int64_t classes) {
  inference::TensorViewSet set{};
  set.count = 1u;
  set.tensors[0] = inference::TensorView{
      data.data(),
      data.size() * sizeof(float),
      inference::Shape{{batch, steps, classes}, 3},
      inference::DataType::kFloat32,
      "logits",
  };
  return set;
}

}  // namespace

TEST(OcrPostprocessTest, CtcGreedyCollapsesDuplicatesAndPreservesBlankSeparatedRepeats) {
  // Charset: 0="<blank>", 1="A", 2="B", 3="5", 4="-".
  model_package::OcrOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "logits", inference::Shape{{-1, 6, 5}, 3}, inference::DataType::kFloat32});
  out_spec.score_semantics = model_package::OcrScoreSemantics::kSoftmaxProb;

  model_package::OcrPostprocessSpec post_spec{};
  post_spec.charset_file = "charset.txt";
  post_spec.blank_token_index = 0u;
  post_spec.decoding = model_package::OcrDecodingMode::kCtcGreedy;
  post_spec.charset = {"<blank>", "A", "B", "5", "-"};

  OcrPostprocessor ocr;
  ASSERT_TRUE(ocr.configure(out_spec, post_spec));

  // Sequence: [A, A, blank, A, B, 5] -> "AAB5".
  std::vector<float> probs(6u * 5u, 0.01f);
  auto set_step = [&](std::size_t t, std::size_t cls, float val) {
    probs[t * 5u + cls] = val;
  };
  set_step(0, 1, 0.90f);  // A
  set_step(1, 1, 0.80f);  // A (collapsed)
  set_step(2, 0, 0.95f);  // blank (resets prev_idx)
  set_step(3, 1, 0.85f);  // A (preserved)
  set_step(4, 2, 0.75f);  // B
  set_step(5, 3, 0.92f);  // 5

  char buf[32]{};
  std::size_t len = 0;
  float conf = 0.0f;
  ASSERT_TRUE(ocr.decode(make_ocr_view_set(probs, 1, 6, 5), 0u, buf, sizeof(buf), len, conf));
  EXPECT_EQ(std::string(buf, len), "AAB5");
  EXPECT_NEAR(conf, (0.90f + 0.85f + 0.75f + 0.92f) / 4.0f, 1e-5f);
}

TEST(OcrPostprocessTest, SupportsLogitStabilityLogSoftmaxNonZeroBlankUtf8AndBatchIndex) {
  // Non-zero blank index (index 2 = "_"), multi-byte UTF-8 token "Đ".
  model_package::OcrOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "logits", inference::Shape{{-1, 3, 4}, 3}, inference::DataType::kFloat32});
  out_spec.score_semantics = model_package::OcrScoreSemantics::kLogit;

  model_package::OcrPostprocessSpec post_spec{};
  post_spec.charset_file = "charset.txt";
  post_spec.blank_token_index = 2u;
  post_spec.decoding = model_package::OcrDecodingMode::kCtcGreedy;
  post_spec.charset = {"5", "Đ", "_", "A"};

  OcrPostprocessor ocr;
  ASSERT_TRUE(ocr.configure(out_spec, post_spec));

  // Batch 0: all blanks -> empty string, conf = 0.0f.
  // Batch 1: extreme logits [+500 on 'Đ', +500 on '5', +500 on '_'] -> "Đ5", no NaN/Inf.
  std::vector<float> logits(2u * 3u * 4u, -500.0f);
  // Batch 0 all blanks (idx 2):
  logits[0 * 12 + 0 * 4 + 2] = 10.0f;
  logits[0 * 12 + 1 * 4 + 2] = 10.0f;
  logits[0 * 12 + 2 * 4 + 2] = 10.0f;
  // Batch 1: 'Đ' (1), '5' (0), '_' (2):
  logits[1 * 12 + 0 * 4 + 1] = 500.0f;
  logits[1 * 12 + 1 * 4 + 0] = 500.0f;
  logits[1 * 12 + 2 * 4 + 2] = 500.0f;

  char buf[32]{};
  std::size_t len = 99u;
  float conf = 99.0f;
  ASSERT_TRUE(ocr.decode(make_ocr_view_set(logits, 2, 3, 4), 0u, buf, sizeof(buf), len, conf));
  EXPECT_EQ(len, 0u);
  EXPECT_FLOAT_EQ(conf, 0.0f);

  ASSERT_TRUE(ocr.decode(make_ocr_view_set(logits, 2, 3, 4), 1u, buf, sizeof(buf), len, conf));
  EXPECT_EQ(std::string(buf, len), "Đ5");
  EXPECT_TRUE(std::isfinite(conf));
  EXPECT_NEAR(conf, 1.0f, 1e-5f);

  // log_softmax mode: log(0.5) ~ -0.693147 -> prob ~ 0.5.
  out_spec.score_semantics = model_package::OcrScoreSemantics::kLogSoftmax;
  ASSERT_TRUE(ocr.configure(out_spec, post_spec));
  std::vector<float> log_probs(3u * 4u, -10.0f);
  log_probs[0 * 4 + 3] = std::log(0.5f);  // A
  log_probs[1 * 4 + 2] = std::log(0.9f);  // blank
  log_probs[2 * 4 + 0] = std::log(0.8f);  // 5
  ASSERT_TRUE(ocr.decode(make_ocr_view_set(log_probs, 1, 3, 4), 0u, buf, sizeof(buf), len, conf));
  EXPECT_EQ(std::string(buf, len), "A5");
  EXPECT_NEAR(conf, 0.65f, 1e-5f);
}

TEST(OcrPostprocessTest, HotPathPerformsZeroHeapAllocations) {
  model_package::OcrOutputSpec out_spec{};
  out_spec.tensors.push_back(inference::TensorSpec{
      "logits", inference::Shape{{-1, 4, 4}, 3}, inference::DataType::kFloat32});
  out_spec.score_semantics = model_package::OcrScoreSemantics::kLogit;

  model_package::OcrPostprocessSpec post_spec{};
  post_spec.charset_file = "charset.txt";
  post_spec.blank_token_index = 0u;
  post_spec.decoding = model_package::OcrDecodingMode::kCtcGreedy;
  post_spec.charset = {"<blank>", "5", "1", "A"};

  OcrPostprocessor ocr;
  ASSERT_TRUE(ocr.configure(out_spec, post_spec));

  std::vector<float> logits(4u * 4u, 0.0f);
  logits[0 * 4 + 1] = 5.0f;
  logits[1 * 4 + 2] = 5.0f;
  logits[2 * 4 + 3] = 5.0f;
  logits[3 * 4 + 0] = 5.0f;
  const auto view_set = make_ocr_view_set(logits, 1, 4, 4);

  char buf[32]{};
  std::size_t len = 0;
  float conf = 0.0f;
  ASSERT_TRUE(ocr.decode(view_set, 0u, buf, sizeof(buf), len, conf));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (int i = 0; i < 50; ++i) {
    ASSERT_TRUE(ocr.decode(view_set, 0u, buf, sizeof(buf), len, conf));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
}

}  // namespace edgealpr::vision::testing
