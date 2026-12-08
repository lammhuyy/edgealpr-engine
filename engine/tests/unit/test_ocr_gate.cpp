#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"
#include "edgealpr/vision/ocr_gate.hpp"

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

std::vector<std::uint8_t> make_det_tensor(float x1, float y1, float x2, float y2, float conf) {
  // DetectorOutputSpec uses kXywh normalized [cx, cy, w, h, conf].
  const float cx = (x1 + x2) * 0.5f;
  const float cy = (y1 + y2) * 0.5f;
  const float w = x2 - x1;
  const float h = y2 - y1;
  const std::vector<float> vals = {cx, cy, w, h, conf};
  std::vector<std::uint8_t> bytes(vals.size() * sizeof(float));
  std::memcpy(bytes.data(), vals.data(), bytes.size());
  return bytes;
}

// Charset: 0=<blank>, 1=A, 2=B, 3=C, 4=1, 5=2, 6=3
std::vector<std::uint8_t> make_ocr_logits(const std::vector<std::size_t>& seq, float win_logit) {
  constexpr std::size_t kSteps = 8u;
  constexpr std::size_t kClasses = 7u;
  std::vector<float> logits(kSteps * kClasses, -4.0f);
  for (std::size_t t = 0; t < kSteps; ++t) {
    const std::size_t cls = (t < seq.size()) ? seq[t] : 0u;
    logits[t * kClasses + cls] = win_logit;
  }
  std::vector<std::uint8_t> bytes(logits.size() * sizeof(float));
  std::memcpy(bytes.data(), logits.data(), bytes.size());
  return bytes;
}

void build_test_entries(model_package::PackageModelEntry& det_entry,
                        model_package::PackageModelEntry& ocr_entry) {
  det_entry = model_package::PackageModelEntry{};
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

  ocr_entry = model_package::PackageModelEntry{};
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
  ocr_post.charset = {"<blank>", "A", "B", "C", "1", "2", "3"};
  ocr_entry.ocr_postprocess = ocr_post;
}

inference::ModelSpec make_det_spec(const model_package::PackageModelEntry& det_entry) {
  inference::ModelSpec spec{};
  spec.model_path = "fake://0.1.0";
  spec.input = det_entry.input.tensor;
  spec.outputs = det_entry.detector_output->tensors;
  return spec;
}

inference::ModelSpec make_ocr_spec(const model_package::PackageModelEntry& ocr_entry) {
  inference::ModelSpec spec{};
  spec.model_path = "fake://0.1.0";
  spec.input = ocr_entry.input.tensor;
  spec.outputs = ocr_entry.ocr_output->tensors;
  return spec;
}
}  // namespace

TEST(OcrGateTest, RetriesUpToThreeTimesBelowThresholdAndKeepsBestResult) {
  OcrGate gate;
  ASSERT_TRUE(gate.configure(OcrGateConfig{true, 0.6f, 3u}));

  tracker::Track t{};
  t.active = true;
  t.track_id = 7u;
  t.confirmed = false;
  EXPECT_FALSE(gate.should_run(t));

  t.confirmed = true;
  core::FinalizedTrackRecord rec{};

  // Attempt 1 (initial): 0.42 < 0.6 -> no emit, continue retrying.
  EXPECT_TRUE(gate.should_run(t));
  EXPECT_FALSE(gate.record_attempt(t, "ABC12", 5u, 0.42f, {1, 2, 3, 4}, rec));

  // Retry 1: 0.55 < 0.6 -> becomes best, still retrying.
  EXPECT_TRUE(gate.should_run(t));
  EXPECT_FALSE(gate.record_attempt(t, "ABC123", 6u, 0.55f, {2, 3, 4, 5}, rec));

  // Retry 2: 0.38 < 0.6 -> worse, keep 0.55.
  EXPECT_TRUE(gate.should_run(t));
  EXPECT_FALSE(gate.record_attempt(t, "AB", 2u, 0.38f, {3, 4, 5, 6}, rec));

  // Retry 3 (exhausts 1 + 3 = 4 attempts): 0.51 < 0.6 -> finalizes and emits best (0.55, "ABC123").
  EXPECT_TRUE(gate.should_run(t));
  EXPECT_TRUE(gate.record_attempt(t, "ABC1", 4u, 0.51f, {4, 5, 6, 7}, rec));
  EXPECT_EQ(rec.track_id, 7u);
  EXPECT_EQ(std::string(rec.plate_text.data(), rec.plate_text_len), "ABC123");
  EXPECT_NEAR(rec.confidence, 0.55f, 1e-5f);
  EXPECT_FLOAT_EQ(rec.bbox.x1, 2.0f);

  EXPECT_FALSE(gate.should_run(t));
  EXPECT_FALSE(gate.finalize_on_expiry(t, rec));
  EXPECT_EQ(gate.stats().ocr_calls, 4u);
  EXPECT_EQ(gate.stats().ocr_retries, 3u);
  EXPECT_EQ(gate.stats().tracks_finalized_retries_exhausted, 1u);
}

TEST(OcrGateTest, StopsEarlyOnThresholdAndDoesNotEmitEmptyReads) {
  OcrGate gate;
  ASSERT_TRUE(gate.configure(OcrGateConfig{true, 0.6f, 3u}));

  tracker::Track t1{};
  t1.active = true;
  t1.track_id = 1u;
  t1.confirmed = true;
  core::FinalizedTrackRecord rec{};

  EXPECT_FALSE(gate.record_attempt(t1, "A1", 2u, 0.4f, {0, 0, 10, 10}, rec));
  EXPECT_TRUE(gate.record_attempt(t1, "ABC123", 6u, 0.85f, {1, 1, 11, 11}, rec));
  EXPECT_EQ(std::string(rec.plate_text.data(), rec.plate_text_len), "ABC123");
  EXPECT_FALSE(gate.should_run(t1));

  // Track with empty reads across all attempts never emits an invalid empty record.
  tracker::Track t2{};
  t2.active = true;
  t2.track_id = 2u;
  t2.confirmed = true;
  for (int i = 0; i < 4; ++i) {
    EXPECT_FALSE(gate.record_attempt(t2, "", 0u, 0.9f, {0, 0, 10, 10}, rec));
  }
  EXPECT_FALSE(gate.finalize_on_expiry(t2, rec));
  EXPECT_FALSE(gate.finalize_on_shutdown(t2, rec));
}

TEST(OcrGateTest, StageGatingOnRunsOnceAcross30FramesWithSparseDetectionResultAndZeroAllocs) {
  model_package::PackageModelEntry det_entry;
  model_package::PackageModelEntry ocr_entry;
  build_test_entries(det_entry, ocr_entry);

  backends::FakeBackendConfig det_cfg{};
  det_cfg.raw_frames = {{{make_det_tensor(0.25f, 0.25f, 0.75f, 0.75f, 0.95f)}}};
  auto det_be = std::make_unique<backends::FakeBackend>(std::move(det_cfg));
  ASSERT_TRUE(det_be->load(make_det_spec(det_entry)).ok());

  backends::FakeBackendConfig ocr_cfg{};
  ocr_cfg.raw_frames = {{{make_ocr_logits({1, 2, 3, 4, 5, 6}, 8.0f)}}};
  auto ocr_be = std::make_unique<backends::FakeBackend>(std::move(ocr_cfg));
  ASSERT_TRUE(ocr_be->load(make_ocr_spec(ocr_entry)).ok());

  AlprInferenceStageConfig cfg{};
  cfg.max_src_width = 64u;
  cfg.max_src_height = 64u;
  cfg.ocr_conf_threshold = 0.6f;
  cfg.ocr_gating_enabled = true;
  cfg.ocr_max_retries = 3u;
  cfg.tracker = tracker::TrackerConfig{64, 3, 15, 0.3f};

  AlprInferenceStage stage;
  std::string err;
  ASSERT_TRUE(stage.initialize(det_entry, std::move(det_be),
                               ocr_entry, std::move(ocr_be), cfg, &err)) << err;

  core::FrameBufferPool frame_pool(2u, 64u, 64u, pipeline::PixelFormat::kBGR8);
  core::ResultPool result_pool(2u, 8u, 8u);
  stage.attach_result_pool(&result_pool);

  auto fb = frame_pool.acquire();
  ASSERT_TRUE(fb.has_value());
  pipeline::Frame frame{*fb, 0u, 1000, 64u, 64u, pipeline::PixelFormat::kBGR8};

  // Warm 1st frame outside alloc trap? Even 1st frame should be 0 allocs; let's check all 30 frames!
  std::uint64_t total_finalized = 0u;
  std::uint64_t frames_with_ocr = 0u;
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (int f = 1; f <= 30; ++f) {
    auto pkt = result_pool.acquire_packet();
    ASSERT_TRUE(pkt.has_value());
    ASSERT_TRUE(stage.process(frame, pkt->detection, pkt->finalized_tracks));
    ASSERT_EQ(pkt->detection.boxes.size(), 1u);
    ASSERT_EQ(pkt->detection.track_ids.size(), 1u);
    ASSERT_EQ(pkt->detection.ocr_results.size(), 1u);

    if (f == 3) {
      EXPECT_TRUE(pkt->detection.ocr_results[0].has_value());
      EXPECT_EQ(pkt->detection.ocr_results[0]->text, "ABC123");
      EXPECT_EQ(pkt->finalized_tracks.size(), 1u);
      ++frames_with_ocr;
    } else {
      EXPECT_FALSE(pkt->detection.ocr_results[0].has_value());
      EXPECT_TRUE(pkt->finalized_tracks.empty());
    }
    total_finalized += pkt->finalized_tracks.size();
    result_pool.release_packet(std::move(*pkt));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif

  std::vector<core::FinalizedTrackRecord> flushed;
  flushed.reserve(64);
  stage.flush_finalized(flushed);
  EXPECT_TRUE(flushed.empty());

  const auto st = stage.stage_stats();
  EXPECT_EQ(st.ocr_calls, 1u);
  EXPECT_EQ(frames_with_ocr, 1u);
  EXPECT_EQ(total_finalized, 1u);
  EXPECT_LT(static_cast<double>(st.ocr_calls) / 30.0, 0.1);
  EXPECT_TRUE(frame_pool.release(frame.buffer));
}

TEST(OcrGateTest, StageGatingOffMatchesPreChangePerFrameOcrAndShutdownFlushesPendingBestRead) {
  model_package::PackageModelEntry det_entry;
  model_package::PackageModelEntry ocr_entry;
  build_test_entries(det_entry, ocr_entry);

  // Part A: gating "off" runs OCR on every detection every frame.
  {
    backends::FakeBackendConfig det_cfg{};
    det_cfg.raw_frames = {{{make_det_tensor(0.25f, 0.25f, 0.75f, 0.75f, 0.95f)}}};
    auto det_be = std::make_unique<backends::FakeBackend>(std::move(det_cfg));
    ASSERT_TRUE(det_be->load(make_det_spec(det_entry)).ok());

    backends::FakeBackendConfig ocr_cfg{};
    ocr_cfg.raw_frames = {{{make_ocr_logits({1, 2, 3, 4, 5, 6}, 8.0f)}}};
    auto ocr_be = std::make_unique<backends::FakeBackend>(std::move(ocr_cfg));
    ASSERT_TRUE(ocr_be->load(make_ocr_spec(ocr_entry)).ok());

    AlprInferenceStageConfig cfg{64u, 64u, 0.0f};
    cfg.ocr_gating_enabled = false;
    AlprInferenceStage stage;
    ASSERT_TRUE(stage.initialize(det_entry, std::move(det_be),
                                 ocr_entry, std::move(ocr_be), cfg));

    core::FrameBufferPool frame_pool(2u, 64u, 64u, pipeline::PixelFormat::kBGR8);
    core::ResultPool result_pool(2u, 8u, 8u);
    stage.attach_result_pool(&result_pool);
    auto fb = frame_pool.acquire();
    ASSERT_TRUE(fb.has_value());
    pipeline::Frame frame{*fb, 0u, 1000, 64u, 64u, pipeline::PixelFormat::kBGR8};

    for (int f = 0; f < 10; ++f) {
      auto pkt = result_pool.acquire_packet();
      ASSERT_TRUE(pkt.has_value());
      ASSERT_TRUE(stage.process(frame, pkt->detection, pkt->finalized_tracks));
      ASSERT_EQ(pkt->detection.ocr_results.size(), 1u);
      ASSERT_TRUE(pkt->detection.ocr_results[0].has_value());
      EXPECT_EQ(pkt->detection.ocr_results[0]->text, "ABC123");
      EXPECT_TRUE(pkt->finalized_tracks.empty());
      result_pool.release_packet(std::move(*pkt));
    }
    EXPECT_EQ(stage.stage_stats().ocr_calls, 10u);
    EXPECT_TRUE(frame_pool.release(frame.buffer));
  }

  // Part B: low-confidence track interrupted before exhausting retries flushes best read at shutdown.
  {
    backends::FakeBackendConfig det_cfg{};
    det_cfg.raw_frames = {{{make_det_tensor(0.25f, 0.25f, 0.75f, 0.75f, 0.95f)}}};
    auto det_be = std::make_unique<backends::FakeBackend>(std::move(det_cfg));
    ASSERT_TRUE(det_be->load(make_det_spec(det_entry)).ok());

    // Low win logit (-3.5 vs -4.0) produces low softmax confidence < 0.6.
    backends::FakeBackendConfig ocr_cfg{};
    ocr_cfg.raw_frames = {{{make_ocr_logits({1, 2, 3, 4}, -3.5f)}}};
    auto ocr_be = std::make_unique<backends::FakeBackend>(std::move(ocr_cfg));
    ASSERT_TRUE(ocr_be->load(make_ocr_spec(ocr_entry)).ok());

    AlprInferenceStageConfig cfg{64u, 64u, 0.99f, true, 3u, tracker::TrackerConfig{64, 3, 15, 0.3f}};
    AlprInferenceStage stage;
    ASSERT_TRUE(stage.initialize(det_entry, std::move(det_be),
                                 ocr_entry, std::move(ocr_be), cfg));

    core::FrameBufferPool frame_pool(2u, 64u, 64u, pipeline::PixelFormat::kBGR8);
    core::ResultPool result_pool(2u, 8u, 8u);
    stage.attach_result_pool(&result_pool);
    auto fb = frame_pool.acquire();
    ASSERT_TRUE(fb.has_value());
    pipeline::Frame frame{*fb, 0u, 1000, 64u, 64u, pipeline::PixelFormat::kBGR8};

    // Run 4 frames (confirm at frame 3 + 1 retry at frame 4 -> 2 retries still remaining).
    for (int f = 1; f <= 4; ++f) {
      auto pkt = result_pool.acquire_packet();
      ASSERT_TRUE(pkt.has_value());
      ASSERT_TRUE(stage.process(frame, pkt->detection, pkt->finalized_tracks));
      EXPECT_TRUE(pkt->finalized_tracks.empty());
      if (f >= 3) {
        ASSERT_TRUE(pkt->detection.ocr_results[0].has_value());
      } else {
        EXPECT_FALSE(pkt->detection.ocr_results[0].has_value());
      }
      result_pool.release_packet(std::move(*pkt));
    }

    std::vector<core::FinalizedTrackRecord> flushed;
    flushed.reserve(64);
    stage.flush_finalized(flushed);
    ASSERT_EQ(flushed.size(), 1u);
    EXPECT_EQ(std::string(flushed[0].plate_text.data(), flushed[0].plate_text_len), "ABC1");
    EXPECT_EQ(stage.stage_stats().ocr_calls, 2u);

    // Repeated flush_finalized() must be idempotent and never re-emit the same track.
    stage.flush_finalized(flushed);
    EXPECT_TRUE(flushed.empty());
    EXPECT_TRUE(frame_pool.release(frame.buffer));
  }
}

}  // namespace edgealpr::vision::testing
