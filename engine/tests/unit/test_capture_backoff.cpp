#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/capture/capture_session.hpp"
#include "edgealpr/capture/retrying_frame_source.hpp"
#include "edgealpr/capture/source_factory.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/config.hpp"
#include "edgealpr/io/jsonl_writer.hpp"

namespace edgealpr::capture::testing {

namespace {

enum class ScriptStep : std::uint8_t {
  kFailOpen = 0,
  kFrame,
  kPullError,
  kPoolExhausted,
  kBlockUntilStop,
};

struct ScriptState {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<ScriptStep> steps;
  bool repeat_frame_after_script = false;
  int open_count = 0;
  int close_count = 0;
  int frames_emitted = 0;
};

class FakeCaptureSession final : public ICaptureSession {
 public:
  explicit FakeCaptureSession(std::shared_ptr<ScriptState> state) : state_(std::move(state)) {}

  bool open(const std::atomic<bool>& stop_requested) noexcept override {
    if (stop_requested.load(std::memory_order_acquire) ||
        stop_notified_.load(std::memory_order_acquire)) {
      return false;
    }
    std::scoped_lock<std::mutex> lock(state_->mu);
    ++state_->open_count;
    if (!state_->steps.empty() && state_->steps.front() == ScriptStep::kFailOpen) {
      state_->steps.pop_front();
      state_->cv.notify_all();
      return false;
    }
    opened_ = true;
    return true;
  }

  SessionPullStatus pull_frame(core::FrameBufferPool& pool,
                               const std::atomic<bool>& stop_requested,
                               std::uint64_t seq_no,
                               pipeline::Frame& out_frame) noexcept override {
    if (!opened_) {
      return SessionPullStatus::kError;
    }
    if (stop_requested.load(std::memory_order_acquire) ||
        stop_notified_.load(std::memory_order_acquire)) {
      return SessionPullStatus::kStopped;
    }

    ScriptStep step = ScriptStep::kPullError;
    {
      std::scoped_lock<std::mutex> lock(state_->mu);
      if (!state_->steps.empty()) {
        step = state_->steps.front();
        state_->steps.pop_front();
      } else if (state_->repeat_frame_after_script) {
        step = ScriptStep::kFrame;
      } else {
        step = ScriptStep::kPullError;
      }
      state_->cv.notify_all();
    }

    if (step == ScriptStep::kBlockUntilStop) {
      std::unique_lock<std::mutex> lock(wait_mu_);
      wait_cv_.wait(lock, [this, &stop_requested]() {
        return stop_notified_.load(std::memory_order_acquire) ||
               stop_requested.load(std::memory_order_acquire);
      });
      return SessionPullStatus::kStopped;
    }

    if (step == ScriptStep::kPullError) {
      return SessionPullStatus::kError;
    }

    if (step == ScriptStep::kPoolExhausted) {
      return SessionPullStatus::kPoolExhausted;
    }

    auto handle_opt = pool.acquire();
    if (!handle_opt.has_value()) {
      return SessionPullStatus::kPoolExhausted;
    }

    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    out_frame.buffer = *handle_opt;
    out_frame.seq_no = seq_no;
    out_frame.capture_ts_monotonic_ns = now_ns;
    out_frame.width = 64;
    out_frame.height = 48;
    out_frame.pixel_format = pipeline::PixelFormat::kBGR8;

    {
      std::scoped_lock<std::mutex> lock(state_->mu);
      ++state_->frames_emitted;
      state_->cv.notify_all();
    }
    return SessionPullStatus::kFrame;
  }

  void notify_stop() noexcept override {
    stop_notified_.store(true, std::memory_order_release);
    wait_cv_.notify_all();
  }

  void close() noexcept override {
    if (opened_) {
      opened_ = false;
    }
    std::scoped_lock<std::mutex> lock(state_->mu);
    ++state_->close_count;
  }

 private:
  std::shared_ptr<ScriptState> state_;
  bool opened_ = false;
  std::atomic<bool> stop_notified_{false};
  std::mutex wait_mu_{};
  std::condition_variable wait_cv_{};
};

}  // namespace

TEST(CaptureBackoffTest, ExponentialBackoffCapsAtConfiguredMaxAndResetsOnRecovery) {
  auto state = std::make_shared<ScriptState>();
  state->steps = {
      ScriptStep::kFailOpen,   // sleep 1: 10 ms
      ScriptStep::kFailOpen,   // sleep 2: 20 ms
      ScriptStep::kFailOpen,   // sleep 3: 35 ms (capped)
      ScriptStep::kFailOpen,   // sleep 4: 35 ms (remains capped)
      ScriptStep::kFrame,      // frame seq 0 (resets backoff)
      ScriptStep::kPullError,  // sleep 5: 10 ms (reset!)
      ScriptStep::kFrame,      // frame seq 1 (continuous seq_no)
  };

  std::vector<std::int64_t> recorded_sleeps_ms;
  io::BackoffConfig backoff{};
  backoff.initial_ms = 10;
  backoff.max_ms = 35;
  backoff.multiplier = 2.0;

  RetryingFrameSource src(
      backoff,
      [state]() { return std::make_unique<FakeCaptureSession>(state); },
      [&recorded_sleeps_ms](std::chrono::milliseconds d) {
        recorded_sleeps_ms.push_back(d.count());
      });

  core::FrameBufferPool pool(4, 64, 48, pipeline::PixelFormat::kBGR8);
  std::atomic<bool> stop{false};

  pipeline::Frame f1{};
  ASSERT_EQ(src.produce(pool, stop, f1), core::FrameProduceStatus::kProduced);
  EXPECT_EQ(f1.seq_no, 0u);
  EXPECT_TRUE(pool.release(f1.buffer));

  pipeline::Frame f2{};
  ASSERT_EQ(src.produce(pool, stop, f2), core::FrameProduceStatus::kProduced);
  EXPECT_EQ(f2.seq_no, 1u);
  EXPECT_TRUE(pool.release(f2.buffer));

  src.close();

  ASSERT_EQ(recorded_sleeps_ms.size(), 5u);
  EXPECT_EQ(recorded_sleeps_ms[0], 10);
  EXPECT_EQ(recorded_sleeps_ms[1], 20);
  EXPECT_EQ(recorded_sleeps_ms[2], 35);
  EXPECT_EQ(recorded_sleeps_ms[3], 35);
  EXPECT_EQ(recorded_sleeps_ms[4], 10);

  const auto stats = src.capture_stats();
  EXPECT_EQ(stats.errors, 5u);
  EXPECT_EQ(stats.retries, 5u);
  EXPECT_EQ(pool.in_use_count(), 0u);
}

TEST(CaptureBackoffTest, NotifyStopInterruptsLongBackoffSleepImmediately) {
  auto state = std::make_shared<ScriptState>();
  state->steps = {ScriptStep::kFailOpen};

  std::mutex obs_mu;
  std::condition_variable obs_cv;
  bool entered_sleep = false;

  io::BackoffConfig backoff{};
  backoff.initial_ms = 10000;
  backoff.max_ms = 10000;
  backoff.multiplier = 2.0;

  RetryingFrameSource src(
      backoff,
      [state]() { return std::make_unique<FakeCaptureSession>(state); },
      [&](std::chrono::milliseconds) {
        std::scoped_lock<std::mutex> lock(obs_mu);
        entered_sleep = true;
        obs_cv.notify_all();
      });

  core::FrameBufferPool pool(4, 64, 48, pipeline::PixelFormat::kBGR8);
  std::atomic<bool> stop{false};
  pipeline::Frame frame{};
  core::FrameProduceStatus result = core::FrameProduceStatus::kProduced;

  const auto start_tp = std::chrono::steady_clock::now();
  std::thread t1([&]() { result = src.produce(pool, stop, frame); });

  {
    std::unique_lock<std::mutex> lock(obs_mu);
    ASSERT_TRUE(obs_cv.wait_for(lock, std::chrono::seconds(2), [&]() { return entered_sleep; }));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  stop.store(true, std::memory_order_release);
  src.notify_stop();
  t1.join();

  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start_tp);
  EXPECT_EQ(result, core::FrameProduceStatus::kStopped);
  EXPECT_LT(elapsed.count(), 1000);
  EXPECT_EQ(src.capture_stats().errors, 1u);
  EXPECT_EQ(src.capture_stats().retries, 1u);
}

TEST(CaptureBackoffTest, NotifyStopDuringOpenOrPullFailureSkipsBackoffSleepAndCountsZeroRetries) {
  auto state = std::make_shared<ScriptState>();
  state->steps = {ScriptStep::kFailOpen};

  io::BackoffConfig backoff{};
  backoff.initial_ms = 5000;
  backoff.max_ms = 5000;
  backoff.multiplier = 2.0;

  std::unique_ptr<RetryingFrameSource> src_holder;
  src_holder = std::make_unique<RetryingFrameSource>(
      backoff,
      [&]() {
        src_holder->notify_stop();
        return std::make_unique<FakeCaptureSession>(state);
      });

  core::FrameBufferPool pool(4, 64, 48, pipeline::PixelFormat::kBGR8);
  std::atomic<bool> stop{false};
  pipeline::Frame frame{};

  EXPECT_EQ(src_holder->produce(pool, stop, frame), core::FrameProduceStatus::kStopped);
  EXPECT_EQ(src_holder->capture_stats().errors, 0u);
  EXPECT_EQ(src_holder->capture_stats().retries, 0u);

  // Also verify notify_stop() signaled during a pull failure skips sleep/retry.
  auto pull_err_state = std::make_shared<ScriptState>();
  pull_err_state->steps = {ScriptStep::kPullError};
  std::unique_ptr<RetryingFrameSource> pull_src;
  class NotifyOnPullErrorSession final : public ICaptureSession {
   public:
    explicit NotifyOnPullErrorSession(RetryingFrameSource* owner) : owner_(owner) {}
    bool open(const std::atomic<bool>&) noexcept override { return true; }
    SessionPullStatus pull_frame(core::FrameBufferPool&,
                                 const std::atomic<bool>&,
                                 std::uint64_t,
                                 pipeline::Frame&) noexcept override {
      owner_->notify_stop();
      return SessionPullStatus::kError;
    }
    void notify_stop() noexcept override {}
    void close() noexcept override {}

   private:
    RetryingFrameSource* owner_;
  };
  pull_src = std::make_unique<RetryingFrameSource>(
      backoff, [&]() { return std::make_unique<NotifyOnPullErrorSession>(pull_src.get()); });
  EXPECT_EQ(pull_src->produce(pool, stop, frame), core::FrameProduceStatus::kStopped);
  EXPECT_EQ(pull_src->capture_stats().errors, 0u);
  EXPECT_EQ(pull_src->capture_stats().retries, 0u);
}

TEST(CaptureBackoffTest, PipelineAccountsExactFramesAcrossInjectedDisconnectsAndShutdownDuringBackoff) {
  auto state = std::make_shared<ScriptState>();
  state->steps = {
      ScriptStep::kFrame,      // frame 0
      ScriptStep::kFrame,      // frame 1
      ScriptStep::kPullError,  // err 1: sleep 5 ms
      ScriptStep::kFailOpen,   // err 2: sleep 100 ms
      ScriptStep::kFrame,      // frame 2 (resets backoff to 5 ms)
      ScriptStep::kFrame,      // frame 3
      ScriptStep::kPullError,  // err 3: sleep 5 ms
      ScriptStep::kFailOpen,   // err 4: sleep 100 ms
      ScriptStep::kFailOpen,   // err 5: sleep 2000 ms (long backoff wait)
  };

  std::mutex obs_mu;
  std::condition_variable obs_cv;
  bool entered_long_backoff = false;

  io::BackoffConfig backoff{};
  backoff.initial_ms = 5;
  backoff.max_ms = 5000;
  backoff.multiplier = 20.0;

  auto src = std::make_unique<RetryingFrameSource>(
      backoff,
      [state]() { return std::make_unique<FakeCaptureSession>(state); },
      [&](std::chrono::milliseconds d) {
        if (d.count() >= 2000) {
          std::scoped_lock<std::mutex> lock(obs_mu);
          entered_long_backoff = true;
          obs_cv.notify_all();
        }
      });

  backends::FakeBackendConfig be_cfg{};
  be_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{10.0f, 10.0f, 30.0f, 20.0f},
          0.95f,
          1u,
          "51A-99999",
      }},
  };
  auto backend = std::make_unique<backends::FakeBackend>(std::move(be_cfg));
  ASSERT_TRUE(backend->load(backends::make_default_model_spec(
                                64u, 48u, 3u, inference::Precision::kFp32,
                                inference::DataType::kUInt8))
                  .ok());

  const std::string log_path = "/tmp/edgealpr_test_backoff_e2e.jsonl";
  std::remove(log_path.c_str());
  auto sink = std::make_unique<io::JsonlWriter>(log_path);

  core::PipelineOptions opts{};
  opts.width = 64u;
  opts.height = 48u;
  opts.fps = 30.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12u;
  opts.q1_capacity = 4u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.backend_name = "fake";

  core::Pipeline pipeline(opts, std::move(src), std::move(backend), std::move(sink));
  pipeline.start();

  // Wait until 4 frames have been produced and capture enters the 2000 ms backoff sleep.
  {
    std::unique_lock<std::mutex> lock(obs_mu);
    ASSERT_TRUE(
        obs_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return entered_long_backoff; }));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));

  const auto stop_begin = std::chrono::steady_clock::now();
  pipeline.stop();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - stop_begin)
                           .count();

  const auto metrics = pipeline.collect_metrics();
  std::remove(log_path.c_str());

  EXPECT_LT(stop_ms, 1000);
  EXPECT_EQ(metrics.frames_produced, 4u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_GE(metrics.capture_errors, 5u);
  EXPECT_GE(metrics.capture_retries, 5u);
  EXPECT_GT(metrics.rss_start_bytes, 0u);
  EXPECT_GT(metrics.rss_end_bytes, 0u);
}

#ifndef EDGEALPR_HAS_GSTREAMER
TEST(SourceFactoryTest, CreatesSyntheticAndRejectsGStreamerSourcesWhenDisabled) {
  io::RuntimeConfig cfg{};
  cfg.capture.source_type = io::CaptureSourceType::kSynthetic;
  cfg.capture.source = "synthetic";
  cfg.capture.width = 64u;
  cfg.capture.height = 48u;
  cfg.capture.fps = 30.0;
  cfg.capture.pixel_format = pipeline::PixelFormat::kBGR8;
  cfg.capture.buffer_pool_size = 12u;

  const auto syn = create_frame_source(cfg);
  EXPECT_TRUE(syn.ok) << syn.error;
  EXPECT_NE(syn.source, nullptr);

  cfg.capture.source_type = io::CaptureSourceType::kFile;
  cfg.capture.source = "file";
  const auto file_res = create_frame_source(cfg);
  EXPECT_FALSE(file_res.ok);
  EXPECT_NE(file_res.error.find("EDGEALPR_ENABLE_GSTREAMER=ON"), std::string::npos);

  cfg.capture.source_type = io::CaptureSourceType::kCamera;
  cfg.capture.source = "camera";
  const auto cam_res = create_frame_source(cfg);
  EXPECT_FALSE(cam_res.ok);
  EXPECT_NE(cam_res.error.find("EDGEALPR_ENABLE_GSTREAMER=ON"), std::string::npos);
}
#endif

}  // namespace edgealpr::capture::testing
