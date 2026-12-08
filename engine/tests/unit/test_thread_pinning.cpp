#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/core/thread_pinning.hpp"

namespace edgealpr::core::testing {

namespace {

class StubZeroDetBackend final : public inference::IInferenceBackend {
 public:
  StubZeroDetBackend() = default;
  StubZeroDetBackend(std::atomic<int>* captured_core, std::atomic<bool>* recorded)
      : captured_core_(captured_core), recorded_(recorded) {}

  inference::Status load(const inference::ModelSpec& spec) override {
    in_shape_ = spec.input.shape;
    return inference::Status::Ok();
  }
  inference::Result<inference::TensorViewSet> infer(
      const inference::TensorView& /*input*/) override {
    if (captured_core_ != nullptr && recorded_ != nullptr &&
        !recorded_->exchange(true, std::memory_order_acq_rel)) {
      const auto cores = get_current_thread_affinity_cores();
      captured_core_->store(cores.size() == 1 ? cores[0] : -1, std::memory_order_release);
    }
    return inference::Result<inference::TensorViewSet>::Ok(inference::TensorViewSet{});
  }
  inference::BackendInfo info() const override {
    return {"stub", inference::Precision::kFp32, "cpu"};
  }
  inference::Shape input_shape() const noexcept override { return in_shape_; }
  std::vector<inference::Shape> output_shapes() const override { return {}; }

 private:
  inference::Shape in_shape_{{1, 3, 32, 32}, 4};
  std::atomic<int>* captured_core_ = nullptr;
  std::atomic<bool>* recorded_ = nullptr;
};

class AffinityCapturingSource final : public IFrameSource {
 public:
  AffinityCapturingSource(std::atomic<int>& captured_core,
                          std::atomic<bool>& recorded)
      : captured_core_(captured_core), recorded_(recorded) {}

  FrameProduceStatus produce(FrameBufferPool& pool,
                             const std::atomic<bool>& stop_requested,
                             pipeline::Frame& out_frame) noexcept override {
    if (!recorded_.exchange(true, std::memory_order_acq_rel)) {
      const auto cores = get_current_thread_affinity_cores();
      captured_core_.store(cores.size() == 1 ? cores[0] : -1, std::memory_order_release);
    }
    if (stop_requested.load(std::memory_order_acquire)) {
      return FrameProduceStatus::kStopped;
    }
    auto h = pool.acquire();
    if (!h.has_value()) {
      return FrameProduceStatus::kPoolExhausted;
    }
    out_frame.buffer = *h;
    out_frame.seq_no = seq_++;
    out_frame.capture_ts_monotonic_ns = 1000;
    out_frame.width = 32;
    out_frame.height = 32;
    out_frame.pixel_format = pipeline::PixelFormat::kBGR8;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return FrameProduceStatus::kProduced;
  }

  void notify_stop() noexcept override {}

 private:
  std::atomic<int>& captured_core_;
  std::atomic<bool>& recorded_;
  std::uint64_t seq_ = 0;
};

class AffinityCapturingSink final : public IResultSink {
 public:
  AffinityCapturingSink(std::atomic<int>& captured_core,
                        std::atomic<bool>& recorded)
      : captured_core_(captured_core), recorded_(recorded) {}

  bool write_result(const pipeline::DetectionResult& /*result*/,
                    const std::string& /*model_package_version*/,
                    const std::string& /*backend_name*/) noexcept override {
    if (!recorded_.exchange(true, std::memory_order_acq_rel)) {
      const auto cores = get_current_thread_affinity_cores();
      captured_core_.store(cores.size() == 1 ? cores[0] : -1, std::memory_order_release);
    }
    return true;
  }

  void flush() noexcept override {}

 private:
  std::atomic<int>& captured_core_;
  std::atomic<bool>& recorded_;
};

}  // namespace

TEST(ThreadPinningTest, ValidatesAllowedAndDisallowedCores) {
  const auto allowed = get_allowed_cpu_cores();
  ASSERT_FALSE(allowed.empty());

  std::string err;
  EXPECT_TRUE(is_cpu_core_allowed(allowed.front(), &err));
  EXPECT_TRUE(validate_pipeline_cpu_cores(allowed.front(), allowed.front(), allowed.front(), &err));
  EXPECT_TRUE(validate_pipeline_cpu_cores(
      allowed.front(), allowed.front(), allowed.front(), allowed.back(), &err));

  EXPECT_FALSE(is_cpu_core_allowed(-1, &err));
  EXPECT_FALSE(err.empty());
  EXPECT_FALSE(is_cpu_core_allowed(99999, &err));
  EXPECT_FALSE(err.empty());
  EXPECT_FALSE(validate_pipeline_cpu_cores(allowed.front(), 99999, allowed.front(), &err));
  EXPECT_FALSE(validate_pipeline_cpu_cores(
      allowed.front(), allowed.front(), allowed.front(), 99999, &err));
  EXPECT_FALSE(err.empty());
}

TEST(ThreadPinningTest, PinsWorkerThreadToConfiguredCore) {
  const auto allowed = get_allowed_cpu_cores();
  ASSERT_FALSE(allowed.empty());
  const int target_core = allowed.back();

  int pin_rc = -1;
  std::vector<int> active_cores;
  std::thread worker([&]() {
    pin_rc = pin_current_thread_to_core(target_core);
    active_cores = get_current_thread_affinity_cores();
  });
  worker.join();

  EXPECT_EQ(pin_rc, 0);
  ASSERT_EQ(active_cores.size(), 1u);
  EXPECT_EQ(active_cores[0], target_core);
}

TEST(ThreadPinningTest, PipelinePinsWorkerThreadsAndFailsLoudOnDisallowedCore) {
  const auto allowed = get_allowed_cpu_cores();
  ASSERT_FALSE(allowed.empty());
  const int c1 = allowed[0];
  const int c2 = allowed[1 % allowed.size()];
  const int c3 = allowed[2 % allowed.size()];
  const int c4 = allowed[3 % allowed.size()];

  // Reject disallowed core before spawning threads.
  {
    PipelineOptions bad_opts{};
    bad_opts.width = 32;
    bad_opts.height = 32;
    bad_opts.fps = 30.0;
    bad_opts.pin_threads = true;
    bad_opts.capture_core = 99999;
    bad_opts.inference_core = c2;
    bad_opts.output_core = c3;

    std::atomic<int> dummy_core{-1};
    std::atomic<bool> dummy_rec{false};
    auto backend = std::make_unique<StubZeroDetBackend>();

    EXPECT_THROW(
        Pipeline(bad_opts,
                 std::make_unique<AffinityCapturingSource>(dummy_core, dummy_rec),
                 std::move(backend),
                 std::make_unique<AffinityCapturingSink>(dummy_core, dummy_rec)),
        PinningError);
  }

  // Reject disallowed log_writer_core before spawning threads.
  {
    PipelineOptions bad_lw_opts{};
    bad_lw_opts.width = 32;
    bad_lw_opts.height = 32;
    bad_lw_opts.fps = 30.0;
    bad_lw_opts.pin_threads = true;
    bad_lw_opts.capture_core = c1;
    bad_lw_opts.inference_core = c2;
    bad_lw_opts.output_core = c3;
    bad_lw_opts.log_writer_core = 99999;

    std::atomic<int> dummy_core{-1};
    std::atomic<bool> dummy_rec{false};
    auto backend = std::make_unique<StubZeroDetBackend>();

    EXPECT_THROW(
        Pipeline(bad_lw_opts,
                 std::make_unique<AffinityCapturingSource>(dummy_core, dummy_rec),
                 std::move(backend),
                 std::make_unique<AffinityCapturingSink>(dummy_core, dummy_rec)),
        PinningError);
  }

  // Verify T1, T2, and T3 run on their pinned cores (with 4-core log_writer_core configured).
  PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 60.0;
  opts.pin_threads = true;
  opts.capture_core = c1;
  opts.inference_core = c2;
  opts.output_core = c3;
  opts.log_writer_core = c4;

  std::atomic<int> t1_core{-1};
  std::atomic<bool> t1_rec{false};
  std::atomic<int> t2_core{-1};
  std::atomic<bool> t2_rec{false};
  std::atomic<int> t3_core{-1};
  std::atomic<bool> t3_rec{false};

  auto backend = std::make_unique<StubZeroDetBackend>(&t2_core, &t2_rec);

  Pipeline pipeline(opts,
                    std::make_unique<AffinityCapturingSource>(t1_core, t1_rec),
                    std::move(backend),
                    std::make_unique<AffinityCapturingSink>(t3_core, t3_rec));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  pipeline.stop();

  EXPECT_EQ(t1_core.load(std::memory_order_acquire), c1);
  EXPECT_EQ(t2_core.load(std::memory_order_acquire), c2);
  EXPECT_EQ(t3_core.load(std::memory_order_acquire), c3);
}

}  // namespace edgealpr::core::testing
