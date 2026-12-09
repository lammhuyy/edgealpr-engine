#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>

#include "edgealpr/core/bounded_spsc_queue.hpp"
#include "edgealpr/core/frame_buffer_pool.hpp"
#include "edgealpr/core/metrics.hpp"
#include "edgealpr/core/result_pool.hpp"
#include "edgealpr/core/thread_pinning.hpp"
#include "inference_backend.hpp"
#include "messages.hpp"

namespace edgealpr::core {

enum class FrameProduceStatus : std::uint8_t {
  kProduced = 0,
  kPoolExhausted,
  kEndOfStream,
  kStopped,
};

struct CaptureSourceStats {
  std::uint64_t errors = 0;
  std::uint64_t retries = 0;
};

/// Abstract frame capture source owned exclusively by Thread 1 (capture).
class IFrameSource {
 public:
  virtual ~IFrameSource() = default;

  /// Waits for the next frame interval and populates `out_frame` using a handle
  /// acquired from `pool`. Must return immediately with kStopped when `stop_requested`
  /// is signaled via `notify_stop()`.
  virtual FrameProduceStatus produce(FrameBufferPool& pool,
                                     const std::atomic<bool>& stop_requested,
                                     pipeline::Frame& out_frame) noexcept = 0;

  /// Wakes `produce()` if it is waiting on a frame cadence timer or retry backoff.
  virtual void notify_stop() noexcept = 0;

  /// Optional T1-only teardown invoked right before Thread 1 exits.
  virtual void close() noexcept {}

  /// Returns monotonic fault/retry counters owned by the source.
  [[nodiscard]] virtual CaptureSourceStats capture_stats() const noexcept { return {}; }
};

struct InferenceStageStats {
  std::uint64_t ocr_calls = 0;
  std::uint64_t tracks_created = 0;
  std::uint64_t tracks_confirmed = 0;
  std::uint64_t tracks_expired = 0;
  std::uint64_t tracks_dropped_capacity = 0;
};

struct LogWriterStats {
  QueueSnapshot queue{};
  std::uint64_t records_written = 0;
  std::uint64_t write_errors = 0;
  std::uint64_t rotations = 0;
};

/// Abstract result output sink owned exclusively by Thread 3 (output).
class IResultSink {
 public:
  virtual ~IResultSink() = default;

  /// Optional startup lifecycle hook (e.g. launching and pinning T3 log-writer helper).
  virtual void start() {}

  /// Optional shutdown lifecycle hook called after flush() during Pipeline::stop().
  virtual void stop() noexcept {}

  /// Returns true when the sink consumes finalized per-track records instead of per-frame results.
  [[nodiscard]] virtual bool handles_finalized_tracks() const noexcept { return false; }

  /// Writes finalized per-frame results for `result` without throwing. Returns false on sink write error.
  virtual bool write_result(const pipeline::DetectionResult& result,
                            const std::string& model_package_version,
                            const std::string& backend_name) noexcept = 0;

  /// Writes finalized per-track records without throwing. Returns false on error.
  virtual bool write_finalized_records(const FinalizedTrackRecord* records,
                                       std::size_t count,
                                       const std::string& model_package_version,
                                       const std::string& backend_name) noexcept {
    (void)records;
    (void)count;
    (void)model_package_version;
    (void)backend_name;
    return true;
  }

  /// Flushes any buffered output during graceful shutdown.
  virtual void flush() noexcept = 0;

  /// Returns monotonic log-writer queue/write/error counters.
  [[nodiscard]] virtual LogWriterStats log_writer_stats() const noexcept { return {}; }
};

/// Abstract Stage 2 frame processor owned exclusively by Thread 2 (inference).
/// Keeps Pipeline independent of concrete vision/model-package modules.
class IFrameProcessor {
 public:
  virtual ~IFrameProcessor() = default;

  /// Optional startup hook invoked on Thread 2 (inference) after CPU pinning
  /// and before Thread 1 (capture) launches. Return false on startup failure.
  virtual bool on_thread_start(std::string* error_out) {
    (void)error_out;
    return true;
  }

  /// Optional teardown hook invoked on Thread 2 (inference) right before exit.
  virtual void on_thread_stop() noexcept {}

  /// Optional startup hook allowing a processor to borrow preallocated OCR text
  /// buffers from Pipeline's ResultPool for zero-allocation hot-path strings.
  virtual void attach_result_pool(ResultPool* pool) noexcept { (void)pool; }

  /// Runs inference/postprocessing on `frame` and populates `out` without throwing
  /// or allocating on the hot path. Returns false if inference failed.
  virtual bool process(const pipeline::Frame& frame,
                       pipeline::DetectionResult& out) noexcept = 0;

  /// Extended Stage 2 entry point also emitting any tracks finalized on this frame.
  virtual bool process(const pipeline::Frame& frame,
                       pipeline::DetectionResult& out,
                       std::vector<FinalizedTrackRecord>& finalized_out) noexcept {
    finalized_out.clear();
    return process(frame, out);
  }

  /// Flushes any remaining confirmed tracks with valid unemitted OCR reads at EOS/stop.
  virtual void flush_finalized(std::vector<FinalizedTrackRecord>& finalized_out) noexcept {
    finalized_out.clear();
  }

  /// Returns monotonic tracker and OCR-call counters owned by Stage 2.
  [[nodiscard]] virtual InferenceStageStats stage_stats() const noexcept { return {}; }
};

/// Core-only configuration struct (zero JSON dependency) per data-model.md §2.7.
struct PipelineOptions {
  std::uint32_t width = 640;
  std::uint32_t height = 480;
  double fps = 30.0;
  pipeline::PixelFormat pixel_format = pipeline::PixelFormat::kBGR8;
  std::size_t buffer_pool_size = 16;
  std::size_t q1_capacity = 4;
  std::size_t q2_capacity = 4;
  std::size_t max_finalized_per_frame = ResultPool::kDefaultMaxFinalizedPerFrame;
  bool pin_threads = false;
  int capture_core = 0;
  int inference_core = 1;
  int output_core = 2;
  int log_writer_core = -1;
  std::string model_package_version = "0.1.0";
  std::string backend_name = "fake";
  std::function<void()> on_capture_eos{};
};

struct PipelineCountersSnapshot {
  std::uint64_t frames_produced = 0;
  std::uint64_t frames_processed = 0;
  std::uint64_t dropped_pool_exhausted = 0;
  std::uint64_t dropped_q1_overflow = 0;
  std::uint64_t dropped_infer_error = 0;
  std::uint64_t dropped_q2_overflow = 0;
  std::uint64_t dropped_output_error = 0;
  std::uint64_t dropped_shutdown = 0;
  QueueSnapshot q1{};
  QueueSnapshot q2{};
  std::size_t pool_capacity = 0;
  std::size_t pool_in_use = 0;
  std::size_t result_pool_in_use = 0;

  [[nodiscard]] std::uint64_t total_dropped() const noexcept {
    return dropped_pool_exhausted + dropped_q1_overflow + dropped_infer_error +
           dropped_q2_overflow + dropped_output_error + dropped_shutdown;
  }

  [[nodiscard]] bool accounting_ok() const noexcept {
    return frames_produced == frames_processed + total_dropped();
  }
};

/// Three-thread producer-consumer pipeline with strict single-owner stage isolation:
/// T1 (capture) -> Q1 -> T2 (inference) -> Q2 -> T3 (output).
class Pipeline {
 public:
  Pipeline(PipelineOptions options,
           std::unique_ptr<IFrameSource> source,
           std::unique_ptr<inference::IInferenceBackend> backend,
           std::unique_ptr<IResultSink> sink);
  Pipeline(PipelineOptions options,
           std::unique_ptr<IFrameSource> source,
           std::unique_ptr<IFrameProcessor> processor,
           std::unique_ptr<IResultSink> sink);
  ~Pipeline();

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&&) = delete;
  Pipeline& operator=(Pipeline&&) = delete;

  /// Launches T3, T2, and T1 and enforces CPU pinning handshake if enabled.
  /// Throws PinningError after cleanly joining started threads if pinning fails.
  void start();

  /// Idempotent graceful shutdown: stops T1, drains/joins T2, drains/joins T3,
  /// and guarantees all handles are returned to the pool.
  void stop();

  [[nodiscard]] PipelineCountersSnapshot snapshot() const;

  /// Returns full latency histograms and accounting metrics. Call after stop().
  [[nodiscard]] PipelineMetrics collect_metrics() const;

  [[nodiscard]] const PipelineOptions& options() const noexcept;

 private:
  struct InferenceStartStatus {
    int pin_rc = 0;
    bool init_ok = true;
    std::string init_error{};
  };

  void run_capture(std::promise<int>* pin_promise);
  void run_inference(std::promise<InferenceStartStatus>* start_promise);
  void run_output(std::promise<int>* pin_promise);

  void decode_outputs(const inference::TensorViewSet& outputs,
                      pipeline::DetectionResult& out) const noexcept;

  PipelineOptions options_;
  std::unique_ptr<IFrameSource> source_;
  std::unique_ptr<inference::IInferenceBackend> backend_;
  std::unique_ptr<IFrameProcessor> processor_;
  std::unique_ptr<IResultSink> sink_;

  FrameBufferPool frame_pool_;
  ResultPool result_pool_;
  BoundedSpscQueue<pipeline::Frame> q1_;
  BoundedSpscQueue<Stage2Packet> q2_;

  std::atomic<bool> started_{false};
  std::atomic<bool> stopped_{false};
  std::atomic<bool> stop_capture_{false};
  std::atomic<bool> stop_infer_{false};
  std::atomic<bool> capture_eos_{false};

  std::uint64_t rss_start_bytes_ = 0;
  std::uint64_t rss_end_bytes_ = 0;
  std::int64_t wall_start_ns_ = 0;
  std::int64_t wall_end_ns_ = 0;
  std::int64_t cpu_start_ns_ = 0;
  std::int64_t cpu_end_ns_ = 0;

  std::atomic<std::uint64_t> frames_produced_{0};
  std::atomic<std::uint64_t> frames_processed_{0};
  std::atomic<std::uint64_t> dropped_pool_exhausted_{0};
  std::atomic<std::uint64_t> dropped_infer_error_{0};
  std::atomic<std::uint64_t> dropped_output_error_{0};
  std::atomic<std::uint64_t> dropped_shutdown_{0};

  // Single-writer histograms: T1 owns stage1_hist_, T2 owns stage2_hist_,
  // T3 owns stage3_hist_ and e2e_hist_. Read on main thread only after stop() joins.
  LatencyHistogram stage1_hist_{};
  LatencyHistogram stage2_hist_{};
  LatencyHistogram stage3_hist_{};
  LatencyHistogram e2e_hist_{};

  std::thread t1_capture_{};
  std::thread t2_inference_{};
  std::thread t3_output_{};
};

}  // namespace edgealpr::core
