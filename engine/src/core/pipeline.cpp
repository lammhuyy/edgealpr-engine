#include "edgealpr/core/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <stdexcept>
#include <utility>

#include "edgealpr/core/process_memory.hpp"

namespace edgealpr::core {

namespace {

constexpr std::size_t kBoxFields = 6;
constexpr std::size_t kPlateSlotBytes = 16;

void validate_options(const PipelineOptions& opts,
                      const std::unique_ptr<IFrameSource>& source,
                      const std::unique_ptr<inference::IInferenceBackend>& backend,
                      const std::unique_ptr<IFrameProcessor>& processor,
                      const std::unique_ptr<IResultSink>& sink) {
  if (opts.width == 0 || opts.height == 0) {
    throw std::invalid_argument("Pipeline width and height must be >= 1");
  }
  if (opts.fps <= 0.0) {
    throw std::invalid_argument("Pipeline fps must be > 0");
  }
  if (opts.q1_capacity == 0 || opts.q2_capacity == 0) {
    throw std::invalid_argument("Pipeline queue capacities must be >= 1");
  }
  if (opts.max_finalized_per_frame == 0) {
    throw std::invalid_argument("Pipeline max_finalized_per_frame must be >= 1");
  }
  const std::size_t min_pool_size = opts.q1_capacity + opts.q2_capacity + 3u;
  if (opts.buffer_pool_size < min_pool_size) {
    throw std::invalid_argument("Pipeline buffer_pool_size must be >= q1_capacity + q2_capacity + 3");
  }
  if (!source || (!backend && !processor) || !sink) {
    throw std::invalid_argument("Pipeline source, backend/processor, and sink must be non-null");
  }
  if (opts.pin_threads) {
    std::string pin_err;
    const bool pin_ok =
        opts.log_writer_core >= 0
            ? validate_pipeline_cpu_cores(opts.capture_core, opts.inference_core,
                                          opts.output_core, opts.log_writer_core, &pin_err)
            : validate_pipeline_cpu_cores(opts.capture_core, opts.inference_core,
                                          opts.output_core, &pin_err);
    if (!pin_ok) {
      throw PinningError(pin_err);
    }
  }
}

std::int64_t steady_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::int64_t process_cpu_now_ns() noexcept {
  struct timespec ts {};
  if (::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) {
    return 0;
  }
  return (static_cast<std::int64_t>(ts.tv_sec) * 1000000000LL) +
         static_cast<std::int64_t>(ts.tv_nsec);
}

}  // namespace

Pipeline::Pipeline(PipelineOptions options,
                   std::unique_ptr<IFrameSource> source,
                   std::unique_ptr<inference::IInferenceBackend> backend,
                   std::unique_ptr<IResultSink> sink)
    : options_((validate_options(options, source, backend, nullptr, sink), std::move(options))),
      source_(std::move(source)),
      backend_(std::move(backend)),
      processor_(nullptr),
      sink_(std::move(sink)),
      frame_pool_(options_.buffer_pool_size,
                  options_.width,
                  options_.height,
                  options_.pixel_format),
      result_pool_(options_.buffer_pool_size,
                   ResultPool::kDefaultMaxDetectionsPerFrame,
                   options_.max_finalized_per_frame),
      q1_(options_.q1_capacity),
      q2_(options_.q2_capacity) {}

Pipeline::Pipeline(PipelineOptions options,
                   std::unique_ptr<IFrameSource> source,
                   std::unique_ptr<IFrameProcessor> processor,
                   std::unique_ptr<IResultSink> sink)
    : options_((validate_options(options, source, nullptr, processor, sink), std::move(options))),
      source_(std::move(source)),
      backend_(nullptr),
      processor_(std::move(processor)),
      sink_(std::move(sink)),
      frame_pool_(options_.buffer_pool_size,
                  options_.width,
                  options_.height,
                  options_.pixel_format),
      result_pool_(options_.buffer_pool_size,
                   ResultPool::kDefaultMaxDetectionsPerFrame,
                   options_.max_finalized_per_frame),
      q1_(options_.q1_capacity),
      q2_(options_.q2_capacity) {
  if (processor_ != nullptr) {
    processor_->attach_result_pool(&result_pool_);
  }
}

Pipeline::~Pipeline() {
  stop();
}

void Pipeline::start() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    throw std::logic_error("Pipeline::start() called more than once");
  }

  try {
    sink_->start();
  } catch (...) {
    started_.store(false, std::memory_order_release);
    throw;
  }

  std::promise<int> p1;
  std::promise<InferenceStartStatus> p2;
  std::promise<int> p3;
  std::future<int> f1 = p1.get_future();
  std::future<InferenceStartStatus> f2 = p2.get_future();
  std::future<int> f3 = p3.get_future();

  // Spawn downstream consumers before upstream producer and synchronize T2 startup
  // (pinning + backend initialization) before launching capture.
  t3_output_ = std::thread(&Pipeline::run_output, this, &p3);
  const int rc3 = f3.get();
  if (rc3 != 0) {
    stop();
    throw PinningError(describe_pin_error("logger/output", options_.output_core, rc3));
  }

  t2_inference_ = std::thread(&Pipeline::run_inference, this, &p2);
  const auto t2_status = f2.get();
  if (t2_status.pin_rc != 0) {
    stop();
    throw PinningError(
        describe_pin_error("detector/inference", options_.inference_core, t2_status.pin_rc));
  }
  if (!t2_status.init_ok) {
    stop();
    throw std::runtime_error(t2_status.init_error.empty()
                                 ? "Inference stage thread startup failed"
                                 : t2_status.init_error);
  }

  t1_capture_ = std::thread(&Pipeline::run_capture, this, &p1);
  const int rc1 = f1.get();
  if (rc1 != 0) {
    stop();
    throw PinningError(describe_pin_error("capture", options_.capture_core, rc1));
  }
  rss_start_bytes_ = read_process_rss_bytes();
  wall_start_ns_ = steady_now_ns();
  cpu_start_ns_ = process_cpu_now_ns();
}

void Pipeline::stop() {
  if (!started_.load(std::memory_order_acquire)) {
    return;
  }
  bool expected = false;
  if (!stopped_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return;
  }

  // 1. Stop Stage 1 producer and join T1 so frames_produced_ is immutable.
  stop_capture_.store(true, std::memory_order_release);
  source_->notify_stop();
  if (t1_capture_.joinable()) {
    t1_capture_.join();
  }

  // 2. On fast stop (SIGINT/stop), cancel pending inference in Q1; on natural file EOS, let T2 drain Q1.
  if (!capture_eos_.load(std::memory_order_acquire)) {
    stop_infer_.store(true, std::memory_order_release);
  }
  q1_.close();
  if (t2_inference_.joinable()) {
    t2_inference_.join();
  }
  const std::size_t q1_evicted = q1_.drain_evict([this](pipeline::Frame&& frame) {
    frame_pool_.release(frame.buffer);
  });
  if (q1_evicted > 0) {
    dropped_shutdown_.fetch_add(q1_evicted, std::memory_order_relaxed);
  }

  // 3. Close Q2 and join T3 so queued results drain cleanly, then defensively drain any remainder.
  q2_.close();
  if (t3_output_.joinable()) {
    t3_output_.join();
  }
  std::size_t q2_frame_evicted = 0;
  (void)q2_.drain_evict([this, &q2_frame_evicted](Stage2Packet&& pkt) {
    if (!pkt.is_flush_only && pkt.detection.frame.pool_slot != pipeline::kInvalidPoolSlot) {
      frame_pool_.release(pkt.detection.frame);
      ++q2_frame_evicted;
    }
    result_pool_.release_packet(std::move(pkt));
  });
  if (q2_frame_evicted > 0) {
    dropped_shutdown_.fetch_add(q2_frame_evicted, std::memory_order_relaxed);
  }

  sink_->flush();
  sink_->stop();
  wall_end_ns_ = steady_now_ns();
  cpu_end_ns_ = process_cpu_now_ns();
  rss_end_bytes_ = read_process_rss_bytes();
}

void Pipeline::run_capture(std::promise<int>* pin_promise) {
  int pin_rc = 0;
  if (options_.pin_threads) {
    pin_rc = pin_current_thread_to_core(options_.capture_core);
  }
  if (pin_promise != nullptr) {
    pin_promise->set_value(pin_rc);
  }
  if (pin_rc != 0) {
    return;
  }

  while (!stop_capture_.load(std::memory_order_acquire)) {
    pipeline::Frame frame{};
    const FrameProduceStatus status = source_->produce(frame_pool_, stop_capture_, frame);
    if (status == FrameProduceStatus::kStopped) {
      break;
    }
    if (status == FrameProduceStatus::kEndOfStream) {
      capture_eos_.store(true, std::memory_order_release);
      q1_.close();
      break;
    }
    if (status == FrameProduceStatus::kPoolExhausted) {
      frames_produced_.fetch_add(1, std::memory_order_relaxed);
      dropped_pool_exhausted_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }

    const std::int64_t capture_ts = frame.capture_ts_monotonic_ns;
    frames_produced_.fetch_add(1, std::memory_order_relaxed);
    if (auto evicted = q1_.push_drop_oldest(frame)) {
      frame_pool_.release(evicted->buffer);
    }
    stage1_hist_.record_ns(steady_now_ns() - capture_ts);
  }

  source_->close();
  if (capture_eos_.load(std::memory_order_acquire) && options_.on_capture_eos) {
    try {
      options_.on_capture_eos();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // Never throw out of capture thread.
    }
  }
}

void Pipeline::run_inference(std::promise<InferenceStartStatus>* start_promise) {
  InferenceStartStatus start_status{};
  if (options_.pin_threads) {
    start_status.pin_rc = pin_current_thread_to_core(options_.inference_core);
  }
  if (start_status.pin_rc == 0 && processor_ != nullptr) {
    try {
      start_status.init_ok = processor_->on_thread_start(&start_status.init_error);
    } catch (const std::exception& e) {
      start_status.init_ok = false;
      start_status.init_error = e.what();
    } catch (...) {
      start_status.init_ok = false;
      start_status.init_error = "Unknown exception in IFrameProcessor::on_thread_start";
    }
  }
  if (start_promise != nullptr) {
    start_promise->set_value(start_status);
  }
  if (start_status.pin_rc != 0 || !start_status.init_ok) {
    return;
  }

  const inference::Shape expected_shape =
      backend_ ? backend_->input_shape() : inference::Shape{};
  const std::size_t payload_bytes = FrameBufferPool::compute_frame_bytes(
      options_.width, options_.height, options_.pixel_format);

  while (true) {
    auto frame_opt = q1_.pop_wait();
    if (!frame_opt.has_value()) {
      break;
    }

    if (stop_infer_.load(std::memory_order_acquire)) {
      frame_pool_.release(frame_opt->buffer);
      dropped_shutdown_.fetch_add(1, std::memory_order_relaxed);
      break;
    }

    const std::int64_t t2_start_ns = steady_now_ns();
    auto pkt_opt = result_pool_.acquire_packet();
    if (!pkt_opt.has_value()) {
      frame_pool_.release(frame_opt->buffer);
      dropped_infer_error_.fetch_add(1, std::memory_order_relaxed);
      stage2_hist_.record_ns(steady_now_ns() - t2_start_ns);
      continue;
    }

    if (processor_ != nullptr) {
      if (!processor_->process(*frame_opt, pkt_opt->detection, pkt_opt->finalized_tracks)) {
        frame_pool_.release(frame_opt->buffer);
        result_pool_.release_packet(std::move(*pkt_opt));
        dropped_infer_error_.fetch_add(1, std::memory_order_relaxed);
        stage2_hist_.record_ns(steady_now_ns() - t2_start_ns);
        continue;
      }
      pkt_opt->detection.frame = frame_opt->buffer;
      pkt_opt->detection.seq_no = frame_opt->seq_no;
      pkt_opt->detection.capture_ts_monotonic_ns = frame_opt->capture_ts_monotonic_ns;
    } else {
      const inference::TensorView input_view{
          frame_opt->buffer.data,
          payload_bytes,
          expected_shape,
          inference::DataType::kUInt8,
          "images",
      };

      const auto infer_res = backend_->infer(input_view);
      if (!infer_res.ok()) {
        frame_pool_.release(frame_opt->buffer);
        result_pool_.release_packet(std::move(*pkt_opt));
        dropped_infer_error_.fetch_add(1, std::memory_order_relaxed);
        stage2_hist_.record_ns(steady_now_ns() - t2_start_ns);
        continue;
      }

      pkt_opt->detection.frame = frame_opt->buffer;
      pkt_opt->detection.seq_no = frame_opt->seq_no;
      pkt_opt->detection.capture_ts_monotonic_ns = frame_opt->capture_ts_monotonic_ns;
      if (infer_res.value.has_value()) {
        decode_outputs(*infer_res.value, pkt_opt->detection);
      }
    }

    if (auto evicted = q2_.push_drop_oldest(std::move(*pkt_opt))) {
      if (!evicted->is_flush_only &&
          evicted->detection.frame.pool_slot != pipeline::kInvalidPoolSlot) {
        frame_pool_.release(evicted->detection.frame);
      }
      result_pool_.release_packet(std::move(*evicted));
    }
    stage2_hist_.record_ns(steady_now_ns() - t2_start_ns);
  }

  if (processor_ != nullptr) {
    if (auto flush_pkt = result_pool_.acquire_packet()) {
      flush_pkt->is_flush_only = true;
      processor_->flush_finalized(flush_pkt->finalized_tracks);
      if (!flush_pkt->finalized_tracks.empty()) {
        if (auto evicted = q2_.push_drop_oldest(std::move(*flush_pkt))) {
          if (!evicted->is_flush_only &&
              evicted->detection.frame.pool_slot != pipeline::kInvalidPoolSlot) {
            frame_pool_.release(evicted->detection.frame);
          }
          result_pool_.release_packet(std::move(*evicted));
        }
      } else {
        result_pool_.release_packet(std::move(*flush_pkt));
      }
    }
  }

  if (processor_ != nullptr) {
    processor_->on_thread_stop();
  }
}

void Pipeline::run_output(std::promise<int>* pin_promise) {
  int pin_rc = 0;
  if (options_.pin_threads) {
    pin_rc = pin_current_thread_to_core(options_.output_core);
  }
  if (pin_promise != nullptr) {
    pin_promise->set_value(pin_rc);
  }
  if (pin_rc != 0) {
    return;
  }

  while (true) {
    auto pkt_opt = q2_.pop_wait();
    if (!pkt_opt.has_value()) {
      break;
    }

    if (pkt_opt->is_flush_only) {
      if (!pkt_opt->finalized_tracks.empty() && sink_->handles_finalized_tracks()) {
        (void)sink_->write_finalized_records(pkt_opt->finalized_tracks.data(),
                                             pkt_opt->finalized_tracks.size(),
                                             options_.model_package_version,
                                             options_.backend_name);
      }
      result_pool_.release_packet(std::move(*pkt_opt));
      continue;
    }

    const std::int64_t t3_start_ns = steady_now_ns();
    const std::int64_t capture_ts = pkt_opt->detection.capture_ts_monotonic_ns;
    bool write_ok = true;
    if (sink_->handles_finalized_tracks()) {
      if (!pkt_opt->finalized_tracks.empty()) {
        write_ok = sink_->write_finalized_records(pkt_opt->finalized_tracks.data(),
                                                  pkt_opt->finalized_tracks.size(),
                                                  options_.model_package_version,
                                                  options_.backend_name);
      }
    } else {
      write_ok = sink_->write_result(
          pkt_opt->detection, options_.model_package_version, options_.backend_name);
    }

    frame_pool_.release(pkt_opt->detection.frame);
    result_pool_.release_packet(std::move(*pkt_opt));

    const std::int64_t t3_end_ns = steady_now_ns();
    stage3_hist_.record_ns(t3_end_ns - t3_start_ns);
    if (write_ok) {
      frames_processed_.fetch_add(1, std::memory_order_relaxed);
      e2e_hist_.record_ns(t3_end_ns - capture_ts);
    } else {
      dropped_output_error_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void Pipeline::decode_outputs(const inference::TensorViewSet& outputs,
                              pipeline::DetectionResult& out) const noexcept {
  if (outputs.count == 0) {
    return;
  }

  const inference::TensorView& boxes_view = outputs.tensors[0];
  if (boxes_view.data == nullptr || boxes_view.dtype != inference::DataType::kFloat32 ||
      boxes_view.shape.rank != 3 || boxes_view.shape.dims[0] != 1 ||
      boxes_view.shape.dims[1] <= 0 || boxes_view.shape.dims[2] != static_cast<std::int64_t>(kBoxFields)) {
    return;
  }

  const auto raw_count = static_cast<std::size_t>(boxes_view.shape.dims[1]);
  const std::size_t max_safe = std::min({out.boxes.capacity(), out.track_ids.capacity(), out.ocr_results.capacity()});
  const std::size_t count = std::min(raw_count, max_safe);
  const auto* boxes_data = static_cast<const float*>(boxes_view.data);

  const char* texts_data = nullptr;
  std::size_t texts_count = 0;
  if (outputs.count >= 2) {
    const inference::TensorView& texts_view = outputs.tensors[1];
    if (texts_view.data != nullptr && texts_view.dtype == inference::DataType::kUInt8 &&
        texts_view.shape.rank == 3 && texts_view.shape.dims[0] == 1 &&
        texts_view.shape.dims[1] > 0 &&
        texts_view.shape.dims[2] == static_cast<std::int64_t>(kPlateSlotBytes)) {
      texts_data = static_cast<const char*>(texts_view.data);
      texts_count = static_cast<std::size_t>(texts_view.shape.dims[1]);
    }
  }

  for (std::size_t i = 0; i < count; ++i) {
    const float* row = boxes_data + (i * kBoxFields);
    out.boxes.push_back(pipeline::DetectionBox{
        pipeline::BoundingBox{row[0], row[1], row[2], row[3]},
        row[4],
    });
    const std::uint64_t track_id = row[5] >= 0.0f ? static_cast<std::uint64_t>(row[5]) : 0u;
    out.track_ids.push_back(track_id);

    if (texts_data != nullptr && i < texts_count) {
      const char* slot = texts_data + (i * kPlateSlotBytes);
      std::size_t len = 0;
      while (len < kPlateSlotBytes - 1u && slot[len] != '\0') {
        ++len;
      }
      if (len > 0) {
        pipeline::OcrResult ocr{};
        ocr.text.assign(slot, len);
        ocr.confidence = row[4];
        out.ocr_results.emplace_back(std::move(ocr));
      } else {
        out.ocr_results.emplace_back(std::nullopt);
      }
    } else {
      out.ocr_results.emplace_back(std::nullopt);
    }
  }
}

PipelineCountersSnapshot Pipeline::snapshot() const {
  PipelineCountersSnapshot snap{};
  snap.frames_produced = frames_produced_.load(std::memory_order_relaxed);
  snap.frames_processed = frames_processed_.load(std::memory_order_relaxed);
  snap.dropped_pool_exhausted = dropped_pool_exhausted_.load(std::memory_order_relaxed);
  snap.dropped_infer_error = dropped_infer_error_.load(std::memory_order_relaxed);
  snap.dropped_output_error = dropped_output_error_.load(std::memory_order_relaxed);
  snap.dropped_shutdown = dropped_shutdown_.load(std::memory_order_relaxed);

  snap.q1 = q1_.snapshot();
  snap.q2 = q2_.snapshot();
  snap.dropped_q1_overflow = snap.q1.counters.dropped;
  snap.dropped_q2_overflow = snap.q2.counters.dropped;

  snap.pool_capacity = frame_pool_.capacity();
  snap.pool_in_use = frame_pool_.in_use_count();
  snap.result_pool_in_use = result_pool_.in_use_count();
  return snap;
}

PipelineMetrics Pipeline::collect_metrics() const {
  const auto snap = snapshot();
  PipelineMetrics metrics{};
  metrics.stage1_capture = stage1_hist_;
  metrics.stage2_inference = stage2_hist_;
  metrics.stage3_output = stage3_hist_;
  metrics.end_to_end = e2e_hist_;
  metrics.frames_produced = snap.frames_produced;
  metrics.frames_processed = snap.frames_processed;
  metrics.dropped_pool_exhausted = snap.dropped_pool_exhausted;
  metrics.dropped_q1_overflow = snap.dropped_q1_overflow;
  metrics.dropped_infer_error = snap.dropped_infer_error;
  metrics.dropped_q2_overflow = snap.dropped_q2_overflow;
  metrics.dropped_output_error = snap.dropped_output_error;
  metrics.dropped_shutdown = snap.dropped_shutdown;
  metrics.pool_capacity = snap.pool_capacity;
  metrics.pool_in_use_at_shutdown = snap.pool_in_use;
  if (source_ != nullptr) {
    const auto stats = source_->capture_stats();
    metrics.capture_errors = stats.errors;
    metrics.capture_retries = stats.retries;
  }
  metrics.rss_start_bytes = rss_start_bytes_;
  metrics.rss_end_bytes = rss_end_bytes_;
  if (processor_ != nullptr) {
    const auto st = processor_->stage_stats();
    metrics.ocr_calls = st.ocr_calls;
    metrics.tracks_created = st.tracks_created;
    metrics.tracks_confirmed = st.tracks_confirmed;
    metrics.tracks_expired = st.tracks_expired;
    metrics.tracks_dropped_capacity = st.tracks_dropped_capacity;
  }
  if (sink_ != nullptr) {
    const auto lw = sink_->log_writer_stats();
    metrics.log_queue = lw.queue;
    metrics.log_records_written = lw.records_written;
    metrics.log_write_errors = lw.write_errors;
  }
  metrics.wall_time_sec =
      wall_end_ns_ > wall_start_ns_
          ? static_cast<double>(wall_end_ns_ - wall_start_ns_) / 1e9
          : 0.0;
  metrics.cpu_time_sec =
      cpu_end_ns_ > cpu_start_ns_
          ? static_cast<double>(cpu_end_ns_ - cpu_start_ns_) / 1e9
          : 0.0;
  metrics.q1 = snap.q1;
  metrics.q2 = snap.q2;
  return metrics;
}

const PipelineOptions& Pipeline::options() const noexcept {
  return options_;
}

}  // namespace edgealpr::core
