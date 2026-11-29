#include "edgealpr/core/pipeline.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace edgealpr::core {

namespace {

constexpr std::size_t kBoxFields = 6;
constexpr std::size_t kPlateSlotBytes = 16;

void validate_options(const PipelineOptions& opts,
                      const std::unique_ptr<IFrameSource>& source,
                      const std::unique_ptr<inference::IInferenceBackend>& backend,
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
  const std::size_t min_pool_size = opts.q1_capacity + opts.q2_capacity + 3u;
  if (opts.buffer_pool_size < min_pool_size) {
    throw std::invalid_argument("Pipeline buffer_pool_size must be >= q1_capacity + q2_capacity + 3");
  }
  if (!source || !backend || !sink) {
    throw std::invalid_argument("Pipeline source, backend, and sink must be non-null");
  }
}

}  // namespace

Pipeline::Pipeline(PipelineOptions options,
                   std::unique_ptr<IFrameSource> source,
                   std::unique_ptr<inference::IInferenceBackend> backend,
                   std::unique_ptr<IResultSink> sink)
    : options_((validate_options(options, source, backend, sink), std::move(options))),
      source_(std::move(source)),
      backend_(std::move(backend)),
      sink_(std::move(sink)),
      frame_pool_(options_.buffer_pool_size,
                  options_.width,
                  options_.height,
                  options_.pixel_format),
      result_pool_(options_.buffer_pool_size, ResultPool::kDefaultMaxDetectionsPerFrame),
      q1_(options_.q1_capacity),
      q2_(options_.q2_capacity) {}

Pipeline::~Pipeline() {
  stop();
}

void Pipeline::start() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    throw std::logic_error("Pipeline::start() called more than once");
  }

  // Spawn downstream consumers before upstream producer.
  t3_output_ = std::thread(&Pipeline::run_output, this);
  t2_inference_ = std::thread(&Pipeline::run_inference, this);
  t1_capture_ = std::thread(&Pipeline::run_capture, this);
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

  // 2. Signal Stage 2 to stop, close Q1, join T2, and evict any unstarted Q1 frames.
  stop_infer_.store(true, std::memory_order_release);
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
  const std::size_t q2_evicted = q2_.drain_evict([this](pipeline::DetectionResult&& res) {
    frame_pool_.release(res.frame);
    result_pool_.release(std::move(res));
  });
  if (q2_evicted > 0) {
    dropped_shutdown_.fetch_add(q2_evicted, std::memory_order_relaxed);
  }

  sink_->flush();
}

void Pipeline::run_capture() {
  while (!stop_capture_.load(std::memory_order_acquire)) {
    pipeline::Frame frame{};
    const FrameProduceStatus status = source_->produce(frame_pool_, stop_capture_, frame);
    if (status == FrameProduceStatus::kStopped) {
      break;
    }
    if (status == FrameProduceStatus::kPoolExhausted) {
      frames_produced_.fetch_add(1, std::memory_order_relaxed);
      dropped_pool_exhausted_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }

    frames_produced_.fetch_add(1, std::memory_order_relaxed);
    if (auto evicted = q1_.push_drop_oldest(frame)) {
      frame_pool_.release(evicted->buffer);
    }
  }
}

void Pipeline::run_inference() {
  const inference::Shape expected_shape = backend_->input_shape();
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
      dropped_infer_error_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }

    auto res_opt = result_pool_.acquire();
    if (!res_opt.has_value()) {
      frame_pool_.release(frame_opt->buffer);
      dropped_infer_error_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }

    res_opt->frame = frame_opt->buffer;
    res_opt->seq_no = frame_opt->seq_no;
    res_opt->capture_ts_monotonic_ns = frame_opt->capture_ts_monotonic_ns;
    if (infer_res.value.has_value()) {
      decode_outputs(*infer_res.value, *res_opt);
    }

    if (auto evicted = q2_.push_drop_oldest(std::move(*res_opt))) {
      frame_pool_.release(evicted->frame);
      result_pool_.release(std::move(*evicted));
    }
  }
}

void Pipeline::run_output() {
  while (true) {
    auto res_opt = q2_.pop_wait();
    if (!res_opt.has_value()) {
      break;
    }

    const bool write_ok = sink_->write_result(
        *res_opt, options_.model_package_version, options_.backend_name);

    frame_pool_.release(res_opt->frame);
    result_pool_.release(std::move(*res_opt));

    if (write_ok) {
      frames_processed_.fetch_add(1, std::memory_order_relaxed);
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

const PipelineOptions& Pipeline::options() const noexcept {
  return options_;
}

}  // namespace edgealpr::core
