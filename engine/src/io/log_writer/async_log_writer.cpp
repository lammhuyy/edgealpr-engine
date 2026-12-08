#include "edgealpr/io/log_writer/async_log_writer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "edgealpr/core/thread_pinning.hpp"

namespace edgealpr::io::log_writer {

namespace {

std::int64_t now_utc_epoch_us() noexcept {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::size_t clamp_utf8_plate(const char* text,
                             std::size_t len,
                             std::size_t max_codepoints,
                             std::size_t max_bytes) noexcept {
  if (text == nullptr || len == 0u) {
    return 0u;
  }
  const std::size_t limit = std::min(len, max_bytes);
  std::size_t i = 0u;
  std::size_t codepoints = 0u;
  while (i < limit && codepoints < max_codepoints) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::size_t seq_len = 1u;
    if ((lead & 0x80u) == 0u) {
      seq_len = 1u;
    } else if ((lead & 0xE0u) == 0xC0u) {
      seq_len = 2u;
    } else if ((lead & 0xF0u) == 0xE0u) {
      seq_len = 3u;
    } else if ((lead & 0xF8u) == 0xF0u) {
      seq_len = 4u;
    } else {
      break;
    }
    if (i + seq_len > limit) {
      break;
    }
    i += seq_len;
    ++codepoints;
  }
  return i;
}

void format_utc_from_epoch_us(std::int64_t epoch_us, char* out, std::size_t cap) noexcept {
  const std::int64_t clamped_us = epoch_us < 0 ? 0 : epoch_us;
  const auto secs = static_cast<std::time_t>(clamped_us / 1000000LL);
  const long sub_us = static_cast<long>(clamped_us % 1000000LL);
  std::tm utc_tm{};
  gmtime_r(&secs, &utc_tm);
  std::snprintf(out,
                cap,
                "%04d-%02d-%02dT%02d:%02d:%02d.%06ldZ",
                utc_tm.tm_year + 1900,
                utc_tm.tm_mon + 1,
                utc_tm.tm_mday,
                utc_tm.tm_hour,
                utc_tm.tm_min,
                utc_tm.tm_sec,
                sub_us);
}

}  // namespace

AsyncLogWriter::AsyncLogWriter(AsyncLogWriterConfig cfg)
    : cfg_(std::move(cfg)),
      queue_(cfg_.queue_capacity),
      file_(cfg_.file) {
  if (cfg_.model_package_version.empty()) {
    throw std::invalid_argument("AsyncLogWriter model_package_version must be non-empty");
  }
  if (cfg_.backend_name.empty()) {
    throw std::invalid_argument("AsyncLogWriter backend_name must be non-empty");
  }
}

AsyncLogWriter::~AsyncLogWriter() {
  stop();
}

void AsyncLogWriter::start() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return;
  }
  if (cfg_.pin_thread) {
    std::string err;
    if (!core::is_cpu_core_allowed(cfg_.log_writer_core, &err)) {
      started_.store(false, std::memory_order_release);
      throw core::PinningError("Invalid log_writer CPU core: " + err);
    }
  }

  std::promise<int> pin_promise;
  std::future<int> pin_future = pin_promise.get_future();
  writer_thread_ = std::thread(&AsyncLogWriter::run_writer, this, &pin_promise);

  const int rc = pin_future.get();
  if (rc != 0) {
    stop();
    throw core::PinningError(core::describe_pin_error("log_writer", cfg_.log_writer_core, rc));
  }
}

void AsyncLogWriter::stop() noexcept {
  if (!started_.load(std::memory_order_acquire)) {
    return;
  }
  bool expected = false;
  if (!stopped_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    if (writer_thread_.joinable()) {
      writer_thread_.join();
    }
    return;
  }
  queue_.close();
  if (writer_thread_.joinable()) {
    writer_thread_.join();
  }
}

bool AsyncLogWriter::write_result(const pipeline::DetectionResult& result,
                                  const std::string& /*model_package_version*/,
                                  const std::string& /*backend_name*/) noexcept {
  if (!started_.load(std::memory_order_acquire) || stopped_.load(std::memory_order_acquire)) {
    return true;
  }

  const std::size_t count =
      std::min({result.boxes.size(), result.track_ids.size(), result.ocr_results.size()});
  if (count == 0u) {
    return true;
  }

  const std::int64_t ts_us = now_utc_epoch_us();
  for (std::size_t i = 0u; i < count; ++i) {
    const auto& ocr = result.ocr_results[i];
    if (!ocr.has_value() || ocr->text.empty()) {
      continue;
    }
    const std::size_t len = clamp_utf8_plate(
        ocr->text.data(), ocr->text.size(), 32u, FixedLogRecord::kMaxPlateTextBytes);
    if (len == 0u) {
      continue;
    }

    FixedLogRecord rec{};
    rec.wall_ts_epoch_us = ts_us;
    rec.track_id = result.track_ids[i];
    std::memcpy(rec.plate_text.data(), ocr->text.data(), len);
    rec.plate_text_len = static_cast<std::uint8_t>(len);
    const float raw_conf = result.boxes[i].confidence;
    rec.confidence = std::isfinite(raw_conf) ? std::clamp(raw_conf, 0.0f, 1.0f) : 0.0f;
    rec.bbox = result.boxes[i].bbox;
    (void)queue_.try_push_drop_newest(rec);
  }
  return true;
}

bool AsyncLogWriter::write_finalized_records(
    const core::FinalizedTrackRecord* records,
    std::size_t count,
    const std::string& /*model_package_version*/,
    const std::string& /*backend_name*/) noexcept {
  if (records == nullptr || count == 0u ||
      !started_.load(std::memory_order_acquire) ||
      stopped_.load(std::memory_order_acquire)) {
    return true;
  }

  const std::int64_t ts_us = now_utc_epoch_us();
  for (std::size_t i = 0u; i < count; ++i) {
    const auto& src = records[i];
    const std::size_t len = clamp_utf8_plate(
        src.plate_text.data(), src.plate_text_len, 32u, FixedLogRecord::kMaxPlateTextBytes);
    if (len == 0u) {
      continue;
    }

    FixedLogRecord rec{};
    rec.wall_ts_epoch_us = ts_us;
    rec.track_id = src.track_id;
    std::memcpy(rec.plate_text.data(), src.plate_text.data(), len);
    rec.plate_text_len = static_cast<std::uint8_t>(len);
    rec.confidence =
        std::isfinite(src.confidence) ? std::clamp(src.confidence, 0.0f, 1.0f) : 0.0f;
    rec.bbox = src.bbox;
    (void)queue_.try_push_drop_newest(rec);
  }
  return true;
}

void AsyncLogWriter::flush() noexcept {
  stop();
}

core::LogWriterStats AsyncLogWriter::log_writer_stats() const noexcept {
  core::LogWriterStats stats{};
  stats.queue = queue_.snapshot();
  stats.records_written = file_.lines_written();
  stats.write_errors =
      file_.write_errors() + serialization_errors_.load(std::memory_order_acquire);
  stats.rotations = file_.rotations();
  return stats;
}

int AsyncLogWriter::pinned_core() const noexcept {
  return pinned_core_.load(std::memory_order_acquire);
}

void AsyncLogWriter::set_inject_write_error(bool inject) noexcept {
  file_.set_inject_write_error(inject);
}

void AsyncLogWriter::set_simulated_delay(std::chrono::microseconds delay) noexcept {
  file_.set_simulated_delay(delay);
}

void AsyncLogWriter::run_writer(std::promise<int>* pin_promise) {
  int pin_rc = 0;
  if (cfg_.pin_thread) {
    pin_rc = core::pin_current_thread_to_core(cfg_.log_writer_core);
    if (pin_rc == 0) {
      const auto cores = core::get_current_thread_affinity_cores();
      pinned_core_.store(cores.size() == 1u ? cores[0] : -1, std::memory_order_release);
    }
  }
  if (pin_promise != nullptr) {
    pin_promise->set_value(pin_rc);
  }
  if (pin_rc != 0) {
    return;
  }

  std::array<char, 64> utc_buf{};
  auto finite_or_zero = [](float v) noexcept -> double {
    return std::isfinite(v) ? static_cast<double>(v) : 0.0;
  };
  while (true) {
    auto rec_opt = queue_.pop_wait();
    if (!rec_opt.has_value()) {
      break;
    }
    const FixedLogRecord& rec = *rec_opt;
    format_utc_from_epoch_us(rec.wall_ts_epoch_us, utc_buf.data(), utc_buf.size());

    try {
      const double clamped_conf = std::isfinite(rec.confidence)
                                      ? std::clamp(static_cast<double>(rec.confidence), 0.0, 1.0)
                                      : 0.0;
      nlohmann::json obj = {
          {"wall_ts_utc", utc_buf.data()},
          {"track_id", rec.track_id},
          {"plate_text", std::string(rec.plate_text.data(), rec.plate_text_len)},
          {"confidence", clamped_conf},
          {"bbox",
           {{"x1", finite_or_zero(rec.bbox.x1)},
            {"y1", finite_or_zero(rec.bbox.y1)},
            {"x2", finite_or_zero(rec.bbox.x2)},
            {"y2", finite_or_zero(rec.bbox.y2)}}},
          {"model_package_version", cfg_.model_package_version},
          {"backend_name", cfg_.backend_name},
      };
      std::string line = obj.dump();
      line.push_back('\n');
      (void)file_.write_line(line);
    } catch (...) {
      serialization_errors_.fetch_add(1u, std::memory_order_relaxed);
    }
  }
}

}  // namespace edgealpr::io::log_writer
