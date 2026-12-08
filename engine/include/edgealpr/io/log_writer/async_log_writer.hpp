#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <string>
#include <thread>

#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/log_writer/log_record_queue.hpp"
#include "edgealpr/io/log_writer/rotating_file.hpp"

namespace edgealpr::io::log_writer {

struct AsyncLogWriterConfig {
  RotatingFileConfig file{};
  std::size_t queue_capacity = 64;
  bool gated_mode = true;
  bool pin_thread = false;
  int log_writer_core = 0;
  std::string model_package_version = "0.1.0";
  std::string backend_name = "fake";
};

/// T3-owned asynchronous JSONL sink spawning a single dedicated helper thread (T3_helper)
/// fed via a bounded drop-newest LogRecordQueue. Uses nlohmann::json serialization and
/// size-based RotatingFile strictly on T3_helper so T3 hot path performs zero allocations
/// and never stalls on slow or full storage.
class AsyncLogWriter final : public core::IResultSink {
 public:
  explicit AsyncLogWriter(AsyncLogWriterConfig cfg);
  ~AsyncLogWriter() override;

  AsyncLogWriter(const AsyncLogWriter&) = delete;
  AsyncLogWriter& operator=(const AsyncLogWriter&) = delete;
  AsyncLogWriter(AsyncLogWriter&&) = delete;
  AsyncLogWriter& operator=(AsyncLogWriter&&) = delete;

  void start() override;
  void stop() noexcept override;

  [[nodiscard]] bool handles_finalized_tracks() const noexcept override {
    return cfg_.gated_mode;
  }

  bool write_result(const pipeline::DetectionResult& result,
                    const std::string& model_package_version,
                    const std::string& backend_name) noexcept override;

  bool write_finalized_records(const core::FinalizedTrackRecord* records,
                               std::size_t count,
                               const std::string& model_package_version,
                               const std::string& backend_name) noexcept override;

  void flush() noexcept override;

  [[nodiscard]] core::LogWriterStats log_writer_stats() const noexcept override;
  [[nodiscard]] int pinned_core() const noexcept;

  void set_inject_write_error(bool inject) noexcept;
  void set_simulated_delay(std::chrono::microseconds delay) noexcept;

 private:
  void run_writer(std::promise<int>* pin_promise);

  AsyncLogWriterConfig cfg_;
  LogRecordQueue queue_;
  RotatingFile file_;
  std::atomic<bool> started_{false};
  std::atomic<bool> stopped_{false};
  std::atomic<int> pinned_core_{-1};
  std::atomic<std::uint64_t> serialization_errors_{0};
  std::thread writer_thread_{};
};

}  // namespace edgealpr::io::log_writer
