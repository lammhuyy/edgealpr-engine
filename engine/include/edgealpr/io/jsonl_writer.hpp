#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

#include "edgealpr/core/pipeline.hpp"

namespace edgealpr::io {

/// Zero-allocation fixed-buffer JSONL writer conforming to Contract D log_record.schema.json.
/// Owned exclusively by Thread 3 (output).
class JsonlWriter final : public core::IResultSink {
 public:
  explicit JsonlWriter(const std::string& path);
  explicit JsonlWriter(std::FILE* non_owning_stream);
  ~JsonlWriter() override;

  JsonlWriter(const JsonlWriter&) = delete;
  JsonlWriter& operator=(const JsonlWriter&) = delete;
  JsonlWriter(JsonlWriter&&) = delete;
  JsonlWriter& operator=(JsonlWriter&&) = delete;

  bool write_result(const pipeline::DetectionResult& result,
                    const std::string& model_package_version,
                    const std::string& backend_name) noexcept override;

  void flush() noexcept override;

  void set_inject_write_error(bool inject) noexcept;
  void set_simulated_delay(std::chrono::microseconds delay) noexcept;
  [[nodiscard]] std::uint64_t records_written() const noexcept;

 private:
  bool format_record(std::size_t index,
                     const pipeline::DetectionResult& result,
                     const char* utc_ts,
                     const std::string& model_package_version,
                     const std::string& backend_name,
                     std::size_t& out_len) noexcept;

  std::FILE* stream_ = nullptr;
  int fd_ = -1;
  bool owns_fd_ = false;
  std::atomic<bool> inject_write_error_{false};
  std::chrono::microseconds simulated_delay_{0};
  std::uint64_t records_written_ = 0;
  std::array<char, 2048> line_buf_{};
};

}  // namespace edgealpr::io
