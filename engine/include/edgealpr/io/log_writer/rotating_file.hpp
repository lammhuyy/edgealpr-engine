#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace edgealpr::io::log_writer {

struct RotatingFileConfig {
  std::string path{};
  std::uint64_t max_file_size_bytes = 10ULL * 1024ULL * 1024ULL;
  std::uint32_t max_rotated_files = 3;
};

/// RAII POSIX file writer with line-atomic size-based rotation (<path>.1 .. <path>.N).
/// Owned and written exclusively by T3_helper.
class RotatingFile {
 public:
  explicit RotatingFile(RotatingFileConfig cfg);
  ~RotatingFile();

  RotatingFile(const RotatingFile&) = delete;
  RotatingFile& operator=(const RotatingFile&) = delete;
  RotatingFile(RotatingFile&&) = delete;
  RotatingFile& operator=(RotatingFile&&) = delete;

  /// Writes one complete JSONL line (must end with '\n'). Rotates before writing
  /// if `bytes_written_ + line.size() > max_file_size_bytes`. Never throws.
  bool write_line(const std::string& line) noexcept;

  void set_inject_write_error(bool inject) noexcept;
  void set_simulated_delay(std::chrono::microseconds delay) noexcept;

  [[nodiscard]] std::uint64_t lines_written() const noexcept {
    return lines_written_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t write_errors() const noexcept {
    return write_errors_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t rotations() const noexcept {
    return rotations_.load(std::memory_order_acquire);
  }

 private:
  bool open_active_file(bool truncate_existing) noexcept;
  bool rotate_files() noexcept;

  RotatingFileConfig cfg_{};
  int fd_ = -1;
  bool is_stdout_ = false;
  std::uint64_t bytes_written_ = 0;

  std::atomic<bool> inject_write_error_{false};
  std::atomic<std::int64_t> simulated_delay_us_{0};
  std::atomic<std::uint64_t> lines_written_{0};
  std::atomic<std::uint64_t> write_errors_{0};
  std::atomic<std::uint64_t> rotations_{0};
};

}  // namespace edgealpr::io::log_writer
