#include "edgealpr/io/log_writer/rotating_file.hpp"

#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <utility>

namespace edgealpr::io::log_writer {

namespace {

bool write_all_fd(int fd, const char* data, std::size_t len) noexcept {
  std::size_t written = 0u;
  while (written < len) {
    const ssize_t n = ::write(fd, data + written, len - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    written += static_cast<std::size_t>(n);
  }
  return true;
}

}  // namespace

RotatingFile::RotatingFile(RotatingFileConfig cfg) : cfg_(std::move(cfg)) {
  if (cfg_.path.empty()) {
    throw std::invalid_argument("RotatingFile path must be non-empty");
  }
  if (cfg_.max_file_size_bytes == 0u) {
    throw std::invalid_argument("RotatingFile max_file_size_bytes must be >= 1");
  }
  if (cfg_.max_rotated_files == 0u) {
    throw std::invalid_argument("RotatingFile max_rotated_files must be >= 1");
  }

  if (cfg_.path == "stdout" || cfg_.path == "-") {
    fd_ = STDOUT_FILENO;
    is_stdout_ = true;
    return;
  }

  if (!open_active_file(true)) {
    throw std::runtime_error("Failed to open JSONL output file: " + cfg_.path);
  }
}

RotatingFile::~RotatingFile() {
  if (!is_stdout_ && fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = -1;
}

bool RotatingFile::open_active_file(bool truncate_existing) noexcept {
  const int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (truncate_existing ? O_TRUNC : O_APPEND);
  const int opened = ::open(cfg_.path.c_str(), flags, 0644);
  if (opened < 0) {
    return false;
  }
  std::uint64_t initial_size = 0u;
  if (!truncate_existing) {
    const off_t end_pos = ::lseek(opened, 0, SEEK_END);
    if (end_pos > 0) {
      initial_size = static_cast<std::uint64_t>(end_pos);
    }
  }
  fd_ = opened;
  bytes_written_ = initial_size;
  return true;
}

bool RotatingFile::rotate_files() noexcept {
  if (is_stdout_) {
    return true;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }

  // Shift archives: <path>.(N-1) -> <path>.N ... <path>.1 -> <path>.2, then <path> -> <path>.1.
  try {
    const std::string oldest = cfg_.path + "." + std::to_string(cfg_.max_rotated_files);
    (void)std::remove(oldest.c_str());

    for (std::uint32_t idx = cfg_.max_rotated_files; idx > 1u; --idx) {
      const std::string src = cfg_.path + "." + std::to_string(idx - 1u);
      const std::string dst = cfg_.path + "." + std::to_string(idx);
      (void)std::rename(src.c_str(), dst.c_str());
    }
    const std::string first_archive = cfg_.path + ".1";
    if (std::rename(cfg_.path.c_str(), first_archive.c_str()) != 0 && errno != ENOENT) {
      (void)open_active_file(false);
      return false;
    }
  } catch (...) {
    (void)open_active_file(false);
    return false;
  }

  if (!open_active_file(true)) {
    return false;
  }
  rotations_.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

bool RotatingFile::write_line(const std::string& line) noexcept {
  const std::int64_t delay_us = simulated_delay_us_.load(std::memory_order_acquire);
  if (delay_us > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
  }

  if (inject_write_error_.load(std::memory_order_acquire)) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }

  if (fd_ < 0 && !is_stdout_) {
    if (!open_active_file(false)) {
      write_errors_.fetch_add(1u, std::memory_order_relaxed);
      return false;
    }
  }

  if (!is_stdout_ && bytes_written_ > 0u &&
      (bytes_written_ + static_cast<std::uint64_t>(line.size())) > cfg_.max_file_size_bytes) {
    if (!rotate_files()) {
      write_errors_.fetch_add(1u, std::memory_order_relaxed);
      return false;
    }
  }

  if (!write_all_fd(fd_, line.data(), line.size())) {
    if (!is_stdout_ && fd_ >= 0) {
      if (::ftruncate(fd_, static_cast<off_t>(bytes_written_)) == 0) {
        (void)::lseek(fd_, static_cast<off_t>(bytes_written_), SEEK_SET);
      }
    }
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }

  bytes_written_ += static_cast<std::uint64_t>(line.size());
  lines_written_.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

void RotatingFile::set_inject_write_error(bool inject) noexcept {
  inject_write_error_.store(inject, std::memory_order_release);
}

void RotatingFile::set_simulated_delay(std::chrono::microseconds delay) noexcept {
  simulated_delay_us_.store(delay.count(), std::memory_order_release);
}

}  // namespace edgealpr::io::log_writer
