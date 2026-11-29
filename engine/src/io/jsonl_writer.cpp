#include "edgealpr/io/jsonl_writer.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <ctime>
#include <stdexcept>
#include <thread>

namespace edgealpr::io {

namespace {

bool append_raw(char* buf, std::size_t cap, std::size_t& pos, const char* src, std::size_t len) noexcept {
  if (pos + len > cap) {
    return false;
  }
  for (std::size_t i = 0; i < len; ++i) {
    buf[pos + i] = src[i];
  }
  pos += len;
  return true;
}

bool append_cstr(char* buf, std::size_t cap, std::size_t& pos, const char* str) noexcept {
  std::size_t len = 0;
  while (str[len] != '\0') {
    ++len;
  }
  return append_raw(buf, cap, pos, str, len);
}

bool append_json_escaped(char* buf,
                         std::size_t cap,
                         std::size_t& pos,
                         const std::string& value) noexcept {
  if (!append_raw(buf, cap, pos, "\"", 1)) {
    return false;
  }
  for (const unsigned char ch : value) {
    switch (ch) {
      case '\"':
        if (!append_raw(buf, cap, pos, "\\\"", 2)) {
          return false;
        }
        break;
      case '\\':
        if (!append_raw(buf, cap, pos, "\\\\", 2)) {
          return false;
        }
        break;
      case '\b':
        if (!append_raw(buf, cap, pos, "\\b", 2)) {
          return false;
        }
        break;
      case '\f':
        if (!append_raw(buf, cap, pos, "\\f", 2)) {
          return false;
        }
        break;
      case '\n':
        if (!append_raw(buf, cap, pos, "\\n", 2)) {
          return false;
        }
        break;
      case '\r':
        if (!append_raw(buf, cap, pos, "\\r", 2)) {
          return false;
        }
        break;
      case '\t':
        if (!append_raw(buf, cap, pos, "\\t", 2)) {
          return false;
        }
        break;
      default:
        if (ch < 0x20u) {
          std::array<char, 7> esc{};
          const int written =
              std::snprintf(esc.data(), esc.size(), "\\u%04x", static_cast<unsigned int>(ch));
          if (written != 6 || !append_raw(buf, cap, pos, esc.data(), 6)) {
            return false;
          }
        } else {
          const char c = static_cast<char>(ch);
          if (!append_raw(buf, cap, pos, &c, 1)) {
            return false;
          }
        }
        break;
    }
  }
  return append_raw(buf, cap, pos, "\"", 1);
}

void format_utc_timestamp(char* out, std::size_t cap) noexcept {
  const auto now = std::chrono::system_clock::now();
  const auto secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now - secs).count();
  const std::time_t t = std::chrono::system_clock::to_time_t(secs);

  std::tm utc_tm{};
  gmtime_r(&t, &utc_tm);
  std::snprintf(out,
                cap,
                "%04d-%02d-%02dT%02d:%02d:%02d.%06ldZ",
                utc_tm.tm_year + 1900,
                utc_tm.tm_mon + 1,
                utc_tm.tm_mday,
                utc_tm.tm_hour,
                utc_tm.tm_min,
                utc_tm.tm_sec,
                static_cast<long>(us));
}

bool write_all_fd(int fd, const char* data, std::size_t len) noexcept {
  std::size_t written = 0;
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

JsonlWriter::JsonlWriter(const std::string& path) {
  if (path.empty()) {
    throw std::invalid_argument("JsonlWriter path must be non-empty");
  }
  if (path == "stdout" || path == "-") {
    fd_ = STDOUT_FILENO;
    owns_fd_ = false;
    return;
  }
  fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to open JSONL output file: " + path);
  }
  owns_fd_ = true;
}

JsonlWriter::JsonlWriter(std::FILE* non_owning_stream)
    : stream_(non_owning_stream) {
  if (stream_ == nullptr) {
    throw std::invalid_argument("JsonlWriter stream must be non-null");
  }
}

JsonlWriter::~JsonlWriter() {
  if (owns_fd_ && fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = -1;
  owns_fd_ = false;
}

bool JsonlWriter::format_record(std::size_t index,
                                const pipeline::DetectionResult& result,
                                const char* utc_ts,
                                const std::string& model_package_version,
                                const std::string& backend_name,
                                std::size_t& out_len) noexcept {
  const auto& det = result.boxes[index];
  const auto& ocr = result.ocr_results[index];
  if (!ocr.has_value() || ocr->text.empty()) {
    out_len = 0;
    return true;
  }

  std::size_t pos = 0;
  char* buf = line_buf_.data();
  const std::size_t cap = line_buf_.size();

  if (!append_cstr(buf, cap, pos, R"({"wall_ts_utc":")") ||
      !append_cstr(buf, cap, pos, utc_ts) ||
      !append_cstr(buf, cap, pos, R"(","track_id":)")) {
    return false;
  }

  std::array<char, 256> num_buf{};
  const int tid_len = std::snprintf(
      num_buf.data(), num_buf.size(), "%llu", static_cast<unsigned long long>(result.track_ids[index]));
  if (tid_len <= 0 || static_cast<std::size_t>(tid_len) >= num_buf.size() ||
      !append_raw(buf, cap, pos, num_buf.data(), static_cast<std::size_t>(tid_len))) {
    return false;
  }

  if (!append_cstr(buf, cap, pos, R"(,"plate_text":)") ||
      !append_json_escaped(buf, cap, pos, ocr->text)) {
    return false;
  }

  const float clamped_conf = std::clamp(det.confidence, 0.0f, 1.0f);
  const int geom_len = std::snprintf(num_buf.data(),
                                     num_buf.size(),
                                     R"(,"confidence":%.4f,"bbox":{"x1":%.2f,"y1":%.2f,"x2":%.2f,"y2":%.2f})",
                                     static_cast<double>(clamped_conf),
                                     static_cast<double>(det.bbox.x1),
                                     static_cast<double>(det.bbox.y1),
                                     static_cast<double>(det.bbox.x2),
                                     static_cast<double>(det.bbox.y2));
  if (geom_len <= 0 || static_cast<std::size_t>(geom_len) >= num_buf.size() ||
      !append_raw(buf, cap, pos, num_buf.data(), static_cast<std::size_t>(geom_len))) {
    return false;
  }

  if (!append_cstr(buf, cap, pos, R"(,"model_package_version":)") ||
      !append_json_escaped(buf, cap, pos, model_package_version) ||
      !append_cstr(buf, cap, pos, R"(,"backend_name":)") ||
      !append_json_escaped(buf, cap, pos, backend_name) ||
      !append_raw(buf, cap, pos, "}\n", 2)) {
    return false;
  }

  out_len = pos;
  return true;
}

bool JsonlWriter::write_result(const pipeline::DetectionResult& result,
                               const std::string& model_package_version,
                               const std::string& backend_name) noexcept {
  if (simulated_delay_.count() > 0) {
    std::this_thread::sleep_for(simulated_delay_);
  }
  if (inject_write_error_.load(std::memory_order_acquire) ||
      (stream_ == nullptr && fd_ < 0)) {
    return false;
  }

  const std::size_t count =
      std::min({result.boxes.size(), result.track_ids.size(), result.ocr_results.size()});
  if (count == 0) {
    return true;
  }

  std::array<char, 96> utc_ts{};
  format_utc_timestamp(utc_ts.data(), utc_ts.size());

  for (std::size_t i = 0; i < count; ++i) {
    std::size_t line_len = 0;
    if (!format_record(i, result, utc_ts.data(), model_package_version, backend_name, line_len)) {
      return false;
    }
    if (line_len == 0) {
      continue;
    }
    if (fd_ >= 0) {
      if (!write_all_fd(fd_, line_buf_.data(), line_len)) {
        return false;
      }
    } else {
      const std::size_t written = std::fwrite(line_buf_.data(), 1, line_len, stream_);
      if (written != line_len || std::ferror(stream_) != 0) {
        std::clearerr(stream_);
        return false;
      }
    }
    ++records_written_;
  }
  return true;
}

void JsonlWriter::flush() noexcept {
  if (stream_ != nullptr) {
    std::fflush(stream_);
  }
}

void JsonlWriter::set_inject_write_error(bool inject) noexcept {
  inject_write_error_.store(inject, std::memory_order_release);
}

void JsonlWriter::set_simulated_delay(std::chrono::microseconds delay) noexcept {
  simulated_delay_ = delay;
}

std::uint64_t JsonlWriter::records_written() const noexcept {
  return records_written_;
}

}  // namespace edgealpr::io
