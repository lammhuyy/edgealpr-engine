#include "trt_engine_cache.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>

#include "edgealpr/model_package/sha256.hpp"

namespace edgealpr::backends::trt_detail {

namespace {

std::atomic<std::uint64_t> g_tmp_counter{0};

std::string errno_message(int err_num) {
  return std::system_category().message(err_num);
}

const char* read_env_startup(const char* name) noexcept {
  return std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
}

bool hex_to_bytes32(std::string_view hex, std::array<std::uint8_t, 32>& out) noexcept {
  if (hex.size() != 64u) {
    return false;
  }
  auto nibble = [](char c, std::uint8_t& val) -> bool {
    if (c >= '0' && c <= '9') {
      val = static_cast<std::uint8_t>(c - '0');
      return true;
    }
    if (c >= 'a' && c <= 'f') {
      val = static_cast<std::uint8_t>(10 + (c - 'a'));
      return true;
    }
    if (c >= 'A' && c <= 'F') {
      val = static_cast<std::uint8_t>(10 + (c - 'A'));
      return true;
    }
    return false;
  };

  for (std::size_t i = 0u; i < 32u; ++i) {
    std::uint8_t hi = 0;
    std::uint8_t lo = 0;
    if (!nibble(hex[2u * i], hi) || !nibble(hex[2u * i + 1u], lo)) {
      return false;
    }
    out[i] = static_cast<std::uint8_t>((hi << 4u) | lo);
  }
  return true;
}

void write_u32_le(std::uint8_t* dst, std::uint32_t v) noexcept {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
  dst[1] = static_cast<std::uint8_t>((v >> 8u) & 0xFFu);
  dst[2] = static_cast<std::uint8_t>((v >> 16u) & 0xFFu);
  dst[3] = static_cast<std::uint8_t>((v >> 24u) & 0xFFu);
}

void write_u64_le(std::uint8_t* dst, std::uint64_t v) noexcept {
  for (std::size_t i = 0u; i < 8u; ++i) {
    dst[i] = static_cast<std::uint8_t>((v >> (i * 8u)) & 0xFFu);
  }
}

std::uint32_t read_u32_le(const std::uint8_t* src) noexcept {
  return static_cast<std::uint32_t>(src[0]) |
         (static_cast<std::uint32_t>(src[1]) << 8u) |
         (static_cast<std::uint32_t>(src[2]) << 16u) |
         (static_cast<std::uint32_t>(src[3]) << 24u);
}

std::uint64_t read_u64_le(const std::uint8_t* src) noexcept {
  std::uint64_t v = 0;
  for (std::size_t i = 0u; i < 8u; ++i) {
    v |= static_cast<std::uint64_t>(src[i]) << (i * 8u);
  }
  return v;
}

bool write_all_fd(int fd, const void* buf, std::size_t len, std::string& error_out) {
  const auto* p = static_cast<const std::uint8_t*>(buf);
  std::size_t written = 0u;
  while (written < len) {
    const ssize_t rc = ::write(fd, p + written, len - written);
    if (rc < 0) {
      const int saved_errno = errno;
      if (saved_errno == EINTR) {
        continue;
      }
      error_out = std::string("write() failed: ") + errno_message(saved_errno);
      return false;
    }
    if (rc == 0) {
      error_out = "write() returned 0 bytes";
      return false;
    }
    written += static_cast<std::size_t>(rc);
  }
  return true;
}

std::filesystem::path normalize_for_containment(const std::filesystem::path& p) {
  std::error_code ec;
  std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
  if (ec) {
    abs_p = p;
  }
  std::filesystem::path canon = std::filesystem::weakly_canonical(abs_p, ec);
  if (ec) {
    canon = abs_p.lexically_normal();
  }
  // Strip trailing empty component if path ended with '/'
  std::string s = canon.string();
  while (s.size() > 1u && s.back() == '/') {
    s.pop_back();
  }
  return {s};
}

}  // namespace

std::string sanitize_gpu_name(std::string_view raw_name) {
  std::string out;
  out.reserve(raw_name.size());
  bool prev_underscore = false;
  for (const char c : raw_name) {
    const auto uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc) != 0 || c == '-' || c == '.') {
      out.push_back(c);
      prev_underscore = false;
    } else if (!prev_underscore) {
      out.push_back('_');
      prev_underscore = true;
    }
  }
  while (!out.empty() && out.back() == '_') {
    out.pop_back();
  }
  if (!out.empty() && out.front() == '_') {
    out.erase(out.begin());
  }
  return out.empty() ? std::string("unknown_gpu") : out;
}

EngineCacheKeyInfo build_engine_cache_key(const EngineCacheKeyInputs& inputs) {
  EngineCacheKeyInfo info{};
  const std::string gpu_clean = sanitize_gpu_name(inputs.gpu_name);
  info.canonical_key = "v1|sha256=" + inputs.model_sha256 +
                       "|trt=" + inputs.trt_version +
                       "|gpu=" + gpu_clean +
                       "|cc=" + inputs.compute_capability +
                       "|prec=" + inputs.precision +
                       "|in=" + inputs.fixed_input_shape;
  info.key_sha256_hex =
      model_package::sha256_bytes(info.canonical_key.data(), info.canonical_key.size());
  (void)hex_to_bytes32(info.key_sha256_hex, info.key_sha256_bytes);

  const std::string model_prefix =
      inputs.model_sha256.size() >= 16u ? inputs.model_sha256.substr(0, 16u) : inputs.model_sha256;
  const std::string key_prefix =
      info.key_sha256_hex.size() >= 16u ? info.key_sha256_hex.substr(0, 16u) : info.key_sha256_hex;
  info.filename = model_prefix + "_" + key_prefix + ".engine";
  return info;
}

std::filesystem::path resolve_default_cache_dir() {
  if (const char* xdg = read_env_startup("XDG_CACHE_HOME")) {
    if (xdg[0] != '\0') {
      return std::filesystem::path(xdg) / "edgealpr" / "tensorrt";
    }
  }
  if (const char* home = read_env_startup("HOME")) {
    if (home[0] != '\0') {
      return std::filesystem::path(home) / ".cache" / "edgealpr" / "tensorrt";
    }
  }
  if (const char* tmpdir = read_env_startup("TMPDIR")) {
    if (tmpdir[0] != '\0') {
      return std::filesystem::path(tmpdir) / "edgealpr" / "tensorrt";
    }
  }
  return std::filesystem::path("/tmp") / "edgealpr" / "tensorrt";
}

bool is_path_inside_directory(const std::filesystem::path& candidate,
                              const std::filesystem::path& directory) {
  if (candidate.empty() || directory.empty()) {
    return false;
  }
  const std::filesystem::path norm_cand = normalize_for_containment(candidate);
  const std::filesystem::path norm_dir = normalize_for_containment(directory);

  auto dir_it = norm_dir.begin();
  auto cand_it = norm_cand.begin();
  for (; dir_it != norm_dir.end(); ++dir_it, ++cand_it) {
    if (cand_it == norm_cand.end() || *dir_it != *cand_it) {
      return false;
    }
  }
  return true;
}

bool read_verified_cache(const std::filesystem::path& cache_path,
                         const std::array<std::uint8_t, 32>& expected_key_sha256,
                         std::vector<std::uint8_t>& payload_out,
                         std::string& reason_out) {
  payload_out.clear();
  std::error_code ec;
  if (!std::filesystem::exists(cache_path, ec) || ec) {
    reason_out = "cache file missing";
    return false;
  }
  if (!std::filesystem::is_regular_file(cache_path, ec) || ec) {
    reason_out = "cache entry is not a regular file";
    return false;
  }
  const std::uintmax_t file_size = std::filesystem::file_size(cache_path, ec);
  if (ec || file_size < kEngineCacheHeaderBytes) {
    reason_out = "cache file truncated (< 88-byte header)";
    return false;
  }

  std::ifstream ifs(cache_path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    reason_out = "unable to open cache file";
    return false;
  }

  std::array<std::uint8_t, kEngineCacheHeaderBytes> hdr{};
  ifs.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  if (ifs.gcount() != static_cast<std::streamsize>(hdr.size())) {
    reason_out = "short read on cache header";
    return false;
  }

  if (std::memcmp(hdr.data(), kEngineCacheMagic.data(), kEngineCacheMagic.size()) != 0) {
    reason_out = "invalid cache header magic";
    return false;
  }
  const std::uint32_t version = read_u32_le(hdr.data() + 8u);
  if (version != kEngineCacheFormatVersion) {
    reason_out = "unsupported cache format version " + std::to_string(version);
    return false;
  }
  const std::uint32_t reserved = read_u32_le(hdr.data() + 12u);
  if (reserved != 0u) {
    reason_out = "non-zero reserved field in cache header";
    return false;
  }
  if (std::memcmp(hdr.data() + 16u, expected_key_sha256.data(), 32u) != 0) {
    reason_out = "cache key SHA-256 mismatch (stale entry)";
    return false;
  }

  const std::uint64_t payload_size = read_u64_le(hdr.data() + 80u);
  if (payload_size == 0u ||
      payload_size != static_cast<std::uint64_t>(file_size - kEngineCacheHeaderBytes)) {
    reason_out = "cache payload size mismatch (truncated or trailing bytes)";
    return false;
  }

  payload_out.resize(static_cast<std::size_t>(payload_size));
  ifs.read(reinterpret_cast<char*>(payload_out.data()),
           static_cast<std::streamsize>(payload_size));
  if (ifs.gcount() != static_cast<std::streamsize>(payload_size) || ifs.bad()) {
    payload_out.clear();
    reason_out = "short read on cache payload";
    return false;
  }

  const std::string actual_payload_hex =
      model_package::sha256_bytes(payload_out.data(), payload_out.size());
  std::array<std::uint8_t, 32> actual_payload_bytes{};
  if (!hex_to_bytes32(actual_payload_hex, actual_payload_bytes) ||
      std::memcmp(hdr.data() + 48u, actual_payload_bytes.data(), 32u) != 0) {
    payload_out.clear();
    reason_out = "cache payload SHA-256 mismatch (corrupted engine)";
    return false;
  }

  return true;
}

bool write_cache_atomic(const std::filesystem::path& cache_path,
                        const std::array<std::uint8_t, 32>& key_sha256,
                        const void* payload_data,
                        std::size_t payload_size,
                        std::string& error_out) {
  if (payload_data == nullptr || payload_size == 0u) {
    error_out = "cannot write empty TensorRT engine cache payload";
    return false;
  }

  std::error_code ec;
  const std::filesystem::path parent = cache_path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      error_out = "Failed to create TensorRT cache directory '" + parent.string() +
                  "': " + ec.message();
      return false;
    }
  }

  const std::string payload_hex = model_package::sha256_bytes(payload_data, payload_size);
  std::array<std::uint8_t, 32> payload_sha256{};
  if (!hex_to_bytes32(payload_hex, payload_sha256)) {
    error_out = "Failed computing payload SHA-256";
    return false;
  }

  std::array<std::uint8_t, kEngineCacheHeaderBytes> hdr{};
  std::memcpy(hdr.data(), kEngineCacheMagic.data(), kEngineCacheMagic.size());
  write_u32_le(hdr.data() + 8u, kEngineCacheFormatVersion);
  write_u32_le(hdr.data() + 12u, 0u);
  std::memcpy(hdr.data() + 16u, key_sha256.data(), 32u);
  std::memcpy(hdr.data() + 48u, payload_sha256.data(), 32u);
  write_u64_le(hdr.data() + 80u, static_cast<std::uint64_t>(payload_size));

  const std::uint64_t seq = g_tmp_counter.fetch_add(1u, std::memory_order_relaxed);
  const std::filesystem::path tmp_path(
      cache_path.string() + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq));

  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    const int saved_errno = errno;
    error_out = "Failed to open temp cache file '" + tmp_path.string() +
                "': " + errno_message(saved_errno);
    return false;
  }

  bool ok = write_all_fd(fd, hdr.data(), hdr.size(), error_out) &&
            write_all_fd(fd, payload_data, payload_size, error_out);
  if (ok && ::fsync(fd) != 0) {
    const int saved_errno = errno;
    error_out = std::string("fsync() failed on cache file: ") + errno_message(saved_errno);
    ok = false;
  }
  if (::close(fd) != 0 && ok) {
    const int saved_errno = errno;
    error_out = std::string("close() failed on cache file: ") + errno_message(saved_errno);
    ok = false;
  }

  if (!ok) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }

  std::filesystem::rename(tmp_path, cache_path, ec);
  if (ec) {
    error_out = "Failed to atomically rename cache file to '" + cache_path.string() +
                "': " + ec.message();
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  return true;
}

}  // namespace edgealpr::backends::trt_detail
