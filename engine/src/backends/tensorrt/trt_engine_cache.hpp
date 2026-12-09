#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace edgealpr::backends::trt_detail {

inline constexpr std::array<char, 8> kEngineCacheMagic = {
    'E', 'A', 'L', 'P', 'R', 'T', 'R', 'T'};
inline constexpr std::uint32_t kEngineCacheFormatVersion = 1u;
inline constexpr std::size_t kEngineCacheHeaderBytes = 88u;

struct EngineCacheKeyInputs {
  std::string model_sha256{};
  std::string trt_version{};
  std::string gpu_name{};
  std::string compute_capability{};
  std::string precision{};
  std::string fixed_input_shape{};
};

struct EngineCacheKeyInfo {
  std::string canonical_key{};
  std::array<std::uint8_t, 32> key_sha256_bytes{};
  std::string key_sha256_hex{};
  std::string filename{};
};

/// Replaces non-alphanumeric GPU name characters with '_' for safe cache keys/filenames.
[[nodiscard]] std::string sanitize_gpu_name(std::string_view raw_name);

/// Builds the deterministic cache key, SHA-256 digest, and `.engine` filename.
[[nodiscard]] EngineCacheKeyInfo build_engine_cache_key(const EngineCacheKeyInputs& inputs);

/// Resolves the default user-local engine cache directory outside the workspace/package.
[[nodiscard]] std::filesystem::path resolve_default_cache_dir();

/// Returns true if `candidate` equals or lies inside `directory` (lexically or canonically).
[[nodiscard]] bool is_path_inside_directory(const std::filesystem::path& candidate,
                                            const std::filesystem::path& directory);

/// Reads and verifies the 88-byte cache envelope (magic, version, key SHA-256,
/// exact payload size, and payload SHA-256). Returns false with `reason_out` on
/// missing, stale, truncated, or corrupted cache files.
[[nodiscard]] bool read_verified_cache(const std::filesystem::path& cache_path,
                                       const std::array<std::uint8_t, 32>& expected_key_sha256,
                                       std::vector<std::uint8_t>& payload_out,
                                       std::string& reason_out);

/// Atomically writes the 88-byte header + serialized TensorRT plan via temp file,
/// POSIX `fsync`, and `std::filesystem::rename`.
[[nodiscard]] bool write_cache_atomic(const std::filesystem::path& cache_path,
                                      const std::array<std::uint8_t, 32>& key_sha256,
                                      const void* payload_data,
                                      std::size_t payload_size,
                                      std::string& error_out);

}  // namespace edgealpr::backends::trt_detail
