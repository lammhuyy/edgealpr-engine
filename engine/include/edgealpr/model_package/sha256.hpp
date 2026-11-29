#pragma once

#include <cstddef>
#include <string>

namespace edgealpr::model_package {

/// Computes the lowercase hexadecimal FIPS 180-4 SHA-256 digest of a memory buffer.
[[nodiscard]] std::string sha256_bytes(const void* data, std::size_t size);

/// Streams a regular file using a fixed 64 KiB stack buffer and computes its
/// lowercase hexadecimal SHA-256 digest. Returns false with `error_out` on I/O failure.
[[nodiscard]] bool sha256_file(const std::string& file_path,
                               std::string& hex_out,
                               std::string& error_out);

}  // namespace edgealpr::model_package
