#include "edgealpr/model_package/sha256.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace edgealpr::model_package {

namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

constexpr std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}

class Sha256Hasher {
 public:
  Sha256Hasher() noexcept = default;

  void update(const std::uint8_t* data, std::size_t len) noexcept {
    if (len == 0 || data == nullptr) {
      return;
    }

    total_bits_ += static_cast<std::uint64_t>(len) * 8u;
    std::size_t offset = 0;

    if (buffer_len_ > 0) {
      const std::size_t take = std::min(len, 64u - buffer_len_);
      std::memcpy(buffer_.data() + buffer_len_, data, take);
      buffer_len_ += take;
      offset += take;
      if (buffer_len_ == 64u) {
        compress_block(buffer_.data());
        buffer_len_ = 0;
      }
    }

    while (offset + 64u <= len) {
      compress_block(data + offset);
      offset += 64u;
    }

    if (offset < len) {
      const std::size_t rem = len - offset;
      std::memcpy(buffer_.data(), data + offset, rem);
      buffer_len_ = rem;
    }
  }

  std::string finalize_hex() {
    std::array<std::uint8_t, 64> pad_block{};
    std::memcpy(pad_block.data(), buffer_.data(), buffer_len_);
    pad_block[buffer_len_] = 0x80u;

    if (buffer_len_ >= 56u) {
      compress_block(pad_block.data());
      pad_block.fill(0u);
    }

    for (std::size_t i = 0; i < 8u; ++i) {
      pad_block[56u + i] = static_cast<std::uint8_t>((total_bits_ >> ((7u - i) * 8u)) & 0xffu);
    }
    compress_block(pad_block.data());

    static constexpr std::array<char, 16> kHexDigits = {
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
    };
    std::string out(64, '0');
    for (std::size_t i = 0; i < 8u; ++i) {
      const std::uint32_t word = state_[i];
      for (std::size_t b = 0; b < 4u; ++b) {
        const auto byte = static_cast<std::uint8_t>((word >> ((3u - b) * 8u)) & 0xffu);
        const std::size_t pos = (i * 4u + b) * 2u;
        out[pos] = kHexDigits[(byte >> 4u) & 0x0fu];
        out[pos + 1u] = kHexDigits[byte & 0x0fu];
      }
    }
    return out;
  }

 private:
  void compress_block(const std::uint8_t* block) noexcept {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16u; ++i) {
      const std::size_t j = i * 4u;
      w[i] = (static_cast<std::uint32_t>(block[j]) << 24u) |
             (static_cast<std::uint32_t>(block[j + 1u]) << 16u) |
             (static_cast<std::uint32_t>(block[j + 2u]) << 8u) |
             static_cast<std::uint32_t>(block[j + 3u]);
    }
    for (std::size_t i = 16u; i < 64u; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
      const std::uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];

    for (std::size_t i = 0; i < 64u; ++i) {
      const std::uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + s1 + ch + kRoundConstants[i] + w[i];
      const std::uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_ = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffer_len_ = 0;
  std::uint64_t total_bits_ = 0;
};

}  // namespace

std::string sha256_bytes(const void* data, std::size_t size) {
  Sha256Hasher hasher;
  hasher.update(static_cast<const std::uint8_t*>(data), size);
  return hasher.finalize_hex();
}

bool sha256_file(const std::string& file_path,
                 std::string& hex_out,
                 std::string& error_out) {
  if (file_path.empty()) {
    error_out = "SHA-256 file path must be non-empty";
    return false;
  }

  std::error_code ec;
  const std::filesystem::path fs_path(file_path);
  if (!std::filesystem::exists(fs_path, ec)) {
    error_out = "File not found for SHA-256 verification: " + file_path;
    return false;
  }
  if (!std::filesystem::is_regular_file(fs_path, ec)) {
    error_out = "Path is not a regular file for SHA-256 verification: " + file_path;
    return false;
  }

  std::ifstream ifs(file_path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    error_out = "Failed to open file for SHA-256 verification: " + file_path;
    return false;
  }

  Sha256Hasher hasher;
  std::array<char, 65536> read_buf{};
  while (ifs) {
    ifs.read(read_buf.data(), static_cast<std::streamsize>(read_buf.size()));
    const std::streamsize got = ifs.gcount();
    if (got > 0) {
      hasher.update(reinterpret_cast<const std::uint8_t*>(read_buf.data()),
                    static_cast<std::size_t>(got));
    }
  }

  if (ifs.bad()) {
    error_out = "I/O error while reading file for SHA-256 verification: " + file_path;
    return false;
  }

  hex_out = hasher.finalize_hex();
  error_out.clear();
  return true;
}

}  // namespace edgealpr::model_package
