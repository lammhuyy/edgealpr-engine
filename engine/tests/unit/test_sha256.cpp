#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "edgealpr/model_package/sha256.hpp"

namespace edgealpr::model_package::testing {

TEST(Sha256Test, MatchesNistFips1804Vectors) {
  EXPECT_EQ(sha256_bytes("", 0),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

  const std::string abc = "abc";
  EXPECT_EQ(sha256_bytes(abc.data(), abc.size()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  const std::string two_block = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  EXPECT_EQ(sha256_bytes(two_block.data(), two_block.size()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

  const std::string million_a(1000000u, 'a');
  EXPECT_EQ(sha256_bytes(million_a.data(), million_a.size()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(Sha256Test, StreamsMultiBlockFilesAndHandlesEmptyAndMissingFiles) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_sha256";
  std::filesystem::create_directories(tmp_dir);

  const std::filesystem::path empty_path = tmp_dir / "empty.bin";
  {
    std::ofstream ofs(empty_path, std::ios::binary);
  }
  std::string hex;
  std::string err;
  EXPECT_TRUE(sha256_file(empty_path.string(), hex, err)) << err;
  EXPECT_EQ(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

  // > 64 KiB payload to verify multi-chunk streaming matches in-memory digest.
  std::vector<std::uint8_t> payload(140000u);
  for (std::size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::uint8_t>((i * 31u + 7u) & 0xffu);
  }
  const std::filesystem::path large_path = tmp_dir / "large.bin";
  {
    std::ofstream ofs(large_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
  }
  EXPECT_TRUE(sha256_file(large_path.string(), hex, err)) << err;
  EXPECT_EQ(hex, sha256_bytes(payload.data(), payload.size()));

  EXPECT_FALSE(sha256_file((tmp_dir / "missing.bin").string(), hex, err));
  EXPECT_FALSE(err.empty());

  EXPECT_FALSE(sha256_file(tmp_dir.string(), hex, err));
  EXPECT_FALSE(err.empty());

  EXPECT_FALSE(sha256_file("", hex, err));
  EXPECT_FALSE(err.empty());

  std::filesystem::remove_all(tmp_dir);
}

}  // namespace edgealpr::model_package::testing
