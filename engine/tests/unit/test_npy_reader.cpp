#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "npy_reader.hpp"

namespace edgealpr::testing {

namespace {

std::filesystem::path write_npy(const std::filesystem::path& path,
                                std::uint8_t major,
                                const std::string& header_dict,
                                const std::vector<std::uint8_t>& payload) {
  std::string padded = header_dict;
  const std::size_t preamble = (major == 1u) ? 10u : 12u;
  while ((preamble + padded.size() + 1u) % 64u != 0u) {
    padded.push_back(' ');
  }
  padded.push_back('\n');

  std::ofstream ofs(path, std::ios::binary);
  ofs.write("\x93NUMPY", 6);
  const char ver[2] = {static_cast<char>(major), 0};
  ofs.write(ver, 2);
  if (major == 1u) {
    const auto len = static_cast<std::uint16_t>(padded.size());
    const char lb[2] = {static_cast<char>(len & 0xFFu), static_cast<char>((len >> 8u) & 0xFFu)};
    ofs.write(lb, 2);
  } else {
    const auto len = static_cast<std::uint32_t>(padded.size());
    const char lb[4] = {
        static_cast<char>(len & 0xFFu),
        static_cast<char>((len >> 8u) & 0xFFu),
        static_cast<char>((len >> 16u) & 0xFFu),
        static_cast<char>((len >> 24u) & 0xFFu),
    };
    ofs.write(lb, 4);
  }
  ofs.write(padded.data(), static_cast<std::streamsize>(padded.size()));
  ofs.write(reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(payload.size()));
  return path;
}

}  // namespace

TEST(NpyReaderTest, ParsesSupportedDtypesV1AndV2AndConvertsFloat16) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "edgealpr_npy_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  // <f4 v1.0
  {
    const float vals[2] = {1.5f, -2.25f};
    std::vector<std::uint8_t> bytes(sizeof(vals));
    std::memcpy(bytes.data(), vals, sizeof(vals));
    const auto p = write_npy(dir / "f32.npy", 1u,
                             "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }", bytes);
    const auto res = load_npy_file(p.string());
    ASSERT_TRUE(res.ok()) << res.status.message;
    EXPECT_EQ(res.value->dtype, inference::DataType::kFloat32);
    EXPECT_EQ(res.value->shape.rank, 1u);
    EXPECT_EQ(res.value->shape.dims[0], 2);
    float out[2]{};
    std::memcpy(out, res.value->bytes.data(), sizeof(out));
    EXPECT_FLOAT_EQ(out[0], 1.5f);
    EXPECT_FLOAT_EQ(out[1], -2.25f);
  }

  // <f2 v2.0 (0x3C00 == 1.0f, 0xC000 == -2.0f)
  {
    const std::uint16_t hvals[2] = {0x3C00u, 0xC000u};
    std::vector<std::uint8_t> bytes(sizeof(hvals));
    std::memcpy(bytes.data(), hvals, sizeof(hvals));
    const auto p = write_npy(dir / "f16.npy", 2u,
                             "{'descr': '<f2', 'fortran_order': False, 'shape': (1, 2), }", bytes);
    const auto res = load_npy_file(p.string());
    ASSERT_TRUE(res.ok()) << res.status.message;
    EXPECT_EQ(res.value->dtype, inference::DataType::kFloat16);
    EXPECT_FLOAT_EQ(float16_to_float32(0x3C00u), 1.0f);
    EXPECT_FLOAT_EQ(float16_to_float32(0xC000u), -2.0f);
  }

  // |u1, |i1, <i4, <i8
  {
    const auto u1 = write_npy(dir / "u1.npy", 1u,
                              "{'descr': '|u1', 'fortran_order': False, 'shape': (1,), }", {42u});
    EXPECT_EQ(load_npy_file(u1.string()).value->dtype, inference::DataType::kUInt8);

    const auto i1 = write_npy(dir / "i1.npy", 1u,
                              "{'descr': '|i1', 'fortran_order': False, 'shape': (1,), }", {0xFEu});
    EXPECT_EQ(load_npy_file(i1.string()).value->dtype, inference::DataType::kInt8);

    const std::int32_t i4v = -12345;
    std::vector<std::uint8_t> i4b(4);
    std::memcpy(i4b.data(), &i4v, 4);
    const auto i4 = write_npy(dir / "i4.npy", 1u,
                              "{'descr': '<i4', 'fortran_order': False, 'shape': (1,), }", i4b);
    EXPECT_EQ(load_npy_file(i4.string()).value->dtype, inference::DataType::kInt32);

    const std::int64_t i8v = 9876543210LL;
    std::vector<std::uint8_t> i8b(8);
    std::memcpy(i8b.data(), &i8v, 8);
    const auto i8 = write_npy(dir / "i8.npy", 1u,
                              "{'descr': '<i8', 'fortran_order': False, 'shape': (1,), }", i8b);
    EXPECT_EQ(load_npy_file(i8.string()).value->dtype, inference::DataType::kInt64);
  }

  std::filesystem::remove_all(dir);
}

TEST(NpyReaderTest, RejectsFortranOrderMalformedHeaderAndSizeMismatch) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "edgealpr_npy_neg";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  const auto fortran = write_npy(dir / "fortran.npy", 1u,
                                 "{'descr': '<f4', 'fortran_order': True, 'shape': (1,), }",
                                 {0, 0, 0, 0});
  EXPECT_FALSE(load_npy_file(fortran.string()).ok());

  const auto bad_len = write_npy(dir / "bad_len.npy", 1u,
                                 "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }",
                                 {0, 0, 0, 0});
  EXPECT_FALSE(load_npy_file(bad_len.string()).ok());

  const auto bad_magic = dir / "bad_magic.npy";
  {
    std::ofstream ofs(bad_magic, std::ios::binary);
    ofs << "NOTNUMPYHEADERBYTES";
  }
  EXPECT_FALSE(load_npy_file(bad_magic.string()).ok());

  std::filesystem::remove_all(dir);
}

}  // namespace edgealpr::testing
