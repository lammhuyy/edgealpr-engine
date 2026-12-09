#include "npy_reader.hpp"

#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace edgealpr::testing {

namespace {

using Json = nlohmann::json;
using inference::DataType;
using inference::Precision;
using inference::Result;
using inference::Shape;
using inference::Status;
using inference::StatusCode;

std::size_t dtype_bytes(DataType dtype) noexcept {
  switch (dtype) {
    case DataType::kFloat32:
      return 4u;
    case DataType::kFloat16:
      return 2u;
    case DataType::kUInt8:
    case DataType::kInt8:
      return 1u;
    case DataType::kInt32:
      return 4u;
    case DataType::kInt64:
      return 8u;
  }
  return 0u;
}

bool parse_descr(const std::string& header, DataType& out) noexcept {
  auto pos = header.find("'descr'");
  if (pos == std::string::npos) {
    pos = header.find("\"descr\"");
  }
  if (pos == std::string::npos) {
    return false;
  }
  const auto colon = header.find(':', pos);
  if (colon == std::string::npos) {
    return false;
  }
  const auto q1 = header.find_first_of("'\"", colon + 1u);
  if (q1 == std::string::npos) {
    return false;
  }
  const char quote = header[q1];
  const auto q2 = header.find(quote, q1 + 1u);
  if (q2 == std::string::npos) {
    return false;
  }
  const std::string_view descr(header.data() + q1 + 1u, q2 - q1 - 1u);
  if (descr == "<f4") {
    out = DataType::kFloat32;
    return true;
  }
  if (descr == "<f2") {
    out = DataType::kFloat16;
    return true;
  }
  if (descr == "|u1" || descr == "<u1") {
    out = DataType::kUInt8;
    return true;
  }
  if (descr == "|i1" || descr == "<i1") {
    out = DataType::kInt8;
    return true;
  }
  if (descr == "<i4") {
    out = DataType::kInt32;
    return true;
  }
  if (descr == "<i8") {
    out = DataType::kInt64;
    return true;
  }
  return false;
}

bool parse_fortran_order_false(const std::string& header) noexcept {
  auto pos = header.find("'fortran_order'");
  if (pos == std::string::npos) {
    pos = header.find("\"fortran_order\"");
  }
  if (pos == std::string::npos) {
    return false;
  }
  const auto colon = header.find(':', pos);
  if (colon == std::string::npos) {
    return false;
  }
  std::size_t cur = colon + 1u;
  while (cur < header.size() && std::isspace(static_cast<unsigned char>(header[cur])) != 0) {
    ++cur;
  }
  return header.compare(cur, 5u, "False") == 0;
}

bool parse_shape_tuple(const std::string& header, Shape& out) noexcept {
  auto pos = header.find("'shape'");
  if (pos == std::string::npos) {
    pos = header.find("\"shape\"");
  }
  if (pos == std::string::npos) {
    return false;
  }
  const auto open = header.find('(', pos);
  const auto close = header.find(')', open == std::string::npos ? pos : open);
  if (open == std::string::npos || close == std::string::npos || close <= open + 1u) {
    return false;
  }
  const std::string inside = header.substr(open + 1u, close - open - 1u);
  out = Shape{};
  std::size_t idx = 0u;
  while (idx < inside.size()) {
    while (idx < inside.size() &&
           (std::isspace(static_cast<unsigned char>(inside[idx])) != 0 || inside[idx] == ',')) {
      ++idx;
    }
    if (idx >= inside.size()) {
      break;
    }
    if (std::isdigit(static_cast<unsigned char>(inside[idx])) == 0) {
      return false;
    }
    std::int64_t val = 0;
    while (idx < inside.size() && std::isdigit(static_cast<unsigned char>(inside[idx])) != 0) {
      val = val * 10 + static_cast<std::int64_t>(inside[idx] - '0');
      ++idx;
    }
    if (val <= 0 || out.rank >= inference::kMaxTensorDims) {
      return false;
    }
    out.dims[out.rank++] = val;
  }
  return out.rank > 0u;
}

}  // namespace

float float16_to_float32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16u;
  const std::uint32_t exp = (bits >> 10u) & 0x1Fu;
  const std::uint32_t mant = bits & 0x03FFu;
  std::uint32_t f_bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      f_bits = sign;
    } else {
      std::uint32_t e = 127u - 14u;
      std::uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03FFu;
      f_bits = sign | (e << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    f_bits = sign | 0x7F800000u | (mant << 13u);
  } else {
    f_bits = sign | ((exp + 127u - 15u) << 23u) | (mant << 13u);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

Result<NpyTensor> load_npy_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kFileNotFound, "Unable to open .npy file: " + path));
  }
  const std::streamsize file_size_signed = ifs.tellg();
  if (file_size_signed < 10) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kInvalidArgument, ".npy file too small: " + path));
  }
  const auto file_size = static_cast<std::size_t>(file_size_signed);
  ifs.seekg(0, std::ios::beg);

  std::uint8_t prefix[10]{};
  ifs.read(reinterpret_cast<char*>(prefix), 8);
  if (!ifs || prefix[0] != 0x93u || std::memcmp(prefix + 1, "NUMPY", 5) != 0) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kInvalidArgument, "Invalid .npy magic header: " + path));
  }
  const std::uint8_t major = prefix[6];
  const std::uint8_t minor = prefix[7];
  if (minor != 0u || (major != 1u && major != 2u && major != 3u)) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kUnsupported, "Unsupported .npy format version"));
  }

  std::size_t header_len = 0u;
  std::size_t preamble_len = 0u;
  if (major == 1u) {
    std::uint8_t len_bytes[2]{};
    ifs.read(reinterpret_cast<char*>(len_bytes), 2);
    header_len = static_cast<std::size_t>(len_bytes[0]) |
                 (static_cast<std::size_t>(len_bytes[1]) << 8u);
    preamble_len = 10u;
  } else {
    std::uint8_t len_bytes[4]{};
    ifs.read(reinterpret_cast<char*>(len_bytes), 4);
    header_len = static_cast<std::size_t>(len_bytes[0]) |
                 (static_cast<std::size_t>(len_bytes[1]) << 8u) |
                 (static_cast<std::size_t>(len_bytes[2]) << 16u) |
                 (static_cast<std::size_t>(len_bytes[3]) << 24u);
    preamble_len = 12u;
  }
  if (!ifs || preamble_len + header_len > file_size) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kInvalidArgument, "Truncated .npy header: " + path));
  }

  std::string header(header_len, '\0');
  ifs.read(header.data(), static_cast<std::streamsize>(header_len));
  if (!ifs) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kInvalidArgument, "Failed reading .npy header: " + path));
  }

  NpyTensor tensor{};
  if (!parse_descr(header, tensor.dtype)) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kDTypeMismatch, "Unsupported or invalid .npy descr: " + path));
  }
  if (!parse_fortran_order_false(header)) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kInvalidArgument, ".npy must be C-contiguous (fortran_order=False)"));
  }
  if (!parse_shape_tuple(header, tensor.shape)) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kShapeMismatch, "Invalid .npy shape tuple: " + path));
  }

  std::size_t expected_bytes = dtype_bytes(tensor.dtype);
  for (std::size_t i = 0; i < tensor.shape.rank; ++i) {
    const auto d = static_cast<std::size_t>(tensor.shape.dims[i]);
    if (expected_bytes > std::numeric_limits<std::size_t>::max() / d) {
      return Result<NpyTensor>::Error(
          Status::Error(StatusCode::kInvalidArgument, ".npy byte size overflow"));
    }
    expected_bytes *= d;
  }

  const std::size_t payload_bytes = file_size - (preamble_len + header_len);
  if (payload_bytes != expected_bytes) {
    return Result<NpyTensor>::Error(
        Status::Error(StatusCode::kInvalidArgument, ".npy payload byte size mismatch: " + path));
  }

  tensor.bytes.resize(payload_bytes);
  if (payload_bytes > 0u) {
    ifs.read(reinterpret_cast<char*>(tensor.bytes.data()),
             static_cast<std::streamsize>(payload_bytes));
    if (!ifs) {
      return Result<NpyTensor>::Error(
          Status::Error(StatusCode::kInvalidArgument, "Failed reading .npy payload: " + path));
    }
  }

  return Result<NpyTensor>::Ok(std::move(tensor));
}

Result<GoldenSuite> load_golden_suite(const std::string& suite_json_path) {
  std::ifstream ifs(suite_json_path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    return Result<GoldenSuite>::Error(
        Status::Error(StatusCode::kFileNotFound, "Unable to open golden suite.json: " + suite_json_path));
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();

  Json root;
  try {
    root = Json::parse(oss.str());
  } catch (const Json::parse_error& e) {
    return Result<GoldenSuite>::Error(
        Status::Error(StatusCode::kInvalidArgument, std::string("Malformed suite.json: ") + e.what()));
  }

  if (!root.is_object() || !root.contains("contract_version") ||
      !root.contains("tolerances") || !root.contains("cases")) {
    return Result<GoldenSuite>::Error(
        Status::Error(StatusCode::kInvalidArgument, "suite.json missing required fields"));
  }

  GoldenSuite suite{};
  suite.contract_version = root.at("contract_version").get<std::string>();
  const auto dot = suite.contract_version.find('.');
  if (dot == std::string::npos || suite.contract_version.substr(0, dot) != "0") {
    return Result<GoldenSuite>::Error(
        Status::Error(StatusCode::kUnsupported, "Unsupported suite.json contract major version"));
  }

  const Json& tol = root.at("tolerances");
  if (!tol.contains("fp32")) {
    return Result<GoldenSuite>::Error(
        Status::Error(StatusCode::kInvalidArgument, "suite.json missing fp32 tolerance"));
  }
  suite.fp32_tolerance = GoldenTolerance{
      tol.at("fp32").at("atol").get<double>(),
      tol.at("fp32").at("rtol").get<double>(),
  };
  if (tol.contains("fp16")) {
    suite.fp16_tolerance = GoldenTolerance{
        tol.at("fp16").at("atol").get<double>(),
        tol.at("fp16").at("rtol").get<double>(),
    };
  }
  if (tol.contains("int8")) {
    suite.int8_tolerance = GoldenTolerance{
        tol.at("int8").at("atol").get<double>(),
        tol.at("int8").at("rtol").get<double>(),
    };
  }

  for (const auto& c : root.at("cases")) {
    GoldenCase gc{};
    gc.id = c.at("id").get<std::string>();
    const std::string role = c.at("role").get<std::string>();
    if (role == "detector") {
      gc.role = model_package::ModelRole::kDetector;
    } else if (role == "ocr") {
      gc.role = model_package::ModelRole::kOcr;
    } else {
      return Result<GoldenSuite>::Error(
          Status::Error(StatusCode::kInvalidArgument, "Unknown role in suite.json: " + role));
    }

    const std::string prec = c.at("precision").get<std::string>();
    if (prec == "fp32") {
      gc.precision = Precision::kFp32;
    } else if (prec == "int8") {
      gc.precision = Precision::kInt8;
    } else {
      return Result<GoldenSuite>::Error(
          Status::Error(StatusCode::kInvalidArgument, "Unknown precision in suite.json: " + prec));
    }

    gc.input_path = c.at("input").get<std::string>();
    for (const auto& out_p : c.at("outputs")) {
      gc.output_paths.push_back(out_p.get<std::string>());
    }
    suite.cases.push_back(std::move(gc));
  }

  return Result<GoldenSuite>::Ok(std::move(suite));
}

}  // namespace edgealpr::testing
