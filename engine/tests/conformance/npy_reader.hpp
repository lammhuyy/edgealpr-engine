#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "edgealpr/model_package/manifest.hpp"
#include "inference_backend.hpp"

namespace edgealpr::testing {

struct NpyTensor {
  inference::DataType dtype = inference::DataType::kFloat32;
  inference::Shape shape{};
  std::vector<std::uint8_t> bytes{};
};

struct GoldenTolerance {
  double atol = 0.0;
  double rtol = 0.0;
};

struct GoldenCase {
  std::string id{};
  model_package::ModelRole role = model_package::ModelRole::kDetector;
  inference::Precision precision = inference::Precision::kFp32;
  std::string input_path{};
  std::vector<std::string> output_paths{};
};

struct GoldenSuite {
  std::string contract_version{};
  GoldenTolerance fp32_tolerance{};
  std::optional<GoldenTolerance> fp16_tolerance{};
  std::optional<GoldenTolerance> int8_tolerance{};
  std::vector<GoldenCase> cases{};
};

/// Loads a NumPy .npy (v1.0/v2.0/v3.0) little-endian C-contiguous array file.
[[nodiscard]] inference::Result<NpyTensor> load_npy_file(const std::string& path);

/// Converts an IEEE-754 binary16 value to float32.
[[nodiscard]] float float16_to_float32(std::uint16_t bits) noexcept;

/// Parses and validates a Contract A golden/suite.json file.
[[nodiscard]] inference::Result<GoldenSuite> load_golden_suite(
    const std::string& suite_json_path);

}  // namespace edgealpr::testing
