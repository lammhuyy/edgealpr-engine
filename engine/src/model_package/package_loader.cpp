#include "edgealpr/model_package/package_loader.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "edgealpr/model_package/sha256.hpp"

namespace edgealpr::model_package {

namespace {

using inference::ModelSpec;
using inference::Precision;
using inference::Status;
using inference::StatusCode;

PackageLoadResult fail_pkg(StatusCode code, std::string msg) {
  return PackageLoadResult{Status::Error(code, std::move(msg)), std::nullopt};
}

bool is_valid_utf8(const std::string& s) noexcept {
  std::size_t i = 0;
  const std::size_t n = s.size();
  while (i < n) {
    const auto b0 = static_cast<std::uint8_t>(s[i]);
    if (b0 <= 0x7Fu) {
      ++i;
      continue;
    }
    std::size_t extra = 0;
    std::uint32_t cp = 0;
    std::uint32_t min_cp = 0;
    if ((b0 & 0xE0u) == 0xC0u) {
      extra = 1;
      cp = b0 & 0x1Fu;
      min_cp = 0x80u;
    } else if ((b0 & 0xF0u) == 0xE0u) {
      extra = 2;
      cp = b0 & 0x0Fu;
      min_cp = 0x800u;
    } else if ((b0 & 0xF8u) == 0xF0u) {
      extra = 3;
      cp = b0 & 0x07u;
      min_cp = 0x10000u;
    } else {
      return false;
    }
    if (i + extra >= n) {
      return false;
    }
    for (std::size_t k = 1; k <= extra; ++k) {
      const auto bx = static_cast<std::uint8_t>(s[i + k]);
      if ((bx & 0xC0u) != 0x80u) {
        return false;
      }
      cp = (cp << 6u) | (bx & 0x3Fu);
    }
    if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
      return false;
    }
    i += extra + 1;
  }
  return true;
}

bool has_forbidden_engine_extension(const std::filesystem::path& p) {
  const std::string ext = p.extension().string();
  return ext == ".engine" || ext == ".plan";
}

bool is_within_root(const std::filesystem::path& canon_root,
                    const std::filesystem::path& canon_target) {
  auto root_it = canon_root.begin();
  auto target_it = canon_target.begin();
  for (; root_it != canon_root.end(); ++root_it, ++target_it) {
    if (target_it == canon_target.end() || *root_it != *target_it) {
      return false;
    }
  }
  return true;
}

bool resolve_contained_file(const std::filesystem::path& canon_root,
                            const std::string& rel_path,
                            std::filesystem::path& resolved_out,
                            StatusCode& err_code,
                            std::string& err_msg) {
  const std::filesystem::path candidate = canon_root / rel_path;
  std::error_code ec;
  if (!std::filesystem::exists(candidate, ec)) {
    err_code = StatusCode::kFileNotFound;
    err_msg = "Package file not found: " + candidate.string();
    return false;
  }
  const std::filesystem::path canon_file = std::filesystem::canonical(candidate, ec);
  if (ec) {
    err_code = StatusCode::kInvalidArgument;
    err_msg = "Failed to canonicalize package file '" + rel_path + "': " + ec.message();
    return false;
  }
  if (!is_within_root(canon_root, canon_file)) {
    err_code = StatusCode::kInvalidArgument;
    err_msg = "Package file '" + rel_path + "' escapes model package directory";
    return false;
  }
  if (!std::filesystem::is_regular_file(canon_file, ec)) {
    err_code = StatusCode::kInvalidArgument;
    err_msg = "Package file '" + rel_path + "' is not a regular file";
    return false;
  }
  resolved_out = canon_file;
  return true;
}

bool load_charset_file(const std::filesystem::path& charset_path,
                       std::vector<std::string>& tokens_out,
                       std::string& err_msg) {
  std::ifstream ifs(charset_path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    err_msg = "Failed to open OCR charset file: " + charset_path.string();
    return false;
  }
  tokens_out.clear();
  std::string line;
  std::size_t line_no = 0;
  while (std::getline(ifs, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      err_msg = "Empty token on line " + std::to_string(line_no) + " in charset file: " +
                charset_path.string();
      return false;
    }
    if (!is_valid_utf8(line)) {
      err_msg = "Invalid UTF-8 sequence on line " + std::to_string(line_no) +
                " in charset file: " + charset_path.string();
      return false;
    }
    tokens_out.push_back(std::move(line));
  }
  if (ifs.bad()) {
    err_msg = "I/O error reading OCR charset file: " + charset_path.string();
    return false;
  }
  if (tokens_out.empty()) {
    err_msg = "OCR charset file is empty: " + charset_path.string();
    return false;
  }
  return true;
}

}  // namespace

PackageLoadResult load_model_package(const std::string& package_dir, bool verify_checksums) {
  if (package_dir.empty()) {
    return fail_pkg(StatusCode::kInvalidArgument, "Model package directory path must be non-empty");
  }

  std::error_code ec;
  const std::filesystem::path dir_path(package_dir);
  if (!std::filesystem::exists(dir_path, ec)) {
    return fail_pkg(StatusCode::kFileNotFound,
                    "Model package directory does not exist: " + package_dir);
  }
  if (!std::filesystem::is_directory(dir_path, ec)) {
    return fail_pkg(StatusCode::kInvalidArgument,
                    "Model package path is not a directory: " + package_dir);
  }

  const std::filesystem::path canon_root = std::filesystem::canonical(dir_path, ec);
  if (ec) {
    return fail_pkg(StatusCode::kInvalidArgument,
                    "Failed to canonicalize model package directory '" + package_dir + "': " +
                        ec.message());
  }

  // Reject forbidden TensorRT engine/plan artifacts anywhere inside the package directory.
  for (std::filesystem::recursive_directory_iterator it(
           canon_root, std::filesystem::directory_options::skip_permission_denied, ec);
       !ec && it != std::filesystem::recursive_directory_iterator();
       it.increment(ec)) {
    if (has_forbidden_engine_extension(it->path())) {
      return fail_pkg(StatusCode::kInvalidArgument,
                      "Forbidden precompiled engine artifact inside model package: " +
                          it->path().string());
    }
  }

  std::filesystem::path manifest_path;
  StatusCode err_code = StatusCode::kOk;
  std::string err_msg;
  if (!resolve_contained_file(canon_root, "manifest.json", manifest_path, err_code, err_msg)) {
    return fail_pkg(err_code, std::move(err_msg));
  }

  std::ifstream manifest_ifs(manifest_path, std::ios::in | std::ios::binary);
  if (!manifest_ifs.is_open()) {
    return fail_pkg(StatusCode::kFileNotFound,
                    "Unable to open manifest.json: " + manifest_path.string());
  }
  std::ostringstream buf;
  buf << manifest_ifs.rdbuf();
  if (manifest_ifs.bad()) {
    return fail_pkg(StatusCode::kInvalidArgument,
                    "Failed reading manifest.json: " + manifest_path.string());
  }

  auto parsed = parse_manifest_json(buf.str());
  if (!parsed.ok() || !parsed.value.has_value()) {
    return PackageLoadResult{std::move(parsed.status), std::nullopt};
  }

  LoadedModelPackage loaded{};
  loaded.package_dir = canon_root.string();
  loaded.manifest = std::move(*parsed.value);

  for (auto& entry : loaded.manifest.models) {
    std::filesystem::path resolved_model;
    if (!resolve_contained_file(canon_root, entry.relative_file, resolved_model, err_code, err_msg)) {
      return fail_pkg(err_code, std::move(err_msg));
    }
    entry.resolved_path = resolved_model.string();

    if (verify_checksums) {
      std::string actual_sha256;
      if (!sha256_file(entry.resolved_path, actual_sha256, err_msg)) {
        return fail_pkg(StatusCode::kFileNotFound, std::move(err_msg));
      }
      if (actual_sha256 != entry.sha256) {
        return fail_pkg(StatusCode::kChecksumMismatch,
                        "SHA-256 checksum mismatch for '" + entry.relative_file +
                            "': expected " + entry.sha256 + ", actual " + actual_sha256);
      }
    }

    if (entry.role == ModelRole::kOcr) {
      if (!entry.ocr_output.has_value() || !entry.ocr_postprocess.has_value()) {
        return fail_pkg(StatusCode::kInvalidArgument,
                        "OCR model entry missing output or postprocess metadata");
      }
      std::filesystem::path resolved_charset;
      if (!resolve_contained_file(canon_root, entry.ocr_postprocess->charset_file,
                                  resolved_charset, err_code, err_msg)) {
        return fail_pkg(err_code, std::move(err_msg));
      }
      if (!load_charset_file(resolved_charset, entry.ocr_postprocess->charset, err_msg)) {
        return fail_pkg(StatusCode::kInvalidArgument, std::move(err_msg));
      }
      if (entry.ocr_postprocess->blank_token_index >= entry.ocr_postprocess->charset.size()) {
        return fail_pkg(StatusCode::kInvalidArgument,
                        "OCR blank_token_index (" +
                            std::to_string(entry.ocr_postprocess->blank_token_index) +
                            ") out of bounds for charset of size " +
                            std::to_string(entry.ocr_postprocess->charset.size()));
      }
      const auto& out_tensor = entry.ocr_output->tensors.front();
      if (out_tensor.shape.rank >= 2) {
        const std::int64_t class_dim = out_tensor.shape.dims[out_tensor.shape.rank - 1u];
        if (class_dim > 0 &&
            class_dim != static_cast<std::int64_t>(entry.ocr_postprocess->charset.size())) {
          return fail_pkg(StatusCode::kShapeMismatch,
                          "OCR output class dimension (" + std::to_string(class_dim) +
                              ") does not match charset size (" +
                              std::to_string(entry.ocr_postprocess->charset.size()) + ")");
        }
      }
    }
  }

  return PackageLoadResult{Status::Ok(), std::move(loaded)};
}

const PackageModelEntry* find_model_entry(const LoadedModelPackage& pkg,
                                          ModelRole role,
                                          Precision precision) noexcept {
  for (const auto& entry : pkg.manifest.models) {
    if (entry.role == role && entry.precision == precision) {
      return &entry;
    }
  }
  return nullptr;
}

ModelSpec to_model_spec(const PackageModelEntry& entry) {
  ModelSpec spec{};
  spec.model_path = entry.resolved_path;
  spec.expected_sha256 = entry.sha256;
  spec.precision = entry.precision;
  spec.input = entry.input.tensor;
  if (entry.role == ModelRole::kDetector && entry.detector_output.has_value()) {
    spec.outputs = entry.detector_output->tensors;
  } else if (entry.role == ModelRole::kOcr && entry.ocr_output.has_value()) {
    spec.outputs = entry.ocr_output->tensors;
  }
  return spec;
}

}  // namespace edgealpr::model_package
