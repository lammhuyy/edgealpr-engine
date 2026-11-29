#pragma once

#include <string>

#include "edgealpr/model_package/manifest.hpp"
#include "inference_backend.hpp"

namespace edgealpr::model_package {

/// Parses and strictly validates manifest JSON text against Contract A 0.1.0.
[[nodiscard]] inference::Result<PackageManifest> parse_manifest_json(
    const std::string& json_text);

/// Loads and validates a model package directory (manifest.json, every model file's
/// SHA-256 digest, relative path containment, forbidden engine caches, and OCR charset).
[[nodiscard]] PackageLoadResult load_model_package(const std::string& package_dir,
                                                   bool verify_checksums = true);

/// Returns the entry matching `(role, precision)` or nullptr if absent.
[[nodiscard]] const PackageModelEntry* find_model_entry(
    const LoadedModelPackage& pkg,
    ModelRole role,
    inference::Precision precision) noexcept;

/// Converts a validated PackageModelEntry into a Contract B ModelSpec.
[[nodiscard]] inference::ModelSpec to_model_spec(const PackageModelEntry& entry);

}  // namespace edgealpr::model_package
