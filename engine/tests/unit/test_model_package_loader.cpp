#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/model_package/sha256.hpp"

namespace edgealpr::model_package::testing {

namespace {

class TempPackageDir {
 public:
  explicit TempPackageDir(const std::string& name)
      : root_(std::filesystem::temp_directory_path() / ("edgealpr_pkg_" + name)) {
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
  }
  ~TempPackageDir() {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  const std::filesystem::path& path() const { return root_; }

  std::string write_binary(const std::string& rel, const std::string& bytes) const {
    const auto full = root_ / rel;
    std::filesystem::create_directories(full.parent_path());
    std::ofstream ofs(full, std::ios::binary);
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return sha256_bytes(bytes.data(), bytes.size());
  }

  void write_text(const std::string& rel, const std::string& text) const {
    const auto full = root_ / rel;
    std::filesystem::create_directories(full.parent_path());
    std::ofstream ofs(full, std::ios::binary);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  }

 private:
  std::filesystem::path root_;
};

struct FixtureHashes {
  std::string det_fp32;
  std::string det_int8;
  std::string ocr_fp32;
};

FixtureHashes populate_valid_files(const TempPackageDir& dir) {
  FixtureHashes h{};
  h.det_fp32 = dir.write_binary("detector.onnx", "dummy-detector-fp32-bytes");
  h.det_int8 = dir.write_binary("detector.int8.onnx", "dummy-detector-int8-bytes");
  h.ocr_fp32 = dir.write_binary("ocr.onnx", "dummy-ocr-fp32-bytes");
  dir.write_text("charset.txt", "<blank>\n0\n1\n2\nA\n");
  return h;
}

std::string build_manifest_json(
    const FixtureHashes& h,
    const std::string& contract_ver = "0.1.0",
    const std::string& det_file = "detector.onnx",
    const std::string& charset_file = "charset.txt",
    int blank_idx = 0,
    const std::string& ocr_out_shape = "[null, 4, 5]",
    const std::string& extra_root_field = "",
    bool include_int8_calib = true) {
  const std::string calib_field =
      include_int8_calib
          ? R"("calibration_dataset_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)"
          : "";
  return std::string(R"({
  "contract_version": ")") +
         contract_ver + R"(",
  "package_name": "edgealpr-test-pkg",
  "package_version": "1.2.3",
  "created_utc": "2026-11-29T12:00:00Z",
  "source_git_hash": "a1b2c3d",
  )" + extra_root_field +
         R"("models": [
    {
      "role": "detector",
      "file": ")" +
         det_file + R"(",
      "sha256": ")" +
         h.det_fp32 + R"(",
      "precision": "fp32",
      "input": {
        "tensor_name": "images",
        "shape": [1, 3, 640, 640],
        "dtype": "float32",
        "layout": "NCHW",
        "color_order": "RGB",
        "normalization": { "scale": 0.00392156862745098 },
        "resize_policy": { "mode": "letterbox", "pad_value": 114 }
      },
      "output": {
        "tensors": [
          { "tensor_name": "output0", "shape": [1, 5, 8400], "dtype": "float32" }
        ],
        "semantics": {
          "box_format": "xywh",
          "coords_normalized": false,
          "nms_applied": false,
          "score_semantics": "class_prob"
        }
      },
      "postprocess": {
        "conf_threshold": 0.35,
        "nms_iou_threshold": 0.45
      }
    },
    {
      "role": "detector",
      "file": "detector.int8.onnx",
      "sha256": ")" +
         h.det_int8 + R"(",
      "precision": "int8",
      )" + calib_field +
         R"(
      "input": {
        "tensor_name": "images",
        "shape": [1, 3, 640, 640],
        "dtype": "float32",
        "layout": "NCHW",
        "color_order": "BGR",
        "normalization": { "scale": 0.00392156862745098 },
        "resize_policy": { "mode": "stretch" }
      },
      "output": {
        "tensors": [
          { "tensor_name": "output0", "shape": [1, 5, 8400], "dtype": "float32" }
        ],
        "semantics": {
          "box_format": "xyxy",
          "coords_normalized": true,
          "nms_applied": true,
          "score_semantics": "logit"
        }
      },
      "postprocess": {
        "conf_threshold": 0.40,
        "nms_iou_threshold": 0.50
      }
    },
    {
      "role": "ocr",
      "file": "ocr.onnx",
      "sha256": ")" +
         h.ocr_fp32 + R"(",
      "precision": "fp32",
      "input": {
        "tensor_name": "plate_crop",
        "shape": [null, 3, 48, 160],
        "dtype": "float32",
        "layout": "NCHW",
        "color_order": "RGB",
        "normalization": { "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5] },
        "resize_policy": { "mode": "stretch" }
      },
      "output": {
        "tensors": [
          { "tensor_name": "logits", "shape": )" +
         ocr_out_shape + R"(, "dtype": "float32" }
        ],
        "semantics": { "score_semantics": "logit" }
      },
      "postprocess": {
        "charset_file": ")" +
         charset_file + R"(",
        "blank_token_index": )" +
         std::to_string(blank_idx) + R"(,
        "decoding": "ctc_greedy"
      }
    }
  ],
  "metrics": {
    "eval_dataset_hash": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    "detector": { "fp32": { "map_50": 0.96 }, "int8": { "map_50": 0.95 } },
    "ocr": { "fp32": { "plate_exact_match": 0.94, "char_accuracy": 0.98 } }
  }
})";
}

}  // namespace

TEST(ModelPackageLoaderTest, LoadsValidPackageAndConvertsEntriesToModelSpec) {
  TempPackageDir dir("valid");
  const auto hashes = populate_valid_files(dir);
  dir.write_text("manifest.json", build_manifest_json(hashes));

  const auto res = load_model_package(dir.path().string());
  ASSERT_TRUE(res.ok()) << res.status.message;
  const auto& pkg = *res.package;
  EXPECT_EQ(pkg.manifest.contract_version, "0.1.0");
  EXPECT_EQ(pkg.manifest.models.size(), 3u);

  const auto* det_fp32 = find_model_entry(pkg, ModelRole::kDetector, inference::Precision::kFp32);
  ASSERT_NE(det_fp32, nullptr);
  EXPECT_EQ(det_fp32->input.resize_policy.mode, ResizeMode::kLetterbox);
  EXPECT_EQ(det_fp32->input.resize_policy.pad_value, 114u);

  const auto spec = to_model_spec(*det_fp32);
  EXPECT_EQ(spec.model_path, det_fp32->resolved_path);
  EXPECT_EQ(spec.expected_sha256, hashes.det_fp32);
  EXPECT_EQ(spec.precision, inference::Precision::kFp32);
  EXPECT_EQ(spec.input.name, "images");
  ASSERT_EQ(spec.outputs.size(), 1u);
  EXPECT_EQ(spec.outputs[0].name, "output0");

  const auto* ocr_fp32 = find_model_entry(pkg, ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(ocr_fp32, nullptr);
  ASSERT_TRUE(ocr_fp32->ocr_postprocess.has_value());
  ASSERT_EQ(ocr_fp32->ocr_postprocess->charset.size(), 5u);
  EXPECT_EQ(ocr_fp32->ocr_postprocess->charset[0], "<blank>");
  EXPECT_EQ(ocr_fp32->ocr_postprocess->charset[4], "A");
  EXPECT_EQ(ocr_fp32->input.tensor.shape.dims[0], -1);

  EXPECT_EQ(find_model_entry(pkg, ModelRole::kOcr, inference::Precision::kInt8), nullptr);
}

TEST(ModelPackageLoaderTest, AcceptsCompatibleMinorAndRejectsUnknownMajorOrBadSemver) {
  TempPackageDir dir("semver");
  const auto hashes = populate_valid_files(dir);

  dir.write_text("manifest.json", build_manifest_json(hashes, "0.2.5"));
  const auto ok_res = load_model_package(dir.path().string());
  EXPECT_TRUE(ok_res.ok()) << ok_res.status.message;

  dir.write_text("manifest.json", build_manifest_json(hashes, "1.0.0"));
  const auto major_res = load_model_package(dir.path().string());
  EXPECT_FALSE(major_res.ok());
  EXPECT_EQ(major_res.status.code, inference::StatusCode::kUnsupported);
  EXPECT_NE(major_res.status.message.find("major"), std::string::npos);

  dir.write_text("manifest.json", build_manifest_json(hashes, "01.0.0"));
  const auto bad_res = load_model_package(dir.path().string());
  EXPECT_FALSE(bad_res.ok());
  EXPECT_EQ(bad_res.status.code, inference::StatusCode::kInvalidArgument);
}

TEST(ModelPackageLoaderTest, RejectsUnknownFieldsAndMissingInt8CalibrationHash) {
  TempPackageDir dir("schema");
  const auto hashes = populate_valid_files(dir);

  dir.write_text("manifest.json",
                 build_manifest_json(hashes, "0.1.0", "detector.onnx", "charset.txt", 0,
                                     "[null, 4, 5]", R"("extra_field": true,)"));
  const auto extra_res = load_model_package(dir.path().string());
  EXPECT_FALSE(extra_res.ok());
  EXPECT_EQ(extra_res.status.code, inference::StatusCode::kInvalidArgument);

  dir.write_text("manifest.json",
                 build_manifest_json(hashes, "0.1.0", "detector.onnx", "charset.txt", 0,
                                     "[null, 4, 5]", "", false));
  const auto calib_res = load_model_package(dir.path().string());
  EXPECT_FALSE(calib_res.ok());
  EXPECT_EQ(calib_res.status.code, inference::StatusCode::kInvalidArgument);
  EXPECT_NE(calib_res.status.message.find("calibration_dataset_hash"), std::string::npos);
}

TEST(ModelPackageLoaderTest, DetectsSingleByteModelTamperingAndManifestShaMismatch) {
  TempPackageDir dir("tamper");
  const auto hashes = populate_valid_files(dir);
  dir.write_text("manifest.json", build_manifest_json(hashes));

  // Tamper with a secondary entry (detector.int8.onnx), not only the first entry.
  dir.write_binary("detector.int8.onnx", "dummy-detector-int8-byteZ");
  const auto res_byte = load_model_package(dir.path().string());
  EXPECT_FALSE(res_byte.ok());
  EXPECT_EQ(res_byte.status.code, inference::StatusCode::kChecksumMismatch);
  EXPECT_NE(res_byte.status.message.find("detector.int8.onnx"), std::string::npos);

  // Restore binary, tamper manifest sha256.
  FixtureHashes bad_hashes = hashes;
  bad_hashes.ocr_fp32[0] = (bad_hashes.ocr_fp32[0] == '0') ? '1' : '0';
  populate_valid_files(dir);
  dir.write_text("manifest.json", build_manifest_json(bad_hashes));
  const auto res_manifest = load_model_package(dir.path().string());
  EXPECT_FALSE(res_manifest.ok());
  EXPECT_EQ(res_manifest.status.code, inference::StatusCode::kChecksumMismatch);
  EXPECT_NE(res_manifest.status.message.find("ocr.onnx"), std::string::npos);
}

TEST(ModelPackageLoaderTest, RejectsTraversalAbsolutePathsSymlinkEscapeAndForbiddenEngineFiles) {
  {
    TempPackageDir dir("traversal");
    const auto hashes = populate_valid_files(dir);
    dir.write_text("manifest.json", build_manifest_json(hashes, "0.1.0", "../detector.onnx"));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
  }
  {
    TempPackageDir dir("abs");
    const auto hashes = populate_valid_files(dir);
    dir.write_text("manifest.json", build_manifest_json(hashes, "0.1.0", "/tmp/detector.onnx"));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
  }
  {
    TempPackageDir dir("forbidden_engine");
    const auto hashes = populate_valid_files(dir);
    dir.write_text("manifest.json", build_manifest_json(hashes));
    dir.write_binary("detector.engine", "trt-blob");
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
    EXPECT_NE(res.status.message.find(".engine"), std::string::npos);
  }
  {
    TempPackageDir outside("outside_target");
    const std::string ext_hash = outside.write_binary("ext.onnx", "outside-bytes");
    TempPackageDir dir("symlink_escape");
    auto hashes = populate_valid_files(dir);
    std::filesystem::remove(dir.path() / "detector.onnx");
    std::filesystem::create_symlink(outside.path() / "ext.onnx", dir.path() / "detector.onnx");
    hashes.det_fp32 = ext_hash;
    dir.write_text("manifest.json", build_manifest_json(hashes));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
  }
}

TEST(ModelPackageLoaderTest, ValidatesCharsetPresenceUtf8BlankBoundsAndClassDim) {
  {
    TempPackageDir dir("missing_charset");
    const auto hashes = populate_valid_files(dir);
    std::filesystem::remove(dir.path() / "charset.txt");
    dir.write_text("manifest.json", build_manifest_json(hashes));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kFileNotFound);
  }
  {
    TempPackageDir dir("bad_utf8_charset");
    const auto hashes = populate_valid_files(dir);
    dir.write_binary("charset.txt", std::string("<blank>\n\xFF\xFE\n"));
    dir.write_text("manifest.json", build_manifest_json(hashes));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
  }
  {
    TempPackageDir dir("blank_oob");
    const auto hashes = populate_valid_files(dir);
    dir.write_text("manifest.json",
                   build_manifest_json(hashes, "0.1.0", "detector.onnx", "charset.txt", 5));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
  }
  {
    TempPackageDir dir("ocr_class_mismatch");
    const auto hashes = populate_valid_files(dir);
    dir.write_text("manifest.json",
                   build_manifest_json(hashes, "0.1.0", "detector.onnx", "charset.txt", 0,
                                       "[null, 4, 12]"));
    const auto res = load_model_package(dir.path().string());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status.code, inference::StatusCode::kShapeMismatch);
  }
}

TEST(ModelPackageLoaderTest, RejectsDuplicateRolePrecisionEntries) {
  TempPackageDir dir("dup_role_prec");
  const auto hashes = populate_valid_files(dir);
  std::string json = build_manifest_json(hashes);
  // Replace "int8" in second detector entry with "fp32" (and remove calibration_dataset_hash).
  const auto int8_pos = json.find(R"("precision": "int8")");
  ASSERT_NE(int8_pos, std::string::npos);
  json.replace(int8_pos, 19, R"("precision": "fp32")");
  const auto cal_pos = json.find(
      R"("calibration_dataset_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)");
  ASSERT_NE(cal_pos, std::string::npos);
  json.erase(cal_pos, 96);
  dir.write_text("manifest.json", json);

  const auto res = load_model_package(dir.path().string());
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status.code, inference::StatusCode::kInvalidArgument);
  EXPECT_NE(res.status.message.find("Duplicate"), std::string::npos);
}

}  // namespace edgealpr::model_package::testing
