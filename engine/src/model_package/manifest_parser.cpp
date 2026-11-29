#include "edgealpr/model_package/package_loader.hpp"

#include <cctype>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace edgealpr::model_package {

namespace {

using Json = nlohmann::json;
using inference::DataType;
using inference::Precision;
using inference::Result;
using inference::Shape;
using inference::Status;
using inference::StatusCode;
using inference::TensorSpec;

Result<PackageManifest> fail(StatusCode code, std::string msg) {
  return Result<PackageManifest>::Error(Status::Error(code, std::move(msg)));
}

bool is_lower_hex(std::string_view s) noexcept {
  for (const char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
      return false;
    }
  }
  return true;
}

bool is_valid_ident_char(char c) noexcept {
  const auto uc = static_cast<unsigned char>(c);
  return std::isalnum(uc) != 0 || c == '.' || c == '-';
}

bool parse_semver_part(std::string_view part, std::uint32_t& out) noexcept {
  if (part.empty() || (part.size() > 1 && part[0] == '0')) {
    return false;
  }
  std::uint64_t val = 0;
  for (const char c : part) {
    if (std::isdigit(static_cast<unsigned char>(c)) == 0) {
      return false;
    }
    val = (val * 10u) + static_cast<std::uint64_t>(c - '0');
    if (val > std::numeric_limits<std::uint32_t>::max()) {
      return false;
    }
  }
  out = static_cast<std::uint32_t>(val);
  return true;
}

bool parse_semver(std::string_view version, std::uint32_t& major_out) noexcept {
  const std::size_t plus_pos = version.find('+');
  if (plus_pos != std::string_view::npos) {
    const std::string_view build = version.substr(plus_pos + 1);
    if (build.empty()) {
      return false;
    }
    for (const char c : build) {
      if (!is_valid_ident_char(c)) {
        return false;
      }
    }
    version = version.substr(0, plus_pos);
  }

  const std::size_t dash_pos = version.find('-');
  if (dash_pos != std::string_view::npos) {
    const std::string_view pre = version.substr(dash_pos + 1);
    if (pre.empty()) {
      return false;
    }
    for (const char c : pre) {
      if (!is_valid_ident_char(c)) {
        return false;
      }
    }
    version = version.substr(0, dash_pos);
  }

  const std::size_t dot1 = version.find('.');
  if (dot1 == std::string_view::npos) {
    return false;
  }
  const std::size_t dot2 = version.find('.', dot1 + 1);
  if (dot2 == std::string_view::npos || version.find('.', dot2 + 1) != std::string_view::npos) {
    return false;
  }

  std::uint32_t minor = 0;
  std::uint32_t patch = 0;
  return parse_semver_part(version.substr(0, dot1), major_out) &&
         parse_semver_part(version.substr(dot1 + 1, dot2 - dot1 - 1), minor) &&
         parse_semver_part(version.substr(dot2 + 1), patch);
}

bool is_valid_package_name(std::string_view name) noexcept {
  if (name.empty() || name.size() > 64) {
    return false;
  }
  const char first = name[0];
  if (!((first >= 'a' && first <= 'z') || (first >= '0' && first <= '9'))) {
    return false;
  }
  for (std::size_t i = 1; i < name.size(); ++i) {
    const char c = name[i];
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
          c == '.' || c == '_' || c == '-')) {
      return false;
    }
  }
  return true;
}

bool is_digits(std::string_view s) noexcept {
  if (s.empty()) {
    return false;
  }
  for (const char c : s) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  return true;
}

bool is_valid_utc_timestamp(std::string_view s) noexcept {
  // ^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$
  if (s.size() < 20 || s.back() != 'Z') {
    return false;
  }
  if (s[4] != '-' || s[7] != '-' || s[10] != 'T' || s[13] != ':' || s[16] != ':') {
    return false;
  }
  if (!is_digits(s.substr(0, 4)) || !is_digits(s.substr(5, 2)) ||
      !is_digits(s.substr(8, 2)) || !is_digits(s.substr(11, 2)) ||
      !is_digits(s.substr(14, 2)) || !is_digits(s.substr(17, 2))) {
    return false;
  }
  if (s.size() == 20) {
    return true;
  }
  if (s[19] != '.') {
    return false;
  }
  return is_digits(s.substr(20, s.size() - 21));
}

bool is_valid_relative_path(std::string_view path, bool require_onnx) noexcept {
  if (path.empty() || path[0] == '/' || path.back() == '/') {
    return false;
  }
  if (path.find("..") != std::string_view::npos || path.find('\\') != std::string_view::npos) {
    return false;
  }
  std::size_t seg_len = 0;
  for (const char c : path) {
    if (c == '/') {
      if (seg_len == 0) {
        return false;
      }
      seg_len = 0;
      continue;
    }
    const auto uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc) == 0 && c != '.' && c != '_' && c != '-') {
      return false;
    }
    ++seg_len;
  }
  if (seg_len == 0) {
    return false;
  }
  if (require_onnx) {
    constexpr std::string_view kSuffix = ".onnx";
    if (path.size() <= kSuffix.size() ||
        path.compare(path.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) {
      return false;
    }
  }
  return true;
}

bool check_object_keys(const Json& obj,
                       const std::string& section,
                       const std::set<std::string>& required_keys,
                       const std::set<std::string>& allowed_keys,
                       std::string& err) {
  if (!obj.is_object()) {
    err = section + " must be a JSON object";
    return false;
  }
  for (const auto& req : required_keys) {
    if (!obj.contains(req)) {
      err = "Missing required field '";
      err += section;
      err += '.';
      err += req;
      err += '\'';
      return false;
    }
  }
  for (const auto& item : obj.items()) {
    if (allowed_keys.find(item.key()) == allowed_keys.end()) {
      err = "Unknown field '" + section + "." + item.key() + "' (additionalProperties: false)";
      return false;
    }
  }
  return true;
}

bool get_non_empty_string(const Json& obj, const std::string& path, std::string& out, std::string& err) {
  if (!obj.is_string()) {
    err = path + " must be a string";
    return false;
  }
  out = obj.get<std::string>();
  if (out.empty()) {
    err = path + " must be non-empty";
    return false;
  }
  return true;
}

bool get_sha256_string(const Json& obj, const std::string& path, std::string& out, std::string& err) {
  if (!get_non_empty_string(obj, path, out, err)) {
    return false;
  }
  if (out.size() != 64 || !is_lower_hex(out)) {
    err = path + " must be a 64-character lowercase hex SHA-256 string";
    return false;
  }
  return true;
}

bool get_bool(const Json& obj, const std::string& path, bool& out, std::string& err) {
  if (!obj.is_boolean()) {
    err = path + " must be a boolean";
    return false;
  }
  out = obj.get<bool>();
  return true;
}

bool get_int64(const Json& obj, const std::string& path, std::int64_t& out, std::string& err) {
  if (obj.is_boolean() || !(obj.is_number_integer() || obj.is_number_unsigned())) {
    err = path + " must be an integer";
    return false;
  }
  if (obj.is_number_unsigned()) {
    const auto u = obj.get<std::uint64_t>();
    if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      err = path + " exceeds int64 range";
      return false;
    }
    out = static_cast<std::int64_t>(u);
    return true;
  }
  out = obj.get<std::int64_t>();
  return true;
}

bool get_double(const Json& obj, const std::string& path, double& out, std::string& err) {
  if (obj.is_boolean() || !obj.is_number()) {
    err = path + " must be a finite number";
    return false;
  }
  out = obj.get<double>();
  if (!std::isfinite(out)) {
    err = path + " must be finite";
    return false;
  }
  return true;
}

bool get_prob_double(const Json& obj, const std::string& path, double& out, std::string& err) {
  if (!get_double(obj, path, out, err)) {
    return false;
  }
  if (out < 0.0 || out > 1.0) {
    err = path + " must be in [0.0, 1.0]";
    return false;
  }
  return true;
}

bool parse_shape(const Json& arr, const std::string& path, Shape& out, std::string& err) {
  if (!arr.is_array() || arr.empty() || arr.size() > inference::kMaxTensorDims) {
    err = path + " must be a JSON array with 1 to " +
          std::to_string(inference::kMaxTensorDims) + " elements";
    return false;
  }
  out = Shape{};
  out.rank = arr.size();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const Json& dim = arr[i];
    if (dim.is_null()) {
      out.dims[i] = -1;
      continue;
    }
    std::int64_t val = 0;
    if (!get_int64(dim, path + "[" + std::to_string(i) + "]", val, err)) {
      return false;
    }
    if (val < 1) {
      err = path + "[" + std::to_string(i) + "] must be >= 1 or null";
      return false;
    }
    out.dims[i] = val;
  }
  return true;
}

bool parse_dtype(const std::string& s, const std::string& path, DataType& out, std::string& err) {
  if (s == "float32") {
    out = DataType::kFloat32;
    return true;
  }
  if (s == "float16") {
    out = DataType::kFloat16;
    return true;
  }
  if (s == "uint8") {
    out = DataType::kUInt8;
    return true;
  }
  if (s == "int8") {
    out = DataType::kInt8;
    return true;
  }
  if (s == "int32") {
    out = DataType::kInt32;
    return true;
  }
  if (s == "int64") {
    out = DataType::kInt64;
    return true;
  }
  err = "Invalid dtype '" + s + "' at " + path;
  return false;
}

bool parse_tensor_spec(const Json& obj,
                       const std::string& path,
                       TensorSpec& out,
                       std::string& err) {
  static const std::set<std::string> kKeys = {"tensor_name", "shape", "dtype"};
  if (!check_object_keys(obj, path, kKeys, kKeys, err)) {
    return false;
  }
  if (!get_non_empty_string(obj.at("tensor_name"), path + ".tensor_name", out.name, err)) {
    return false;
  }
  if (!parse_shape(obj.at("shape"), path + ".shape", out.shape, err)) {
    return false;
  }
  std::string dtype_str;
  if (!get_non_empty_string(obj.at("dtype"), path + ".dtype", dtype_str, err)) {
    return false;
  }
  return parse_dtype(dtype_str, path + ".dtype", out.dtype, err);
}

bool parse_normalization(const Json& obj,
                         const std::string& path,
                         NormalizationSpec& out,
                         std::string& err) {
  if (!obj.is_object()) {
    err = path + " must be a JSON object";
    return false;
  }
  if (obj.contains("mean") || obj.contains("std")) {
    static const std::set<std::string> kKeys = {"mean", "std"};
    if (!check_object_keys(obj, path, kKeys, kKeys, err)) {
      return false;
    }
    const Json& mean_arr = obj.at("mean");
    const Json& std_arr = obj.at("std");
    if (!mean_arr.is_array() || mean_arr.empty() || mean_arr.size() > 4) {
      err = path + ".mean must be an array of 1 to 4 numbers";
      return false;
    }
    if (!std_arr.is_array() || std_arr.empty() || std_arr.size() > 4) {
      err = path + ".std must be an array of 1 to 4 positive numbers";
      return false;
    }
    if (mean_arr.size() != std_arr.size()) {
      err = path + ".mean and .std must have matching lengths";
      return false;
    }
    out = NormalizationSpec{};
    out.mode = NormalizationMode::kMeanStd;
    out.mean_std_count = mean_arr.size();
    for (std::size_t i = 0; i < out.mean_std_count; ++i) {
      double m = 0.0;
      double s = 0.0;
      if (!get_double(mean_arr[i], path + ".mean[" + std::to_string(i) + "]", m, err) ||
          !get_double(std_arr[i], path + ".std[" + std::to_string(i) + "]", s, err)) {
        return false;
      }
      if (s <= 0.0) {
        err = path + ".std[" + std::to_string(i) + "] must be > 0";
        return false;
      }
      out.mean[i] = static_cast<float>(m);
      out.std[i] = static_cast<float>(s);
    }
    return true;
  }

  static const std::set<std::string> kScaleKeys = {"scale"};
  if (!check_object_keys(obj, path, kScaleKeys, kScaleKeys, err)) {
    return false;
  }
  double scale = 0.0;
  if (!get_double(obj.at("scale"), path + ".scale", scale, err)) {
    return false;
  }
  if (scale <= 0.0) {
    err = path + ".scale must be > 0";
    return false;
  }
  out = NormalizationSpec{};
  out.mode = NormalizationMode::kScale;
  out.scale = static_cast<float>(scale);
  return true;
}

bool parse_resize_policy(const Json& obj,
                         const std::string& path,
                         ResizePolicy& out,
                         std::string& err) {
  if (!obj.is_object() || !obj.contains("mode")) {
    err = path + " must be an object containing 'mode'";
    return false;
  }
  std::string mode_str;
  if (!get_non_empty_string(obj.at("mode"), path + ".mode", mode_str, err)) {
    return false;
  }
  if (mode_str == "letterbox") {
    static const std::set<std::string> kKeys = {"mode", "pad_value"};
    if (!check_object_keys(obj, path, kKeys, kKeys, err)) {
      return false;
    }
    std::int64_t pad = 0;
    if (!get_int64(obj.at("pad_value"), path + ".pad_value", pad, err)) {
      return false;
    }
    if (pad < 0 || pad > 255) {
      err = path + ".pad_value must be in [0, 255]";
      return false;
    }
    out = ResizePolicy{ResizeMode::kLetterbox, static_cast<std::uint8_t>(pad)};
    return true;
  }
  if (mode_str == "stretch") {
    static const std::set<std::string> kKeys = {"mode"};
    if (!check_object_keys(obj, path, kKeys, kKeys, err)) {
      return false;
    }
    out = ResizePolicy{ResizeMode::kStretch, 0};
    return true;
  }
  err = "Invalid " + path + ".mode '" + mode_str + "' (expected 'letterbox' or 'stretch')";
  return false;
}

bool parse_input_spec(const Json& obj,
                      const std::string& path,
                      ModelInputSpec& out,
                      std::string& err) {
  static const std::set<std::string> kKeys = {
      "tensor_name", "shape", "dtype", "layout", "color_order", "normalization", "resize_policy",
  };
  if (!check_object_keys(obj, path, kKeys, kKeys, err)) {
    return false;
  }
  if (!get_non_empty_string(obj.at("tensor_name"), path + ".tensor_name", out.tensor.name, err) ||
      !parse_shape(obj.at("shape"), path + ".shape", out.tensor.shape, err)) {
    return false;
  }
  std::string dtype_str;
  if (!get_non_empty_string(obj.at("dtype"), path + ".dtype", dtype_str, err) ||
      !parse_dtype(dtype_str, path + ".dtype", out.tensor.dtype, err)) {
    return false;
  }

  std::string layout_str;
  if (!get_non_empty_string(obj.at("layout"), path + ".layout", layout_str, err)) {
    return false;
  }
  if (layout_str == "NCHW") {
    out.layout = TensorLayout::kNchw;
  } else if (layout_str == "NHWC") {
    out.layout = TensorLayout::kNhwc;
  } else {
    err = "Invalid " + path + ".layout '" + layout_str + "'";
    return false;
  }

  std::string color_str;
  if (!get_non_empty_string(obj.at("color_order"), path + ".color_order", color_str, err)) {
    return false;
  }
  if (color_str == "RGB") {
    out.color_order = ColorOrder::kRgb;
  } else if (color_str == "BGR") {
    out.color_order = ColorOrder::kBgr;
  } else {
    err = "Invalid " + path + ".color_order '" + color_str + "'";
    return false;
  }

  return parse_normalization(obj.at("normalization"), path + ".normalization", out.normalization, err) &&
         parse_resize_policy(obj.at("resize_policy"), path + ".resize_policy", out.resize_policy, err);
}

bool parse_output_tensors(const Json& arr,
                          const std::string& path,
                          std::vector<TensorSpec>& out,
                          std::string& err) {
  if (!arr.is_array() || arr.empty() || arr.size() > inference::kMaxOutputTensors) {
    err = path + " must be an array of 1 to " +
          std::to_string(inference::kMaxOutputTensors) + " output tensors";
    return false;
  }
  out.clear();
  out.reserve(arr.size());
  for (std::size_t i = 0; i < arr.size(); ++i) {
    TensorSpec spec{};
    if (!parse_tensor_spec(arr[i], path + "[" + std::to_string(i) + "]", spec, err)) {
      return false;
    }
    out.push_back(std::move(spec));
  }
  return true;
}

bool parse_detector_model(const Json& entry_obj,
                          const std::string& prefix,
                          PackageModelEntry& entry,
                          std::string& err) {
  const Json& out_obj = entry_obj.at("output");
  static const std::set<std::string> kOutKeys = {"tensors", "semantics"};
  if (!check_object_keys(out_obj, prefix + ".output", kOutKeys, kOutKeys, err)) {
    return false;
  }

  DetectorOutputSpec det_out{};
  if (!parse_output_tensors(out_obj.at("tensors"), prefix + ".output.tensors", det_out.tensors, err)) {
    return false;
  }

  const Json& sem = out_obj.at("semantics");
  static const std::set<std::string> kSemKeys = {
      "box_format", "coords_normalized", "nms_applied", "score_semantics",
  };
  if (!check_object_keys(sem, prefix + ".output.semantics", kSemKeys, kSemKeys, err)) {
    return false;
  }

  std::string box_str;
  if (!get_non_empty_string(sem.at("box_format"), prefix + ".output.semantics.box_format", box_str, err)) {
    return false;
  }
  if (box_str == "xyxy") {
    det_out.box_format = BoxFormat::kXyxy;
  } else if (box_str == "xywh") {
    det_out.box_format = BoxFormat::kXywh;
  } else {
    err = "Invalid " + prefix + ".output.semantics.box_format '" + box_str + "'";
    return false;
  }

  if (!get_bool(sem.at("coords_normalized"), prefix + ".output.semantics.coords_normalized",
                det_out.coords_normalized, err) ||
      !get_bool(sem.at("nms_applied"), prefix + ".output.semantics.nms_applied",
                det_out.nms_applied, err)) {
    return false;
  }

  std::string score_str;
  if (!get_non_empty_string(sem.at("score_semantics"),
                            prefix + ".output.semantics.score_semantics", score_str, err)) {
    return false;
  }
  if (score_str == "class_prob") {
    det_out.score_semantics = DetectorScoreSemantics::kClassProb;
  } else if (score_str == "objectness_times_class") {
    det_out.score_semantics = DetectorScoreSemantics::kObjectnessTimesClass;
  } else if (score_str == "logit") {
    det_out.score_semantics = DetectorScoreSemantics::kLogit;
  } else {
    err = "Invalid " + prefix + ".output.semantics.score_semantics '" + score_str + "'";
    return false;
  }

  const Json& post_obj = entry_obj.at("postprocess");
  static const std::set<std::string> kPostKeys = {"conf_threshold", "nms_iou_threshold"};
  if (!check_object_keys(post_obj, prefix + ".postprocess", kPostKeys, kPostKeys, err)) {
    return false;
  }
  double conf = 0.0;
  double iou = 0.0;
  if (!get_prob_double(post_obj.at("conf_threshold"), prefix + ".postprocess.conf_threshold", conf, err) ||
      !get_prob_double(post_obj.at("nms_iou_threshold"), prefix + ".postprocess.nms_iou_threshold", iou, err)) {
    return false;
  }

  entry.detector_output = std::move(det_out);
  entry.detector_postprocess = DetectorPostprocessSpec{
      static_cast<float>(conf),
      static_cast<float>(iou),
  };
  return true;
}

bool parse_ocr_model(const Json& entry_obj,
                     const std::string& prefix,
                     PackageModelEntry& entry,
                     std::string& err) {
  const Json& out_obj = entry_obj.at("output");
  static const std::set<std::string> kOutKeys = {"tensors", "semantics"};
  if (!check_object_keys(out_obj, prefix + ".output", kOutKeys, kOutKeys, err)) {
    return false;
  }

  OcrOutputSpec ocr_out{};
  if (!parse_output_tensors(out_obj.at("tensors"), prefix + ".output.tensors", ocr_out.tensors, err)) {
    return false;
  }

  const Json& sem = out_obj.at("semantics");
  static const std::set<std::string> kSemKeys = {"score_semantics"};
  if (!check_object_keys(sem, prefix + ".output.semantics", kSemKeys, kSemKeys, err)) {
    return false;
  }
  std::string score_str;
  if (!get_non_empty_string(sem.at("score_semantics"),
                            prefix + ".output.semantics.score_semantics", score_str, err)) {
    return false;
  }
  if (score_str == "softmax_prob") {
    ocr_out.score_semantics = OcrScoreSemantics::kSoftmaxProb;
  } else if (score_str == "log_softmax") {
    ocr_out.score_semantics = OcrScoreSemantics::kLogSoftmax;
  } else if (score_str == "logit") {
    ocr_out.score_semantics = OcrScoreSemantics::kLogit;
  } else {
    err = "Invalid " + prefix + ".output.semantics.score_semantics '" + score_str + "'";
    return false;
  }

  const Json& post_obj = entry_obj.at("postprocess");
  static const std::set<std::string> kPostKeys = {
      "charset_file", "blank_token_index", "decoding",
  };
  if (!check_object_keys(post_obj, prefix + ".postprocess", kPostKeys, kPostKeys, err)) {
    return false;
  }

  OcrPostprocessSpec ocr_post{};
  if (!get_non_empty_string(post_obj.at("charset_file"),
                            prefix + ".postprocess.charset_file", ocr_post.charset_file, err)) {
    return false;
  }
  if (!is_valid_relative_path(ocr_post.charset_file, false)) {
    err = prefix + ".postprocess.charset_file '" + ocr_post.charset_file +
          "' must be a safe relative path without '..'";
    return false;
  }

  std::int64_t blank = 0;
  if (!get_int64(post_obj.at("blank_token_index"),
                 prefix + ".postprocess.blank_token_index", blank, err)) {
    return false;
  }
  if (blank < 0) {
    err = prefix + ".postprocess.blank_token_index must be >= 0";
    return false;
  }
  ocr_post.blank_token_index = static_cast<std::size_t>(blank);

  std::string dec_str;
  if (!get_non_empty_string(post_obj.at("decoding"),
                            prefix + ".postprocess.decoding", dec_str, err)) {
    return false;
  }
  if (dec_str != "ctc_greedy") {
    err = "Invalid " + prefix + ".postprocess.decoding '" + dec_str + "'";
    return false;
  }
  ocr_post.decoding = OcrDecodingMode::kCtcGreedy;

  entry.ocr_output = std::move(ocr_out);
  entry.ocr_postprocess = std::move(ocr_post);
  return true;
}

bool parse_metrics(const Json& metrics_obj, PackageMetrics& out, std::string& err) {
  static const std::set<std::string> kMetricsKeys = {"eval_dataset_hash", "detector", "ocr"};
  if (!check_object_keys(metrics_obj, "metrics", kMetricsKeys, kMetricsKeys, err)) {
    return false;
  }
  if (!get_sha256_string(metrics_obj.at("eval_dataset_hash"), "metrics.eval_dataset_hash",
                         out.eval_dataset_hash, err)) {
    return false;
  }

  static const std::set<std::string> kPrecReq = {"fp32"};
  static const std::set<std::string> kPrecAllowed = {"fp32", "int8"};

  const Json& det = metrics_obj.at("detector");
  if (!check_object_keys(det, "metrics.detector", kPrecReq, kPrecAllowed, err)) {
    return false;
  }
  auto parse_det_metrics = [&](const Json& obj, const std::string& path, double& map_out) -> bool {
    static const std::set<std::string> kDetMKeys = {"map_50"};
    return check_object_keys(obj, path, kDetMKeys, kDetMKeys, err) &&
           get_prob_double(obj.at("map_50"), path + ".map_50", map_out, err);
  };
  if (!parse_det_metrics(det.at("fp32"), "metrics.detector.fp32", out.detector_fp32_map50)) {
    return false;
  }
  if (det.contains("int8")) {
    double map_int8 = 0.0;
    if (!parse_det_metrics(det.at("int8"), "metrics.detector.int8", map_int8)) {
      return false;
    }
    out.detector_int8_map50 = map_int8;
  }

  const Json& ocr = metrics_obj.at("ocr");
  if (!check_object_keys(ocr, "metrics.ocr", kPrecReq, kPrecAllowed, err)) {
    return false;
  }
  auto parse_ocr_metrics = [&](const Json& obj, const std::string& path,
                               double& exact_out, double& char_out) -> bool {
    static const std::set<std::string> kOcrMKeys = {"plate_exact_match", "char_accuracy"};
    return check_object_keys(obj, path, kOcrMKeys, kOcrMKeys, err) &&
           get_prob_double(obj.at("plate_exact_match"), path + ".plate_exact_match", exact_out, err) &&
           get_prob_double(obj.at("char_accuracy"), path + ".char_accuracy", char_out, err);
  };
  if (!parse_ocr_metrics(ocr.at("fp32"), "metrics.ocr.fp32",
                         out.ocr_fp32_plate_exact_match, out.ocr_fp32_char_accuracy)) {
    return false;
  }
  if (ocr.contains("int8")) {
    double exact_int8 = 0.0;
    double char_int8 = 0.0;
    if (!parse_ocr_metrics(ocr.at("int8"), "metrics.ocr.int8", exact_int8, char_int8)) {
      return false;
    }
    out.ocr_int8_plate_exact_match = exact_int8;
    out.ocr_int8_char_accuracy = char_int8;
  }
  return true;
}

}  // namespace

Result<PackageManifest> parse_manifest_json(const std::string& json_text) {
  Json root;
  try {
    root = Json::parse(json_text);
  } catch (const Json::parse_error& e) {
    return fail(StatusCode::kInvalidArgument,
                std::string("Malformed manifest.json: ") + e.what());
  }

  if (!root.is_object()) {
    return fail(StatusCode::kInvalidArgument, "manifest.json root must be a JSON object");
  }

  static const std::set<std::string> kRootKeys = {
      "contract_version", "package_name", "package_version",
      "created_utc", "source_git_hash", "models", "metrics",
  };
  std::string err;
  if (!check_object_keys(root, "manifest", kRootKeys, kRootKeys, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }

  PackageManifest manifest{};

  // 1. contract_version (reject unsupported major version loudly with kUnsupported).
  if (!get_non_empty_string(root.at("contract_version"), "manifest.contract_version",
                            manifest.contract_version, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }
  std::uint32_t contract_major = 0;
  if (!parse_semver(manifest.contract_version, contract_major)) {
    return fail(StatusCode::kInvalidArgument,
                "manifest.contract_version '" + manifest.contract_version +
                    "' is not a valid SemVer string");
  }
  if (contract_major != 0) {
    return fail(StatusCode::kUnsupported,
                "Unsupported model-package contract_version major " +
                    std::to_string(contract_major) + " (supported major: 0)");
  }

  // 2. package_name, package_version, created_utc, source_git_hash.
  if (!get_non_empty_string(root.at("package_name"), "manifest.package_name",
                            manifest.package_name, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }
  if (!is_valid_package_name(manifest.package_name)) {
    return fail(StatusCode::kInvalidArgument,
                "manifest.package_name '" + manifest.package_name + "' violates pattern");
  }

  if (!get_non_empty_string(root.at("package_version"), "manifest.package_version",
                            manifest.package_version, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }
  std::uint32_t pkg_major = 0;
  if (!parse_semver(manifest.package_version, pkg_major)) {
    return fail(StatusCode::kInvalidArgument,
                "manifest.package_version '" + manifest.package_version +
                    "' is not a valid SemVer string");
  }

  if (!get_non_empty_string(root.at("created_utc"), "manifest.created_utc",
                            manifest.created_utc, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }
  if (!is_valid_utc_timestamp(manifest.created_utc)) {
    return fail(StatusCode::kInvalidArgument,
                "manifest.created_utc '" + manifest.created_utc +
                    "' must match ISO-8601 UTC format YYYY-MM-DDTHH:MM:SSZ");
  }

  if (!get_non_empty_string(root.at("source_git_hash"), "manifest.source_git_hash",
                            manifest.source_git_hash, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }
  if (manifest.source_git_hash.size() < 7 || manifest.source_git_hash.size() > 40 ||
      !is_lower_hex(manifest.source_git_hash)) {
    return fail(StatusCode::kInvalidArgument,
                "manifest.source_git_hash must be 7 to 40 lowercase hex characters");
  }

  // 3. models[].
  const Json& models_arr = root.at("models");
  if (!models_arr.is_array() || models_arr.empty()) {
    return fail(StatusCode::kInvalidArgument, "manifest.models must be a non-empty array");
  }

  std::set<std::pair<ModelRole, Precision>> seen_role_prec;
  manifest.models.reserve(models_arr.size());

  for (std::size_t i = 0; i < models_arr.size(); ++i) {
    const std::string prefix = "manifest.models[" + std::to_string(i) + "]";
    const Json& m_obj = models_arr[i];

    static const std::set<std::string> kModelReq = {
        "role", "file", "sha256", "precision", "input", "output", "postprocess",
    };
    static const std::set<std::string> kModelAllowed = {
        "role", "file", "sha256", "precision", "calibration_dataset_hash",
        "input", "output", "postprocess",
    };
    if (!check_object_keys(m_obj, prefix, kModelReq, kModelAllowed, err)) {
      return fail(StatusCode::kInvalidArgument, err);
    }

    PackageModelEntry entry{};
    std::string role_str;
    if (!get_non_empty_string(m_obj.at("role"), prefix + ".role", role_str, err)) {
      return fail(StatusCode::kInvalidArgument, err);
    }
    if (role_str == "detector") {
      entry.role = ModelRole::kDetector;
    } else if (role_str == "ocr") {
      entry.role = ModelRole::kOcr;
    } else {
      std::string msg = "Invalid ";
      msg += prefix;
      msg += ".role '";
      msg += role_str;
      msg += '\'';
      return fail(StatusCode::kInvalidArgument, std::move(msg));
    }

    if (!get_non_empty_string(m_obj.at("file"), prefix + ".file", entry.relative_file, err)) {
      return fail(StatusCode::kInvalidArgument, err);
    }
    if (!is_valid_relative_path(entry.relative_file, true)) {
      return fail(StatusCode::kInvalidArgument,
                  prefix + ".file '" + entry.relative_file +
                      "' must be a safe relative .onnx path without '..'");
    }

    if (!get_sha256_string(m_obj.at("sha256"), prefix + ".sha256", entry.sha256, err)) {
      return fail(StatusCode::kInvalidArgument, err);
    }

    std::string prec_str;
    if (!get_non_empty_string(m_obj.at("precision"), prefix + ".precision", prec_str, err)) {
      return fail(StatusCode::kInvalidArgument, err);
    }
    if (prec_str == "fp32") {
      entry.precision = Precision::kFp32;
    } else if (prec_str == "int8") {
      entry.precision = Precision::kInt8;
    } else {
      std::string msg = "Invalid ";
      msg += prefix;
      msg += ".precision '";
      msg += prec_str;
      msg += '\'';
      return fail(StatusCode::kInvalidArgument, std::move(msg));
    }

    if (!seen_role_prec.emplace(entry.role, entry.precision).second) {
      std::string msg = "Duplicate model entry for role='";
      msg += role_str;
      msg += "', precision='";
      msg += prec_str;
      msg += '\'';
      return fail(StatusCode::kInvalidArgument, std::move(msg));
    }

    if (entry.precision == Precision::kInt8 && !m_obj.contains("calibration_dataset_hash")) {
      return fail(StatusCode::kInvalidArgument,
                  prefix + " with precision 'int8' requires calibration_dataset_hash");
    }
    if (m_obj.contains("calibration_dataset_hash")) {
      std::string calib_hash;
      if (!get_sha256_string(m_obj.at("calibration_dataset_hash"),
                             prefix + ".calibration_dataset_hash", calib_hash, err)) {
        return fail(StatusCode::kInvalidArgument, err);
      }
      entry.calibration_dataset_hash = std::move(calib_hash);
    }

    if (!parse_input_spec(m_obj.at("input"), prefix + ".input", entry.input, err)) {
      return fail(StatusCode::kInvalidArgument, err);
    }

    const bool role_ok = (entry.role == ModelRole::kDetector)
                             ? parse_detector_model(m_obj, prefix, entry, err)
                             : parse_ocr_model(m_obj, prefix, entry, err);
    if (!role_ok) {
      return fail(StatusCode::kInvalidArgument, err);
    }

    manifest.models.push_back(std::move(entry));
  }

  // 4. metrics.
  if (!parse_metrics(root.at("metrics"), manifest.metrics, err)) {
    return fail(StatusCode::kInvalidArgument, err);
  }

  return Result<PackageManifest>::Ok(std::move(manifest));
}

}  // namespace edgealpr::model_package
