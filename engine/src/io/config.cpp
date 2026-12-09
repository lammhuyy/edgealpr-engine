#include "edgealpr/io/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>

#include <nlohmann/json.hpp>

namespace edgealpr::io {

namespace {

using Json = nlohmann::json;

bool is_valid_ident_char(char c) noexcept {
  const auto uc = static_cast<unsigned char>(c);
  return std::isalnum(uc) != 0 || c == '.' || c == '-';
}

bool parse_semver_part(std::string_view part, std::uint32_t& out) noexcept {
  if (part.empty()) {
    return false;
  }
  if (part.size() > 1 && part[0] == '0') {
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

ConfigLoadResult fail(std::string msg) {
  return ConfigLoadResult{false, {}, std::move(msg)};
}

bool check_object_keys(const Json& obj,
                       const char* section_name,
                       const std::set<std::string>& required_keys,
                       const std::set<std::string>& allowed_keys,
                       std::string& err) {
  if (!obj.is_object()) {
    err = std::string(section_name) + " must be a JSON object";
    return false;
  }
  for (const auto& req : required_keys) {
    if (!obj.contains(req)) {
      err = std::string("Missing required field '") + section_name + "." + req + "'";
      return false;
    }
  }
  for (const auto& item : obj.items()) {
    if (allowed_keys.find(item.key()) == allowed_keys.end()) {
      err = std::string("Unknown field '") + section_name + "." + item.key() +
            "' (additionalProperties: false)";
      return false;
    }
  }
  return true;
}

bool get_non_empty_string(const Json& obj, const char* path, std::string& out, std::string& err) {
  if (!obj.is_string()) {
    err = std::string(path) + " must be a string";
    return false;
  }
  out = obj.get<std::string>();
  if (out.empty()) {
    err = std::string(path) + " must be non-empty";
    return false;
  }
  return true;
}

bool get_int64(const Json& obj, const char* path, std::int64_t& out, std::string& err) {
  if (obj.is_boolean() || !(obj.is_number_integer() || obj.is_number_unsigned())) {
    err = std::string(path) + " must be an integer";
    return false;
  }
  if (obj.is_number_unsigned()) {
    const auto u = obj.get<std::uint64_t>();
    if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      err = std::string(path) + " exceeds int64 range";
      return false;
    }
    out = static_cast<std::int64_t>(u);
    return true;
  }
  out = obj.get<std::int64_t>();
  return true;
}

bool get_u32_bounded(const Json& obj,
                     const char* path,
                     std::uint32_t min_val,
                     std::uint32_t max_val,
                     std::uint32_t& out,
                     std::string& err) {
  std::int64_t val = 0;
  if (!get_int64(obj, path, val, err)) {
    return false;
  }
  if (val < static_cast<std::int64_t>(min_val) || val > static_cast<std::int64_t>(max_val)) {
    std::ostringstream oss;
    oss << path << " (" << val << ") must be in [" << min_val << ", " << max_val << "]";
    err = oss.str();
    return false;
  }
  out = static_cast<std::uint32_t>(val);
  return true;
}

bool get_double(const Json& obj, const char* path, double& out, std::string& err) {
  if (obj.is_boolean() || !obj.is_number()) {
    err = std::string(path) + " must be a number";
    return false;
  }
  out = obj.get<double>();
  if (!std::isfinite(out)) {
    err = std::string(path) + " must be a finite number";
    return false;
  }
  return true;
}

bool parse_pixel_format(const std::string& s, pipeline::PixelFormat& out) noexcept {
  if (s == "RGB8") {
    out = pipeline::PixelFormat::kRGB8;
    return true;
  }
  if (s == "BGR8") {
    out = pipeline::PixelFormat::kBGR8;
    return true;
  }
  if (s == "NV12") {
    out = pipeline::PixelFormat::kNV12;
    return true;
  }
  if (s == "YUV420") {
    out = pipeline::PixelFormat::kYUV420;
    return true;
  }
  if (s == "Gray8") {
    out = pipeline::PixelFormat::kGray8;
    return true;
  }
  return false;
}

bool parse_capture_section(const Json& cap,
                           const char* section_name,
                           CaptureConfig& out,
                           std::string& err) {
  static const std::set<std::string> kAllAllowed = {
      "source",           "file_path",        "playback_mode",     "loop",
      "camera_name",      "width",            "height",            "fps",
      "pixel_format",     "buffer_pool_size", "backoff_initial_ms", "backoff_max_ms",
      "backoff_multiplier",
  };
  static const std::set<std::string> kMinReq = {"source"};
  if (!check_object_keys(cap, section_name, kMinReq, kAllAllowed, err)) {
    return false;
  }

  auto field_path = [section_name](const char* key) {
    return std::string(section_name) + "." + key;
  };

  if (!get_non_empty_string(cap.at("source"), field_path("source").c_str(), out.source, err)) {
    return false;
  }
  if (out.source == "synthetic") {
    out.source_type = CaptureSourceType::kSynthetic;
  } else if (out.source == "file") {
    out.source_type = CaptureSourceType::kFile;
  } else if (out.source == "camera") {
    out.source_type = CaptureSourceType::kCamera;
  } else {
    err = "Unsupported " + field_path("source") + " '" + out.source +
          "' (expected 'synthetic', 'file', or 'camera')";
    return false;
  }

  auto forbid_keys = [&](const std::set<std::string>& forbidden) -> bool {
    for (const auto& key : forbidden) {
      if (cap.contains(key)) {
        err = "Field '" + field_path(key.c_str()) + "' is not valid for " +
              field_path("source") + "='" + out.source + "'";
        return false;
      }
    }
    return true;
  };

  if (out.source_type == CaptureSourceType::kSynthetic) {
    static const std::set<std::string> kReq = {
        "source", "width", "height", "fps", "pixel_format", "buffer_pool_size",
    };
    static const std::set<std::string> kForbidden = {
        "file_path",          "playback_mode",     "loop",
        "camera_name",        "backoff_initial_ms", "backoff_max_ms",
        "backoff_multiplier",
    };
    if (!check_object_keys(cap, section_name, kReq, kAllAllowed, err) ||
        !forbid_keys(kForbidden)) {
      return false;
    }
  } else if (out.source_type == CaptureSourceType::kFile) {
    static const std::set<std::string> kReq = {
        "source", "file_path", "width", "height", "fps", "pixel_format", "buffer_pool_size",
    };
    static const std::set<std::string> kForbidden = {
        "camera_name", "backoff_initial_ms", "backoff_max_ms", "backoff_multiplier",
    };
    if (!check_object_keys(cap, section_name, kReq, kAllAllowed, err) ||
        !forbid_keys(kForbidden)) {
      return false;
    }
    if (!get_non_empty_string(cap.at("file_path"), field_path("file_path").c_str(), out.file_path,
                              err)) {
      return false;
    }
    std::error_code ec;
    const std::filesystem::path fpath(out.file_path);
    if (!std::filesystem::exists(fpath, ec) || ec) {
      err = field_path("file_path") + " does not exist: " + out.file_path;
      return false;
    }
    if (!std::filesystem::is_regular_file(fpath, ec) || ec) {
      err = field_path("file_path") + " is not a regular file: " + out.file_path;
      return false;
    }
    std::ifstream ifs(out.file_path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
      err = field_path("file_path") + " is not readable: " + out.file_path;
      return false;
    }
    if (cap.contains("playback_mode")) {
      std::string mode_str;
      if (!get_non_empty_string(cap.at("playback_mode"), field_path("playback_mode").c_str(),
                                mode_str, err)) {
        return false;
      }
      if (mode_str == "native") {
        out.playback_mode = PlaybackMode::kNative;
      } else if (mode_str == "max_speed") {
        out.playback_mode = PlaybackMode::kMaxSpeed;
      } else {
        err = "Invalid " + field_path("playback_mode") + " '" + mode_str +
              "' (expected 'native' or 'max_speed')";
        return false;
      }
    }
    if (cap.contains("loop")) {
      if (!cap.at("loop").is_boolean()) {
        err = field_path("loop") + " must be a boolean";
        return false;
      }
      out.loop = cap.at("loop").get<bool>();
    }
  } else {
    static const std::set<std::string> kForbidden = {"file_path", "playback_mode", "loop"};
    if (!forbid_keys(kForbidden)) {
      return false;
    }
    out.width = 1280u;
    out.height = 720u;
    out.fps = 30.0;
    out.pixel_format = pipeline::PixelFormat::kBGR8;
    out.buffer_pool_size = 16u;
    out.backoff = BackoffConfig{};

    if (cap.contains("camera_name")) {
      std::string cam_name;
      if (!get_non_empty_string(cap.at("camera_name"), field_path("camera_name").c_str(), cam_name,
                                err)) {
        return false;
      }
      out.camera_name = std::move(cam_name);
    }
    if (cap.contains("backoff_initial_ms")) {
      if (!get_u32_bounded(cap.at("backoff_initial_ms"), field_path("backoff_initial_ms").c_str(),
                           1, std::numeric_limits<std::uint32_t>::max(), out.backoff.initial_ms,
                           err)) {
        return false;
      }
    }
    if (cap.contains("backoff_max_ms")) {
      if (!get_u32_bounded(cap.at("backoff_max_ms"), field_path("backoff_max_ms").c_str(), 1,
                           std::numeric_limits<std::uint32_t>::max(), out.backoff.max_ms, err)) {
        return false;
      }
    }
    if (out.backoff.max_ms < out.backoff.initial_ms) {
      std::ostringstream oss;
      oss << field_path("backoff_max_ms") << " (" << out.backoff.max_ms << ") must be >= "
          << field_path("backoff_initial_ms") << " (" << out.backoff.initial_ms << ")";
      err = oss.str();
      return false;
    }
    if (cap.contains("backoff_multiplier")) {
      if (!get_double(cap.at("backoff_multiplier"), field_path("backoff_multiplier").c_str(),
                      out.backoff.multiplier, err)) {
        return false;
      }
      if (out.backoff.multiplier < 1.0) {
        err = field_path("backoff_multiplier") + " must be >= 1.0";
        return false;
      }
    }
  }

  if (cap.contains("width")) {
    if (!get_u32_bounded(cap.at("width"), field_path("width").c_str(), 1,
                         std::numeric_limits<std::uint32_t>::max(), out.width, err)) {
      return false;
    }
  }
  if (cap.contains("height")) {
    if (!get_u32_bounded(cap.at("height"), field_path("height").c_str(), 1,
                         std::numeric_limits<std::uint32_t>::max(), out.height, err)) {
      return false;
    }
  }
  if (cap.contains("fps")) {
    if (!get_double(cap.at("fps"), field_path("fps").c_str(), out.fps, err)) {
      return false;
    }
    if (out.fps <= 0.0) {
      err = field_path("fps") + " must be > 0";
      return false;
    }
  }
  if (cap.contains("pixel_format")) {
    std::string fmt_str;
    if (!get_non_empty_string(cap.at("pixel_format"), field_path("pixel_format").c_str(), fmt_str,
                              err)) {
      return false;
    }
    if (!parse_pixel_format(fmt_str, out.pixel_format)) {
      err = "Invalid " + field_path("pixel_format") + " '" + fmt_str +
            "' (expected RGB8, BGR8, NV12, YUV420, or Gray8)";
      return false;
    }
  }
  if (cap.contains("buffer_pool_size")) {
    if (!get_u32_bounded(cap.at("buffer_pool_size"), field_path("buffer_pool_size").c_str(), 2,
                         256, out.buffer_pool_size, err)) {
      return false;
    }
  }

  return true;
}

}  // namespace

ConfigLoadResult load_runtime_config_from_string(const std::string& json_text,
                                                 std::uint32_t q1_capacity) {
  if (q1_capacity == 0) {
    return fail("q1_capacity must be >= 1");
  }

  Json root;
  try {
    root = Json::parse(json_text);
  } catch (const Json::parse_error& e) {
    return fail(std::string("Malformed JSON config: ") + e.what());
  }

  if (!root.is_object()) {
    return fail("Runtime config root must be a JSON object");
  }

  static const std::set<std::string> kRootReq = {
      "contract_version", "backend", "thread_cpu_pinning",
      "thresholds",       "model_package_path", "logging", "rtsp",
  };
  static const std::set<std::string> kRootAllowed = {
      "contract_version", "capture", "camera", "backend", "thread_cpu_pinning",
      "thresholds", "ocr", "tracker", "model_package_path", "logging", "rtsp",
  };
  std::string err;
  if (!check_object_keys(root, "root", kRootReq, kRootAllowed, err)) {
    return fail(err);
  }

  const bool has_capture = root.contains("capture");
  const bool has_camera = root.contains("camera");
  if (!has_capture && !has_camera) {
    return fail("Missing required section 'capture' (or legacy 'camera')");
  }
  if (has_capture && has_camera) {
    return fail("Config must specify either 'capture' or legacy 'camera', not both");
  }

  RuntimeConfig cfg{};
  cfg.q1_capacity = q1_capacity;

  // 1. contract_version
  if (!get_non_empty_string(root.at("contract_version"), "contract_version", cfg.contract_version,
                            err)) {
    return fail(err);
  }
  std::uint32_t contract_major = 0;
  if (!parse_semver(cfg.contract_version, contract_major)) {
    return fail("contract_version '" + cfg.contract_version + "' is not a valid SemVer string");
  }
  if (contract_major != 0) {
    return fail("Unsupported contract_version major " + std::to_string(contract_major) +
                " (expected major 0 for contract 0.x.y)");
  }

  // 2. capture / legacy camera
  const char* cap_key = has_capture ? "capture" : "camera";
  if (!parse_capture_section(root.at(cap_key), cap_key, cfg.capture, err)) {
    return fail(err);
  }
  cfg.camera.source = cfg.capture.source;
  cfg.camera.width = cfg.capture.width;
  cfg.camera.height = cfg.capture.height;
  cfg.camera.fps = cfg.capture.fps;
  cfg.camera.pixel_format = cfg.capture.pixel_format;
  cfg.camera.buffer_pool_size = cfg.capture.buffer_pool_size;

  // 3. backend
  {
    const Json& be = root.at("backend");
    static const std::set<std::string> kBeReq = {"type", "precision"};
    static const std::set<std::string> kBeAllowed = {
        "type", "precision", "gpu_index", "device_id", "tensorrt_cache_dir",
    };
    if (!check_object_keys(be, "backend", kBeReq, kBeAllowed, err)) {
      return fail(err);
    }
    if (!get_non_empty_string(be.at("type"), "backend.type", cfg.backend.type, err)) {
      return fail(err);
    }
    if (cfg.backend.type != "onnxruntime" && cfg.backend.type != "tensorrt" &&
        cfg.backend.type != "fake") {
      return fail("Invalid backend.type '" + cfg.backend.type + "'");
    }
    if (cfg.backend.type == "tensorrt") {
#ifndef EDGEALPR_HAS_TENSORRT
      return fail("Unsupported backend.type 'tensorrt': TensorRT support was not compiled in "
                  "(rebuild with -DENABLE_TENSORRT=ON)");
#endif
    }
    std::string prec_str;
    if (!get_non_empty_string(be.at("precision"), "backend.precision", prec_str, err)) {
      return fail(err);
    }
    if (prec_str == "fp32") {
      cfg.backend.precision = inference::Precision::kFp32;
    } else if (prec_str == "fp16") {
      cfg.backend.precision = inference::Precision::kFp16;
    } else if (prec_str == "int8") {
      cfg.backend.precision = inference::Precision::kInt8;
    } else if (prec_str == "bf16" || prec_str == "fp8") {
      return fail("Unsupported backend.precision '" + prec_str +
                  "' (BF16 and FP8 are not offered on the target GPU)");
    } else {
      return fail("Invalid backend.precision '" + prec_str +
                  "' (expected fp32, fp16, or int8)");
    }

    if (cfg.backend.type == "tensorrt" &&
        cfg.backend.precision == inference::Precision::kInt8) {
      return fail("Unsupported backend.precision 'int8' for backend.type 'tensorrt' "
                  "(INT8 is out of scope; supported: fp32, fp16)");
    }
    if ((cfg.backend.type == "onnxruntime" || cfg.backend.type == "fake") &&
        cfg.backend.precision == inference::Precision::kFp16) {
      return fail("Unsupported backend.precision 'fp16' for backend.type '" + cfg.backend.type +
                  "' (expected fp32 or int8)");
    }

    cfg.backend.gpu_index = 0u;
    bool has_gpu_index = false;
    if (be.contains("gpu_index")) {
      std::uint32_t gpu_idx = 0;
      if (!get_u32_bounded(be.at("gpu_index"), "backend.gpu_index", 0,
                           std::numeric_limits<std::uint32_t>::max(), gpu_idx, err)) {
        return fail(err);
      }
      cfg.backend.gpu_index = gpu_idx;
      has_gpu_index = true;
    }
    if (be.contains("device_id")) {
      std::uint32_t dev = 0;
      if (!get_u32_bounded(be.at("device_id"), "backend.device_id", 0,
                           std::numeric_limits<std::uint32_t>::max(), dev, err)) {
        return fail(err);
      }
      cfg.backend.device_id = dev;
      if (has_gpu_index && dev != cfg.backend.gpu_index) {
        return fail("Conflicting backend.gpu_index and legacy backend.device_id");
      }
      if (!has_gpu_index) {
        cfg.backend.gpu_index = dev;
      }
    }
    if (be.contains("tensorrt_cache_dir")) {
      std::string dir;
      if (!get_non_empty_string(be.at("tensorrt_cache_dir"), "backend.tensorrt_cache_dir", dir,
                                err)) {
        return fail(err);
      }
      cfg.backend.tensorrt_cache_dir = std::move(dir);
    }
  }

  // 4. thread_cpu_pinning
  {
    const Json& pin = root.at("thread_cpu_pinning");
    if (!pin.is_object()) {
      return fail("thread_cpu_pinning must be a JSON object");
    }
    for (const auto& item : pin.items()) {
      std::uint32_t core = 0;
      const std::string path = "thread_cpu_pinning." + item.key();
      if (!get_u32_bounded(item.value(), path.c_str(), 0,
                           static_cast<std::uint32_t>(std::numeric_limits<int>::max()), core,
                           err)) {
        return fail(err);
      }
    }
    if (!pin.contains("capture")) {
      return fail("Missing required field 'thread_cpu_pinning.capture'");
    }
    if (!pin.contains("detector") && !pin.contains("inference")) {
      return fail("Missing required field 'thread_cpu_pinning.detector' (or 'inference')");
    }
    if (!pin.contains("logger")) {
      return fail("Missing required field 'thread_cpu_pinning.logger'");
    }
    cfg.thread_cpu_pinning.capture_core = pin.at("capture").get<int>();
    cfg.thread_cpu_pinning.inference_core =
        pin.contains("detector") ? pin.at("detector").get<int>() : pin.at("inference").get<int>();
    cfg.thread_cpu_pinning.output_core = pin.at("logger").get<int>();
    cfg.thread_cpu_pinning.log_writer_core =
        pin.contains("log_writer") ? pin.at("log_writer").get<int>()
                                   : cfg.thread_cpu_pinning.output_core;
  }

  // 5. thresholds
  {
    const Json& th = root.at("thresholds");
    static const std::set<std::string> kThReq = {
        "detector_conf", "detector_nms_iou", "ocr_conf",
    };
    static const std::set<std::string> kThAllowed = {
        "detector_conf", "detector_nms_iou", "ocr_conf", "min_confirm_frames",
    };
    if (!check_object_keys(th, "thresholds", kThReq, kThAllowed, err)) {
      return fail(err);
    }
    auto check_prob = [&](const char* key, double& target) -> bool {
      const std::string path = std::string("thresholds.") + key;
      if (!get_double(th.at(key), path.c_str(), target, err)) {
        return false;
      }
      if (target < 0.0 || target > 1.0) {
        err = path + " must be in [0.0, 1.0]";
        return false;
      }
      return true;
    };
    if (!check_prob("detector_conf", cfg.thresholds.detector_conf) ||
        !check_prob("detector_nms_iou", cfg.thresholds.detector_nms_iou) ||
        !check_prob("ocr_conf", cfg.thresholds.ocr_conf)) {
      return fail(err);
    }
    if (th.contains("min_confirm_frames")) {
      std::uint32_t mcf = 0;
      if (!get_u32_bounded(th.at("min_confirm_frames"), "thresholds.min_confirm_frames", 1,
                           std::numeric_limits<std::uint32_t>::max(), mcf, err)) {
        return fail(err);
      }
      cfg.thresholds.min_confirm_frames = mcf;
    }
  }

  // 5b. ocr (optional; defaults to gating="on", max_retries=3)
  if (root.contains("ocr")) {
    const Json& ocr = root.at("ocr");
    static const std::set<std::string> kOcrReq = {};
    static const std::set<std::string> kOcrAllowed = {"gating", "max_retries"};
    if (!check_object_keys(ocr, "ocr", kOcrReq, kOcrAllowed, err)) {
      return fail(err);
    }
    if (ocr.contains("gating")) {
      std::string gating_str;
      if (!get_non_empty_string(ocr.at("gating"), "ocr.gating", gating_str, err)) {
        return fail(err);
      }
      if (gating_str == "on") {
        cfg.ocr.gating_enabled = true;
      } else if (gating_str == "off") {
        cfg.ocr.gating_enabled = false;
      } else {
        return fail("Invalid ocr.gating '" + gating_str + "' (expected 'on' or 'off')");
      }
    }
    if (ocr.contains("max_retries")) {
      if (!get_u32_bounded(ocr.at("max_retries"), "ocr.max_retries", 0, 32,
                           cfg.ocr.max_retries, err)) {
        return fail(err);
      }
    }
  }

  // 5c. tracker (optional; defaults max_tracks=64, min_confirm_frames=thresholds|3, max_missed=15, iou=0.3)
  cfg.tracker.min_confirm_frames = cfg.thresholds.min_confirm_frames.value_or(3u);
  if (root.contains("tracker")) {
    const Json& tr = root.at("tracker");
    static const std::set<std::string> kTrReq = {};
    static const std::set<std::string> kTrAllowed = {
        "max_tracks", "min_confirm_frames", "max_missed_frames", "iou_threshold",
    };
    if (!check_object_keys(tr, "tracker", kTrReq, kTrAllowed, err)) {
      return fail(err);
    }
    if (tr.contains("max_tracks")) {
      if (!get_u32_bounded(tr.at("max_tracks"), "tracker.max_tracks", 1, 1024,
                           cfg.tracker.max_tracks, err)) {
        return fail(err);
      }
    }
    if (tr.contains("min_confirm_frames")) {
      if (!get_u32_bounded(tr.at("min_confirm_frames"), "tracker.min_confirm_frames", 1,
                           std::numeric_limits<std::uint32_t>::max(),
                           cfg.tracker.min_confirm_frames, err)) {
        return fail(err);
      }
    }
    if (tr.contains("max_missed_frames")) {
      if (!get_u32_bounded(tr.at("max_missed_frames"), "tracker.max_missed_frames", 1,
                           std::numeric_limits<std::uint32_t>::max(),
                           cfg.tracker.max_missed_frames, err)) {
        return fail(err);
      }
    }
    if (tr.contains("iou_threshold")) {
      if (!get_double(tr.at("iou_threshold"), "tracker.iou_threshold",
                      cfg.tracker.iou_threshold, err)) {
        return fail(err);
      }
      if (cfg.tracker.iou_threshold < 0.0 || cfg.tracker.iou_threshold > 1.0) {
        return fail("tracker.iou_threshold must be in [0.0, 1.0]");
      }
    }
  }

  // 6. model_package_path
  if (!get_non_empty_string(root.at("model_package_path"), "model_package_path",
                            cfg.model_package_path, err)) {
    return fail(err);
  }

  // Reject backend.tensorrt_cache_dir inside model_package_path (engine caches
  // must never live inside an immutable model package directory).
  if (cfg.backend.tensorrt_cache_dir.has_value()) {
    std::error_code ec;
    auto normalize_path = [&](const std::string& raw) {
      std::filesystem::path p(raw);
      std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
      if (ec) {
        abs_p = p;
      }
      std::filesystem::path canon = std::filesystem::weakly_canonical(abs_p, ec);
      if (ec) {
        canon = abs_p.lexically_normal();
      }
      std::string s = canon.string();
      while (s.size() > 1u && s.back() == '/') {
        s.pop_back();
      }
      return std::filesystem::path(s);
    };
    const std::filesystem::path pkg_norm = normalize_path(cfg.model_package_path);
    const std::filesystem::path cache_norm = normalize_path(*cfg.backend.tensorrt_cache_dir);
    auto pkg_it = pkg_norm.begin();
    auto cache_it = cache_norm.begin();
    bool inside = true;
    for (; pkg_it != pkg_norm.end(); ++pkg_it, ++cache_it) {
      if (cache_it == cache_norm.end() || *pkg_it != *cache_it) {
        inside = false;
        break;
      }
    }
    if (inside) {
      return fail("backend.tensorrt_cache_dir must not be inside model_package_path "
                  "(engine files must never be stored in a model package)");
    }
  }

  // 7. logging
  {
    const Json& log = root.at("logging");
    static const std::set<std::string> kLogKeys = {
        "path", "max_file_size_mb", "max_rotated_files", "queue_capacity",
    };
    if (!check_object_keys(log, "logging", kLogKeys, kLogKeys, err)) {
      return fail(err);
    }
    if (!get_non_empty_string(log.at("path"), "logging.path", cfg.logging.path, err)) {
      return fail(err);
    }
    if (!get_u32_bounded(log.at("max_file_size_mb"), "logging.max_file_size_mb", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.logging.max_file_size_mb,
                         err) ||
        !get_u32_bounded(log.at("max_rotated_files"), "logging.max_rotated_files", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.logging.max_rotated_files,
                         err) ||
        !get_u32_bounded(log.at("queue_capacity"), "logging.queue_capacity", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.logging.queue_capacity,
                         err)) {
      return fail(err);
    }
    cfg.q2_capacity = cfg.logging.queue_capacity;
  }

  // 8. rtsp
  {
    const Json& rtsp = root.at("rtsp");
    static const std::set<std::string> kRtspReq = {"enabled"};
    static const std::set<std::string> kRtspAllowed = {
        "enabled", "host", "port", "path", "width", "height", "fps", "bitrate_kbps",
    };
    if (!check_object_keys(rtsp, "rtsp", kRtspReq, kRtspAllowed, err)) {
      return fail(err);
    }
    if (!rtsp.at("enabled").is_boolean()) {
      return fail("rtsp.enabled must be a boolean");
    }
    cfg.rtsp.enabled = rtsp.at("enabled").get<bool>();
    if (rtsp.contains("host")) {
      std::string host;
      if (!get_non_empty_string(rtsp.at("host"), "rtsp.host", host, err)) {
        return fail(err);
      }
    }
    if (rtsp.contains("port")) {
      std::uint32_t port = 0;
      if (!get_u32_bounded(rtsp.at("port"), "rtsp.port", 1, 65535, port, err)) {
        return fail(err);
      }
    }
    if (rtsp.contains("path")) {
      std::string rtsp_path;
      if (!get_non_empty_string(rtsp.at("path"), "rtsp.path", rtsp_path, err)) {
        return fail(err);
      }
      if (rtsp_path[0] != '/') {
        return fail("rtsp.path must start with '/'");
      }
    }
    if (rtsp.contains("width")) {
      std::uint32_t width = 0;
      if (!get_u32_bounded(rtsp.at("width"), "rtsp.width", 1,
                           std::numeric_limits<std::uint32_t>::max(), width, err)) {
        return fail(err);
      }
    }
    if (rtsp.contains("height")) {
      std::uint32_t height = 0;
      if (!get_u32_bounded(rtsp.at("height"), "rtsp.height", 1,
                           std::numeric_limits<std::uint32_t>::max(), height, err)) {
        return fail(err);
      }
    }
    if (rtsp.contains("fps")) {
      double fps = 0.0;
      if (!get_double(rtsp.at("fps"), "rtsp.fps", fps, err)) {
        return fail(err);
      }
      if (fps < 15.0) {
        return fail("rtsp.fps must be >= 15");
      }
    }
    if (rtsp.contains("bitrate_kbps")) {
      std::uint32_t bitrate = 0;
      if (!get_u32_bounded(rtsp.at("bitrate_kbps"), "rtsp.bitrate_kbps", 100,
                           std::numeric_limits<std::uint32_t>::max(), bitrate, err)) {
        return fail(err);
      }
    }
    if (cfg.rtsp.enabled) {
      return fail("Unsupported rtsp.enabled=true (RTSP is out of scope for engine skeleton)");
    }
  }

  // 9. Derived pool sizing invariant
  const std::uint64_t min_pool =
      static_cast<std::uint64_t>(cfg.q1_capacity) + static_cast<std::uint64_t>(cfg.q2_capacity) + 3u;
  if (static_cast<std::uint64_t>(cfg.capture.buffer_pool_size) < min_pool) {
    std::ostringstream oss;
    oss << cap_key << ".buffer_pool_size (" << cfg.capture.buffer_pool_size
        << ") is undersized: must be >= q1_capacity (" << cfg.q1_capacity
        << ") + logging.queue_capacity (" << cfg.q2_capacity << ") + 3 = " << min_pool;
    return fail(oss.str());
  }

  return ConfigLoadResult{true, std::move(cfg), {}};
}

ConfigLoadResult load_runtime_config_from_file(const std::string& file_path,
                                               std::uint32_t q1_capacity) {
  if (file_path.empty()) {
    return fail("Config file path must be non-empty");
  }
  std::ifstream ifs(file_path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    return fail("Unable to open config file: " + file_path);
  }
  std::ostringstream buffer;
  buffer << ifs.rdbuf();
  if (ifs.bad()) {
    return fail("Failed reading config file: " + file_path);
  }
  return load_runtime_config_from_string(buffer.str(), q1_capacity);
}

core::PipelineOptions to_pipeline_options(const RuntimeConfig& config) {
  core::PipelineOptions opts{};
  opts.width = config.capture.width;
  opts.height = config.capture.height;
  opts.fps = config.capture.fps;
  opts.pixel_format = config.capture.pixel_format;
  opts.buffer_pool_size = config.capture.buffer_pool_size;
  opts.q1_capacity = config.q1_capacity;
  opts.q2_capacity = config.q2_capacity;
  opts.max_finalized_per_frame = std::max<std::size_t>(
      core::ResultPool::kDefaultMaxFinalizedPerFrame, config.tracker.max_tracks);
  opts.pin_threads = true;
  opts.capture_core = config.thread_cpu_pinning.capture_core;
  opts.inference_core = config.thread_cpu_pinning.inference_core;
  opts.output_core = config.thread_cpu_pinning.output_core;
  opts.log_writer_core = config.thread_cpu_pinning.log_writer_core;
  opts.backend_name = config.backend.type;

  constexpr std::string_view kFakePrefix = "fake://";
  opts.model_package_version = "0.1.0";
  if (config.model_package_path.size() > kFakePrefix.size() &&
      config.model_package_path.compare(0, kFakePrefix.size(), kFakePrefix) == 0) {
    const std::string_view suffix(
        config.model_package_path.data() + kFakePrefix.size(),
        config.model_package_path.size() - kFakePrefix.size());
    std::uint32_t major = 0;
    if (parse_semver(suffix, major)) {
      opts.model_package_version = std::string(suffix);
    }
  }
  return opts;
}

}  // namespace edgealpr::io
