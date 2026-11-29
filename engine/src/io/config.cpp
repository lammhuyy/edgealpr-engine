#include "edgealpr/io/config.hpp"

#include <cctype>
#include <cmath>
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

  static const std::set<std::string> kRootKeys = {
      "contract_version", "camera", "backend", "thread_cpu_pinning",
      "thresholds", "model_package_path", "logging", "rtsp",
  };
  std::string err;
  if (!check_object_keys(root, "root", kRootKeys, kRootKeys, err)) {
    return fail(err);
  }

  RuntimeConfig cfg{};
  cfg.q1_capacity = q1_capacity;

  // 1. contract_version
  if (!get_non_empty_string(root.at("contract_version"), "contract_version", cfg.contract_version, err)) {
    return fail(err);
  }
  std::uint32_t contract_major = 0;
  if (!parse_semver(cfg.contract_version, contract_major)) {
    return fail("contract_version '" + cfg.contract_version + "' is not a valid SemVer string");
  }
  if (contract_major != 0) {
    return fail("Unsupported contract_version major " + std::to_string(contract_major) +
                " (expected major 0 for contract 0.1.0)");
  }

  // 2. camera
  {
    const Json& cam = root.at("camera");
    static const std::set<std::string> kCamKeys = {
        "source", "width", "height", "fps", "pixel_format", "buffer_pool_size",
    };
    if (!check_object_keys(cam, "camera", kCamKeys, kCamKeys, err)) {
      return fail(err);
    }
    if (!get_non_empty_string(cam.at("source"), "camera.source", cfg.camera.source, err)) {
      return fail(err);
    }
    if (cfg.camera.source != "synthetic") {
      return fail("Unsupported camera.source '" + cfg.camera.source +
                  "' (skeleton only supports 'synthetic')");
    }
    if (!get_u32_bounded(cam.at("width"), "camera.width", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.camera.width, err) ||
        !get_u32_bounded(cam.at("height"), "camera.height", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.camera.height, err)) {
      return fail(err);
    }
    if (!get_double(cam.at("fps"), "camera.fps", cfg.camera.fps, err)) {
      return fail(err);
    }
    if (cfg.camera.fps <= 0.0) {
      return fail("camera.fps must be > 0");
    }
    std::string fmt_str;
    if (!get_non_empty_string(cam.at("pixel_format"), "camera.pixel_format", fmt_str, err)) {
      return fail(err);
    }
    if (!parse_pixel_format(fmt_str, cfg.camera.pixel_format)) {
      return fail("Invalid camera.pixel_format '" + fmt_str +
                  "' (expected RGB8, BGR8, NV12, YUV420, or Gray8)");
    }
    if (!get_u32_bounded(cam.at("buffer_pool_size"), "camera.buffer_pool_size", 2, 256,
                         cfg.camera.buffer_pool_size, err)) {
      return fail(err);
    }
  }

  // 3. backend
  {
    const Json& be = root.at("backend");
    static const std::set<std::string> kBeReq = {"type", "precision"};
    static const std::set<std::string> kBeAllowed = {
        "type", "precision", "device_id", "tensorrt_cache_dir",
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
    if (cfg.backend.type != "fake") {
      return fail("Unsupported backend.type '" + cfg.backend.type +
                  "' (skeleton only supports 'fake')");
    }
    std::string prec_str;
    if (!get_non_empty_string(be.at("precision"), "backend.precision", prec_str, err)) {
      return fail(err);
    }
    if (prec_str == "fp32") {
      cfg.backend.precision = inference::Precision::kFp32;
    } else if (prec_str == "int8") {
      cfg.backend.precision = inference::Precision::kInt8;
    } else {
      return fail("Invalid backend.precision '" + prec_str + "' (expected fp32 or int8)");
    }
    if (be.contains("device_id")) {
      std::uint32_t dev = 0;
      if (!get_u32_bounded(be.at("device_id"), "backend.device_id", 0,
                           std::numeric_limits<std::uint32_t>::max(), dev, err)) {
        return fail(err);
      }
      cfg.backend.device_id = dev;
    }
    if (be.contains("tensorrt_cache_dir")) {
      std::string dir;
      if (!get_non_empty_string(be.at("tensorrt_cache_dir"), "backend.tensorrt_cache_dir", dir, err)) {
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
                           static_cast<std::uint32_t>(std::numeric_limits<int>::max()), core, err)) {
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

  // 6. model_package_path
  if (!get_non_empty_string(root.at("model_package_path"), "model_package_path",
                            cfg.model_package_path, err)) {
    return fail(err);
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
                         std::numeric_limits<std::uint32_t>::max(), cfg.logging.max_file_size_mb, err) ||
        !get_u32_bounded(log.at("max_rotated_files"), "logging.max_rotated_files", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.logging.max_rotated_files, err) ||
        !get_u32_bounded(log.at("queue_capacity"), "logging.queue_capacity", 1,
                         std::numeric_limits<std::uint32_t>::max(), cfg.logging.queue_capacity, err)) {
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
  if (static_cast<std::uint64_t>(cfg.camera.buffer_pool_size) < min_pool) {
    std::ostringstream oss;
    oss << "camera.buffer_pool_size (" << cfg.camera.buffer_pool_size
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
  opts.width = config.camera.width;
  opts.height = config.camera.height;
  opts.fps = config.camera.fps;
  opts.pixel_format = config.camera.pixel_format;
  opts.buffer_pool_size = config.camera.buffer_pool_size;
  opts.q1_capacity = config.q1_capacity;
  opts.q2_capacity = config.q2_capacity;
  opts.pin_threads = true;
  opts.capture_core = config.thread_cpu_pinning.capture_core;
  opts.inference_core = config.thread_cpu_pinning.inference_core;
  opts.output_core = config.thread_cpu_pinning.output_core;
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
