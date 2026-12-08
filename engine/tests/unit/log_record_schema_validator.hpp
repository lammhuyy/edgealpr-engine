#pragma once

#include <regex.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace edgealpr::testing {

/// Test-only Draft 2020-12 subset validator loaded dynamically from
/// ../contracts/external-outputs/log_record.schema.json.
class LogRecordSchemaValidator {
 public:
  static std::filesystem::path default_schema_path(const std::string& engine_source_dir) {
    return std::filesystem::path(engine_source_dir).parent_path() /
           "contracts/external-outputs/log_record.schema.json";
  }

  static LogRecordSchemaValidator load_from_file(const std::filesystem::path& schema_path) {
    std::ifstream ifs(schema_path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
      throw std::runtime_error("Failed to open log record schema: " + schema_path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
      throw std::runtime_error("Failed to read log record schema: " + schema_path.string());
    }
    nlohmann::json parsed = nlohmann::json::parse(oss.str());
    if (!parsed.is_object()) {
      throw std::runtime_error("Log record schema root must be a JSON object");
    }
    return LogRecordSchemaValidator(std::move(parsed));
  }

  bool validate_line(const std::string& json_line, std::string* error_out = nullptr) const {
    nlohmann::json doc;
    try {
      doc = nlohmann::json::parse(json_line);
    } catch (const nlohmann::json::parse_error& e) {
      if (error_out != nullptr) {
        *error_out = std::string("Malformed JSON line: ") + e.what();
      }
      return false;
    }
    return validate_json(doc, error_out);
  }

  bool validate_json(const nlohmann::json& doc, std::string* error_out = nullptr) const {
    return validate_node(doc, schema_, "$", error_out);
  }

 private:
  explicit LogRecordSchemaValidator(nlohmann::json schema) : schema_(std::move(schema)) {}

  static std::size_t utf8_codepoint_length(const std::string& s) noexcept {
    std::size_t count = 0;
    for (const unsigned char c : s) {
      if ((c & 0xC0u) != 0x80u) {
        ++count;
      }
    }
    return count;
  }

  static std::string to_posix_ere(const std::string& js_pattern) {
    std::string out;
    out.reserve(js_pattern.size() * 2u);
    for (std::size_t i = 0u; i < js_pattern.size(); ++i) {
      if (js_pattern[i] == '\\' && i + 1u < js_pattern.size() && js_pattern[i + 1u] == 'd') {
        out += "[0-9]";
        ++i;
      } else if (js_pattern[i] == '(' && i + 2u < js_pattern.size() &&
                 js_pattern[i + 1u] == '?' && js_pattern[i + 2u] == ':') {
        out.push_back('(');
        i += 2u;
      } else {
        out.push_back(js_pattern[i]);
      }
    }
    return out;
  }

  static bool matches_pattern(const std::string& value, const std::string& js_pattern) {
    const std::string ere = to_posix_ere(js_pattern);
    regex_t re{};
    if (::regcomp(&re, ere.c_str(), REG_EXTENDED | REG_NOSUB) != 0) {
      return false;
    }
    const int rc = ::regexec(&re, value.c_str(), 0, nullptr, 0);
    ::regfree(&re);
    return rc == 0;
  }

  static bool set_err(std::string* error_out, const std::string& msg) {
    if (error_out != nullptr) {
      *error_out = msg;
    }
    return false;
  }

  static bool validate_node(const nlohmann::json& val,
                            const nlohmann::json& subschema,
                            const std::string& path,
                            std::string* error_out) {
    if (subschema.contains("type")) {
      const std::string expected_type = subschema.at("type").get<std::string>();
      if (expected_type == "object") {
        if (!val.is_object()) {
          return set_err(error_out, path + " must be an object");
        }
      } else if (expected_type == "string") {
        if (!val.is_string()) {
          return set_err(error_out, path + " must be a string");
        }
      } else if (expected_type == "integer") {
        if (val.is_boolean() || !(val.is_number_integer() || val.is_number_unsigned())) {
          return set_err(error_out, path + " must be an integer");
        }
      } else if (expected_type == "number") {
        if (val.is_boolean() || !val.is_number()) {
          return set_err(error_out, path + " must be a number");
        }
        const double d = val.get<double>();
        if (!std::isfinite(d)) {
          return set_err(error_out, path + " must be a finite number");
        }
      } else {
        return set_err(error_out, path + " has unsupported schema type '" + expected_type + "'");
      }
    }

    if (subschema.contains("enum")) {
      bool matched = false;
      for (const auto& candidate : subschema.at("enum")) {
        if (val == candidate) {
          matched = true;
          break;
        }
      }
      if (!matched) {
        return set_err(error_out, path + " is not in allowed enum values");
      }
    }

    if (val.is_string()) {
      const std::string s = val.get<std::string>();
      const std::size_t cp_len = utf8_codepoint_length(s);
      if (subschema.contains("minLength")) {
        const auto min_len = subschema.at("minLength").get<std::size_t>();
        if (cp_len < min_len) {
          return set_err(error_out, path + " length < minLength");
        }
      }
      if (subschema.contains("maxLength")) {
        const auto max_len = subschema.at("maxLength").get<std::size_t>();
        if (cp_len > max_len) {
          return set_err(error_out, path + " length > maxLength");
        }
      }
      if (subschema.contains("pattern")) {
        const std::string pat = subschema.at("pattern").get<std::string>();
        if (!matches_pattern(s, pat)) {
          return set_err(error_out, path + " '" + s + "' does not match pattern '" + pat + "'");
        }
      }
    }

    if (!val.is_boolean() && val.is_number()) {
      const double d = val.get<double>();
      if (subschema.contains("minimum")) {
        const double min_v = subschema.at("minimum").get<double>();
        if (d < min_v) {
          return set_err(error_out, path + " < minimum");
        }
      }
      if (subschema.contains("maximum")) {
        const double max_v = subschema.at("maximum").get<double>();
        if (d > max_v) {
          return set_err(error_out, path + " > maximum");
        }
      }
    }

    if (val.is_object()) {
      if (subschema.contains("required")) {
        for (const auto& req : subschema.at("required")) {
          const std::string key = req.get<std::string>();
          if (!val.contains(key)) {
            return set_err(error_out, path + " missing required property '" + key + "'");
          }
        }
      }
      const bool forbid_additional = subschema.contains("additionalProperties") &&
                                     subschema.at("additionalProperties").is_boolean() &&
                                     !subschema.at("additionalProperties").get<bool>();
      const auto* props = subschema.contains("properties") && subschema.at("properties").is_object()
                              ? &subschema.at("properties")
                              : nullptr;
      for (const auto& item : val.items()) {
        if (props != nullptr && props->contains(item.key())) {
          if (!validate_node(item.value(),
                             props->at(item.key()),
                             path + "." + item.key(),
                             error_out)) {
            return false;
          }
        } else if (forbid_additional) {
          return set_err(error_out, path + " contains disallowed additional property '" + item.key() + "'");
        }
      }
    }

    return true;
  }

  nlohmann::json schema_{};
};

}  // namespace edgealpr::testing
