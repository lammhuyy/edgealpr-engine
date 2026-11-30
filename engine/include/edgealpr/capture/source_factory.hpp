#pragma once

#include <memory>
#include <string>

#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/config.hpp"

namespace edgealpr::capture {

struct SourceCreateResult {
  bool ok = false;
  std::unique_ptr<core::IFrameSource> source{};
  std::string error{};
};

/// Instantiates the configured IFrameSource (synthetic, file, or retrying camera).
[[nodiscard]] SourceCreateResult create_frame_source(const io::RuntimeConfig& config);

}  // namespace edgealpr::capture
