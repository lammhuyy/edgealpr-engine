#pragma once

#include <cstdint>

namespace edgealpr::core {

/// Reads current resident set size (RSS) in bytes from Linux /proc/self/statm.
/// Returns 0 if unavailable or unreadable.
[[nodiscard]] std::uint64_t read_process_rss_bytes() noexcept;

}  // namespace edgealpr::core
