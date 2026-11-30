#include "edgealpr/core/process_memory.hpp"

#include <unistd.h>

#include <fstream>

namespace edgealpr::core {

std::uint64_t read_process_rss_bytes() noexcept {
  try {
    std::ifstream ifs("/proc/self/statm");
    if (!ifs.is_open()) {
      return 0u;
    }
    std::uint64_t total_pages = 0;
    std::uint64_t resident_pages = 0;
    if (!(ifs >> total_pages >> resident_pages)) {
      return 0u;
    }
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
      return 0u;
    }
    return resident_pages * static_cast<std::uint64_t>(page_size);
  } catch (...) {
    return 0u;
  }
}

}  // namespace edgealpr::core
