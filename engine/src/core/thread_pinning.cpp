#include "edgealpr/core/thread_pinning.hpp"

#include <pthread.h>
#include <sched.h>

#include <cerrno>
#include <sstream>
#include <system_error>

namespace edgealpr::core {

std::vector<int> get_allowed_cpu_cores() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (::sched_getaffinity(0, sizeof(cpu_set_t), &set) != 0) {
    return {};
  }

  std::vector<int> cores;
  for (int core = 0; core < CPU_SETSIZE; ++core) {
    if (CPU_ISSET(core, &set)) {
      cores.push_back(core);
    }
  }
  return cores;
}

bool is_cpu_core_allowed(int core_id, std::string* error_out) {
  if (core_id < 0 || core_id >= CPU_SETSIZE) {
    if (error_out != nullptr) {
      std::ostringstream oss;
      oss << "CPU core ID " << core_id << " is out of valid range [0, " << (CPU_SETSIZE - 1)
          << ']';
      *error_out = oss.str();
    }
    return false;
  }

  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (::sched_getaffinity(0, sizeof(cpu_set_t), &allowed) != 0) {
    if (error_out != nullptr) {
      std::ostringstream oss;
      oss << "sched_getaffinity failed: " << std::system_category().message(errno);
      *error_out = oss.str();
    }
    return false;
  }

  if (!CPU_ISSET(core_id, &allowed)) {
    if (error_out != nullptr) {
      std::ostringstream oss;
      oss << "CPU core ID " << core_id
          << " is not present or not permitted in process CPU affinity mask (allowed:";
      for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &allowed)) {
          oss << ' ' << c;
        }
      }
      oss << ')';
      *error_out = oss.str();
    }
    return false;
  }

  return true;
}

bool validate_pipeline_cpu_cores(int capture_core,
                                 int inference_core,
                                 int output_core,
                                 std::string* error_out) {
  std::string detail;
  if (!is_cpu_core_allowed(capture_core, &detail)) {
    if (error_out != nullptr) {
      *error_out = std::string("Invalid capture CPU core: ") + detail;
    }
    return false;
  }
  if (!is_cpu_core_allowed(inference_core, &detail)) {
    if (error_out != nullptr) {
      *error_out = std::string("Invalid detector/inference CPU core: ") + detail;
    }
    return false;
  }
  if (!is_cpu_core_allowed(output_core, &detail)) {
    if (error_out != nullptr) {
      *error_out = std::string("Invalid logger/output CPU core: ") + detail;
    }
    return false;
  }
  return true;
}

bool validate_pipeline_cpu_cores(int capture_core,
                                 int inference_core,
                                 int output_core,
                                 int log_writer_core,
                                 std::string* error_out) {
  if (!validate_pipeline_cpu_cores(capture_core, inference_core, output_core, error_out)) {
    return false;
  }
  std::string detail;
  if (!is_cpu_core_allowed(log_writer_core, &detail)) {
    if (error_out != nullptr) {
      *error_out = std::string("Invalid log_writer CPU core: ") + detail;
    }
    return false;
  }
  return true;
}

int pin_current_thread_to_core(int core_id) noexcept {
  if (core_id < 0 || core_id >= CPU_SETSIZE) {
    return EINVAL;
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core_id, &set);
  return ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set);
}

std::string describe_pin_error(const char* role, int core_id, int err_code) {
  std::ostringstream oss;
  oss << "Failed to pin " << (role != nullptr ? role : "worker") << " thread to CPU core "
      << core_id << ": " << std::system_category().message(err_code);
  return oss.str();
}

std::vector<int> get_current_thread_affinity_cores() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (::pthread_getaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set) != 0) {
    return {};
  }

  std::vector<int> cores;
  for (int core = 0; core < CPU_SETSIZE; ++core) {
    if (CPU_ISSET(core, &set)) {
      cores.push_back(core);
    }
  }
  return cores;
}

}  // namespace edgealpr::core
