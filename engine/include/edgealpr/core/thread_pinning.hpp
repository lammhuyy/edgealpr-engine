#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace edgealpr::core {

/// Distinct exception type for CPU affinity validation and pthread pinning failures
/// so the CLI can distinguish OS/pinning failures (exit 2) from schema errors (exit 1).
class PinningError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Returns all Linux CPU core IDs currently allowed for this process via sched_getaffinity.
[[nodiscard]] std::vector<int> get_allowed_cpu_cores();

/// Returns true iff `core_id` is in [0, CPU_SETSIZE) and allowed in the process affinity mask.
[[nodiscard]] bool is_cpu_core_allowed(int core_id, std::string* error_out = nullptr);

/// Pre-validates all three pipeline stage CPU core assignments before launching threads.
[[nodiscard]] bool validate_pipeline_cpu_cores(int capture_core,
                                               int inference_core,
                                               int output_core,
                                               std::string* error_out = nullptr);

/// Pre-validates all three pipeline stage CPU cores plus the T3 log-writer helper core.
[[nodiscard]] bool validate_pipeline_cpu_cores(int capture_core,
                                               int inference_core,
                                               int output_core,
                                               int log_writer_core,
                                               std::string* error_out = nullptr);

/// Pins the calling thread to `core_id` via pthread_setaffinity_np.
/// Returns 0 on success or a positive POSIX errno on failure.
int pin_current_thread_to_core(int core_id) noexcept;

/// Formats a human-readable diagnostic for a failed pin_current_thread_to_core call.
[[nodiscard]] std::string describe_pin_error(const char* role, int core_id, int err_code);

/// Queries the calling thread's active CPU affinity mask via pthread_getaffinity_np.
[[nodiscard]] std::vector<int> get_current_thread_affinity_cores();

}  // namespace edgealpr::core
