#pragma once

#include <csignal>
#include <chrono>
#include <cstdint>

namespace edgealpr::io {

enum class SignalWaitResult : std::uint8_t {
  kSignaled = 0,
  kTimeout,
  kError,
};

/// Async-signal-safe RAII SIGINT handler backed by a non-blocking self-pipe and poll().
/// Only one SignalHandler instance may be active at a time.
class SignalHandler {
 public:
  SignalHandler();
  ~SignalHandler();

  SignalHandler(const SignalHandler&) = delete;
  SignalHandler& operator=(const SignalHandler&) = delete;
  SignalHandler(SignalHandler&&) = delete;
  SignalHandler& operator=(SignalHandler&&) = delete;

  /// Blocks until SIGINT is received or `timeout` elapses (negative timeout waits indefinitely).
  [[nodiscard]] SignalWaitResult wait_for_sigint(
      std::chrono::milliseconds timeout = std::chrono::milliseconds(-1)) const noexcept;

  /// Returns true if SIGINT has already arrived without blocking.
  [[nodiscard]] bool was_signaled() const noexcept;

  /// Wakes a blocked wait_for_sigint() caller via the self-pipe (e.g. on file EOS).
  void notify_wakeup() const noexcept;

 private:
  int read_fd_ = -1;
  int write_fd_ = -1;
  bool installed_ = false;
  struct sigaction prev_action_{};
  bool sigpipe_installed_ = false;
  struct sigaction prev_sigpipe_action_{};
};

}  // namespace edgealpr::io
