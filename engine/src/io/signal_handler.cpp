#include "edgealpr/io/signal_handler.hpp"

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <stdexcept>
#include <system_error>

namespace edgealpr::io {

namespace {

std::atomic<int> g_signal_pipe_write_fd{-1};
static_assert(std::atomic<int>::is_always_lock_free,
              "Signal pipe fd atomic must be lock-free for async-signal safety");

void sigint_handler(int /*signum*/) noexcept {
  const int fd = g_signal_pipe_write_fd.load(std::memory_order_relaxed);
  if (fd < 0) {
    return;
  }
  const char byte = 1;
  const ssize_t ignored = ::write(fd, &byte, 1);
  (void)ignored;
}

void drain_pipe(int read_fd) noexcept {
  std::array<char, 64> buf{};
  while (true) {
    const ssize_t n = ::read(read_fd, buf.data(), buf.size());
    if (n > 0) {
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    break;
  }
}

}  // namespace

SignalHandler::SignalHandler() {
  std::array<int, 2> fds{-1, -1};
  if (::pipe2(fds.data(), O_NONBLOCK | O_CLOEXEC) != 0) {
    throw std::runtime_error("pipe2 failed: " + std::system_category().message(errno));
  }
  read_fd_ = fds[0];
  write_fd_ = fds[1];

  int expected = -1;
  if (!g_signal_pipe_write_fd.compare_exchange_strong(
          expected, write_fd_, std::memory_order_acq_rel)) {
    ::close(read_fd_);
    ::close(write_fd_);
    read_fd_ = -1;
    write_fd_ = -1;
    throw std::logic_error("Only one active SignalHandler instance is permitted");
  }

  struct sigaction sa{};
  sa.sa_handler = &sigint_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if (::sigaction(SIGINT, &sa, &prev_action_) != 0) {
    g_signal_pipe_write_fd.store(-1, std::memory_order_release);
    ::close(read_fd_);
    ::close(write_fd_);
    read_fd_ = -1;
    write_fd_ = -1;
    throw std::runtime_error("sigaction(SIGINT) failed: " + std::system_category().message(errno));
  }
  installed_ = true;

  struct sigaction pipe_sa{};
  pipe_sa.sa_handler = SIG_IGN;  // NOLINT(performance-no-int-to-ptr)
  sigemptyset(&pipe_sa.sa_mask);
  pipe_sa.sa_flags = 0;
  if (::sigaction(SIGPIPE, &pipe_sa, &prev_sigpipe_action_) != 0) {
    ::sigaction(SIGINT, &prev_action_, nullptr);
    g_signal_pipe_write_fd.store(-1, std::memory_order_release);
    ::close(read_fd_);
    ::close(write_fd_);
    read_fd_ = -1;
    write_fd_ = -1;
    installed_ = false;
    throw std::runtime_error("sigaction(SIGPIPE) failed: " +
                             std::system_category().message(errno));
  }
  sigpipe_installed_ = true;
}

SignalHandler::~SignalHandler() {
  if (sigpipe_installed_) {
    ::sigaction(SIGPIPE, &prev_sigpipe_action_, nullptr);
    sigpipe_installed_ = false;
  }
  if (installed_) {
    ::sigaction(SIGINT, &prev_action_, nullptr);
    g_signal_pipe_write_fd.store(-1, std::memory_order_release);
    installed_ = false;
  }
  if (read_fd_ >= 0) {
    ::close(read_fd_);
    read_fd_ = -1;
  }
  if (write_fd_ >= 0) {
    ::close(write_fd_);
    write_fd_ = -1;
  }
}

SignalWaitResult SignalHandler::wait_for_sigint(
    std::chrono::milliseconds timeout) const noexcept {
  if (read_fd_ < 0) {
    return SignalWaitResult::kError;
  }

  const bool infinite = timeout.count() < 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;

  while (true) {
    int poll_timeout_ms = -1;
    if (!infinite) {
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
          deadline - std::chrono::steady_clock::now());
      if (remaining.count() <= 0) {
        poll_timeout_ms = 0;
      } else {
        poll_timeout_ms = static_cast<int>(remaining.count());
      }
    }

    struct pollfd pfd{};
    pfd.fd = read_fd_;
    pfd.events = POLLIN;
    pfd.revents = 0;

    const int rc = ::poll(&pfd, 1, poll_timeout_ms);
    if (rc > 0) {
      if ((pfd.revents & POLLIN) != 0) {
        drain_pipe(read_fd_);
        return SignalWaitResult::kSignaled;
      }
      return SignalWaitResult::kError;
    }
    if (rc == 0) {
      return SignalWaitResult::kTimeout;
    }
    if (errno == EINTR) {
      continue;
    }
    return SignalWaitResult::kError;
  }
}

bool SignalHandler::was_signaled() const noexcept {
  return wait_for_sigint(std::chrono::milliseconds(0)) == SignalWaitResult::kSignaled;
}

void SignalHandler::notify_wakeup() const noexcept {
  if (write_fd_ < 0) {
    return;
  }
  const char byte = 1;
  const ssize_t ignored = ::write(write_fd_, &byte, 1);
  (void)ignored;
}

}  // namespace edgealpr::io
