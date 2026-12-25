#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace dlshogi_mcts {

constexpr int kVirtualLoss = 1;

template <typename T>
inline void AtomicFetchAdd(std::atomic<T>* obj, T arg) {
  obj->fetch_add(arg, std::memory_order_acq_rel);
}

class Timer {
 public:
  using Clock = std::chrono::steady_clock;

  Timer() { Restart(); }
  void Restart() { Restart(Clock::now()); }
  void Restart(Clock::time_point start) {
    start_ns_.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            start.time_since_epoch())
            .count(),
        std::memory_order_release);
  }
  int ElapsedMs() const {
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            Clock::now().time_since_epoch())
                            .count();
    const int64_t diff_ns = now_ns - start_ns_.load(std::memory_order_acquire);
    return diff_ns > 0 ? static_cast<int>(diff_ns / 1000000) : 0;
  }
  Clock::time_point start() const {
    return Clock::time_point(
        std::chrono::nanoseconds(start_ns_.load(std::memory_order_acquire)));
  }

 private:
  std::atomic<int64_t> start_ns_{0};
};

}  // namespace dlshogi_mcts
