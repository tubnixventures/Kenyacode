#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace kenyacode {

class ThreadPool {
 public:
  explicit ThreadPool(uint32_t num_threads);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  uint32_t num_threads() const { return num_threads_; }

  // Parallelizes [0, count) across workers + calling thread when count >= min_grain.
  void parallel_for(uint32_t count, uint32_t min_grain,
                    const std::function<void(uint32_t begin, uint32_t end)>& fn);

 private:
  void worker_loop(uint32_t worker_idx);

  uint32_t num_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  bool stop_ = false;

  uint64_t job_generation_ = 0;
  uint32_t active_workers_ = 0;
  uint32_t current_count_ = 0;
  uint32_t current_chunks_ = 0;
  const std::function<void(uint32_t, uint32_t)>* current_fn_ = nullptr;
};

}  // namespace kenyacode
