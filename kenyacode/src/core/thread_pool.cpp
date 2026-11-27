#include "core/thread_pool.hpp"

#include <algorithm>

namespace kenyacode {

ThreadPool::ThreadPool(uint32_t num_threads)
    : num_threads_(std::max<uint32_t>(1, num_threads)) {
  if (num_threads_ > 1) {
    workers_.reserve(num_threads_ - 1);
    for (uint32_t i = 0; i < num_threads_ - 1; ++i) {
      workers_.emplace_back(&ThreadPool::worker_loop, this, i);
    }
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    ++job_generation_;
  }
  cv_start_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
}

void ThreadPool::worker_loop(uint32_t worker_idx) {
  uint64_t local_gen = 0;
  while (true) {
    uint32_t count = 0;
    uint32_t chunks = 1;
    const std::function<void(uint32_t, uint32_t)>* fn = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_start_.wait(lock, [&] { return stop_ || job_generation_ != local_gen; });
      if (stop_) return;
      local_gen = job_generation_;
      count = current_count_;
      chunks = current_chunks_;
      fn = current_fn_;
    }

    const uint32_t chunk_idx = worker_idx + 1;
    if (chunk_idx < chunks && fn != nullptr) {
      const uint32_t begin = (static_cast<uint64_t>(count) * chunk_idx) / chunks;
      const uint32_t end = (static_cast<uint64_t>(count) * (chunk_idx + 1)) / chunks;
      if (begin < end) {
        (*fn)(begin, end);
      }
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (--active_workers_ == 0) {
        cv_done_.notify_one();
      }
    }
  }
}

void ThreadPool::parallel_for(uint32_t count, uint32_t min_grain,
                              const std::function<void(uint32_t begin, uint32_t end)>& fn) {
  if (count == 0) return;
  if (num_threads_ <= 1 || count < min_grain) {
    fn(0, count);
    return;
  }

  const uint32_t chunks = std::min(num_threads_, (count + min_grain - 1) / min_grain);
  if (chunks <= 1) {
    fn(0, count);
    return;
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    current_count_ = count;
    current_chunks_ = chunks;
    current_fn_ = &fn;
    active_workers_ = num_threads_ - 1;
    ++job_generation_;
  }
  cv_start_.notify_all();

  // Calling thread executes chunk 0
  const uint32_t begin0 = 0;
  const uint32_t end0 = count / chunks;
  if (begin0 < end0) {
    fn(begin0, end0);
  }

  {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [&] { return active_workers_ == 0; });
    current_fn_ = nullptr;
  }
}

}  // namespace kenyacode
