#include <cstddef>
#include <vector>

template <typename T>
class RingBuffer {
 public:
  explicit RingBuffer(size_t capacity) : buf_(capacity), cap_(capacity) {}

  bool push(const T& item) {
    if (count_ == cap_) return false;
    buf_[tail_] = item;
    tail_ = (tail_ + 1) % cap_;
    ++count_;
    return true;
  }

  bool pop(T& out) {
    if (count_ == 0) return false;
    out = buf_[head_];
    head_ = (head_ + 1) % cap_;
    --count_;
    return true;
  }

  size_t size() const { return count_; }
  bool empty() const { return count_ == 0; }

 private:
  std::vector<T> buf_;
  size_t cap_ = 0;
  size_t head_ = 0;
  size_t tail_ = 0;
  size_t count_ = 0;
};
