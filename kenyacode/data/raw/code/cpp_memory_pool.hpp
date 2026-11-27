#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kenyacode_patterns {

// Fixed-capacity arena buffer to avoid heap fragmentation on hot CPU paths.
class ScratchArena {
 public:
  explicit ScratchArena(size_t capacity_bytes) : buffer_(capacity_bytes, 0) {}

  void reset() { offset_ = 0; }

  uint8_t* allocate(size_t bytes, size_t alignment = 16) {
    const size_t mask = alignment - 1;
    const size_t aligned = (offset_ + mask) & ~mask;
    if (aligned + bytes > buffer_.size()) {
      return nullptr;
    }
    offset_ = aligned + bytes;
    return buffer_.data() + aligned;
  }

  size_t bytes_used() const { return offset_; }
  size_t capacity() const { return buffer_.size(); }

 private:
  std::vector<uint8_t> buffer_;
  size_t offset_ = 0;
};

}  // namespace kenyacode_patterns
