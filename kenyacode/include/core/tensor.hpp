#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kenyacode {

class Tensor {
 public:
  Tensor() = default;
  Tensor(uint32_t rows, uint32_t cols, float init_val = 0.0f);

  void resize(uint32_t rows, uint32_t cols, float init_val = 0.0f);
  void zero();
  void fill(float val);

  uint32_t rows() const { return rows_; }
  uint32_t cols() const { return cols_; }
  size_t size() const { return data_.size(); }
  bool empty() const { return data_.empty(); }

  float* data() { return data_.data(); }
  const float* data() const { return data_.data(); }

  float* row_ptr(uint32_t r) { return data_.data() + static_cast<size_t>(r) * cols_; }
  const float* row_ptr(uint32_t r) const { return data_.data() + static_cast<size_t>(r) * cols_; }

  float& operator[](size_t idx) { return data_[idx]; }
  const float& operator[](size_t idx) const { return data_[idx]; }

  float& at(uint32_t r, uint32_t c) { return data_[static_cast<size_t>(r) * cols_ + c]; }
  const float& at(uint32_t r, uint32_t c) const { return data_[static_cast<size_t>(r) * cols_ + c]; }

  std::vector<float>& raw() { return data_; }
  const std::vector<float>& raw() const { return data_; }

 private:
  uint32_t rows_ = 0;
  uint32_t cols_ = 0;
  std::vector<float> data_;
};

}  // namespace kenyacode
