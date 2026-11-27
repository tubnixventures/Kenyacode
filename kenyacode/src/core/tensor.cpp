#include "core/tensor.hpp"

#include <algorithm>

namespace kenyacode {

Tensor::Tensor(uint32_t rows, uint32_t cols, float init_val) {
  resize(rows, cols, init_val);
}

void Tensor::resize(uint32_t rows, uint32_t cols, float init_val) {
  rows_ = rows;
  cols_ = cols;
  data_.assign(static_cast<size_t>(rows) * cols, init_val);
}

void Tensor::zero() {
  std::fill(data_.begin(), data_.end(), 0.0f);
}

void Tensor::fill(float val) {
  std::fill(data_.begin(), data_.end(), val);
}

}  // namespace kenyacode
