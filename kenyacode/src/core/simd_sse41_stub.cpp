#include "core/math_ops.hpp"

namespace kenyacode {

float dot_sse41(const float* a, const float* b, uint32_t n) { return dot_scalar(a, b, n); }
void axpy_sse41(float alpha, const float* x, float* y, uint32_t n) { axpy_scalar(alpha, x, y, n); }
void matvec_add_sse41(const float* W, const float* x, const float* bias, float* y,
                      uint32_t rows, uint32_t cols) {
  matvec_add_scalar(W, x, bias, y, rows, cols);
}
void matvec_accum_sse41(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
  matvec_accum_scalar(W, x, y, rows, cols);
}
void matvec_t_accum_sse41(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols) {
  matvec_t_accum_scalar(W, dy, dx, rows, cols);
}
void outer_accum_sse41(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols) {
  outer_accum_scalar(dy, x, dW, rows, cols);
}

}  // namespace kenyacode
