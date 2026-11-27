#pragma once

#include "core/thread_pool.hpp"

#include <cstdint>

namespace kenyacode {

bool cpu_supports_sse41();
bool cpu_supports_avx2_fma();

// Scalar reference operations
float dot_scalar(const float* a, const float* b, uint32_t n);
void axpy_scalar(float alpha, const float* x, float* y, uint32_t n);
void matvec_add_scalar(const float* W, const float* x, const float* bias, float* y,
                       uint32_t rows, uint32_t cols);
void matvec_accum_scalar(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols);
void matvec_t_accum_scalar(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols);
void outer_accum_scalar(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols);

// Optional SSE4.1 operations
float dot_sse41(const float* a, const float* b, uint32_t n);
void axpy_sse41(float alpha, const float* x, float* y, uint32_t n);
void matvec_add_sse41(const float* W, const float* x, const float* bias, float* y,
                      uint32_t rows, uint32_t cols);
void matvec_accum_sse41(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols);
void matvec_t_accum_sse41(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols);
void outer_accum_sse41(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols);

// Optional AVX2+FMA operations (runtime-dispatched)
float dot_avx2(const float* a, const float* b, uint32_t n);
void matvec_add_avx2(const float* W, const float* x, const float* bias, float* y, uint32_t rows,
                     uint32_t cols);
void matvec_accum_avx2(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols);
void matvec_add_int8_avx2(const int8_t* Wq, const float* scales, const float* x, const float* bias,
                          float* y, uint32_t rows, uint32_t cols);
void matvec_accum_int8_avx2(const int8_t* Wq, const float* scales, const float* x, float* y,
                            uint32_t rows, uint32_t cols);
void sigmoid_vec_avx2(float* x, uint32_t n);
void tanh_vec_avx2(float* x, uint32_t n);

// Int8 row-wise quantized inference operations
void matvec_add_int8_scalar(const int8_t* Wq, const float* scales, const float* x,
                            const float* bias, float* y, uint32_t rows, uint32_t cols);
void matvec_accum_int8_scalar(const int8_t* Wq, const float* scales, const float* x, float* y,
                              uint32_t rows, uint32_t cols);
void matvec_add_int8_sse41(const int8_t* Wq, const float* scales, const float* x,
                           const float* bias, float* y, uint32_t rows, uint32_t cols);
void matvec_accum_int8_sse41(const int8_t* Wq, const float* scales, const float* x, float* y,
                             uint32_t rows, uint32_t cols);

// Unified dispatch (optional AVX2+FMA / SSE4.1 + optional ThreadPool for large matrices)
float dot(const float* a, const float* b, uint32_t n, bool use_sse41);
void axpy(float alpha, const float* x, float* y, uint32_t n, bool use_sse41);
void matvec_add(const float* W, const float* x, const float* bias, float* y,
                uint32_t rows, uint32_t cols, bool use_sse41, ThreadPool* pool = nullptr);
void matvec_accum(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols,
                  bool use_sse41, ThreadPool* pool = nullptr);
void matvec_t_accum(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols,
                    bool use_sse41, ThreadPool* pool = nullptr);
void outer_accum(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols,
                 bool use_sse41, ThreadPool* pool = nullptr);

void matvec_add_int8(const int8_t* Wq, const float* scales, const float* x, const float* bias,
                     float* y, uint32_t rows, uint32_t cols, bool use_sse41,
                     ThreadPool* pool = nullptr);
void matvec_accum_int8(const int8_t* Wq, const float* scales, const float* x, float* y,
                       uint32_t rows, uint32_t cols, bool use_sse41, ThreadPool* pool = nullptr);

// Nonlinearities & numerically stable softmax
float sigmoid_f(float x);
void sigmoid_vec_sse41(float* x, uint32_t n);
void tanh_vec_sse41(float* x, uint32_t n);
void sigmoid_vec(float* x, uint32_t n, bool use_sse41);
void tanh_vec(float* x, uint32_t n, bool use_sse41);
void softmax_stable(const float* logits, float* probs, uint32_t n);
void log_softmax_stable(const float* logits, float* log_probs, uint32_t n);
float log_sum_exp(const float* logits, uint32_t n);

}  // namespace kenyacode
