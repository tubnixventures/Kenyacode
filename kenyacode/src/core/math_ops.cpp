#include "core/math_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <vector>

namespace kenyacode {

bool cpu_supports_sse41() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(KENYACODE_HAS_SSE41_UNIT) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported = (__builtin_cpu_supports("sse4.1") != 0);
  return supported;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool cpu_supports_avx2_fma() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(KENYACODE_HAS_AVX2_UNIT) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported =
      (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
  return supported;
#else
  return false;
#endif
#else
  return false;
#endif
}

float dot_scalar(const float* a, const float* b, uint32_t n) {
  float sum = 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

void axpy_scalar(float alpha, const float* x, float* y, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

void matvec_add_scalar(const float* W, const float* x, const float* bias, float* y,
                       uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* row = W + static_cast<size_t>(r) * cols;
    float sum = bias ? bias[r] : 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      sum += row[c] * x[c];
    }
    y[r] = sum;
  }
}

void matvec_accum_scalar(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* row = W + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      sum += row[c] * x[c];
    }
    y[r] += sum;
  }
}

void matvec_t_accum_scalar(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float dy_r = dy[r];
    if (dy_r == 0.0f) continue;
    const float* row = W + static_cast<size_t>(r) * cols;
    for (uint32_t c = 0; c < cols; ++c) {
      dx[c] += row[c] * dy_r;
    }
  }
}

void outer_accum_scalar(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float dy_r = dy[r];
    if (dy_r == 0.0f) continue;
    float* drow = dW + static_cast<size_t>(r) * cols;
    for (uint32_t c = 0; c < cols; ++c) {
      drow[c] += dy_r * x[c];
    }
  }
}

void matvec_add_int8_scalar(const int8_t* Wq, const float* scales, const float* x,
                            const float* bias, float* y, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    const int8_t* row = Wq + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      sum += static_cast<float>(row[c]) * x[c];
    }
    y[r] = (bias ? bias[r] : 0.0f) + scales[r] * sum;
  }
}

void matvec_accum_int8_scalar(const int8_t* Wq, const float* scales, const float* x, float* y,
                              uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    const int8_t* row = Wq + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      sum += static_cast<float>(row[c]) * x[c];
    }
    y[r] += scales[r] * sum;
  }
}

float dot(const float* a, const float* b, uint32_t n, bool use_sse41) {
  if (use_sse41) {
    if (cpu_supports_avx2_fma()) return dot_avx2(a, b, n);
    if (cpu_supports_sse41()) return dot_sse41(a, b, n);
  }
  return dot_scalar(a, b, n);
}

void axpy(float alpha, const float* x, float* y, uint32_t n, bool use_sse41) {
  if (use_sse41 && cpu_supports_sse41()) {
    axpy_sse41(alpha, x, y, n);
  } else {
    axpy_scalar(alpha, x, y, n);
  }
}

void matvec_add(const float* W, const float* x, const float* bias, float* y,
                uint32_t rows, uint32_t cols, bool use_sse41, ThreadPool* pool) {
  const bool avx2 = use_sse41 && cpu_supports_avx2_fma();
  const bool simd = !avx2 && use_sse41 && cpu_supports_sse41();
  if (pool && pool->num_threads() > 1 && rows >= 512) {
    pool->parallel_for(rows, 256, [&](uint32_t begin, uint32_t end) {
      const float* w_ptr = W + static_cast<size_t>(begin) * cols;
      const float* b_ptr = bias ? (bias + begin) : nullptr;
      float* y_ptr = y + begin;
      if (avx2) {
        matvec_add_avx2(w_ptr, x, b_ptr, y_ptr, end - begin, cols);
      } else if (simd) {
        matvec_add_sse41(w_ptr, x, b_ptr, y_ptr, end - begin, cols);
      } else {
        matvec_add_scalar(w_ptr, x, b_ptr, y_ptr, end - begin, cols);
      }
    });
    return;
  }
  if (avx2) {
    matvec_add_avx2(W, x, bias, y, rows, cols);
  } else if (simd) {
    matvec_add_sse41(W, x, bias, y, rows, cols);
  } else {
    matvec_add_scalar(W, x, bias, y, rows, cols);
  }
}

void matvec_accum(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols,
                  bool use_sse41, ThreadPool* pool) {
  const bool avx2 = use_sse41 && cpu_supports_avx2_fma();
  const bool simd = !avx2 && use_sse41 && cpu_supports_sse41();
  if (pool && pool->num_threads() > 1 && rows >= 512) {
    pool->parallel_for(rows, 256, [&](uint32_t begin, uint32_t end) {
      const float* w_ptr = W + static_cast<size_t>(begin) * cols;
      float* y_ptr = y + begin;
      if (avx2) {
        matvec_accum_avx2(w_ptr, x, y_ptr, end - begin, cols);
      } else if (simd) {
        matvec_accum_sse41(w_ptr, x, y_ptr, end - begin, cols);
      } else {
        matvec_accum_scalar(w_ptr, x, y_ptr, end - begin, cols);
      }
    });
    return;
  }
  if (avx2) {
    matvec_accum_avx2(W, x, y, rows, cols);
  } else if (simd) {
    matvec_accum_sse41(W, x, y, rows, cols);
  } else {
    matvec_accum_scalar(W, x, y, rows, cols);
  }
}

void matvec_t_accum(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols,
                    bool use_sse41, ThreadPool* pool) {
  const bool simd = use_sse41 && cpu_supports_sse41();
  if (pool && pool->num_threads() > 1 && rows >= 512 && cols <= 1024) {
    std::mutex dx_mtx;
    pool->parallel_for(rows, 512, [&](uint32_t begin, uint32_t end) {
      std::vector<float> local_dx(cols, 0.0f);
      const float* w_ptr = W + static_cast<size_t>(begin) * cols;
      const float* dy_ptr = dy + begin;
      if (simd) {
        matvec_t_accum_sse41(w_ptr, dy_ptr, local_dx.data(), end - begin, cols);
      } else {
        matvec_t_accum_scalar(w_ptr, dy_ptr, local_dx.data(), end - begin, cols);
      }
      std::lock_guard<std::mutex> lock(dx_mtx);
      for (uint32_t c = 0; c < cols; ++c) dx[c] += local_dx[c];
    });
    return;
  }
  if (simd) {
    matvec_t_accum_sse41(W, dy, dx, rows, cols);
  } else {
    matvec_t_accum_scalar(W, dy, dx, rows, cols);
  }
}

void outer_accum(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols,
                 bool use_sse41, ThreadPool* pool) {
  const bool simd = use_sse41 && cpu_supports_sse41();
  if (pool && pool->num_threads() > 1 && rows >= 512) {
    pool->parallel_for(rows, 256, [&](uint32_t begin, uint32_t end) {
      float* dw_ptr = dW + static_cast<size_t>(begin) * cols;
      const float* dy_ptr = dy + begin;
      if (simd) {
        outer_accum_sse41(dy_ptr, x, dw_ptr, end - begin, cols);
      } else {
        outer_accum_scalar(dy_ptr, x, dw_ptr, end - begin, cols);
      }
    });
    return;
  }
  if (simd) {
    outer_accum_sse41(dy, x, dW, rows, cols);
  } else {
    outer_accum_scalar(dy, x, dW, rows, cols);
  }
}

void matvec_add_int8(const int8_t* Wq, const float* scales, const float* x, const float* bias,
                     float* y, uint32_t rows, uint32_t cols, bool use_sse41, ThreadPool* pool) {
  const bool avx2 = use_sse41 && cpu_supports_avx2_fma();
  const bool simd = !avx2 && use_sse41 && cpu_supports_sse41();
  if (pool && pool->num_threads() > 1 && rows >= 512) {
    pool->parallel_for(rows, 256, [&](uint32_t begin, uint32_t end) {
      const int8_t* w_ptr = Wq + static_cast<size_t>(begin) * cols;
      const float* s_ptr = scales + begin;
      const float* b_ptr = bias ? (bias + begin) : nullptr;
      float* y_ptr = y + begin;
      if (avx2) {
        matvec_add_int8_avx2(w_ptr, s_ptr, x, b_ptr, y_ptr, end - begin, cols);
      } else if (simd) {
        matvec_add_int8_sse41(w_ptr, s_ptr, x, b_ptr, y_ptr, end - begin, cols);
      } else {
        matvec_add_int8_scalar(w_ptr, s_ptr, x, b_ptr, y_ptr, end - begin, cols);
      }
    });
    return;
  }
  if (avx2) {
    matvec_add_int8_avx2(Wq, scales, x, bias, y, rows, cols);
  } else if (simd) {
    matvec_add_int8_sse41(Wq, scales, x, bias, y, rows, cols);
  } else {
    matvec_add_int8_scalar(Wq, scales, x, bias, y, rows, cols);
  }
}

void matvec_accum_int8(const int8_t* Wq, const float* scales, const float* x, float* y,
                       uint32_t rows, uint32_t cols, bool use_sse41, ThreadPool* pool) {
  const bool avx2 = use_sse41 && cpu_supports_avx2_fma();
  const bool simd = !avx2 && use_sse41 && cpu_supports_sse41();
  if (pool && pool->num_threads() > 1 && rows >= 512) {
    pool->parallel_for(rows, 256, [&](uint32_t begin, uint32_t end) {
      const int8_t* w_ptr = Wq + static_cast<size_t>(begin) * cols;
      const float* s_ptr = scales + begin;
      float* y_ptr = y + begin;
      if (avx2) {
        matvec_accum_int8_avx2(w_ptr, s_ptr, x, y_ptr, end - begin, cols);
      } else if (simd) {
        matvec_accum_int8_sse41(w_ptr, s_ptr, x, y_ptr, end - begin, cols);
      } else {
        matvec_accum_int8_scalar(w_ptr, s_ptr, x, y_ptr, end - begin, cols);
      }
    });
    return;
  }
  if (avx2) {
    matvec_accum_int8_avx2(Wq, scales, x, y, rows, cols);
  } else if (simd) {
    matvec_accum_int8_sse41(Wq, scales, x, y, rows, cols);
  } else {
    matvec_accum_int8_scalar(Wq, scales, x, y, rows, cols);
  }
}

float sigmoid_f(float x) {
  if (x >= 0.0f) {
    float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  float z = std::exp(x);
  return z / (1.0f + z);
}

void sigmoid_vec(float* x, uint32_t n, bool use_sse41) {
  if (use_sse41) {
    if (cpu_supports_avx2_fma()) {
      sigmoid_vec_avx2(x, n);
      return;
    }
    if (cpu_supports_sse41()) {
      sigmoid_vec_sse41(x, n);
      return;
    }
  }
  for (uint32_t i = 0; i < n; ++i) {
    x[i] = sigmoid_f(x[i]);
  }
}

void tanh_vec(float* x, uint32_t n, bool use_sse41) {
  if (use_sse41) {
    if (cpu_supports_avx2_fma()) {
      tanh_vec_avx2(x, n);
      return;
    }
    if (cpu_supports_sse41()) {
      tanh_vec_sse41(x, n);
      return;
    }
  }
  for (uint32_t i = 0; i < n; ++i) {
    x[i] = std::tanh(x[i]);
  }
}

void softmax_stable(const float* logits, float* probs, uint32_t n) {
  if (n == 0) return;
  float max_val = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0; i < n; ++i) {
    if (logits[i] > max_val) max_val = logits[i];
  }
  double sum = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    float e = std::exp(logits[i] - max_val);
    probs[i] = e;
    sum += static_cast<double>(e);
  }
  const float inv_sum = static_cast<float>(1.0 / std::max(sum, 1e-30));
  for (uint32_t i = 0; i < n; ++i) {
    probs[i] *= inv_sum;
  }
}

void log_softmax_stable(const float* logits, float* log_probs, uint32_t n) {
  if (n == 0) return;
  const float log_z = log_sum_exp(logits, n);
  for (uint32_t i = 0; i < n; ++i) {
    log_probs[i] = logits[i] - log_z;
  }
}

float log_sum_exp(const float* logits, uint32_t n) {
  if (n == 0) return 0.0f;
  float max_val = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0; i < n; ++i) {
    if (logits[i] > max_val) max_val = logits[i];
  }
  double sum = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    sum += static_cast<double>(std::exp(logits[i] - max_val));
  }
  return max_val + static_cast<float>(std::log(std::max(sum, 1e-30)));
}

}  // namespace kenyacode
