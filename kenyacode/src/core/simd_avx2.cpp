#include "core/math_ops.hpp"

#include <cmath>
#include <immintrin.h>

namespace kenyacode {

namespace {
inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
  sum = _mm_add_ps(sum, shuf);
  shuf = _mm_movehl_ps(shuf, sum);
  sum = _mm_add_ss(sum, shuf);
  return _mm_cvtss_f32(sum);
}

inline __m256 fast_exp256_ps(__m256 x) {
  const __m256 v_min = _mm256_set1_ps(-87.0f);
  const __m256 v_max = _mm256_set1_ps(88.0f);
  x = _mm256_min_ps(_mm256_max_ps(x, v_min), v_max);

  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.42860676533018704e-6f);

  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
  r = _mm256_fnmadd_ps(fx, ln2_lo, r);

  __m256 p = _mm256_set1_ps(0.00833333377f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666679f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166666672f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

  __m256i ik = _mm256_cvtps_epi32(fx);
  ik = _mm256_add_epi32(ik, _mm256_set1_epi32(127));
  ik = _mm256_slli_epi32(ik, 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(ik));
}

inline __m256 cvt_i8x8_to_ps(const int8_t* ptr) {
  __m128i bytes8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
  __m256i i32 = _mm256_cvtepi8_epi32(bytes8);
  return _mm256_cvtepi32_ps(i32);
}
}  // namespace

float dot_avx2(const float* a, const float* b, uint32_t n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  uint32_t i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  float sum = hsum256_ps(acc0);
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

void matvec_add_avx2(const float* W, const float* x, const float* bias, float* y, uint32_t rows,
                     uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float* r0 = W + static_cast<size_t>(r) * cols;
    const float* r1 = r0 + cols;
    const float* r2 = r1 + cols;
    const float* r3 = r2 + cols;

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m256 vx0 = _mm256_loadu_ps(x + c);
      __m256 vx1 = _mm256_loadu_ps(x + c + 8);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c), vx0, a0);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 8), vx1, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c), vx0, a1);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 8), vx1, a1);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c), vx0, a2);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 8), vx1, a2);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c), vx0, a3);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c + 8), vx1, a3);
    }
    for (; c + 8 <= cols; c += 8) {
      __m256 vx = _mm256_loadu_ps(x + c);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c), vx, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c), vx, a1);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c), vx, a2);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c), vx, a3);
    }
    float s0 = (bias ? bias[r] : 0.0f) + hsum256_ps(a0);
    float s1 = (bias ? bias[r + 1] : 0.0f) + hsum256_ps(a1);
    float s2 = (bias ? bias[r + 2] : 0.0f) + hsum256_ps(a2);
    float s3 = (bias ? bias[r + 3] : 0.0f) + hsum256_ps(a3);
    for (; c < cols; ++c) {
      const float xc = x[c];
      s0 += r0[c] * xc;
      s1 += r1[c] * xc;
      s2 += r2[c] * xc;
      s3 += r3[c] * xc;
    }
    y[r] = s0;
    y[r + 1] = s1;
    y[r + 2] = s2;
    y[r + 3] = s3;
  }

  for (; r < rows; ++r) {
    const float* row = W + static_cast<size_t>(r) * cols;
    __m256 acc = _mm256_setzero_ps();
    uint32_t c = 0;
    for (; c + 8 <= cols; c += 8) {
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), acc);
    }
    float sum = (bias ? bias[r] : 0.0f) + hsum256_ps(acc);
    for (; c < cols; ++c) {
      sum += row[c] * x[c];
    }
    y[r] = sum;
  }
}

void matvec_accum_avx2(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float* r0 = W + static_cast<size_t>(r) * cols;
    const float* r1 = r0 + cols;
    const float* r2 = r1 + cols;
    const float* r3 = r2 + cols;

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m256 vx0 = _mm256_loadu_ps(x + c);
      __m256 vx1 = _mm256_loadu_ps(x + c + 8);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c), vx0, a0);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 8), vx1, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c), vx0, a1);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 8), vx1, a1);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c), vx0, a2);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 8), vx1, a2);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c), vx0, a3);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c + 8), vx1, a3);
    }
    for (; c + 8 <= cols; c += 8) {
      __m256 vx = _mm256_loadu_ps(x + c);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c), vx, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c), vx, a1);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c), vx, a2);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c), vx, a3);
    }
    float s0 = hsum256_ps(a0);
    float s1 = hsum256_ps(a1);
    float s2 = hsum256_ps(a2);
    float s3 = hsum256_ps(a3);
    for (; c < cols; ++c) {
      const float xc = x[c];
      s0 += r0[c] * xc;
      s1 += r1[c] * xc;
      s2 += r2[c] * xc;
      s3 += r3[c] * xc;
    }
    y[r] += s0;
    y[r + 1] += s1;
    y[r + 2] += s2;
    y[r + 3] += s3;
  }

  for (; r < rows; ++r) {
    const float* row = W + static_cast<size_t>(r) * cols;
    __m256 acc = _mm256_setzero_ps();
    uint32_t c = 0;
    for (; c + 8 <= cols; c += 8) {
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), acc);
    }
    float sum = hsum256_ps(acc);
    for (; c < cols; ++c) {
      sum += row[c] * x[c];
    }
    y[r] += sum;
  }
}

void matvec_add_int8_avx2(const int8_t* Wq, const float* scales, const float* x, const float* bias,
                          float* y, uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const int8_t* r0 = Wq + static_cast<size_t>(r) * cols;
    const int8_t* r1 = r0 + cols;
    const int8_t* r2 = r1 + cols;
    const int8_t* r3 = r2 + cols;

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m256 vx0 = _mm256_loadu_ps(x + c);
      __m256 vx1 = _mm256_loadu_ps(x + c + 8);

      a0 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r0 + c), vx0, a0);
      a0 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r0 + c + 8), vx1, a0);

      a1 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r1 + c), vx0, a1);
      a1 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r1 + c + 8), vx1, a1);

      a2 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r2 + c), vx0, a2);
      a2 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r2 + c + 8), vx1, a2);

      a3 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r3 + c), vx0, a3);
      a3 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r3 + c + 8), vx1, a3);
    }
    for (; c + 8 <= cols; c += 8) {
      __m256 vx = _mm256_loadu_ps(x + c);
      a0 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r0 + c), vx, a0);
      a1 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r1 + c), vx, a1);
      a2 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r2 + c), vx, a2);
      a3 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r3 + c), vx, a3);
    }

    float s0 = hsum256_ps(a0);
    float s1 = hsum256_ps(a1);
    float s2 = hsum256_ps(a2);
    float s3 = hsum256_ps(a3);
    for (; c < cols; ++c) {
      const float xc = x[c];
      s0 += static_cast<float>(r0[c]) * xc;
      s1 += static_cast<float>(r1[c]) * xc;
      s2 += static_cast<float>(r2[c]) * xc;
      s3 += static_cast<float>(r3[c]) * xc;
    }
    y[r] = (bias ? bias[r] : 0.0f) + scales[r] * s0;
    y[r + 1] = (bias ? bias[r + 1] : 0.0f) + scales[r + 1] * s1;
    y[r + 2] = (bias ? bias[r + 2] : 0.0f) + scales[r + 2] * s2;
    y[r + 3] = (bias ? bias[r + 3] : 0.0f) + scales[r + 3] * s3;
  }

  for (; r < rows; ++r) {
    const int8_t* row = Wq + static_cast<size_t>(r) * cols;
    __m256 acc = _mm256_setzero_ps();
    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      acc = _mm256_fmadd_ps(cvt_i8x8_to_ps(row + c), _mm256_loadu_ps(x + c), acc);
      acc = _mm256_fmadd_ps(cvt_i8x8_to_ps(row + c + 8), _mm256_loadu_ps(x + c + 8), acc);
    }
    for (; c + 8 <= cols; c += 8) {
      acc = _mm256_fmadd_ps(cvt_i8x8_to_ps(row + c), _mm256_loadu_ps(x + c), acc);
    }
    float sum = hsum256_ps(acc);
    for (; c < cols; ++c) {
      sum += static_cast<float>(row[c]) * x[c];
    }
    y[r] = (bias ? bias[r] : 0.0f) + scales[r] * sum;
  }
}

void matvec_accum_int8_avx2(const int8_t* Wq, const float* scales, const float* x, float* y,
                            uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const int8_t* r0 = Wq + static_cast<size_t>(r) * cols;
    const int8_t* r1 = r0 + cols;
    const int8_t* r2 = r1 + cols;
    const int8_t* r3 = r2 + cols;

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m256 vx0 = _mm256_loadu_ps(x + c);
      __m256 vx1 = _mm256_loadu_ps(x + c + 8);

      a0 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r0 + c), vx0, a0);
      a0 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r0 + c + 8), vx1, a0);

      a1 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r1 + c), vx0, a1);
      a1 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r1 + c + 8), vx1, a1);

      a2 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r2 + c), vx0, a2);
      a2 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r2 + c + 8), vx1, a2);

      a3 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r3 + c), vx0, a3);
      a3 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r3 + c + 8), vx1, a3);
    }
    for (; c + 8 <= cols; c += 8) {
      __m256 vx = _mm256_loadu_ps(x + c);
      a0 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r0 + c), vx, a0);
      a1 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r1 + c), vx, a1);
      a2 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r2 + c), vx, a2);
      a3 = _mm256_fmadd_ps(cvt_i8x8_to_ps(r3 + c), vx, a3);
    }

    float s0 = hsum256_ps(a0);
    float s1 = hsum256_ps(a1);
    float s2 = hsum256_ps(a2);
    float s3 = hsum256_ps(a3);
    for (; c < cols; ++c) {
      const float xc = x[c];
      s0 += static_cast<float>(r0[c]) * xc;
      s1 += static_cast<float>(r1[c]) * xc;
      s2 += static_cast<float>(r2[c]) * xc;
      s3 += static_cast<float>(r3[c]) * xc;
    }
    y[r] += scales[r] * s0;
    y[r + 1] += scales[r + 1] * s1;
    y[r + 2] += scales[r + 2] * s2;
    y[r + 3] += scales[r + 3] * s3;
  }

  for (; r < rows; ++r) {
    const int8_t* row = Wq + static_cast<size_t>(r) * cols;
    __m256 acc = _mm256_setzero_ps();
    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      acc = _mm256_fmadd_ps(cvt_i8x8_to_ps(row + c), _mm256_loadu_ps(x + c), acc);
      acc = _mm256_fmadd_ps(cvt_i8x8_to_ps(row + c + 8), _mm256_loadu_ps(x + c + 8), acc);
    }
    for (; c + 8 <= cols; c += 8) {
      acc = _mm256_fmadd_ps(cvt_i8x8_to_ps(row + c), _mm256_loadu_ps(x + c), acc);
    }
    float sum = hsum256_ps(acc);
    for (; c < cols; ++c) {
      sum += static_cast<float>(row[c]) * x[c];
    }
    y[r] += scales[r] * sum;
  }
}

void sigmoid_vec_avx2(float* x, uint32_t n) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 v_lo = _mm256_set1_ps(-40.0f);
  const __m256 v_hi = _mm256_set1_ps(40.0f);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 vx = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(x + i), v_lo), v_hi);
    __m256 ex = fast_exp256_ps(_mm256_sub_ps(zero, vx));
    _mm256_storeu_ps(x + i, _mm256_div_ps(one, _mm256_add_ps(one, ex)));
  }
  for (; i < n; ++i) {
    x[i] = sigmoid_f(x[i]);
  }
}

void tanh_vec_avx2(float* x, uint32_t n) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 v_lo = _mm256_set1_ps(-20.0f);
  const __m256 v_hi = _mm256_set1_ps(20.0f);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 vx = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(x + i), v_lo), v_hi);
    __m256 e2x = fast_exp256_ps(_mm256_mul_ps(two, vx));
    _mm256_storeu_ps(x + i, _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(one, e2x))));
  }
  for (; i < n; ++i) {
    x[i] = std::tanh(x[i]);
  }
}

}  // namespace kenyacode
