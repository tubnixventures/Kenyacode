#include "core/math_ops.hpp"

#include <cmath>
#include <smmintrin.h>  // SSE4.1 (includes SSE/SSE2/SSE3/SSSE3)

namespace kenyacode {

namespace {
inline float hsum_ps(__m128 v) {
  __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
  __m128 sums = _mm_add_ps(v, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

inline __m128 fast_exp_ps(__m128 x) {
  const __m128 v_min = _mm_set1_ps(-87.0f);
  const __m128 v_max = _mm_set1_ps(88.0f);
  x = _mm_min_ps(_mm_max_ps(x, v_min), v_max);

  const __m128 log2e = _mm_set1_ps(1.44269504088896341f);
  const __m128 ln2_hi = _mm_set1_ps(0.693145751953125f);
  const __m128 ln2_lo = _mm_set1_ps(1.42860676533018704e-6f);

  __m128 fx = _mm_round_ps(_mm_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m128 r = _mm_sub_ps(x, _mm_mul_ps(fx, ln2_hi));
  r = _mm_sub_ps(r, _mm_mul_ps(fx, ln2_lo));

  __m128 p = _mm_set1_ps(0.00833333377f);
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(0.0416666679f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(0.166666672f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(0.5f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0f));

  __m128i ik = _mm_cvtps_epi32(fx);
  ik = _mm_add_epi32(ik, _mm_set1_epi32(127));
  ik = _mm_slli_epi32(ik, 23);
  return _mm_mul_ps(p, _mm_castsi128_ps(ik));
}
}  // namespace

float dot_sse41(const float* a, const float* b, uint32_t n) {
  __m128 acc0 = _mm_setzero_ps();
  __m128 acc1 = _mm_setzero_ps();
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
  }
  __m128 acc = _mm_add_ps(acc0, acc1);
  for (; i + 4 <= n; i += 4) {
    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  }
  float sum = hsum_ps(acc);
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

void axpy_sse41(float alpha, const float* x, float* y, uint32_t n) {
  __m128 va = _mm_set1_ps(alpha);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m128 vx0 = _mm_loadu_ps(x + i);
    __m128 vy0 = _mm_loadu_ps(y + i);
    __m128 vx1 = _mm_loadu_ps(x + i + 4);
    __m128 vy1 = _mm_loadu_ps(y + i + 4);
    _mm_storeu_ps(y + i, _mm_add_ps(vy0, _mm_mul_ps(va, vx0)));
    _mm_storeu_ps(y + i + 4, _mm_add_ps(vy1, _mm_mul_ps(va, vx1)));
  }
  for (; i + 4 <= n; i += 4) {
    __m128 vx = _mm_loadu_ps(x + i);
    __m128 vy = _mm_loadu_ps(y + i);
    _mm_storeu_ps(y + i, _mm_add_ps(vy, _mm_mul_ps(va, vx)));
  }
  for (; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

void matvec_add_sse41(const float* W, const float* x, const float* bias, float* y,
                      uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float* r0 = W + static_cast<size_t>(r) * cols;
    const float* r1 = r0 + cols;
    const float* r2 = r1 + cols;
    const float* r3 = r2 + cols;

    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();

    uint32_t c = 0;
    for (; c + 8 <= cols; c += 8) {
      __m128 vx0 = _mm_loadu_ps(x + c);
      __m128 vx1 = _mm_loadu_ps(x + c + 4);
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0 + c), vx0));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0 + c + 4), vx1));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1 + c), vx0));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1 + c + 4), vx1));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2 + c), vx0));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2 + c + 4), vx1));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3 + c), vx0));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3 + c + 4), vx1));
    }
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0 + c), vx));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1 + c), vx));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2 + c), vx));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3 + c), vx));
    }
    float s0 = (bias ? bias[r] : 0.0f) + hsum_ps(a0);
    float s1 = (bias ? bias[r + 1] : 0.0f) + hsum_ps(a1);
    float s2 = (bias ? bias[r + 2] : 0.0f) + hsum_ps(a2);
    float s3 = (bias ? bias[r + 3] : 0.0f) + hsum_ps(a3);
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
    __m128 acc = _mm_setzero_ps();
    uint32_t c = 0;
    for (; c + 4 <= cols; c += 4) {
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row + c), _mm_loadu_ps(x + c)));
    }
    float sum = (bias ? bias[r] : 0.0f) + hsum_ps(acc);
    for (; c < cols; ++c) {
      sum += row[c] * x[c];
    }
    y[r] = sum;
  }
}

void matvec_accum_sse41(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float* r0 = W + static_cast<size_t>(r) * cols;
    const float* r1 = r0 + cols;
    const float* r2 = r1 + cols;
    const float* r3 = r2 + cols;

    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();

    uint32_t c = 0;
    for (; c + 8 <= cols; c += 8) {
      __m128 vx0 = _mm_loadu_ps(x + c);
      __m128 vx1 = _mm_loadu_ps(x + c + 4);
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0 + c), vx0));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0 + c + 4), vx1));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1 + c), vx0));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1 + c + 4), vx1));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2 + c), vx0));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2 + c + 4), vx1));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3 + c), vx0));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3 + c + 4), vx1));
    }
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0 + c), vx));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1 + c), vx));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2 + c), vx));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3 + c), vx));
    }
    float s0 = hsum_ps(a0);
    float s1 = hsum_ps(a1);
    float s2 = hsum_ps(a2);
    float s3 = hsum_ps(a3);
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
    __m128 acc = _mm_setzero_ps();
    uint32_t c = 0;
    for (; c + 4 <= cols; c += 4) {
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row + c), _mm_loadu_ps(x + c)));
    }
    float sum = hsum_ps(acc);
    for (; c < cols; ++c) {
      sum += row[c] * x[c];
    }
    y[r] += sum;
  }
}

void matvec_t_accum_sse41(const float* W, const float* dy, float* dx, uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float d0 = dy[r];
    const float d1 = dy[r + 1];
    const float d2 = dy[r + 2];
    const float d3 = dy[r + 3];
    if (d0 == 0.0f && d1 == 0.0f && d2 == 0.0f && d3 == 0.0f) continue;

    const float* r0 = W + static_cast<size_t>(r) * cols;
    const float* r1 = r0 + cols;
    const float* r2 = r1 + cols;
    const float* r3 = r2 + cols;

    __m128 v0 = _mm_set1_ps(d0);
    __m128 v1 = _mm_set1_ps(d1);
    __m128 v2 = _mm_set1_ps(d2);
    __m128 v3 = _mm_set1_ps(d3);

    uint32_t c = 0;
    for (; c + 4 <= cols; c += 4) {
      __m128 acc = _mm_loadu_ps(dx + c);
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r0 + c), v0));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + c), v1));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + c), v2));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r3 + c), v3));
      _mm_storeu_ps(dx + c, acc);
    }
    for (; c < cols; ++c) {
      dx[c] += r0[c] * d0 + r1[c] * d1 + r2[c] * d2 + r3[c] * d3;
    }
  }

  for (; r < rows; ++r) {
    const float dy_r = dy[r];
    if (dy_r == 0.0f) continue;
    const float* row = W + static_cast<size_t>(r) * cols;
    __m128 vdy = _mm_set1_ps(dy_r);
    uint32_t c = 0;
    for (; c + 4 <= cols; c += 4) {
      __m128 vw = _mm_loadu_ps(row + c);
      __m128 vdx = _mm_loadu_ps(dx + c);
      _mm_storeu_ps(dx + c, _mm_add_ps(vdx, _mm_mul_ps(vw, vdy)));
    }
    for (; c < cols; ++c) {
      dx[c] += row[c] * dy_r;
    }
  }
}

void outer_accum_sse41(const float* dy, const float* x, float* dW, uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float d0 = dy[r];
    const float d1 = dy[r + 1];
    const float d2 = dy[r + 2];
    const float d3 = dy[r + 3];
    if (d0 == 0.0f && d1 == 0.0f && d2 == 0.0f && d3 == 0.0f) continue;

    float* dr0 = dW + static_cast<size_t>(r) * cols;
    float* dr1 = dr0 + cols;
    float* dr2 = dr1 + cols;
    float* dr3 = dr2 + cols;

    __m128 v0 = _mm_set1_ps(d0);
    __m128 v1 = _mm_set1_ps(d1);
    __m128 v2 = _mm_set1_ps(d2);
    __m128 v3 = _mm_set1_ps(d3);

    uint32_t c = 0;
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      _mm_storeu_ps(dr0 + c, _mm_add_ps(_mm_loadu_ps(dr0 + c), _mm_mul_ps(v0, vx)));
      _mm_storeu_ps(dr1 + c, _mm_add_ps(_mm_loadu_ps(dr1 + c), _mm_mul_ps(v1, vx)));
      _mm_storeu_ps(dr2 + c, _mm_add_ps(_mm_loadu_ps(dr2 + c), _mm_mul_ps(v2, vx)));
      _mm_storeu_ps(dr3 + c, _mm_add_ps(_mm_loadu_ps(dr3 + c), _mm_mul_ps(v3, vx)));
    }
    for (; c < cols; ++c) {
      const float xc = x[c];
      dr0[c] += d0 * xc;
      dr1[c] += d1 * xc;
      dr2[c] += d2 * xc;
      dr3[c] += d3 * xc;
    }
  }

  for (; r < rows; ++r) {
    const float dy_r = dy[r];
    if (dy_r == 0.0f) continue;
    float* drow = dW + static_cast<size_t>(r) * cols;
    __m128 vdy = _mm_set1_ps(dy_r);
    uint32_t c = 0;
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      __m128 vdw = _mm_loadu_ps(drow + c);
      _mm_storeu_ps(drow + c, _mm_add_ps(vdw, _mm_mul_ps(vdy, vx)));
    }
    for (; c < cols; ++c) {
      drow[c] += dy_r * x[c];
    }
  }
}

void matvec_add_int8_sse41(const int8_t* Wq, const float* scales, const float* x,
                           const float* bias, float* y, uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const int8_t* r0 = Wq + static_cast<size_t>(r) * cols;
    const int8_t* r1 = r0 + cols;
    const int8_t* r2 = r1 + cols;
    const int8_t* r3 = r2 + cols;

    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();

    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m128 vx0 = _mm_loadu_ps(x + c);
      __m128 vx1 = _mm_loadu_ps(x + c + 4);
      __m128 vx2 = _mm_loadu_ps(x + c + 8);
      __m128 vx3 = _mm_loadu_ps(x + c + 12);

      __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + c));
      __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + c));
      __m128i w2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + c));
      __m128i w3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + c));

      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w0)), vx0));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0, 4))), vx1));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0, 8))), vx2));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0, 12))), vx3));

      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w1)), vx0));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1, 4))), vx1));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1, 8))), vx2));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1, 12))), vx3));

      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w2)), vx0));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w2, 4))), vx1));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w2, 8))), vx2));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w2, 12))), vx3));

      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w3)), vx0));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w3, 4))), vx1));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w3, 8))), vx2));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w3, 12))), vx3));
    }
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      __m128i q0 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r0 + c)));
      __m128i q1 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r1 + c)));
      __m128i q2 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r2 + c)));
      __m128i q3 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r3 + c)));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(q0), vx));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(q1), vx));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(q2), vx));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(q3), vx));
    }

    float s0 = hsum_ps(a0);
    float s1 = hsum_ps(a1);
    float s2 = hsum_ps(a2);
    float s3 = hsum_ps(a3);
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
    __m128 acc = _mm_setzero_ps();
    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w)), _mm_loadu_ps(x + c)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 4))), _mm_loadu_ps(x + c + 4)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 8))), _mm_loadu_ps(x + c + 8)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 12))), _mm_loadu_ps(x + c + 12)));
    }
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      __m128i qi = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(row + c)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(qi), vx));
    }
    float sum = hsum_ps(acc);
    for (; c < cols; ++c) {
      sum += static_cast<float>(row[c]) * x[c];
    }
    y[r] = (bias ? bias[r] : 0.0f) + scales[r] * sum;
  }
}

void matvec_accum_int8_sse41(const int8_t* Wq, const float* scales, const float* x, float* y,
                             uint32_t rows, uint32_t cols) {
  uint32_t r = 0;
  for (; r + 4 <= rows; r += 4) {
    const int8_t* r0 = Wq + static_cast<size_t>(r) * cols;
    const int8_t* r1 = r0 + cols;
    const int8_t* r2 = r1 + cols;
    const int8_t* r3 = r2 + cols;

    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();

    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m128 vx0 = _mm_loadu_ps(x + c);
      __m128 vx1 = _mm_loadu_ps(x + c + 4);
      __m128 vx2 = _mm_loadu_ps(x + c + 8);
      __m128 vx3 = _mm_loadu_ps(x + c + 12);

      __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + c));
      __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + c));
      __m128i w2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + c));
      __m128i w3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + c));

      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w0)), vx0));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0, 4))), vx1));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0, 8))), vx2));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0, 12))), vx3));

      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w1)), vx0));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1, 4))), vx1));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1, 8))), vx2));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1, 12))), vx3));

      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w2)), vx0));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w2, 4))), vx1));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w2, 8))), vx2));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w2, 12))), vx3));

      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w3)), vx0));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w3, 4))), vx1));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w3, 8))), vx2));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w3, 12))), vx3));
    }
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      __m128i q0 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r0 + c)));
      __m128i q1 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r1 + c)));
      __m128i q2 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r2 + c)));
      __m128i q3 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(r3 + c)));
      a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_cvtepi32_ps(q0), vx));
      a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_cvtepi32_ps(q1), vx));
      a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_cvtepi32_ps(q2), vx));
      a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_cvtepi32_ps(q3), vx));
    }

    float s0 = hsum_ps(a0);
    float s1 = hsum_ps(a1);
    float s2 = hsum_ps(a2);
    float s3 = hsum_ps(a3);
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
    __m128 acc = _mm_setzero_ps();
    uint32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
      __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w)), _mm_loadu_ps(x + c)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 4))), _mm_loadu_ps(x + c + 4)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 8))), _mm_loadu_ps(x + c + 8)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 12))), _mm_loadu_ps(x + c + 12)));
    }
    for (; c + 4 <= cols; c += 4) {
      __m128 vx = _mm_loadu_ps(x + c);
      __m128i qi = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(row + c)));
      acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(qi), vx));
    }
    float sum = hsum_ps(acc);
    for (; c < cols; ++c) {
      sum += static_cast<float>(row[c]) * x[c];
    }
    y[r] += scales[r] * sum;
  }
}

void sigmoid_vec_sse41(float* x, uint32_t n) {
  const __m128 one = _mm_set1_ps(1.0f);
  const __m128 zero = _mm_setzero_ps();
  const __m128 v_lo = _mm_set1_ps(-40.0f);
  const __m128 v_hi = _mm_set1_ps(40.0f);
  uint32_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m128 vx = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(x + i), v_lo), v_hi);
    __m128 neg_x = _mm_sub_ps(zero, vx);
    __m128 ex = fast_exp_ps(neg_x);
    _mm_storeu_ps(x + i, _mm_div_ps(one, _mm_add_ps(one, ex)));
  }
  for (; i < n; ++i) {
    x[i] = sigmoid_f(x[i]);
  }
}

void tanh_vec_sse41(float* x, uint32_t n) {
  const __m128 one = _mm_set1_ps(1.0f);
  const __m128 two = _mm_set1_ps(2.0f);
  const __m128 v_lo = _mm_set1_ps(-20.0f);
  const __m128 v_hi = _mm_set1_ps(20.0f);
  uint32_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m128 vx = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(x + i), v_lo), v_hi);
    __m128 e2x = fast_exp_ps(_mm_mul_ps(two, vx));
    _mm_storeu_ps(x + i, _mm_sub_ps(one, _mm_div_ps(two, _mm_add_ps(one, e2x))));
  }
  for (; i < n; ++i) {
    x[i] = std::tanh(x[i]);
  }
}

}  // namespace kenyacode
