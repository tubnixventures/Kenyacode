#include "core/math_ops.hpp"
#include "core/rng.hpp"
#include "model/rasm_model.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace kenyacode;

int main() {
  DeterministicRNG rng(2026);
  const uint32_t rows = 37;
  const uint32_t cols = 53;  // Non-multiple of 4 & 8 to stress SIMD tail loops!

  std::vector<float> W(static_cast<size_t>(rows) * cols);
  std::vector<float> x(cols);
  std::vector<float> bias(rows);
  for (float& v : W) v = rng.normal(0.0f, 0.5f);
  for (float& v : x) v = rng.normal(0.0f, 0.5f);
  for (float& v : bias) v = rng.normal(0.0f, 0.1f);

  // 1. dot scalar vs sse41
  const float d_sc = dot_scalar(W.data(), x.data(), cols);
  const float d_se = dot_sse41(W.data(), x.data(), cols);
  assert(std::fabs(d_sc - d_se) < 1e-4f);

  // 2. matvec_add scalar vs 4-row SSE4.1
  std::vector<float> y_sc(rows), y_se(rows);
  matvec_add_scalar(W.data(), x.data(), bias.data(), y_sc.data(), rows, cols);
  matvec_add_sse41(W.data(), x.data(), bias.data(), y_se.data(), rows, cols);
  for (uint32_t r = 0; r < rows; ++r) {
    assert(std::fabs(y_sc[r] - y_se[r]) < 1e-4f);
  }

  // 3. matvec_accum scalar vs 4-row SSE4.1
  std::vector<float> ya_sc = bias, ya_se = bias;
  matvec_accum_scalar(W.data(), x.data(), ya_sc.data(), rows, cols);
  matvec_accum_sse41(W.data(), x.data(), ya_se.data(), rows, cols);
  for (uint32_t r = 0; r < rows; ++r) {
    assert(std::fabs(ya_sc[r] - ya_se[r]) < 1e-4f);
    assert(std::fabs(ya_se[r] - y_se[r]) < 1e-4f);
  }

  // 4. matvec_t_accum scalar vs 4-row SSE4.1
  std::vector<float> dx_sc(cols, 0.0f), dx_se(cols, 0.0f);
  matvec_t_accum_scalar(W.data(), y_sc.data(), dx_sc.data(), rows, cols);
  matvec_t_accum_sse41(W.data(), y_sc.data(), dx_se.data(), rows, cols);
  for (uint32_t c = 0; c < cols; ++c) {
    assert(std::fabs(dx_sc[c] - dx_se[c]) < 1e-3f);
  }

  // 5. outer_accum scalar vs 4-row SSE4.1
  std::vector<float> dw_sc(static_cast<size_t>(rows) * cols, 0.0f);
  std::vector<float> dw_se(static_cast<size_t>(rows) * cols, 0.0f);
  outer_accum_scalar(y_sc.data(), x.data(), dw_sc.data(), rows, cols);
  outer_accum_sse41(y_sc.data(), x.data(), dw_se.data(), rows, cols);
  for (size_t i = 0; i < dw_sc.size(); ++i) {
    assert(std::fabs(dw_sc[i] - dw_se[i]) < 1e-4f);
  }

  // 6. Int8 quantized matvec scalar vs SSE4.1 & close to FP32
  std::vector<int8_t> Wq(W.size());
  std::vector<float> scales(rows);
  for (uint32_t r = 0; r < rows; ++r) {
    float max_a = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) max_a = std::max(max_a, std::fabs(W[r * cols + c]));
    scales[r] = max_a / 127.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      Wq[r * cols + c] = static_cast<int8_t>(std::lround(W[r * cols + c] / scales[r]));
    }
  }
  std::vector<float> y_i8_sc(rows), y_i8_se(rows);
  matvec_add_int8_scalar(Wq.data(), scales.data(), x.data(), bias.data(), y_i8_sc.data(), rows, cols);
  matvec_add_int8_sse41(Wq.data(), scales.data(), x.data(), bias.data(), y_i8_se.data(), rows, cols);
  for (uint32_t r = 0; r < rows; ++r) {
    assert(std::fabs(y_i8_sc[r] - y_i8_se[r]) < 1e-4f);
    assert(std::fabs(y_i8_se[r] - y_sc[r]) < 0.08f);
  }

  // 7. AVX2+FMA vs scalar/SSE4.1 parity check (if supported)
  if (cpu_supports_avx2_fma()) {
    assert(std::fabs(dot_avx2(W.data(), x.data(), cols) - d_sc) < 1e-4f);
    std::vector<float> y_avx(rows), ya_avx = bias, y_i8_avx(rows);
    matvec_add_avx2(W.data(), x.data(), bias.data(), y_avx.data(), rows, cols);
    matvec_accum_avx2(W.data(), x.data(), ya_avx.data(), rows, cols);
    matvec_add_int8_avx2(Wq.data(), scales.data(), x.data(), bias.data(), y_i8_avx.data(), rows,
                         cols);
    for (uint32_t r = 0; r < rows; ++r) {
      assert(std::fabs(y_avx[r] - y_sc[r]) < 1e-4f);
      assert(std::fabs(ya_avx[r] - ya_sc[r]) < 1e-4f);
      assert(std::fabs(y_i8_avx[r] - y_i8_sc[r]) < 1e-4f);
    }
    std::vector<float> sig_a = x, sig_b = x, th_a = x, th_b = x;
    for (float& v : sig_a) v = sigmoid_f(v);
    for (float& v : th_a) v = std::tanh(v);
    sigmoid_vec_avx2(sig_b.data(), cols);
    tanh_vec_avx2(th_b.data(), cols);
    for (uint32_t c = 0; c < cols; ++c) {
      assert(std::fabs(sig_a[c] - sig_b[c]) < 1e-5f);
      assert(std::fabs(th_a[c] - th_b[c]) < 1e-5f);
    }
  }

  // 8. Numerically stable softmax & log_sum_exp with extreme logits
  std::vector<float> extreme_logits = {1000.0f, 1001.0f, 999.0f, -500.0f};
  std::vector<float> probs(4, 0.0f);
  softmax_stable(extreme_logits.data(), probs.data(), 4);
  float psum = 0.0f;
  for (float p : probs) {
    assert(std::isfinite(p));
    psum += p;
  }
  assert(std::fabs(psum - 1.0f) < 1e-5f);
  assert(probs[1] > probs[0] && probs[0] > probs[2]);
  const float lse = log_sum_exp(extreme_logits.data(), 4);
  assert(std::isfinite(lse) && lse > 1001.0f && lse < 1002.0f);

  std::cout << "test_tensor_math passed (SSE4.1=" << (cpu_supports_sse41() ? "yes" : "no")
            << ", AVX2+FMA=" << (cpu_supports_avx2_fma() ? "yes" : "no") << ")\n";
  return 0;
}
