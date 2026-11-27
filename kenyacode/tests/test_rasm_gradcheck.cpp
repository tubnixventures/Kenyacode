#include "training/grad_check.hpp"
#include "core/rng.hpp"
#include "model/rasm_model.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace kenyacode;

static void check_low_ram_equivalence() {
  ModelConfig cfg;
  cfg.vocab_size = 32;
  cfg.embed_dim = 12;
  cfg.hidden_dim = 16;
  cfg.memory_slots = 8;
  cfg.key_dim = 8;
  cfg.value_dim = 8;
  cfg.top_k = 3;
  cfg.memory_mode = MemoryMode::SparseTopK;
  cfg.use_rmsnorm_residual = true;

  RasmModel m_std(cfg), m_low(cfg);
  DeterministicRNG r1(999), r2(999);
  m_std.init_weights(r1);
  m_low.init_weights(r2);

  const std::vector<uint32_t> tokens = {1, 5, 11, 20, 4, 8};
  const std::vector<uint32_t> targets = {5, 11, 20, 4, 8, 2};
  const std::vector<uint8_t> masks = {1, 1, 1, 1, 1, 1};

  SequenceCache c_std, c_low;
  ForwardBackwardStats s_std, s_low;

  m_std.forward_sequence(tokens.data(), static_cast<uint32_t>(tokens.size()), nullptr, c_std, true,
                         nullptr, nullptr, false);
  m_std.backward_sequence(tokens.data(), targets.data(), masks.data(),
                          static_cast<uint32_t>(tokens.size()), 1.0f / 6.0f, c_std, s_std, true,
                          nullptr, 0.05f, false);

  m_low.forward_sequence(tokens.data(), static_cast<uint32_t>(tokens.size()), nullptr, c_low, true,
                         nullptr, nullptr, true);
  m_low.backward_sequence(tokens.data(), targets.data(), masks.data(),
                          static_cast<uint32_t>(tokens.size()), 1.0f / 6.0f, c_low, s_low, true,
                          nullptr, 0.05f, false);

  assert(std::fabs(s_std.loss_sum - s_low.loss_sum) < 1e-5);
  auto g1 = m_std.const_param_slots();
  auto g2 = m_low.const_param_slots();
  assert(g1.size() == g2.size());
  for (size_t i = 0; i < g1.size(); ++i) {
    const float* p1 = g1[i].grad->data();
    const float* p2 = g2[i].grad->data();
    for (size_t k = 0; k < g1[i].grad->size(); ++k) {
      assert(std::fabs(p1[k] - p2[k]) < 1e-5f);
    }
  }

  // Also check int8 quantized step_inference vs fp32 step_inference
  Int8RasmWeights qw = m_std.quantize_int8();
  std::vector<float> h_fp32, h_i8;
  StepScratch sc_fp32, sc_i8;
  for (uint32_t tok : tokens) {
    m_std.step_inference(tok, h_fp32, sc_fp32, true, nullptr, true);
    m_std.step_inference_int8(qw, tok, h_i8, sc_i8, true, nullptr, true);
  }
  double max_prob_diff = 0.0;
  for (uint32_t j = 0; j < cfg.vocab_size; ++j) {
    max_prob_diff =
        std::max(max_prob_diff, static_cast<double>(std::fabs(sc_fp32.probs[j] - sc_i8.probs[j])));
  }
  assert(max_prob_diff < 0.02);
}

int main() {
  for (MemoryMode mode : {MemoryMode::None, MemoryMode::Dense, MemoryMode::SparseTopK}) {
    GradCheckReport rep = run_finite_difference_gradcheck(mode, 12);
    std::cout << "GradCheck mode=" << rep.mode_name
              << " entries=" << rep.entries.size()
              << " optimizer=" << (rep.optimizer_check_passed ? "PASS" : "FAIL")
              << " all=" << (rep.all_passed ? "PASS" : "FAIL") << "\n";
    for (const auto& e : rep.entries) {
      if (!e.passed) {
        std::cerr << "FAILED tensor: " << e.tensor_name << " abs=" << e.max_abs_error
                  << " rel=" << e.max_rel_error << "\n";
      }
      assert(e.passed);
    }
    assert(rep.optimizer_check_passed);
    assert(rep.all_passed);
  }
  check_low_ram_equivalence();
  std::cout << "test_rasm_gradcheck passed across None, Dense, SparseTopK, low-RAM, and int8\n";
  return 0;
}
