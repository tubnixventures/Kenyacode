#pragma once

#include "core/tensor.hpp"
#include "core/types.hpp"
#include "model/rasm_model.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace kenyacode {

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<uint16_t>((u >> 16) | 0x0040U);
  }
  uint32_t lsb = (u >> 16) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

class AdamWOptimizer {
 public:
  AdamWOptimizer() = default;

  void init(const RasmModel& model, const TrainingConfig& cfg);
  void set_config(const TrainingConfig& cfg) { cfg_ = cfg; }
  bool is_compact() const { return compact_mode_; }
  void set_compact(bool c) { compact_mode_ = c; }

  uint64_t step_count() const { return step_; }
  void set_step_count(uint64_t step) { step_ = step; }

  std::vector<Tensor>& m_states() { return m_; }
  const std::vector<Tensor>& m_states() const { return m_; }
  std::vector<Tensor>& v_states() { return v_; }
  const std::vector<Tensor>& v_states() const { return v_; }

  std::vector<std::vector<uint16_t>>& m_bf16_states() { return m_bf16_; }
  const std::vector<std::vector<uint16_t>>& m_bf16_states() const { return m_bf16_; }
  std::vector<std::vector<uint16_t>>& v_bf16_states() { return v_bf16_; }
  const std::vector<std::vector<uint16_t>>& v_bf16_states() const { return v_bf16_; }

  float compute_lr(uint32_t current_step) const;

  // Returns global L2 gradient norm before clipping, and checks finiteness.
  bool clip_gradients(RasmModel& model, float max_norm, float& norm_out) const;

  // Performs one AdamW update step across all model parameters.
  bool step(RasmModel& model, float lr, float& grad_norm_out);

 private:
  TrainingConfig cfg_{};
  bool compact_mode_ = true;
  uint64_t step_ = 0;
  std::vector<Tensor> m_;
  std::vector<Tensor> v_;
  std::vector<std::vector<uint16_t>> m_bf16_;
  std::vector<std::vector<uint16_t>> v_bf16_;
};

}  // namespace kenyacode
