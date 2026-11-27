#include "training/adamw.hpp"

#include <algorithm>
#include <cmath>

namespace kenyacode {

void AdamWOptimizer::init(const RasmModel& model, const TrainingConfig& cfg) {
  cfg_ = cfg;
  compact_mode_ = cfg.compact_optimizer;
  step_ = 0;
  auto slots = model.const_param_slots();
  if (compact_mode_) {
    m_.clear();
    v_.clear();
    m_bf16_.resize(slots.size());
    v_bf16_.resize(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      m_bf16_[i].assign(slots[i].param->size(), 0U);
      v_bf16_[i].assign(slots[i].param->size(), 0U);
    }
  } else {
    m_bf16_.clear();
    v_bf16_.clear();
    m_.resize(slots.size());
    v_.resize(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      m_[i].resize(slots[i].param->rows(), slots[i].param->cols(), 0.0f);
      v_[i].resize(slots[i].param->rows(), slots[i].param->cols(), 0.0f);
    }
  }
}

float AdamWOptimizer::compute_lr(uint32_t current_step) const {
  const float max_lr = cfg_.learning_rate;
  const float min_lr = cfg_.min_learning_rate;
  if (cfg_.warmup_steps > 0 && current_step < cfg_.warmup_steps) {
    return max_lr * (static_cast<float>(current_step + 1) / static_cast<float>(cfg_.warmup_steps));
  }
  if (cfg_.max_steps <= cfg_.warmup_steps) {
    return max_lr;
  }
  const float progress =
      std::min(1.0f, static_cast<float>(current_step - cfg_.warmup_steps) /
                         static_cast<float>(cfg_.max_steps - cfg_.warmup_steps));
  const float cosine = 0.5f * (1.0f + std::cos(3.14159265358979323846f * progress));
  return min_lr + (max_lr - min_lr) * cosine;
}

bool AdamWOptimizer::clip_gradients(RasmModel& model, float max_norm, float& norm_out) const {
  auto slots = model.param_slots();
  double sum_sq = 0.0;
  for (const auto& s : slots) {
    const float* g = s.grad->data();
    const size_t n = s.grad->size();
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(g[i])) {
        norm_out = g[i];
        return false;
      }
      sum_sq += static_cast<double>(g[i]) * static_cast<double>(g[i]);
    }
  }
  norm_out = static_cast<float>(std::sqrt(sum_sq));
  if (!std::isfinite(norm_out)) return false;

  if (max_norm > 0.0f && norm_out > max_norm) {
    const float scale = max_norm / (norm_out + 1e-6f);
    for (auto& s : slots) {
      float* g = s.grad->data();
      const size_t n = s.grad->size();
      for (size_t i = 0; i < n; ++i) {
        g[i] *= scale;
      }
    }
  }
  return true;
}

bool AdamWOptimizer::step(RasmModel& model, float lr, float& grad_norm_out) {
  if (!clip_gradients(model, cfg_.grad_clip_norm, grad_norm_out)) {
    return false;
  }

  auto slots = model.param_slots();
  if (compact_mode_) {
    if (m_bf16_.size() != slots.size() || v_bf16_.size() != slots.size()) {
      init(model, cfg_);
    }
  } else {
    if (m_.size() != slots.size() || v_.size() != slots.size()) {
      init(model, cfg_);
    }
  }

  ++step_;
  const float b1 = cfg_.beta1;
  const float b2 = cfg_.beta2;
  const float eps = cfg_.epsilon;
  const float wd = cfg_.weight_decay;

  const double bc1 = 1.0 - std::pow(static_cast<double>(b1), static_cast<double>(step_));
  const double bc2 = 1.0 - std::pow(static_cast<double>(b2), static_cast<double>(step_));
  const float inv_bc1 = static_cast<float>(1.0 / std::max(bc1, 1e-12));
  const float inv_bc2 = static_cast<float>(1.0 / std::max(bc2, 1e-12));

  if (compact_mode_) {
    for (size_t idx = 0; idx < slots.size(); ++idx) {
      float* p = slots[idx].param->data();
      const float* g = slots[idx].grad->data();
      uint16_t* mb = m_bf16_[idx].data();
      uint16_t* vb = v_bf16_[idx].data();
      const size_t n = slots[idx].param->size();
      const bool apply_wd = slots[idx].apply_weight_decay && wd > 0.0f;

      for (size_t i = 0; i < n; ++i) {
        const float gi = g[i];
        const float mi = b1 * bf16_to_f32(mb[i]) + (1.0f - b1) * gi;
        const float vi = b2 * bf16_to_f32(vb[i]) + (1.0f - b2) * gi * gi;
        mb[i] = f32_to_bf16(mi);
        vb[i] = f32_to_bf16(vi);
        const float m_hat = mi * inv_bc1;
        const float v_hat = vi * inv_bc2;
        float pi = p[i];
        if (apply_wd) {
          pi -= lr * wd * pi;
        }
        pi -= lr * (m_hat / (std::sqrt(v_hat) + eps));
        if (!std::isfinite(pi)) return false;
        p[i] = pi;
      }
    }
    return true;
  }

  for (size_t idx = 0; idx < slots.size(); ++idx) {
    float* p = slots[idx].param->data();
    const float* g = slots[idx].grad->data();
    float* m = m_[idx].data();
    float* v = v_[idx].data();
    const size_t n = slots[idx].param->size();
    const bool apply_wd = slots[idx].apply_weight_decay && wd > 0.0f;

    for (size_t i = 0; i < n; ++i) {
      const float gi = g[i];
      m[i] = b1 * m[i] + (1.0f - b1) * gi;
      v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
      const float m_hat = m[i] * inv_bc1;
      const float v_hat = v[i] * inv_bc2;
      float pi = p[i];
      if (apply_wd) {
        pi -= lr * wd * pi;
      }
      pi -= lr * (m_hat / (std::sqrt(v_hat) + eps));
      if (!std::isfinite(pi)) return false;
      p[i] = pi;
    }
  }
  return true;
}

}  // namespace kenyacode
