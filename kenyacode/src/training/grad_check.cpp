#include "training/grad_check.hpp"

#include "core/rng.hpp"
#include "model/rasm_model.hpp"
#include "training/adamw.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace kenyacode {

namespace {
float eval_synthetic_loss(const RasmModel& model, const std::vector<uint32_t>& tokens,
                          const std::vector<uint32_t>& targets, const std::vector<uint8_t>& masks,
                          const std::vector<float>& h_init,
                          const std::vector<uint32_t>* fixed_topk, SequenceCache& cache) {
  model.forward_sequence(tokens.data(), static_cast<uint32_t>(tokens.size()), h_init.data(), cache,
                         false, nullptr, fixed_topk, false);
  double loss_sum = 0.0;
  uint32_t valid_count = 0;
  const uint32_t V = model.config().vocab_size;
  for (size_t t = 0; t < tokens.size(); ++t) {
    if (masks[t] == 0) continue;
    ++valid_count;
    const uint32_t tgt = targets[t] % V;
    const float* logits_t = cache.logits.row_ptr(static_cast<uint32_t>(t));
    loss_sum += static_cast<double>(cache.log_z[t]) - static_cast<double>(logits_t[tgt]);
  }
  return valid_count > 0 ? static_cast<float>(loss_sum / static_cast<double>(valid_count)) : 0.0f;
}
}  // namespace

GradCheckReport run_finite_difference_gradcheck(MemoryMode mode, uint32_t samples_per_tensor) {
  GradCheckReport report;
  report.mode_name = memory_mode_to_string(mode);

  ModelConfig cfg;
  cfg.vocab_size = 12;
  cfg.embed_dim = 6;
  cfg.hidden_dim = 8;
  cfg.recurrent_layers = 1;
  cfg.memory_slots = (mode == MemoryMode::None) ? 0 : 6;
  cfg.key_dim = 4;
  cfg.value_dim = 4;
  cfg.top_k = (mode == MemoryMode::Dense) ? 6 : ((mode == MemoryMode::None) ? 0 : 2);
  cfg.memory_mode = mode;
  cfg.retrieval_temperature = 1.0f;

  RasmModel model(cfg);
  DeterministicRNG rng(1337);
  model.init_weights(rng);
  // Also populate biases with small non-zero values for complete gradient coverage
  for (float& v : model.params().bz.raw()) v = rng.normal(0.0f, 0.1f);
  for (float& v : model.params().br.raw()) v = rng.normal(0.0f, 0.1f);
  for (float& v : model.params().bg.raw()) v = rng.normal(0.0f, 0.1f);
  for (float& v : model.params().bo.raw()) v = rng.normal(0.0f, 0.1f);
  for (float& v : model.params().bv.raw()) v = rng.normal(0.0f, 0.1f);
  if (cfg.memory_enabled()) {
    for (float& v : model.params().bq.raw()) v = rng.normal(0.0f, 0.1f);
  }

  const std::vector<uint32_t> tokens = {1, 4, 7, 2, 9};
  const std::vector<uint32_t> targets = {4, 7, 2, 9, 5};
  const std::vector<uint8_t> masks = {1, 1, 1, 1, 1};
  std::vector<float> h_init(cfg.hidden_dim, 0.0f);
  for (uint32_t i = 0; i < cfg.hidden_dim; ++i) {
    h_init[i] = rng.normal(0.0f, 0.15f);
  }

  SequenceCache cache;
  model.forward_sequence(tokens.data(), static_cast<uint32_t>(tokens.size()), h_init.data(), cache,
                         false, nullptr, nullptr);

  // Freeze selected top-k indices for discrete selection conditional gradient verification
  std::vector<uint32_t> fixed_topk = cache.topk_idx;
  const std::vector<uint32_t>* fixed_ptr = cfg.memory_enabled() ? &fixed_topk : nullptr;

  model.zero_grads();
  ForwardBackwardStats stats;
  const float inv_valid = 1.0f / static_cast<float>(tokens.size());
  model.backward_sequence(tokens.data(), targets.data(), masks.data(),
                          static_cast<uint32_t>(tokens.size()), inv_valid, cache, stats, false,
                          nullptr);

  // Use eps = 2e-3f in FP32 to avoid precision loss in central difference
  const float eps = 2e-3f;
  const float rel_tol = 1.5e-2f;
  const float abs_tol = 2.0e-3f;

  auto slots = model.param_slots();
  report.all_passed = true;

  for (auto& slot : slots) {
    GradCheckEntry entry;
    entry.tensor_name = slot.name;
    const size_t n = slot.param->size();
    const uint32_t count = std::min<uint32_t>(samples_per_tensor, static_cast<uint32_t>(n));
    entry.params_checked = count;
    entry.passed = true;

    for (uint32_t s = 0; s < count; ++s) {
      // Deterministic strided sampling across the tensor (plus ensure some active rows for E/K/V)
      size_t idx = (n <= count) ? s : ((static_cast<size_t>(s) * (n - 1)) / (count - 1));
      if (slot.name == "E" && s < tokens.size()) {
        idx = static_cast<size_t>(tokens[s]) * cfg.embed_dim + (s % cfg.embed_dim);
      } else if ((slot.name == "K_mem" || slot.name == "V_mem") && !fixed_topk.empty() &&
                 s < fixed_topk.size()) {
        idx = static_cast<size_t>(fixed_topk[s]) * slot.param->cols() + (s % slot.param->cols());
      }

      const float orig = (*slot.param)[idx];
      const float analytical = (*slot.grad)[idx];

      (*slot.param)[idx] = orig + eps;
      const float loss_plus =
          eval_synthetic_loss(model, tokens, targets, masks, h_init, fixed_ptr, cache);

      (*slot.param)[idx] = orig - eps;
      const float loss_minus =
          eval_synthetic_loss(model, tokens, targets, masks, h_init, fixed_ptr, cache);

      (*slot.param)[idx] = orig;

      const float numerical = (loss_plus - loss_minus) / (2.0f * eps);
      const float abs_err = std::fabs(analytical - numerical);
      const float denom = std::max(std::fabs(analytical) + std::fabs(numerical), 1e-4f);
      const float rel_err = abs_err / denom;

      if (abs_err > entry.max_abs_error) entry.max_abs_error = abs_err;
      if (rel_err > entry.max_rel_error) entry.max_rel_error = rel_err;

      if (abs_err > abs_tol && rel_err > rel_tol) {
        entry.passed = false;
      }
    }

    if (!entry.passed) report.all_passed = false;
    report.entries.push_back(std::move(entry));
  }

  // Verify AdamW optimizer update decreases loss on the synthetic example
  AdamWOptimizer opt;
  TrainingConfig tcfg;
  tcfg.learning_rate = 0.01f;
  tcfg.weight_decay = 0.01f;
  tcfg.grad_clip_norm = 5.0f;
  opt.init(model, tcfg);

  const float loss_before =
      eval_synthetic_loss(model, tokens, targets, masks, h_init, fixed_ptr, cache);
  float gnorm = 0.0f;
  const bool ok_step = opt.step(model, tcfg.learning_rate, gnorm);
  const float loss_after =
      eval_synthetic_loss(model, tokens, targets, masks, h_init, fixed_ptr, cache);
  report.optimizer_check_passed = ok_step && std::isfinite(loss_after) && (loss_after < loss_before);
  if (!report.optimizer_check_passed) report.all_passed = false;

  return report;
}

}  // namespace kenyacode
