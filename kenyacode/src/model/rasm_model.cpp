#include "model/rasm_model.hpp"

#include "core/math_ops.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>

namespace kenyacode {

namespace {
constexpr float kRmsEps = 1e-5f;

void init_xavier_uniform(Tensor& t, DeterministicRNG& rng) {
  if (t.empty()) return;
  const float fan_in = static_cast<float>(t.cols());
  const float fan_out = static_cast<float>(t.rows());
  const float bound = std::sqrt(6.0f / std::max(1.0f, fan_in + fan_out));
  for (size_t i = 0; i < t.size(); ++i) {
    t[i] = rng.uniform(-bound, bound);
  }
}

void init_normal(Tensor& t, DeterministicRNG& rng, float stddev) {
  if (t.empty()) return;
  for (size_t i = 0; i < t.size(); ++i) {
    t[i] = rng.normal(0.0f, stddev);
  }
}

// Zero-allocation deterministic top-k selection using pre-allocated sort_buf
void select_topk_deterministic(const float* scores, uint32_t m_slots, uint32_t k,
                               uint32_t* out_idx, std::vector<uint32_t>& sort_buf) {
  if (k == 0 || m_slots == 0) return;
  if (k >= m_slots) {
    for (uint32_t j = 0; j < m_slots; ++j) out_idx[j] = j;
    return;
  }
  // Register-friendly O(M * K) scan for small K (typical K <= 8) with zero extra memory writes
  if (k <= 8) {
    float best_s[8];
    uint32_t best_i[8];
    uint32_t count = 0;
    for (uint32_t j = 0; j < m_slots; ++j) {
      const float s = scores[j];
      if (count < k || s > best_s[k - 1] || (s == best_s[k - 1] && j < best_i[k - 1])) {
        uint32_t pos = (count < k) ? count++ : (k - 1);
        while (pos > 0 && (s > best_s[pos - 1] || (s == best_s[pos - 1] && j < best_i[pos - 1]))) {
          best_s[pos] = best_s[pos - 1];
          best_i[pos] = best_i[pos - 1];
          --pos;
        }
        best_s[pos] = s;
        best_i[pos] = j;
      }
    }
    for (uint32_t i = 0; i < k; ++i) out_idx[i] = best_i[i];
    return;
  }

  if (sort_buf.size() < m_slots) sort_buf.resize(m_slots);
  std::iota(sort_buf.begin(), sort_buf.begin() + m_slots, 0U);
  std::partial_sort(sort_buf.begin(), sort_buf.begin() + k, sort_buf.begin() + m_slots,
                    [&](uint32_t a, uint32_t b) {
                      if (scores[a] != scores[b]) return scores[a] > scores[b];
                      return a < b;
                    });
  for (uint32_t i = 0; i < k; ++i) {
    out_idx[i] = sort_buf[i];
  }
}

Int8Matrix quantize_tensor_int8(const Tensor& t) {
  Int8Matrix m;
  m.rows = t.rows();
  m.cols = t.cols();
  if (t.empty()) return m;
  m.q.resize(t.size());
  m.scales.resize(m.rows);
  for (uint32_t r = 0; r < m.rows; ++r) {
    const float* row = t.row_ptr(r);
    float max_abs = 0.0f;
    for (uint32_t c = 0; c < m.cols; ++c) {
      const float a = std::fabs(row[c]);
      if (a > max_abs) max_abs = a;
    }
    const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    m.scales[r] = scale;
    int8_t* qrow = m.q.data() + static_cast<size_t>(r) * m.cols;
    for (uint32_t c = 0; c < m.cols; ++c) {
      long v = std::lround(static_cast<double>(row[c] * inv_scale));
      if (v > 127L) v = 127L;
      if (v < -127L) v = -127L;
      qrow[c] = static_cast<int8_t>(v);
    }
  }
  return m;
}
}  // namespace

uint64_t Int8RasmWeights::total_bytes() const {
  uint64_t b = E.bytes() + Wz.bytes() + Uz.bytes() + Wr.bytes() + Ur.bytes() + Wg.bytes() +
               Ug.bytes() + Wgm.bytes() + Wq.bytes() + K_mem.bytes() + V_mem.bytes() +
               Wo.bytes() + Wm.bytes();
  b += (bz.size() + br.size() + bg.size() + bq.size() + bo.size() + gamma_o.size() + bv.size()) *
       sizeof(float);
  return b;
}

void RasmParameters::allocate(const ModelConfig& cfg) {
  const uint32_t V = cfg.vocab_size;
  const uint32_t De = cfg.embed_dim;
  const uint32_t Dh = cfg.hidden_dim;
  const uint32_t M = cfg.memory_slots;
  const uint32_t Dk = cfg.key_dim;
  const uint32_t Dv = cfg.value_dim;
  const bool mem = cfg.memory_enabled();

  E.resize(V, De, 0.0f);

  Wz.resize(Dh, De, 0.0f);
  Uz.resize(Dh, Dh, 0.0f);
  bz.resize(Dh, 1, 0.0f);

  Wr.resize(Dh, De, 0.0f);
  Ur.resize(Dh, Dh, 0.0f);
  br.resize(Dh, 1, 0.0f);

  Wg.resize(Dh, De, 0.0f);
  Ug.resize(Dh, Dh, 0.0f);
  bg.resize(Dh, 1, 0.0f);

  if (mem) {
    Wgm.resize(Dh, Dv, 0.0f);
    Wq.resize(Dk, Dh + De, 0.0f);
    bq.resize(Dk, 1, 0.0f);
    K_mem.resize(M, Dk, 0.0f);
    V_mem.resize(M, Dv, 0.0f);
    Wm.resize(De, Dv, 0.0f);
  } else {
    Wgm.resize(0, 0, 0.0f);
    Wq.resize(0, 0, 0.0f);
    bq.resize(0, 0, 0.0f);
    K_mem.resize(0, 0, 0.0f);
    V_mem.resize(0, 0, 0.0f);
    Wm.resize(0, 0, 0.0f);
  }

  Wo.resize(De, Dh, 0.0f);
  bo.resize(De, 1, 0.0f);
  if (cfg.use_rmsnorm_residual) {
    gamma_o.resize(De, 1, 1.0f);
  } else {
    gamma_o.resize(0, 0, 0.0f);
  }
  bv.resize(V, 1, 0.0f);
}

void RasmParameters::zero() {
  E.zero();
  Wz.zero();
  Uz.zero();
  bz.zero();
  Wr.zero();
  Ur.zero();
  br.zero();
  Wg.zero();
  Ug.zero();
  Wgm.zero();
  bg.zero();
  Wq.zero();
  bq.zero();
  K_mem.zero();
  V_mem.zero();
  Wo.zero();
  Wm.zero();
  bo.zero();
  gamma_o.zero();
  bv.zero();
}

void SequenceCache::prepare(uint32_t seq_len, const ModelConfig& model_cfg, bool low_ram) {
  const bool need_realloc =
      (seq_len > max_seq_len) || (low_ram != low_ram_activations) ||
      (h_init.rows() != model_cfg.hidden_dim) || (u_norm.cols() != model_cfg.embed_dim) ||
      (scores.cols() != model_cfg.memory_slots) || (logits_buf.size() != model_cfg.vocab_size);
  cfg = model_cfg;
  low_ram_activations = low_ram;
  if (!need_realloc) {
    return;
  }

  max_seq_len = std::max(max_seq_len, seq_len);
  const uint32_t T = max_seq_len;
  const uint32_t V = cfg.vocab_size;
  const uint32_t De = cfg.embed_dim;
  const uint32_t Dh = cfg.hidden_dim;
  const uint32_t M = cfg.memory_slots;
  const uint32_t Dk = cfg.key_dim;
  const uint32_t Dv = cfg.value_dim;
  const uint32_t K_eff = cfg.effective_top_k();

  h_init.resize(Dh, 1, 0.0f);
  e.resize(T, De, 0.0f);
  if (cfg.memory_enabled()) {
    q.resize(T, Dk, 0.0f);
    q_inv_rms.assign(T, 1.0f);
    scores.resize(T, M, 0.0f);
    topk_idx.assign(static_cast<size_t>(T) * K_eff, 0U);
    topk_weights.resize(T, K_eff, 0.0f);
    m.resize(T, Dv, 0.0f);
    topk_sort_idx.resize(M);
  } else {
    q.resize(0, 0);
    q_inv_rms.clear();
    scores.resize(0, 0);
    topk_idx.clear();
    topk_weights.resize(0, 0);
    m.resize(0, 0);
    topk_sort_idx.clear();
  }

  z.resize(T, Dh, 0.0f);
  r.resize(T, Dh, 0.0f);
  r_h.resize(T, Dh, 0.0f);
  g.resize(T, Dh, 0.0f);
  h.resize(T, Dh, 0.0f);

  u_norm.resize(T, De, 0.0f);
  u_inv_rms.assign(T, 1.0f);
  log_z.assign(T, 0.0f);

  if (low_ram_activations) {
    logits.resize(0, 0);
  } else {
    logits.resize(T, V, 0.0f);
  }

  u_buf.assign(De, 0.0f);
  logits_buf.assign(V, 0.0f);
  probs_buf.assign(V, 0.0f);

  dh_next.assign(Dh, 0.0f);
  dh_cur.assign(Dh, 0.0f);
  dh_prev.assign(Dh, 0.0f);
  dm.assign(Dv, 0.0f);
  de.assign(De, 0.0f);
  d_pre_z.assign(Dh, 0.0f);
  d_pre_r.assign(Dh, 0.0f);
  d_rh.assign(Dh, 0.0f);
  d_pre_g.assign(Dh, 0.0f);
  du.assign(De, 0.0f);
  dpre_u.assign(De, 0.0f);
  dlogits.assign(V, 0.0f);
  dq.assign(Dk, 0.0f);
  dq_raw.assign(Dk, 0.0f);
  dc.assign(Dh + De, 0.0f);
  da.assign(K_eff, 0.0f);
  c_buf.assign(Dh + De, 0.0f);
}

void StepScratch::prepare(const ModelConfig& cfg) {
  e.assign(cfg.embed_dim, 0.0f);
  c.assign(cfg.hidden_dim + cfg.embed_dim, 0.0f);
  q.assign(cfg.key_dim, 0.0f);
  scores.assign(cfg.memory_slots, 0.0f);
  topk_sort_idx.resize(cfg.memory_slots);
  const uint32_t k_eff = cfg.effective_top_k();
  topk_idx.assign(k_eff, 0U);
  topk_weights.assign(k_eff, 0.0f);
  m.assign(cfg.value_dim, 0.0f);
  z.assign(cfg.hidden_dim, 0.0f);
  r.assign(cfg.hidden_dim, 0.0f);
  r_h.assign(cfg.hidden_dim, 0.0f);
  g.assign(cfg.hidden_dim, 0.0f);
  h_next.assign(cfg.hidden_dim, 0.0f);
  u.assign(cfg.embed_dim, 0.0f);
  logits.assign(cfg.vocab_size, 0.0f);
  probs.assign(cfg.vocab_size, 0.0f);
  sample_indices.resize(cfg.vocab_size);
  sample_probs.resize(cfg.vocab_size);
  gate_cache_owner_id = 0;
  gate_cache_dh = cfg.hidden_dim;
  gate_cache_tags.assign(kGateCacheSlots, UINT32_MAX);
  gate_cache_data.assign(static_cast<size_t>(kGateCacheSlots) * 3ULL * cfg.hidden_dim, 0.0f);
}

RasmModel::RasmModel(const ModelConfig& cfg) { configure(cfg); }

void RasmModel::configure(const ModelConfig& cfg) {
  cfg_ = cfg;
  params_.allocate(cfg_);
  grads_.allocate(cfg_);
}

void RasmModel::init_weights(DeterministicRNG& rng) {
  init_normal(params_.E, rng, 0.02f);

  init_xavier_uniform(params_.Wz, rng);
  init_xavier_uniform(params_.Uz, rng);
  params_.bz.zero();

  init_xavier_uniform(params_.Wr, rng);
  init_xavier_uniform(params_.Ur, rng);
  params_.br.zero();

  init_xavier_uniform(params_.Wg, rng);
  init_xavier_uniform(params_.Ug, rng);
  params_.bg.zero();

  if (cfg_.memory_enabled()) {
    init_xavier_uniform(params_.Wgm, rng);
    init_xavier_uniform(params_.Wq, rng);
    params_.bq.zero();
    init_normal(params_.K_mem, rng,
                1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1, cfg_.key_dim))));
    init_normal(params_.V_mem, rng, 0.02f);
    init_xavier_uniform(params_.Wm, rng);
  }

  init_xavier_uniform(params_.Wo, rng);
  params_.bo.zero();
  if (cfg_.use_rmsnorm_residual) {
    std::fill(params_.gamma_o.raw().begin(), params_.gamma_o.raw().end(), 1.0f);
  }
  params_.bv.zero();
  grads_.zero();
}

void RasmModel::zero_grads() { grads_.zero(); }

std::vector<ParamSlot> RasmModel::param_slots() {
  std::vector<ParamSlot> slots;
  slots.push_back({"E", &params_.E, &grads_.E, false});

  slots.push_back({"Wz", &params_.Wz, &grads_.Wz, true});
  slots.push_back({"Uz", &params_.Uz, &grads_.Uz, true});
  slots.push_back({"bz", &params_.bz, &grads_.bz, false});

  slots.push_back({"Wr", &params_.Wr, &grads_.Wr, true});
  slots.push_back({"Ur", &params_.Ur, &grads_.Ur, true});
  slots.push_back({"br", &params_.br, &grads_.br, false});

  slots.push_back({"Wg", &params_.Wg, &grads_.Wg, true});
  slots.push_back({"Ug", &params_.Ug, &grads_.Ug, true});
  if (cfg_.memory_enabled()) {
    slots.push_back({"Wgm", &params_.Wgm, &grads_.Wgm, true});
  }
  slots.push_back({"bg", &params_.bg, &grads_.bg, false});

  if (cfg_.memory_enabled()) {
    slots.push_back({"Wq", &params_.Wq, &grads_.Wq, true});
    slots.push_back({"bq", &params_.bq, &grads_.bq, false});
    slots.push_back({"K_mem", &params_.K_mem, &grads_.K_mem, true});
    slots.push_back({"V_mem", &params_.V_mem, &grads_.V_mem, true});
  }

  slots.push_back({"Wo", &params_.Wo, &grads_.Wo, true});
  if (cfg_.memory_enabled()) {
    slots.push_back({"Wm", &params_.Wm, &grads_.Wm, true});
  }
  slots.push_back({"bo", &params_.bo, &grads_.bo, false});
  if (cfg_.use_rmsnorm_residual) {
    slots.push_back({"gamma_o", &params_.gamma_o, &grads_.gamma_o, false});
  }
  slots.push_back({"bv", &params_.bv, &grads_.bv, false});
  return slots;
}

std::vector<ParamSlot> RasmModel::const_param_slots() const {
  return const_cast<RasmModel*>(this)->param_slots();
}

ParameterBreakdown RasmModel::compute_parameter_breakdown(uint32_t batch_size, uint32_t seq_len,
                                                          bool compact_optimizer,
                                                          bool low_ram_activations) const {
  (void)batch_size;
  ParameterBreakdown bd;
  auto add_comp = [&](const std::string& name, const Tensor& t, uint64_t& group_sum) {
    if (t.empty()) return;
    ComponentParamCount c;
    c.component = name;
    c.shape_desc = std::to_string(t.rows()) + "x" + std::to_string(t.cols());
    c.params = static_cast<uint64_t>(t.size());
    c.bytes_fp32 = c.params * sizeof(float);
    bd.components.push_back(std::move(c));
    group_sum += c.params;
  };

  add_comp("E (Token Embeddings, Tied)", params_.E, bd.embedding_params);

  add_comp("Wz (Update Gate Input)", params_.Wz, bd.recurrent_params);
  add_comp("Uz (Update Gate Hidden)", params_.Uz, bd.recurrent_params);
  add_comp("bz (Update Gate Bias)", params_.bz, bd.recurrent_params);

  add_comp("Wr (Reset Gate Input)", params_.Wr, bd.recurrent_params);
  add_comp("Ur (Reset Gate Hidden)", params_.Ur, bd.recurrent_params);
  add_comp("br (Reset Gate Bias)", params_.br, bd.recurrent_params);

  add_comp("Wg (Candidate Input)", params_.Wg, bd.recurrent_params);
  add_comp("Ug (Candidate Hidden)", params_.Ug, bd.recurrent_params);
  add_comp("Wgm (Candidate Memory)", params_.Wgm, bd.recurrent_params);
  add_comp("bg (Candidate Bias)", params_.bg, bd.recurrent_params);

  add_comp("Wq (Memory Query Proj)", params_.Wq, bd.memory_params);
  add_comp("bq (Memory Query Bias)", params_.bq, bd.memory_params);
  add_comp("K_mem (Memory Keys)", params_.K_mem, bd.memory_params);
  add_comp("V_mem (Memory Values)", params_.V_mem, bd.memory_params);

  add_comp("Wo (Integration Hidden)", params_.Wo, bd.output_params);
  add_comp("Wm (Integration Memory)", params_.Wm, bd.output_params);
  add_comp("bo (Integration Bias)", params_.bo, bd.output_params);
  add_comp("gamma_o (Output RMSNorm)", params_.gamma_o, bd.output_params);
  add_comp("bv (Output Vocab Bias)", params_.bv, bd.output_params);

  bd.total_params =
      bd.embedding_params + bd.recurrent_params + bd.memory_params + bd.output_params;
  bd.weight_bytes = bd.total_params * sizeof(float);
  bd.gradient_bytes = bd.weight_bytes;
  // Compact BF16 AdamW uses 4 bytes/param (2 bytes m + 2 bytes v); FP32 uses 8 bytes/param.
  bd.optimizer_state_bytes =
      bd.total_params * (compact_optimizer ? sizeof(uint16_t) * 2ULL : sizeof(float) * 2ULL);

  const uint64_t T = seq_len;
  const uint64_t vocab_bufs =
      low_ram_activations ? (static_cast<uint64_t>(cfg_.vocab_size) * 3ULL)
                          : (T * static_cast<uint64_t>(cfg_.vocab_size) +
                             static_cast<uint64_t>(cfg_.vocab_size) * 2ULL);
  const uint64_t floats_per_step =
      static_cast<uint64_t>(cfg_.embed_dim) * 2ULL +   // e, u_norm
      static_cast<uint64_t>(cfg_.hidden_dim) * 5ULL +  // z, r, r_h, g, h
      2ULL +                                           // log_z, u_inv_rms
      (cfg_.memory_enabled() ? (static_cast<uint64_t>(cfg_.key_dim) + 1ULL + cfg_.memory_slots +
                                cfg_.effective_top_k() * 2ULL + cfg_.value_dim)
                             : 0ULL);
  bd.activation_bytes_per_seq = (T * floats_per_step + vocab_bufs) * sizeof(float);
  // Sequential micro-sequence cache reuses 1 SequenceCache across batch elements
  bd.batch_activation_bytes = bd.activation_bytes_per_seq;
  bd.total_estimated_ram_bytes =
      bd.weight_bytes + bd.gradient_bytes + bd.optimizer_state_bytes + bd.batch_activation_bytes;

  // Int8 quantized inference weight size (1B/weight for 2D matrices + 4B/row scale + FP32 biases)
  auto mat_i8 = [](const Tensor& t) -> uint64_t {
    return t.empty() ? 0ULL : (static_cast<uint64_t>(t.size()) + t.rows() * sizeof(float));
  };
  bd.inference_int8_bytes =
      mat_i8(params_.E) + mat_i8(params_.Wz) + mat_i8(params_.Uz) + mat_i8(params_.Wr) +
      mat_i8(params_.Ur) + mat_i8(params_.Wg) + mat_i8(params_.Ug) + mat_i8(params_.Wgm) +
      mat_i8(params_.Wq) + mat_i8(params_.K_mem) + mat_i8(params_.V_mem) + mat_i8(params_.Wo) +
      mat_i8(params_.Wm) +
      (params_.bz.size() + params_.br.size() + params_.bg.size() + params_.bq.size() +
       params_.bo.size() + params_.gamma_o.size() + params_.bv.size()) *
          sizeof(float);

  return bd;
}

Int8RasmWeights RasmModel::quantize_int8() const {
  static std::atomic<uint64_t> next_instance_id{1};
  Int8RasmWeights qw;
  qw.instance_id = next_instance_id.fetch_add(1, std::memory_order_relaxed);
  qw.cfg = cfg_;
  qw.E = quantize_tensor_int8(params_.E);
  qw.Wz = quantize_tensor_int8(params_.Wz);
  qw.Uz = quantize_tensor_int8(params_.Uz);
  qw.Wr = quantize_tensor_int8(params_.Wr);
  qw.Ur = quantize_tensor_int8(params_.Ur);
  qw.Wg = quantize_tensor_int8(params_.Wg);
  qw.Ug = quantize_tensor_int8(params_.Ug);
  qw.Wo = quantize_tensor_int8(params_.Wo);

  qw.bz = params_.bz.raw();
  qw.br = params_.br.raw();
  qw.bg = params_.bg.raw();
  qw.bo = params_.bo.raw();
  qw.gamma_o = params_.gamma_o.raw();
  qw.bv = params_.bv.raw();

  if (cfg_.memory_enabled()) {
    qw.Wgm = quantize_tensor_int8(params_.Wgm);
    qw.Wq = quantize_tensor_int8(params_.Wq);
    qw.K_mem = quantize_tensor_int8(params_.K_mem);
    qw.V_mem = quantize_tensor_int8(params_.V_mem);
    qw.Wm = quantize_tensor_int8(params_.Wm);
    qw.bq = params_.bq.raw();
  }
  qw.ready = true;
  return qw;
}

void RasmModel::forward_sequence(const uint32_t* tokens, uint32_t seq_len, const float* h_init,
                                 SequenceCache& cache, bool use_sse41, ThreadPool* pool,
                                 const std::vector<uint32_t>* fixed_topk_indices,
                                 bool low_ram_activations) const {
  cache.prepare(seq_len, cfg_, low_ram_activations);
  const uint32_t V = cfg_.vocab_size;
  const uint32_t De = cfg_.embed_dim;
  const uint32_t Dh = cfg_.hidden_dim;
  const uint32_t M = cfg_.memory_slots;
  const uint32_t Dk = cfg_.key_dim;
  const uint32_t Dv = cfg_.value_dim;
  const bool mem = cfg_.memory_enabled();
  const bool rms_res = cfg_.use_rmsnorm_residual;
  const uint32_t K_eff = cfg_.effective_top_k();
  const float inv_sqrt_dk =
      mem ? (1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1, Dk)))) : 0.0f;
  const float inv_temp = 1.0f / std::max(1e-4f, cfg_.retrieval_temperature);

  if (h_init) {
    std::memcpy(cache.h_init.data(), h_init, Dh * sizeof(float));
  } else {
    cache.h_init.zero();
  }

  for (uint32_t t = 0; t < seq_len; ++t) {
    const uint32_t tok = (tokens[t] < V) ? tokens[t] : 0U;
    float* e_t = cache.e.row_ptr(t);
    std::memcpy(e_t, params_.E.row_ptr(tok), De * sizeof(float));

    const float* h_prev = (t == 0) ? cache.h_init.data() : cache.h.row_ptr(t - 1);

    // 1. Associative memory retrieval
    float* m_t = mem ? cache.m.row_ptr(t) : nullptr;
    if (mem) {
      std::memcpy(cache.c_buf.data(), h_prev, Dh * sizeof(float));
      std::memcpy(cache.c_buf.data() + Dh, e_t, De * sizeof(float));

      float* q_t = cache.q.row_ptr(t);
      matvec_add(params_.Wq.data(), cache.c_buf.data(), params_.bq.data(), q_t, Dk, Dh + De,
                 use_sse41);
      if (rms_res) {
        double ms_q = 0.0;
        for (uint32_t i = 0; i < Dk; ++i) {
          ms_q += static_cast<double>(q_t[i]) * static_cast<double>(q_t[i]);
        }
        const float inv_rms_q =
            static_cast<float>(1.0 / std::sqrt(ms_q / std::max<uint32_t>(1, Dk) + kRmsEps));
        cache.q_inv_rms[t] = inv_rms_q;
        for (uint32_t i = 0; i < Dk; ++i) q_t[i] *= inv_rms_q;
      }

      float* scores_t = cache.scores.row_ptr(t);
      for (uint32_t j = 0; j < M; ++j) {
        scores_t[j] = dot(q_t, params_.K_mem.row_ptr(j), Dk, use_sse41) * inv_sqrt_dk;
      }

      uint32_t* idx_t = cache.topk_idx.data() + static_cast<size_t>(t) * K_eff;
      if (fixed_topk_indices != nullptr) {
        const uint32_t* src_idx = fixed_topk_indices->data() + static_cast<size_t>(t) * K_eff;
        std::memcpy(idx_t, src_idx, K_eff * sizeof(uint32_t));
      } else {
        select_topk_deterministic(scores_t, M, K_eff, idx_t, cache.topk_sort_idx);
      }

      float* w_t = cache.topk_weights.row_ptr(t);
      float max_s = -1e30f;
      for (uint32_t i = 0; i < K_eff; ++i) {
        const float scaled = scores_t[idx_t[i]] * inv_temp;
        if (scaled > max_s) max_s = scaled;
      }
      double sum_w = 0.0;
      for (uint32_t i = 0; i < K_eff; ++i) {
        const float e_val = std::exp(scores_t[idx_t[i]] * inv_temp - max_s);
        w_t[i] = e_val;
        sum_w += static_cast<double>(e_val);
      }
      const float inv_sum_w = static_cast<float>(1.0 / std::max(sum_w, 1e-30));
      for (uint32_t i = 0; i < K_eff; ++i) {
        w_t[i] *= inv_sum_w;
      }

      std::fill(m_t, m_t + Dv, 0.0f);
      for (uint32_t i = 0; i < K_eff; ++i) {
        axpy(w_t[i], params_.V_mem.row_ptr(idx_t[i]), m_t, Dv, use_sse41);
      }
    }

    // 2. Gated recurrent state engine
    float* z_t = cache.z.row_ptr(t);
    matvec_add(params_.Wz.data(), e_t, params_.bz.data(), z_t, Dh, De, use_sse41);
    matvec_accum(params_.Uz.data(), h_prev, z_t, Dh, Dh, use_sse41);
    for (uint32_t i = 0; i < Dh; ++i) z_t[i] = sigmoid_f(z_t[i]);

    float* r_t = cache.r.row_ptr(t);
    matvec_add(params_.Wr.data(), e_t, params_.br.data(), r_t, Dh, De, use_sse41);
    matvec_accum(params_.Ur.data(), h_prev, r_t, Dh, Dh, use_sse41);
    for (uint32_t i = 0; i < Dh; ++i) r_t[i] = sigmoid_f(r_t[i]);

    float* r_h_t = cache.r_h.row_ptr(t);
    for (uint32_t i = 0; i < Dh; ++i) r_h_t[i] = r_t[i] * h_prev[i];

    float* g_t = cache.g.row_ptr(t);
    matvec_add(params_.Wg.data(), e_t, params_.bg.data(), g_t, Dh, De, use_sse41);
    matvec_accum(params_.Ug.data(), r_h_t, g_t, Dh, Dh, use_sse41);
    if (mem) {
      matvec_accum(params_.Wgm.data(), m_t, g_t, Dh, Dv, use_sse41);
    }
    for (uint32_t i = 0; i < Dh; ++i) g_t[i] = std::tanh(g_t[i]);

    float* h_t = cache.h.row_ptr(t);
    for (uint32_t i = 0; i < Dh; ++i) {
      h_t[i] = z_t[i] * h_prev[i] + (1.0f - z_t[i]) * g_t[i];
    }

    // 3. Predictive integration (RMSNorm + residual skip or legacy tanh) & tied output logits
    float* u_norm_t = cache.u_norm.row_ptr(t);
    matvec_add(params_.Wo.data(), h_t, params_.bo.data(), u_norm_t, De, Dh, use_sse41);
    if (mem) {
      matvec_accum(params_.Wm.data(), m_t, u_norm_t, De, Dv, use_sse41);
    }
    if (rms_res) {
      double ms_u = 0.0;
      for (uint32_t i = 0; i < De; ++i) {
        const float val = u_norm_t[i] + e_t[i];
        u_norm_t[i] = val;
        ms_u += static_cast<double>(val) * static_cast<double>(val);
      }
      const float inv_rms_u =
          static_cast<float>(1.0 / std::sqrt(ms_u / std::max<uint32_t>(1, De) + kRmsEps));
      cache.u_inv_rms[t] = inv_rms_u;
      const float* gam = params_.gamma_o.data();
      for (uint32_t i = 0; i < De; ++i) {
        u_norm_t[i] *= inv_rms_u;
        cache.u_buf[i] = gam[i] * u_norm_t[i];
      }
    } else {
      for (uint32_t i = 0; i < De; ++i) {
        u_norm_t[i] = std::tanh(u_norm_t[i]);
        cache.u_buf[i] = u_norm_t[i];
      }
    }

    float* logits_t =
        cache.low_ram_activations ? cache.logits_buf.data() : cache.logits.row_ptr(t);
    matvec_add(params_.E.data(), cache.u_buf.data(), params_.bv.data(), logits_t, V, De, use_sse41,
               pool);
    cache.log_z[t] = log_sum_exp(logits_t, V);
  }
}

void RasmModel::backward_sequence(const uint32_t* tokens, const uint32_t* targets,
                                  const uint8_t* masks, uint32_t seq_len, float loss_scale,
                                  SequenceCache& cache, ForwardBackwardStats& stats, bool use_sse41,
                                  ThreadPool* pool, float label_smoothing, bool compute_topk_acc) {
  const uint32_t V = cfg_.vocab_size;
  const uint32_t De = cfg_.embed_dim;
  const uint32_t Dh = cfg_.hidden_dim;
  const uint32_t Dk = cfg_.key_dim;
  const uint32_t Dv = cfg_.value_dim;
  const bool mem = cfg_.memory_enabled();
  const bool rms_res = cfg_.use_rmsnorm_residual;
  const uint32_t K_eff = cfg_.effective_top_k();
  const float inv_sqrt_dk =
      mem ? (1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1, Dk)))) : 0.0f;
  const float inv_temp = 1.0f / std::max(1e-4f, cfg_.retrieval_temperature);
  const float eps_ls = std::clamp(label_smoothing, 0.0f, 0.25f);
  const float ls_uniform = (V > 0) ? (eps_ls / static_cast<float>(V)) : 0.0f;

  std::fill(cache.dh_next.begin(), cache.dh_next.end(), 0.0f);

  for (int32_t ti = static_cast<int32_t>(seq_len) - 1; ti >= 0; --ti) {
    const uint32_t t = static_cast<uint32_t>(ti);
    const uint32_t tok = (tokens[t] < V) ? tokens[t] : 0U;
    const uint32_t tgt = (targets[t] < V) ? targets[t] : 0U;
    const bool valid = (masks == nullptr) ? (tgt != cfg_.pad_id) : (masks[t] != 0);

    const float* e_t = cache.e.row_ptr(t);
    const float* h_prev = (t == 0) ? cache.h_init.data() : cache.h.row_ptr(t - 1);
    const float* h_t = cache.h.row_ptr(t);
    const float* u_norm_t = cache.u_norm.row_ptr(t);
    const float* m_t = mem ? cache.m.row_ptr(t) : nullptr;

    std::fill(cache.dh_cur.begin(), cache.dh_cur.end(), 0.0f);
    std::copy(cache.dh_next.begin(), cache.dh_next.end(), cache.dh_cur.begin());
    if (mem) std::fill(cache.dm.begin(), cache.dm.end(), 0.0f);
    std::fill(cache.de.begin(), cache.de.end(), 0.0f);

    if (valid) {
      ++stats.valid_tokens;
      if (rms_res) {
        const float* gam = params_.gamma_o.data();
        for (uint32_t i = 0; i < De; ++i) cache.u_buf[i] = gam[i] * u_norm_t[i];
      } else {
        std::memcpy(cache.u_buf.data(), u_norm_t, De * sizeof(float));
      }

      const float* logits_t = nullptr;
      if (cache.low_ram_activations) {
        matvec_add(params_.E.data(), cache.u_buf.data(), params_.bv.data(), cache.logits_buf.data(),
                   V, De, use_sse41, pool);
        logits_t = cache.logits_buf.data();
      } else {
        logits_t = cache.logits.row_ptr(t);
      }

      const float lse_t = cache.log_z[t];
      const double ce_loss = static_cast<double>(lse_t) - static_cast<double>(logits_t[tgt]);
      stats.loss_sum += std::max(0.0, ce_loss);

      if (compute_topk_acc) {
        const float tgt_logit = logits_t[tgt];
        uint32_t strictly_greater = 0;
        for (uint32_t j = 0; j < V; ++j) {
          if (logits_t[j] > tgt_logit || (logits_t[j] == tgt_logit && j < tgt)) {
            ++strictly_greater;
            if (strictly_greater >= 5) break;
          }
        }
        if (strictly_greater == 0) ++stats.top1_correct;
        if (strictly_greater < 5) ++stats.top5_correct;
      }

      // 1. Output softmax + cross-entropy gradient (with optional label smoothing)
      for (uint32_t j = 0; j < V; ++j) {
        const float p_j = std::exp(logits_t[j] - lse_t);
        cache.dlogits[j] = loss_scale * (p_j - ls_uniform);
      }
      cache.dlogits[tgt] -= loss_scale * (1.0f - eps_ls);

      axpy(1.0f, cache.dlogits.data(), grads_.bv.data(), V, use_sse41);
      outer_accum(cache.dlogits.data(), cache.u_buf.data(), grads_.E.data(), V, De, use_sse41,
                  pool);
      std::fill(cache.du.begin(), cache.du.end(), 0.0f);
      matvec_t_accum(params_.E.data(), cache.dlogits.data(), cache.du.data(), V, De, use_sse41,
                     pool);

      if (rms_res) {
        const float* gam = params_.gamma_o.data();
        float* dgam = grads_.gamma_o.data();
        double dot_du_norm = 0.0;
        for (uint32_t i = 0; i < De; ++i) {
          dgam[i] += cache.du[i] * u_norm_t[i];
          const float du_n = cache.du[i] * gam[i];
          cache.dpre_u[i] = du_n;
          dot_du_norm += static_cast<double>(du_n) * static_cast<double>(u_norm_t[i]);
        }
        const float mean_c = static_cast<float>(dot_du_norm / std::max<uint32_t>(1, De));
        const float inv_rms_u = cache.u_inv_rms[t];
        for (uint32_t i = 0; i < De; ++i) {
          cache.dpre_u[i] = inv_rms_u * (cache.dpre_u[i] - u_norm_t[i] * mean_c);
          cache.de[i] += cache.dpre_u[i];  // Residual skip from e_t
        }
      } else {
        for (uint32_t i = 0; i < De; ++i) {
          cache.dpre_u[i] = cache.du[i] * (1.0f - u_norm_t[i] * u_norm_t[i]);
        }
      }

      axpy(1.0f, cache.dpre_u.data(), grads_.bo.data(), De, use_sse41);
      outer_accum(cache.dpre_u.data(), h_t, grads_.Wo.data(), De, Dh, use_sse41);
      matvec_t_accum(params_.Wo.data(), cache.dpre_u.data(), cache.dh_cur.data(), De, Dh, use_sse41);
      if (mem) {
        outer_accum(cache.dpre_u.data(), m_t, grads_.Wm.data(), De, Dv, use_sse41);
        matvec_t_accum(params_.Wm.data(), cache.dpre_u.data(), cache.dm.data(), De, Dv, use_sse41);
      }
    }

    // 2. Backprop through GRU state h_t = z_t * h_prev + (1 - z_t) * g_t
    const float* z_t = cache.z.row_ptr(t);
    const float* r_t = cache.r.row_ptr(t);
    const float* r_h_t = cache.r_h.row_ptr(t);
    const float* g_t = cache.g.row_ptr(t);

    std::fill(cache.dh_prev.begin(), cache.dh_prev.end(), 0.0f);
    for (uint32_t i = 0; i < Dh; ++i) {
      const float dh = cache.dh_cur[i];
      cache.dh_prev[i] += dh * z_t[i];
      const float dg = dh * (1.0f - z_t[i]);
      const float dz = dh * (h_prev[i] - g_t[i]);
      cache.d_pre_g[i] = dg * (1.0f - g_t[i] * g_t[i]);
      cache.d_pre_z[i] = dz * z_t[i] * (1.0f - z_t[i]);
    }

    axpy(1.0f, cache.d_pre_g.data(), grads_.bg.data(), Dh, use_sse41);
    outer_accum(cache.d_pre_g.data(), e_t, grads_.Wg.data(), Dh, De, use_sse41);
    outer_accum(cache.d_pre_g.data(), r_h_t, grads_.Ug.data(), Dh, Dh, use_sse41);
    matvec_t_accum(params_.Wg.data(), cache.d_pre_g.data(), cache.de.data(), Dh, De, use_sse41);

    std::fill(cache.d_rh.begin(), cache.d_rh.end(), 0.0f);
    matvec_t_accum(params_.Ug.data(), cache.d_pre_g.data(), cache.d_rh.data(), Dh, Dh, use_sse41);
    if (mem) {
      outer_accum(cache.d_pre_g.data(), m_t, grads_.Wgm.data(), Dh, Dv, use_sse41);
      matvec_t_accum(params_.Wgm.data(), cache.d_pre_g.data(), cache.dm.data(), Dh, Dv, use_sse41);
    }

    for (uint32_t i = 0; i < Dh; ++i) {
      cache.dh_prev[i] += cache.d_rh[i] * r_t[i];
      const float dr = cache.d_rh[i] * h_prev[i];
      cache.d_pre_r[i] = dr * r_t[i] * (1.0f - r_t[i]);
    }

    axpy(1.0f, cache.d_pre_r.data(), grads_.br.data(), Dh, use_sse41);
    outer_accum(cache.d_pre_r.data(), e_t, grads_.Wr.data(), Dh, De, use_sse41);
    outer_accum(cache.d_pre_r.data(), h_prev, grads_.Ur.data(), Dh, Dh, use_sse41);
    matvec_t_accum(params_.Wr.data(), cache.d_pre_r.data(), cache.de.data(), Dh, De, use_sse41);
    matvec_t_accum(params_.Ur.data(), cache.d_pre_r.data(), cache.dh_prev.data(), Dh, Dh, use_sse41);

    axpy(1.0f, cache.d_pre_z.data(), grads_.bz.data(), Dh, use_sse41);
    outer_accum(cache.d_pre_z.data(), e_t, grads_.Wz.data(), Dh, De, use_sse41);
    outer_accum(cache.d_pre_z.data(), h_prev, grads_.Uz.data(), Dh, Dh, use_sse41);
    matvec_t_accum(params_.Wz.data(), cache.d_pre_z.data(), cache.de.data(), Dh, De, use_sse41);
    matvec_t_accum(params_.Uz.data(), cache.d_pre_z.data(), cache.dh_prev.data(), Dh, Dh, use_sse41);

    // 3. Backprop through associative memory conditioned on selected index set S(t)
    if (mem) {
      const uint32_t* idx_t = cache.topk_idx.data() + static_cast<size_t>(t) * K_eff;
      const float* w_t = cache.topk_weights.row_ptr(t);
      const float* q_t = cache.q.row_ptr(t);

      double sum_wa = 0.0;
      for (uint32_t i = 0; i < K_eff; ++i) {
        const uint32_t slot = idx_t[i];
        axpy(w_t[i], cache.dm.data(), grads_.V_mem.row_ptr(slot), Dv, use_sse41);
        const float da_i = dot(cache.dm.data(), params_.V_mem.row_ptr(slot), Dv, use_sse41);
        cache.da[i] = da_i;
        sum_wa += static_cast<double>(w_t[i]) * static_cast<double>(da_i);
      }

      std::fill(cache.dq.begin(), cache.dq.end(), 0.0f);
      const float mean_wa = static_cast<float>(sum_wa);
      for (uint32_t i = 0; i < K_eff; ++i) {
        const uint32_t slot = idx_t[i];
        const float ds_i = w_t[i] * inv_temp * (cache.da[i] - mean_wa) * inv_sqrt_dk;
        axpy(ds_i, params_.K_mem.row_ptr(slot), cache.dq.data(), Dk, use_sse41);
        axpy(ds_i, q_t, grads_.K_mem.row_ptr(slot), Dk, use_sse41);
      }

      const float* dq_lin = cache.dq.data();
      if (rms_res) {
        double dot_dq_q = 0.0;
        for (uint32_t i = 0; i < Dk; ++i) {
          dot_dq_q += static_cast<double>(cache.dq[i]) * static_cast<double>(q_t[i]);
        }
        const float mean_cq = static_cast<float>(dot_dq_q / std::max<uint32_t>(1, Dk));
        const float inv_rms_q = cache.q_inv_rms[t];
        for (uint32_t i = 0; i < Dk; ++i) {
          cache.dq_raw[i] = inv_rms_q * (cache.dq[i] - q_t[i] * mean_cq);
        }
        dq_lin = cache.dq_raw.data();
      }

      std::memcpy(cache.c_buf.data(), h_prev, Dh * sizeof(float));
      std::memcpy(cache.c_buf.data() + Dh, e_t, De * sizeof(float));
      axpy(1.0f, dq_lin, grads_.bq.data(), Dk, use_sse41);
      outer_accum(dq_lin, cache.c_buf.data(), grads_.Wq.data(), Dk, Dh + De, use_sse41);

      std::fill(cache.dc.begin(), cache.dc.end(), 0.0f);
      matvec_t_accum(params_.Wq.data(), dq_lin, cache.dc.data(), Dk, Dh + De, use_sse41);
      axpy(1.0f, cache.dc.data(), cache.dh_prev.data(), Dh, use_sse41);
      axpy(1.0f, cache.dc.data() + Dh, cache.de.data(), De, use_sse41);
    }

    // 4. Accumulate input embedding gradient into E[tok]
    axpy(1.0f, cache.de.data(), grads_.E.row_ptr(tok), De, use_sse41);

    // Propagate dh to step t-1
    std::copy(cache.dh_prev.begin(), cache.dh_prev.end(), cache.dh_next.begin());
  }
}

void RasmModel::evaluate_sequence(const uint32_t* tokens, const uint32_t* targets,
                                  const uint8_t* masks, uint32_t seq_len, StepScratch& scratch,
                                  ForwardBackwardStats& stats, bool use_sse41, ThreadPool* pool,
                                  const Int8RasmWeights* int8_weights) const {
  const uint32_t V = cfg_.vocab_size;
  std::vector<float> h_state(cfg_.hidden_dim, 0.0f);
  if (scratch.logits.size() != V) scratch.prepare(cfg_);

  for (uint32_t t = 0; t < seq_len; ++t) {
    if (int8_weights && int8_weights->ready) {
      step_inference_int8(*int8_weights, tokens[t], h_state, scratch, use_sse41, pool, false);
    } else {
      step_inference(tokens[t], h_state, scratch, use_sse41, pool, false);
    }

    const uint32_t tgt = (targets[t] < V) ? targets[t] : 0U;
    const bool valid = (masks == nullptr) ? (tgt != cfg_.pad_id) : (masks[t] != 0);
    if (!valid) continue;

    ++stats.valid_tokens;
    const float* logits_t = scratch.logits.data();
    const float lse = log_sum_exp(logits_t, V);
    stats.loss_sum += std::max(0.0, static_cast<double>(lse) - static_cast<double>(logits_t[tgt]));

    const float tgt_logit = logits_t[tgt];
    uint32_t strictly_greater = 0;
    for (uint32_t j = 0; j < V; ++j) {
      if (logits_t[j] > tgt_logit || (logits_t[j] == tgt_logit && j < tgt)) {
        ++strictly_greater;
        if (strictly_greater >= 5) break;
      }
    }
    if (strictly_greater == 0) ++stats.top1_correct;
    if (strictly_greater < 5) ++stats.top5_correct;
  }
}

void RasmModel::step_inference(uint32_t token_id, std::vector<float>& h_state, StepScratch& scratch,
                               bool use_sse41, ThreadPool* pool, bool compute_probs,
                               bool compute_logits) const {
  const uint32_t V = cfg_.vocab_size;
  const uint32_t De = cfg_.embed_dim;
  const uint32_t Dh = cfg_.hidden_dim;
  const uint32_t M = cfg_.memory_slots;
  const uint32_t Dk = cfg_.key_dim;
  const uint32_t Dv = cfg_.value_dim;
  const bool mem = cfg_.memory_enabled();
  const bool rms_res = cfg_.use_rmsnorm_residual;
  const uint32_t K_eff = cfg_.effective_top_k();

  if (h_state.size() != Dh) h_state.assign(Dh, 0.0f);
  if (scratch.logits.size() != V) scratch.prepare(cfg_);

  const uint32_t tok = (token_id < V) ? token_id : 0U;
  std::memcpy(scratch.e.data(), params_.E.row_ptr(tok), De * sizeof(float));

  if (mem) {
    std::memcpy(scratch.c.data(), h_state.data(), Dh * sizeof(float));
    std::memcpy(scratch.c.data() + Dh, scratch.e.data(), De * sizeof(float));
    matvec_add(params_.Wq.data(), scratch.c.data(), params_.bq.data(), scratch.q.data(), Dk,
               Dh + De, use_sse41);
    if (rms_res) {
      double ms_q = 0.0;
      for (uint32_t i = 0; i < Dk; ++i) {
        ms_q += static_cast<double>(scratch.q[i]) * static_cast<double>(scratch.q[i]);
      }
      const float inv_rms_q =
          static_cast<float>(1.0 / std::sqrt(ms_q / std::max<uint32_t>(1, Dk) + kRmsEps));
      for (uint32_t i = 0; i < Dk; ++i) scratch.q[i] *= inv_rms_q;
    }

    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1, Dk)));
    for (uint32_t j = 0; j < M; ++j) {
      scratch.scores[j] =
          dot(scratch.q.data(), params_.K_mem.row_ptr(j), Dk, use_sse41) * inv_sqrt_dk;
    }
    select_topk_deterministic(scratch.scores.data(), M, K_eff, scratch.topk_idx.data(),
                              scratch.topk_sort_idx);

    const float inv_temp = 1.0f / std::max(1e-4f, cfg_.retrieval_temperature);
    float max_s = -1e30f;
    for (uint32_t i = 0; i < K_eff; ++i) {
      const float s = scratch.scores[scratch.topk_idx[i]] * inv_temp;
      if (s > max_s) max_s = s;
    }
    double sum_w = 0.0;
    for (uint32_t i = 0; i < K_eff; ++i) {
      const float w = std::exp(scratch.scores[scratch.topk_idx[i]] * inv_temp - max_s);
      scratch.topk_weights[i] = w;
      sum_w += static_cast<double>(w);
    }
    const float inv_sum_w = static_cast<float>(1.0 / std::max(sum_w, 1e-30));
    std::fill(scratch.m.begin(), scratch.m.end(), 0.0f);
    for (uint32_t i = 0; i < K_eff; ++i) {
      scratch.topk_weights[i] *= inv_sum_w;
      axpy(scratch.topk_weights[i], params_.V_mem.row_ptr(scratch.topk_idx[i]), scratch.m.data(),
           Dv, use_sse41);
    }
  }

  matvec_add(params_.Wz.data(), scratch.e.data(), params_.bz.data(), scratch.z.data(), Dh, De,
             use_sse41);
  matvec_accum(params_.Uz.data(), h_state.data(), scratch.z.data(), Dh, Dh, use_sse41);
  sigmoid_vec(scratch.z.data(), Dh, use_sse41);

  matvec_add(params_.Wr.data(), scratch.e.data(), params_.br.data(), scratch.r.data(), Dh, De,
             use_sse41);
  matvec_accum(params_.Ur.data(), h_state.data(), scratch.r.data(), Dh, Dh, use_sse41);
  sigmoid_vec(scratch.r.data(), Dh, use_sse41);
  for (uint32_t i = 0; i < Dh; ++i) {
    scratch.r_h[i] = scratch.r[i] * h_state[i];
  }

  matvec_add(params_.Wg.data(), scratch.e.data(), params_.bg.data(), scratch.g.data(), Dh, De,
             use_sse41);
  matvec_accum(params_.Ug.data(), scratch.r_h.data(), scratch.g.data(), Dh, Dh, use_sse41);
  if (mem) {
    matvec_accum(params_.Wgm.data(), scratch.m.data(), scratch.g.data(), Dh, Dv, use_sse41);
  }
  tanh_vec(scratch.g.data(), Dh, use_sse41);

  for (uint32_t i = 0; i < Dh; ++i) {
    scratch.h_next[i] = scratch.z[i] * h_state[i] + (1.0f - scratch.z[i]) * scratch.g[i];
  }
  std::swap(h_state, scratch.h_next);

  if (!compute_logits && !compute_probs) return;

  matvec_add(params_.Wo.data(), h_state.data(), params_.bo.data(), scratch.u.data(), De, Dh,
             use_sse41);
  if (mem) {
    matvec_accum(params_.Wm.data(), scratch.m.data(), scratch.u.data(), De, Dv, use_sse41);
  }
  if (rms_res) {
    double ms_u = 0.0;
    for (uint32_t i = 0; i < De; ++i) {
      const float val = scratch.u[i] + scratch.e[i];
      scratch.u[i] = val;
      ms_u += static_cast<double>(val) * static_cast<double>(val);
    }
    const float inv_rms_u =
        static_cast<float>(1.0 / std::sqrt(ms_u / std::max<uint32_t>(1, De) + kRmsEps));
    const float* gam = params_.gamma_o.data();
    for (uint32_t i = 0; i < De; ++i) {
      scratch.u[i] = gam[i] * (scratch.u[i] * inv_rms_u);
    }
  } else {
    for (uint32_t i = 0; i < De; ++i) scratch.u[i] = std::tanh(scratch.u[i]);
  }

  matvec_add(params_.E.data(), scratch.u.data(), params_.bv.data(), scratch.logits.data(), V, De,
             use_sse41, pool);
  if (compute_probs) {
    softmax_stable(scratch.logits.data(), scratch.probs.data(), V);
  }
}

void RasmModel::step_inference_int8(const Int8RasmWeights& qw, uint32_t token_id,
                                    std::vector<float>& h_state, StepScratch& scratch,
                                    bool use_sse41, ThreadPool* pool, bool compute_probs,
                                    bool compute_logits) const {
  const ModelConfig& c = qw.cfg;
  const uint32_t V = c.vocab_size;
  const uint32_t De = c.embed_dim;
  const uint32_t Dh = c.hidden_dim;
  const uint32_t M = c.memory_slots;
  const uint32_t Dk = c.key_dim;
  const uint32_t Dv = c.value_dim;
  const bool mem = c.memory_enabled();
  const bool rms_res = c.use_rmsnorm_residual;
  const uint32_t K_eff = c.effective_top_k();

  if (h_state.size() != Dh) h_state.assign(Dh, 0.0f);
  if (scratch.logits.size() != V) scratch.prepare(c);

  const uint32_t tok = (token_id < V) ? token_id : 0U;
  const int8_t* erow = qw.E.row_ptr(tok);
  const float escale = qw.E.scales[tok];
  for (uint32_t i = 0; i < De; ++i) {
    scratch.e[i] = static_cast<float>(erow[i]) * escale;
  }

  if (mem) {
    std::memcpy(scratch.c.data(), h_state.data(), Dh * sizeof(float));
    std::memcpy(scratch.c.data() + Dh, scratch.e.data(), De * sizeof(float));
    matvec_add_int8(qw.Wq.q.data(), qw.Wq.scales.data(), scratch.c.data(), qw.bq.data(),
                    scratch.q.data(), Dk, Dh + De, use_sse41);
    if (rms_res) {
      double ms_q = 0.0;
      for (uint32_t i = 0; i < Dk; ++i) {
        ms_q += static_cast<double>(scratch.q[i]) * static_cast<double>(scratch.q[i]);
      }
      const float inv_rms_q =
          static_cast<float>(1.0 / std::sqrt(ms_q / std::max<uint32_t>(1, Dk) + kRmsEps));
      for (uint32_t i = 0; i < Dk; ++i) scratch.q[i] *= inv_rms_q;
    }

    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1, Dk)));
    matvec_add_int8(qw.K_mem.q.data(), qw.K_mem.scales.data(), scratch.q.data(), nullptr,
                    scratch.scores.data(), M, Dk, use_sse41);
    for (uint32_t j = 0; j < M; ++j) scratch.scores[j] *= inv_sqrt_dk;

    select_topk_deterministic(scratch.scores.data(), M, K_eff, scratch.topk_idx.data(),
                              scratch.topk_sort_idx);

    const float inv_temp = 1.0f / std::max(1e-4f, c.retrieval_temperature);
    float max_s = -1e30f;
    for (uint32_t i = 0; i < K_eff; ++i) {
      const float s = scratch.scores[scratch.topk_idx[i]] * inv_temp;
      if (s > max_s) max_s = s;
    }
    double sum_w = 0.0;
    for (uint32_t i = 0; i < K_eff; ++i) {
      const float w = std::exp(scratch.scores[scratch.topk_idx[i]] * inv_temp - max_s);
      scratch.topk_weights[i] = w;
      sum_w += static_cast<double>(w);
    }
    const float inv_sum_w = static_cast<float>(1.0 / std::max(sum_w, 1e-30));
    std::fill(scratch.m.begin(), scratch.m.end(), 0.0f);
    for (uint32_t i = 0; i < K_eff; ++i) {
      const float wi = scratch.topk_weights[i] * inv_sum_w;
      scratch.topk_weights[i] = wi;
      const uint32_t slot = scratch.topk_idx[i];
      const float eff_w = wi * qw.V_mem.scales[slot];
      const int8_t* vrow = qw.V_mem.row_ptr(slot);
      for (uint32_t d = 0; d < Dv; ++d) {
        scratch.m[d] += eff_w * static_cast<float>(vrow[d]);
      }
    }
  }

  if (scratch.gate_cache_owner_id != qw.instance_id || scratch.gate_cache_dh != Dh ||
      scratch.gate_cache_tags.size() != StepScratch::kGateCacheSlots) {
    scratch.gate_cache_owner_id = qw.instance_id;
    scratch.gate_cache_dh = Dh;
    scratch.gate_cache_tags.assign(StepScratch::kGateCacheSlots, UINT32_MAX);
    scratch.gate_cache_data.resize(
        static_cast<size_t>(StepScratch::kGateCacheSlots) * 3ULL * Dh, 0.0f);
  }
  const uint32_t slot_idx = tok & (StepScratch::kGateCacheSlots - 1U);
  float* cache_slot =
      scratch.gate_cache_data.data() + static_cast<size_t>(slot_idx) * 3ULL * Dh;
  if (scratch.gate_cache_tags[slot_idx] == tok) {
    std::memcpy(scratch.z.data(), cache_slot, Dh * sizeof(float));
    std::memcpy(scratch.r.data(), cache_slot + Dh, Dh * sizeof(float));
    std::memcpy(scratch.g.data(), cache_slot + 2ULL * Dh, Dh * sizeof(float));
  } else {
    matvec_add_int8(qw.Wz.q.data(), qw.Wz.scales.data(), scratch.e.data(), qw.bz.data(),
                    cache_slot, Dh, De, use_sse41);
    matvec_add_int8(qw.Wr.q.data(), qw.Wr.scales.data(), scratch.e.data(), qw.br.data(),
                    cache_slot + Dh, Dh, De, use_sse41);
    matvec_add_int8(qw.Wg.q.data(), qw.Wg.scales.data(), scratch.e.data(), qw.bg.data(),
                    cache_slot + 2ULL * Dh, Dh, De, use_sse41);
    scratch.gate_cache_tags[slot_idx] = tok;
    std::memcpy(scratch.z.data(), cache_slot, Dh * sizeof(float));
    std::memcpy(scratch.r.data(), cache_slot + Dh, Dh * sizeof(float));
    std::memcpy(scratch.g.data(), cache_slot + 2ULL * Dh, Dh * sizeof(float));
  }

  matvec_accum_int8(qw.Uz.q.data(), qw.Uz.scales.data(), h_state.data(), scratch.z.data(), Dh, Dh,
                    use_sse41);
  sigmoid_vec(scratch.z.data(), Dh, use_sse41);

  matvec_accum_int8(qw.Ur.q.data(), qw.Ur.scales.data(), h_state.data(), scratch.r.data(), Dh, Dh,
                    use_sse41);
  sigmoid_vec(scratch.r.data(), Dh, use_sse41);
  for (uint32_t i = 0; i < Dh; ++i) {
    scratch.r_h[i] = scratch.r[i] * h_state[i];
  }

  matvec_accum_int8(qw.Ug.q.data(), qw.Ug.scales.data(), scratch.r_h.data(), scratch.g.data(), Dh,
                    Dh, use_sse41);
  if (mem) {
    matvec_accum_int8(qw.Wgm.q.data(), qw.Wgm.scales.data(), scratch.m.data(), scratch.g.data(), Dh,
                      Dv, use_sse41);
  }
  tanh_vec(scratch.g.data(), Dh, use_sse41);

  for (uint32_t i = 0; i < Dh; ++i) {
    scratch.h_next[i] = scratch.z[i] * h_state[i] + (1.0f - scratch.z[i]) * scratch.g[i];
  }
  std::swap(h_state, scratch.h_next);

  if (!compute_logits && !compute_probs) return;

  matvec_add_int8(qw.Wo.q.data(), qw.Wo.scales.data(), h_state.data(), qw.bo.data(),
                  scratch.u.data(), De, Dh, use_sse41);
  if (mem) {
    matvec_accum_int8(qw.Wm.q.data(), qw.Wm.scales.data(), scratch.m.data(), scratch.u.data(), De,
                      Dv, use_sse41);
  }
  if (rms_res) {
    double ms_u = 0.0;
    for (uint32_t i = 0; i < De; ++i) {
      const float val = scratch.u[i] + scratch.e[i];
      scratch.u[i] = val;
      ms_u += static_cast<double>(val) * static_cast<double>(val);
    }
    const float inv_rms_u =
        static_cast<float>(1.0 / std::sqrt(ms_u / std::max<uint32_t>(1, De) + kRmsEps));
    for (uint32_t i = 0; i < De; ++i) {
      scratch.u[i] = qw.gamma_o[i] * (scratch.u[i] * inv_rms_u);
    }
  } else {
    for (uint32_t i = 0; i < De; ++i) scratch.u[i] = std::tanh(scratch.u[i]);
  }

  matvec_add_int8(qw.E.q.data(), qw.E.scales.data(), scratch.u.data(), qw.bv.data(),
                  scratch.logits.data(), V, De, use_sse41, pool);
  if (compute_probs) {
    softmax_stable(scratch.logits.data(), scratch.probs.data(), V);
  }
}

}  // namespace kenyacode
