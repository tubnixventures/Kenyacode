#pragma once

#include "core/rng.hpp"
#include "core/tensor.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace kenyacode {

struct ParamSlot {
  std::string name;
  Tensor* param = nullptr;
  Tensor* grad = nullptr;
  bool apply_weight_decay = true;
};

struct RasmParameters {
  Tensor E;        // [V, De]

  Tensor Wz;       // [Dh, De]
  Tensor Uz;       // [Dh, Dh]
  Tensor bz;       // [Dh, 1]

  Tensor Wr;       // [Dh, De]
  Tensor Ur;       // [Dh, Dh]
  Tensor br;       // [Dh, 1]

  Tensor Wg;       // [Dh, De]
  Tensor Ug;       // [Dh, Dh]
  Tensor Wgm;      // [Dh, Dv] (optional)
  Tensor bg;       // [Dh, 1]

  Tensor Wq;       // [Dk, Dh + De] (optional)
  Tensor bq;       // [Dk, 1] (optional)
  Tensor K_mem;    // [M, Dk] (optional)
  Tensor V_mem;    // [M, Dv] (optional)

  Tensor Wo;       // [De, Dh]
  Tensor Wm;       // [De, Dv] (optional)
  Tensor bo;       // [De, 1]
  Tensor gamma_o;  // [De, 1] RMSNorm output scale (used when use_rmsnorm_residual = true)
  Tensor bv;       // [V, 1]

  void allocate(const ModelConfig& cfg);
  void zero();
};

struct Int8Matrix {
  uint32_t rows = 0;
  uint32_t cols = 0;
  std::vector<int8_t> q;
  std::vector<float> scales;

  bool empty() const { return q.empty(); }
  uint64_t bytes() const {
    return static_cast<uint64_t>(q.size()) * sizeof(int8_t) +
           static_cast<uint64_t>(scales.size()) * sizeof(float);
  }
  const int8_t* row_ptr(uint32_t r) const { return q.data() + static_cast<size_t>(r) * cols; }
};

struct Int8RasmWeights {
  bool ready = false;
  uint64_t instance_id = 0;
  ModelConfig cfg{};

  Int8Matrix E;
  Int8Matrix Wz, Uz;
  Int8Matrix Wr, Ur;
  Int8Matrix Wg, Ug, Wgm;
  Int8Matrix Wq, K_mem, V_mem;
  Int8Matrix Wo, Wm;

  // Tiny bias/norm vectors kept in FP32
  std::vector<float> bz, br, bg, bq, bo, gamma_o, bv;

  uint64_t total_bytes() const;
};

struct SequenceCache {
  uint32_t max_seq_len = 0;
  bool low_ram_activations = false;
  ModelConfig cfg{};

  Tensor h_init;                   // [Dh, 1]
  Tensor e;                        // [T, De]
  Tensor q;                        // [T, Dk] (normalized q_t when use_rmsnorm_residual=true)
  std::vector<float> q_inv_rms;    // [T]
  Tensor scores;                   // [T, M]
  std::vector<uint32_t> topk_idx;  // [T * K_eff]
  Tensor topk_weights;             // [T, K_eff]
  Tensor m;                        // [T, Dv]

  Tensor z;                        // [T, Dh]
  Tensor r;                        // [T, Dh]
  Tensor r_h;                      // [T, Dh]
  Tensor g;                        // [T, Dh]
  Tensor h;                        // [T, Dh]

  Tensor u_norm;                   // [T, De] (or post-tanh u_t when use_rmsnorm_residual=false)
  std::vector<float> u_inv_rms;    // [T]
  std::vector<float> log_z;        // [T]
  Tensor logits;                   // [T, V] if !low_ram_activations, else [0, 0]

  // Reusable single-step & backward scratch buffers (zero per-step heap allocations)
  std::vector<uint32_t> topk_sort_idx;
  std::vector<float> u_buf;
  std::vector<float> logits_buf;
  std::vector<float> probs_buf;
  std::vector<float> dh_next;
  std::vector<float> dh_cur;
  std::vector<float> dh_prev;
  std::vector<float> dm;
  std::vector<float> de;
  std::vector<float> d_pre_z;
  std::vector<float> d_pre_r;
  std::vector<float> d_rh;
  std::vector<float> d_pre_g;
  std::vector<float> du;
  std::vector<float> dpre_u;
  std::vector<float> dlogits;
  std::vector<float> dq;
  std::vector<float> dq_raw;
  std::vector<float> dc;
  std::vector<float> da;
  std::vector<float> c_buf;

  void prepare(uint32_t seq_len, const ModelConfig& model_cfg, bool low_ram = false);
};

struct StepScratch {
  std::vector<float> e;
  std::vector<float> c;
  std::vector<float> q;
  std::vector<float> scores;
  std::vector<uint32_t> topk_sort_idx;
  std::vector<uint32_t> topk_idx;
  std::vector<float> topk_weights;
  std::vector<float> m;
  std::vector<float> z;
  std::vector<float> r;
  std::vector<float> r_h;
  std::vector<float> g;
  std::vector<float> h_next;
  std::vector<float> u;
  std::vector<float> logits;
  std::vector<float> probs;

  // Sampling scratch buffers (zero per-token allocation in generator)
  std::vector<uint32_t> sample_indices;
  std::vector<double> sample_probs;

  // Direct-mapped 128-entry cache for token-only Int8 projections (Wz*e+bz, Wr*e+br, Wg*e+bg)
  static constexpr uint32_t kGateCacheSlots = 128U;
  uint64_t gate_cache_owner_id = 0;
  uint32_t gate_cache_dh = 0;
  std::vector<uint32_t> gate_cache_tags;
  std::vector<float> gate_cache_data;

  void prepare(const ModelConfig& cfg);
};

struct ForwardBackwardStats {
  double loss_sum = 0.0;
  uint64_t valid_tokens = 0;
  uint64_t top1_correct = 0;
  uint64_t top5_correct = 0;
};

class RasmModel {
 public:
  RasmModel() = default;
  explicit RasmModel(const ModelConfig& cfg);

  void configure(const ModelConfig& cfg);
  void init_weights(DeterministicRNG& rng);
  void zero_grads();

  const ModelConfig& config() const { return cfg_; }
  RasmParameters& params() { return params_; }
  const RasmParameters& params() const { return params_; }
  RasmParameters& grads() { return grads_; }
  const RasmParameters& grads() const { return grads_; }

  std::vector<ParamSlot> param_slots();
  std::vector<ParamSlot> const_param_slots() const;

  ParameterBreakdown compute_parameter_breakdown(uint32_t batch_size = 4,
                                                 uint32_t seq_len = 64,
                                                 bool compact_optimizer = true,
                                                 bool low_ram_activations = true) const;

  // Build row-wise symmetric int8 quantized weight cache (~4x lower inference weight RAM)
  Int8RasmWeights quantize_int8() const;

  // Forward pass over a sequence of length T <= cache.max_seq_len.
  void forward_sequence(const uint32_t* tokens, uint32_t seq_len, const float* h_init,
                        SequenceCache& cache, bool use_sse41, ThreadPool* pool = nullptr,
                        const std::vector<uint32_t>* fixed_topk_indices = nullptr,
                        bool low_ram_activations = false) const;

  // Backward pass (BPTT) accumulating gradients into grads_ scaled by loss_scale.
  void backward_sequence(const uint32_t* tokens, const uint32_t* targets, const uint8_t* masks,
                         uint32_t seq_len, float loss_scale, SequenceCache& cache,
                         ForwardBackwardStats& stats, bool use_sse41, ThreadPool* pool = nullptr,
                         float label_smoothing = 0.0f, bool compute_topk_acc = false);

  // Low-RAM streaming evaluation over a sequence using O(V) StepScratch (no [T, V] buffers).
  void evaluate_sequence(const uint32_t* tokens, const uint32_t* targets, const uint8_t* masks,
                         uint32_t seq_len, StepScratch& scratch, ForwardBackwardStats& stats,
                         bool use_sse41, ThreadPool* pool = nullptr,
                         const Int8RasmWeights* int8_weights = nullptr) const;

  // Single-token recurrent step for stateful inference (updates h_state in place).
  void step_inference(uint32_t token_id, std::vector<float>& h_state, StepScratch& scratch,
                      bool use_sse41, ThreadPool* pool = nullptr,
                      bool compute_probs = true, bool compute_logits = true) const;

  // Int8 quantized single-token recurrent step for minimal RAM/bandwidth inference.
  void step_inference_int8(const Int8RasmWeights& qw, uint32_t token_id,
                           std::vector<float>& h_state, StepScratch& scratch, bool use_sse41,
                           ThreadPool* pool = nullptr, bool compute_probs = true,
                           bool compute_logits = true) const;

 private:
  ModelConfig cfg_{};
  RasmParameters params_;
  RasmParameters grads_;
};

}  // namespace kenyacode
