#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kenyacode {

enum class MemoryMode : uint8_t {
  None = 0,
  Dense = 1,
  SparseTopK = 2
};

inline const char* memory_mode_to_string(MemoryMode mode) {
  switch (mode) {
    case MemoryMode::None: return "none";
    case MemoryMode::Dense: return "dense";
    case MemoryMode::SparseTopK: return "sparse_topk";
  }
  return "sparse_topk";
}

inline MemoryMode memory_mode_from_string(const std::string& s) {
  if (s == "none" || s == "recurrent_only") return MemoryMode::None;
  if (s == "dense") return MemoryMode::Dense;
  return MemoryMode::SparseTopK;
}

struct ModelConfig {
  uint32_t vocab_size = 8192;
  uint32_t embed_dim = 128;
  uint32_t hidden_dim = 192;
  uint32_t recurrent_layers = 1;
  uint32_t memory_slots = 128;
  uint32_t key_dim = 48;
  uint32_t value_dim = 48;
  uint32_t top_k = 4;
  MemoryMode memory_mode = MemoryMode::SparseTopK;
  float retrieval_temperature = 1.0f;
  bool tied_embeddings = true;
  bool use_rmsnorm_residual = true;
  uint32_t pad_id = 0;
  uint32_t bos_id = 1;
  uint32_t eos_id = 2;

  bool memory_enabled() const {
    return memory_mode != MemoryMode::None && memory_slots > 0;
  }

  uint32_t effective_top_k() const {
    if (!memory_enabled()) return 0;
    if (memory_mode == MemoryMode::Dense) return memory_slots;
    return top_k < memory_slots ? top_k : memory_slots;
  }
};

struct TrainingConfig {
  uint32_t batch_size = 4;
  uint32_t seq_len = 64;
  uint32_t grad_accum_steps = 4;
  uint32_t max_steps = 500;
  uint32_t warmup_steps = 40;
  uint32_t eval_interval = 50;
  uint32_t checkpoint_interval = 100;
  float learning_rate = 0.0003f;
  float min_learning_rate = 0.00003f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float epsilon = 1e-8f;
  float weight_decay = 0.01f;
  float grad_clip_norm = 1.0f;
  float label_smoothing = 0.05f;
  uint64_t seed = 42;
  uint32_t num_threads = 2;
  bool use_sse41 = true;
  bool compact_optimizer = true;     // BF16-packed AdamW m & v states (50% optimizer RAM reduction)
  bool low_ram_activations = true;   // Single-row logit recompute in backward (>85% activation RAM reduction)
};

struct ExperimentConfig {
  std::string name = "kenyacode_base_rasm";
  ModelConfig model;
  TrainingConfig training;
};

struct ComponentParamCount {
  std::string component;
  std::string shape_desc;
  uint64_t params = 0;
  uint64_t bytes_fp32 = 0;
};

struct ParameterBreakdown {
  std::vector<ComponentParamCount> components;
  uint64_t embedding_params = 0;
  uint64_t recurrent_params = 0;
  uint64_t memory_params = 0;
  uint64_t output_params = 0;
  uint64_t total_params = 0;

  uint64_t weight_bytes = 0;
  uint64_t gradient_bytes = 0;
  uint64_t optimizer_state_bytes = 0;
  uint64_t activation_bytes_per_seq = 0;
  uint64_t batch_activation_bytes = 0;
  uint64_t total_estimated_ram_bytes = 0;
  uint64_t inference_int8_bytes = 0;
};

}  // namespace kenyacode
