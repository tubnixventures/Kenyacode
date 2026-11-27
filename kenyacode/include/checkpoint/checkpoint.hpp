#pragma once

#include "core/rng.hpp"
#include "core/types.hpp"
#include "model/rasm_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "training/adamw.hpp"

#include <cstdint>
#include <string>

namespace kenyacode {

struct CheckpointMetadata {
  uint32_t format_version = 1;
  uint64_t step = 0;
  uint64_t epoch = 0;
  uint64_t tokens_seen = 0;
  float best_val_loss = 1e9f;
  bool has_optimizer_state = false;
  bool has_rng_state = false;
  TokenizerMetadata tokenizer_meta{};
  ModelConfig model_config{};
};

bool save_checkpoint(const std::string& path, const RasmModel& model,
                     const TokenizerMetadata& tok_meta, const CheckpointMetadata& ckpt_meta,
                     const AdamWOptimizer* optimizer, const RNGState* rng_state, std::string& err);

bool load_checkpoint(const std::string& path, RasmModel& model, CheckpointMetadata& ckpt_meta_out,
                     AdamWOptimizer* optimizer_out, RNGState* rng_state_out, std::string& err,
                     const TokenizerMetadata* expected_tok = nullptr);

bool inspect_checkpoint(const std::string& path, CheckpointMetadata& ckpt_meta_out, std::string& err);

}  // namespace kenyacode
