#include "checkpoint/checkpoint.hpp"
#include "core/rng.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace kenyacode;

static void test_roundtrip(bool compact_opt) {
  ModelConfig cfg;
  cfg.vocab_size = 64;
  cfg.embed_dim = 16;
  cfg.hidden_dim = 24;
  cfg.memory_slots = 16;
  cfg.key_dim = 8;
  cfg.value_dim = 8;
  cfg.top_k = 4;

  RasmModel model(cfg);
  DeterministicRNG rng(777);
  model.init_weights(rng);

  TrainingConfig tcfg;
  tcfg.compact_optimizer = compact_opt;
  AdamWOptimizer opt;
  opt.init(model, tcfg);
  opt.set_step_count(12);
  if (compact_opt) {
    opt.m_bf16_states()[0][0] = f32_to_bf16(0.125f);
    opt.v_bf16_states()[0][0] = f32_to_bf16(0.0625f);
  } else {
    opt.m_states()[0][0] = 0.125f;
    opt.v_states()[0][0] = 0.0625f;
  }

  TokenizerMetadata tmeta{1, 64, 10, 0x12345678U};
  CheckpointMetadata cmeta;
  cmeta.step = 12;
  cmeta.tokens_seen = 4096;
  cmeta.best_val_loss = 2.34f;

  RNGState rst = rng.state();
  const std::string ckpt_path = "/tmp/kenyacode_test_ckpt.kc";
  std::string err;
  assert(save_checkpoint(ckpt_path, model, tmeta, cmeta, &opt, &rst, err));

  // 1. Valid load roundtrip
  RasmModel loaded;
  CheckpointMetadata loaded_meta;
  AdamWOptimizer loaded_opt;
  RNGState loaded_rng{};
  assert(load_checkpoint(ckpt_path, loaded, loaded_meta, &loaded_opt, &loaded_rng, err, &tmeta));
  assert(loaded_meta.step == 12);
  assert(loaded_meta.tokens_seen == 4096);
  assert(std::fabs(loaded.params().E[0] - model.params().E[0]) < 1e-7f);
  assert(loaded_opt.step_count() == 12);
  assert(loaded_opt.is_compact() == compact_opt);
  if (compact_opt) {
    assert(std::fabs(bf16_to_f32(loaded_opt.m_bf16_states()[0][0]) - 0.125f) < 1e-3f);
    assert(std::fabs(bf16_to_f32(loaded_opt.v_bf16_states()[0][0]) - 0.0625f) < 1e-3f);
  } else {
    assert(std::fabs(loaded_opt.m_states()[0][0] - 0.125f) < 1e-7f);
  }
  assert(loaded_rng.s0 == rst.s0 && loaded_rng.s1 == rst.s1);

  // 2. Incompatible tokenizer rejection
  TokenizerMetadata bad_tmeta{1, 128, 10, 0x12345678U};
  assert(!load_checkpoint(ckpt_path, loaded, loaded_meta, nullptr, nullptr, err, &bad_tmeta));

  // 3. Corruption detection via single-byte flip
  {
    std::fstream f(ckpt_path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(32);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x5A;
    f.seekp(32);
    f.write(&b, 1);
    f.flush();
  }
  assert(!load_checkpoint(ckpt_path, loaded, loaded_meta, nullptr, nullptr, err, &tmeta));

  std::filesystem::remove(ckpt_path);
}

int main() {
  test_roundtrip(true);
  test_roundtrip(false);
  std::cout << "test_checkpoint passed (BF16 compact + FP32 modes)\n";
  return 0;
}
