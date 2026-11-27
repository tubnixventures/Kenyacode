#pragma once

#include "core/types.hpp"
#include "model/rasm_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace kenyacode {

struct EvaluationMetrics {
  bool success = false;
  std::string error;

  double val_loss = 0.0;
  double val_perplexity = 0.0;
  double val_top1_acc = 0.0;
  double val_top5_acc = 0.0;

  double test_loss = 0.0;
  double test_perplexity = 0.0;
  double test_top1_acc = 0.0;
  double test_top5_acc = 0.0;

  double code_syntax_balance_rate = 0.0;
  double code_completion_acc = 0.0;
  double english_coherence_score = 0.0;

  double eval_tokens_per_sec = 0.0;
  double inference_ms_per_token = 0.0;
  double peak_rss_mb = 0.0;
};

struct AblationResult {
  std::string experiment_name;
  std::string memory_mode;
  uint32_t top_k = 0;
  uint64_t total_params = 0;
  double final_train_loss = 0.0;
  double val_loss = 0.0;
  double val_perplexity = 0.0;
  double val_top1_acc = 0.0;
  double val_top5_acc = 0.0;
  double acc_per_100k_params = 0.0;
  double acc_per_train_sec = 0.0;
  double train_time_sec = 0.0;
  double inference_tok_per_sec = 0.0;
  double peak_rss_mb = 0.0;
};

struct KernelBenchResult {
  bool sse41_supported = false;
  uint32_t threads = 2;
  double scalar_dot_ms = 0.0;
  double sse41_dot_ms = 0.0;
  double scalar_matvec_ms = 0.0;
  double sse41_matvec_ms = 0.0;
  double scalar_forward_tok_s = 0.0;
  double sse41_forward_tok_s = 0.0;
  float max_numerical_diff = 0.0f;
};

EvaluationMetrics evaluate_checkpoint(const std::string& ckpt_path,
                                      const std::string& tokenizer_path,
                                      const std::string& data_dir, uint32_t seq_len = 64,
                                      uint32_t num_threads = 2, bool use_sse41 = true);

std::vector<AblationResult> run_ablation_suite(const std::string& data_dir,
                                               const std::string& tokenizer_path,
                                               uint32_t max_steps = 30, uint32_t num_threads = 2);

KernelBenchResult run_cpu_benchmarks(uint32_t iters = 50, uint32_t threads = 2);

}  // namespace kenyacode
