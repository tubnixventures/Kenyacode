#pragma once

#include "core/rng.hpp"
#include "core/types.hpp"
#include "model/rasm_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace kenyacode {

struct TrainStepRecord {
  uint64_t step = 0;
  float lr = 0.0f;
  float train_loss = 0.0f;
  float grad_norm = 0.0f;
  double tokens_per_sec = 0.0;
  double val_loss = -1.0;
  double val_perplexity = -1.0;
  double val_top1 = -1.0;
  double val_top5 = -1.0;
  double current_rss_mb = 0.0;
  double peak_rss_mb = 0.0;
};

struct TrainResult {
  bool success = false;
  std::string error;
  uint64_t final_step = 0;
  uint64_t tokens_seen = 0;
  double total_time_sec = 0.0;
  double avg_tokens_per_sec = 0.0;
  double final_train_loss = 0.0;
  double best_val_loss = 1e9;
  double final_val_loss = 0.0;
  double final_val_perplexity = 0.0;
  double final_val_top1 = 0.0;
  double final_val_top5 = 0.0;
  double peak_rss_mb = 0.0;
  std::string latest_checkpoint;
  std::string best_checkpoint;
  std::vector<TrainStepRecord> history;
};

double get_current_rss_mb();
double get_peak_rss_mb();

TrainResult run_training(const ExperimentConfig& cfg, const std::string& data_dir,
                         const std::string& tokenizer_path, const std::string& out_dir,
                         const std::string& resume_ckpt = "", bool quiet = false);

}  // namespace kenyacode
