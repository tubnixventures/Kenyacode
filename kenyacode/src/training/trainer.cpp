#include "training/trainer.hpp"

#include "checkpoint/checkpoint.hpp"
#include "core/thread_pool.hpp"
#include "dataset/dataset_pipeline.hpp"
#include "training/adamw.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>

#include <sys/resource.h>

namespace fs = std::filesystem;

namespace kenyacode {

namespace {
std::atomic<bool> g_stop_requested{false};

void handle_sigint(int) {
  g_stop_requested.store(true);
}
}  // namespace

double get_current_rss_mb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      size_t pos = 6;
      while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
      try {
        double kb = std::stod(line.substr(pos));
        if (kb > 0.0) return kb / 1024.0;
      } catch (...) {
      }
    }
  }
  return get_peak_rss_mb();
}

double get_peak_rss_mb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  double rss_kb = 0.0;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0 || line.rfind("VmRSS:", 0) == 0) {
      size_t pos = 6;
      while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
      double kb = 0.0;
      try {
        kb = std::stod(line.substr(pos));
      } catch (...) {
        kb = 0.0;
      }
      if (line.rfind("VmHWM:", 0) == 0 && kb > 0.0) return kb / 1024.0;
      if (kb > rss_kb) rss_kb = kb;
    }
  }
  if (rss_kb > 0.0) return rss_kb / 1024.0;
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
  }
  return 0.0;
}

TrainResult run_training(const ExperimentConfig& cfg_in, const std::string& data_dir,
                         const std::string& tokenizer_path, const std::string& out_dir,
                         const std::string& resume_ckpt, bool quiet) {
  TrainResult res;
  g_stop_requested.store(false);
  auto prev_sigint = std::signal(SIGINT, handle_sigint);
  auto prev_sigterm = std::signal(SIGTERM, handle_sigint);

  ExperimentConfig cfg = cfg_in;

  ByteBPETokenizer tokenizer;
  if (!tokenizer_path.empty()) {
    if (!tokenizer.load(tokenizer_path, res.error)) {
      std::signal(SIGINT, prev_sigint);
      std::signal(SIGTERM, prev_sigterm);
      return res;
    }
    cfg.model.vocab_size = tokenizer.vocab_size();
  }
  const TokenizerMetadata tok_meta = tokenizer.metadata();

  StreamingSequenceReader train_reader;
  if (!train_reader.open((fs::path(data_dir) / "train.kcds").string(), cfg.training.seq_len,
                         cfg.model.pad_id, res.error)) {
    std::signal(SIGINT, prev_sigint);
    std::signal(SIGTERM, prev_sigterm);
    return res;
  }

  StreamingSequenceReader val_reader;
  std::string val_err;
  const bool has_val = val_reader.open((fs::path(data_dir) / "val.kcds").string(),
                                       cfg.training.seq_len, cfg.model.pad_id, val_err) &&
                       val_reader.num_sequences() > 0;

  RasmModel model(cfg.model);
  DeterministicRNG rng(cfg.training.seed);
  AdamWOptimizer optimizer;
  optimizer.init(model, cfg.training);

  uint64_t start_step = 0;
  uint64_t tokens_seen = 0;
  float best_val_loss = 1e9f;

  if (!resume_ckpt.empty()) {
    CheckpointMetadata ckpt_meta;
    RNGState rng_state{};
    if (!load_checkpoint(resume_ckpt, model, ckpt_meta, &optimizer, &rng_state, res.error,
                         tokenizer_path.empty() ? nullptr : &tok_meta)) {
      std::signal(SIGINT, prev_sigint);
      std::signal(SIGTERM, prev_sigterm);
      return res;
    }
    cfg.model = ckpt_meta.model_config;
    optimizer.set_config(cfg.training);
    start_step = ckpt_meta.step;
    tokens_seen = ckpt_meta.tokens_seen;
    best_val_loss = ckpt_meta.best_val_loss;
    if (ckpt_meta.has_rng_state) rng.set_state(rng_state);
  } else {
    model.init_weights(rng);
  }

  std::error_code ec;
  fs::create_directories(out_dir, ec);
  res.latest_checkpoint = (fs::path(out_dir) / "latest.kc").string();
  res.best_checkpoint = (fs::path(out_dir) / "best.kc").string();

  std::ofstream metrics_log((fs::path(out_dir) / "metrics.jsonl").string(),
                            resume_ckpt.empty() ? std::ios::trunc : std::ios::app);

  ThreadPool pool(cfg.training.num_threads);
  SequenceCache cache;
  StepScratch eval_scratch;
  SequenceBatch batch;

  auto run_validation = [&](double& val_loss, double& val_ppl, double& val_top1,
                            double& val_top5) {
    if (!has_val) {
      val_loss = -1.0;
      val_ppl = -1.0;
      val_top1 = -1.0;
      val_top5 = -1.0;
      return;
    }
    val_reader.reset();
    ForwardBackwardStats vstats;
    SequenceBatch vbatch;
    uint32_t eval_batches = 0;
    const uint32_t max_eval_batches = 8;
    while (eval_batches < max_eval_batches &&
           val_reader.read_batch(cfg.training.batch_size, vbatch, false)) {
      for (uint32_t b = 0; b < vbatch.batch_size; ++b) {
        const size_t off = static_cast<size_t>(b) * vbatch.seq_len;
        model.evaluate_sequence(vbatch.inputs.data() + off, vbatch.targets.data() + off,
                                vbatch.masks.data() + off, vbatch.seq_len, eval_scratch, vstats,
                                cfg.training.use_sse41, &pool, nullptr);
      }
      ++eval_batches;
    }
    if (vstats.valid_tokens > 0) {
      val_loss = vstats.loss_sum / static_cast<double>(vstats.valid_tokens);
      val_ppl = std::exp(std::min(val_loss, 20.0));
      val_top1 = static_cast<double>(vstats.top1_correct) / static_cast<double>(vstats.valid_tokens);
      val_top5 = static_cast<double>(vstats.top5_correct) / static_cast<double>(vstats.valid_tokens);
    }
  };

  const auto t_train_start = std::chrono::steady_clock::now();
  const uint32_t accum_steps = std::max<uint32_t>(1, cfg.training.grad_accum_steps);
  uint64_t initial_tokens = tokens_seen;

  for (uint64_t step = start_step; step < cfg.training.max_steps; ++step) {
    if (g_stop_requested.load()) {
      break;
    }

    const auto t_step_start = std::chrono::steady_clock::now();
    model.zero_grads();
    ForwardBackwardStats step_stats;

    for (uint32_t acc = 0; acc < accum_steps; ++acc) {
      if (!train_reader.read_shuffled_batch(cfg.training.batch_size, rng, batch)) {
        res.error = "Failed reading training batch";
        std::signal(SIGINT, prev_sigint);
        std::signal(SIGTERM, prev_sigterm);
        return res;
      }
      for (uint32_t b = 0; b < batch.batch_size; ++b) {
        const size_t off = static_cast<size_t>(b) * batch.seq_len;
        model.forward_sequence(batch.inputs.data() + off, batch.seq_len, nullptr, cache,
                               cfg.training.use_sse41, &pool, nullptr,
                               cfg.training.low_ram_activations);
        model.backward_sequence(batch.inputs.data() + off, batch.targets.data() + off,
                                batch.masks.data() + off, batch.seq_len, 1.0f, cache, step_stats,
                                cfg.training.use_sse41, &pool, cfg.training.label_smoothing, false);
      }
    }

    if (step_stats.valid_tokens == 0) continue;

    // Normalize accumulated gradients by total valid tokens in this optimization step
    const float inv_valid = 1.0f / static_cast<float>(step_stats.valid_tokens);
    for (auto& slot : model.param_slots()) {
      float* g = slot.grad->data();
      const size_t n = slot.grad->size();
      for (size_t i = 0; i < n; ++i) g[i] *= inv_valid;
    }

    const float lr = optimizer.compute_lr(static_cast<uint32_t>(step));
    float grad_norm = 0.0f;
    if (!optimizer.step(model, lr, grad_norm)) {
      res.error = "Numerical instability detected (NaN/Inf) at step " + std::to_string(step);
      std::signal(SIGINT, prev_sigint);
      std::signal(SIGTERM, prev_sigterm);
      return res;
    }

    tokens_seen += step_stats.valid_tokens;
    const auto t_step_end = std::chrono::steady_clock::now();
    const double step_sec = std::chrono::duration<double>(t_step_end - t_step_start).count();

    TrainStepRecord rec;
    rec.step = step + 1;
    rec.lr = lr;
    rec.train_loss =
        static_cast<float>(step_stats.loss_sum / static_cast<double>(step_stats.valid_tokens));
    rec.grad_norm = grad_norm;
    rec.tokens_per_sec =
        step_sec > 0.0 ? static_cast<double>(step_stats.valid_tokens) / step_sec : 0.0;
    rec.current_rss_mb = get_current_rss_mb();
    rec.peak_rss_mb = get_peak_rss_mb();

    const bool do_eval = ((step + 1) % std::max<uint32_t>(1, cfg.training.eval_interval) == 0) ||
                         (step + 1 == cfg.training.max_steps);
    if (do_eval) {
      run_validation(rec.val_loss, rec.val_perplexity, rec.val_top1, rec.val_top5);
      if (rec.val_loss >= 0.0 && static_cast<float>(rec.val_loss) < best_val_loss) {
        best_val_loss = static_cast<float>(rec.val_loss);
        CheckpointMetadata ckpt;
        ckpt.step = step + 1;
        ckpt.tokens_seen = tokens_seen;
        ckpt.best_val_loss = best_val_loss;
        RNGState rst = rng.state();
        std::string ckpt_err;
        save_checkpoint(res.best_checkpoint, model, tok_meta, ckpt, &optimizer, &rst, ckpt_err);
      }
      res.final_val_loss = rec.val_loss;
      res.final_val_perplexity = rec.val_perplexity;
      res.final_val_top1 = rec.val_top1;
      res.final_val_top5 = rec.val_top5;
    }

    const bool do_ckpt =
        ((step + 1) % std::max<uint32_t>(1, cfg.training.checkpoint_interval) == 0) ||
        (step + 1 == cfg.training.max_steps) || g_stop_requested.load();
    if (do_ckpt) {
      CheckpointMetadata ckpt;
      ckpt.step = step + 1;
      ckpt.tokens_seen = tokens_seen;
      ckpt.best_val_loss = best_val_loss;
      RNGState rst = rng.state();
      std::string ckpt_err;
      if (!save_checkpoint(res.latest_checkpoint, model, tok_meta, ckpt, &optimizer, &rst,
                           ckpt_err)) {
        res.error = ckpt_err;
        std::signal(SIGINT, prev_sigint);
        std::signal(SIGTERM, prev_sigterm);
        return res;
      }
    }

    if (metrics_log.is_open()) {
      metrics_log << "{\"step\":" << rec.step << ",\"lr\":" << rec.lr
                  << ",\"train_loss\":" << rec.train_loss << ",\"grad_norm\":" << rec.grad_norm
                  << ",\"tokens_per_sec\":" << rec.tokens_per_sec
                  << ",\"val_loss\":" << rec.val_loss << ",\"val_perplexity\":" << rec.val_perplexity
                  << ",\"val_top1\":" << rec.val_top1 << ",\"val_top5\":" << rec.val_top5
                  << ",\"rss_mb\":" << rec.current_rss_mb
                  << ",\"peak_rss_mb\":" << rec.peak_rss_mb << "}" << std::endl;
    }

    const bool log_step = (cfg.training.max_steps <= 120) || ((step + 1) == 1) ||
                          ((step + 1) % 5 == 0) || do_eval;
    if (!quiet && log_step) {
      std::cout << "step=" << rec.step << "/" << cfg.training.max_steps
                << " loss=" << rec.train_loss << " lr=" << rec.lr << " gnorm=" << rec.grad_norm
                << " tok/s=" << rec.tokens_per_sec << " rss_mb=" << rec.current_rss_mb
                << " peak_rss_mb=" << rec.peak_rss_mb;
      if (rec.val_loss >= 0.0) {
        std::cout << " val_loss=" << rec.val_loss << " val_ppl=" << rec.val_perplexity
                  << " top1=" << rec.val_top1;
      }
      std::cout << std::endl;
    }

    res.final_step = step + 1;
    res.final_train_loss = rec.train_loss;
    res.history.push_back(rec);
  }

  const auto t_train_end = std::chrono::steady_clock::now();
  res.total_time_sec = std::chrono::duration<double>(t_train_end - t_train_start).count();
  res.tokens_seen = tokens_seen;
  const uint64_t new_tokens = tokens_seen - initial_tokens;
  res.avg_tokens_per_sec =
      res.total_time_sec > 0.0 ? static_cast<double>(new_tokens) / res.total_time_sec : 0.0;
  res.best_val_loss = best_val_loss;
  res.peak_rss_mb = get_peak_rss_mb();
  res.success = true;

  std::signal(SIGINT, prev_sigint);
  std::signal(SIGTERM, prev_sigterm);
  return res;
}

}  // namespace kenyacode
