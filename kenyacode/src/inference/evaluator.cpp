#include "inference/evaluator.hpp"

#include "checkpoint/checkpoint.hpp"
#include "core/math_ops.hpp"
#include "core/rng.hpp"
#include "core/thread_pool.hpp"
#include "dataset/dataset_pipeline.hpp"
#include "inference/generator.hpp"
#include "training/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

namespace kenyacode {

namespace {
void eval_split(const RasmModel& model, const std::string& bin_path, uint32_t seq_len,
                bool use_sse41, ThreadPool& pool, double& loss_out, double& ppl_out,
                double& top1_out, double& top5_out, double& tok_per_sec_out) {
  StreamingSequenceReader reader;
  std::string err;
  if (!reader.open(bin_path, seq_len, model.config().pad_id, err) ||
      reader.num_sequences() == 0) {
    return;
  }

  StepScratch scratch;
  SequenceBatch batch;
  ForwardBackwardStats stats;
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t batches = 0;
  while (batches < 32 && reader.read_batch(4, batch, false)) {
    for (uint32_t b = 0; b < batch.batch_size; ++b) {
      const size_t off = static_cast<size_t>(b) * batch.seq_len;
      model.evaluate_sequence(batch.inputs.data() + off, batch.targets.data() + off,
                              batch.masks.data() + off, batch.seq_len, scratch, stats, use_sse41,
                              &pool, nullptr);
    }
    ++batches;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  if (stats.valid_tokens > 0) {
    loss_out = stats.loss_sum / static_cast<double>(stats.valid_tokens);
    ppl_out = std::exp(std::min(loss_out, 20.0));
    top1_out = static_cast<double>(stats.top1_correct) / static_cast<double>(stats.valid_tokens);
    top5_out = static_cast<double>(stats.top5_correct) / static_cast<double>(stats.valid_tokens);
    tok_per_sec_out = sec > 0.0 ? static_cast<double>(stats.valid_tokens) / sec : 0.0;
  }
}

bool check_brackets_balanced(const std::string& s) {
  std::vector<char> stack;
  for (char c : s) {
    if (c == '(' || c == '{' || c == '[') {
      stack.push_back(c);
    } else if (c == ')' || c == '}' || c == ']') {
      if (stack.empty()) return false;
      char top = stack.back();
      if ((c == ')' && top != '(') || (c == '}' && top != '{') || (c == ']' && top != '[')) {
        return false;
      }
      stack.pop_back();
    }
  }
  return stack.empty();
}
}  // namespace

EvaluationMetrics evaluate_checkpoint(const std::string& ckpt_path,
                                      const std::string& tokenizer_path,
                                      const std::string& data_dir, uint32_t seq_len,
                                      uint32_t num_threads, bool use_sse41) {
  EvaluationMetrics m;
  ByteBPETokenizer tokenizer;
  if (!tokenizer.load(tokenizer_path, m.error)) return m;
  const TokenizerMetadata tok_meta = tokenizer.metadata();

  RasmModel model;
  CheckpointMetadata ckpt_meta;
  if (!load_checkpoint(ckpt_path, model, ckpt_meta, nullptr, nullptr, m.error, &tok_meta)) {
    return m;
  }

  ThreadPool pool(num_threads);
  double val_tps = 0.0, test_tps = 0.0;
  eval_split(model, (fs::path(data_dir) / "val.kcds").string(), seq_len, use_sse41, pool,
             m.val_loss, m.val_perplexity, m.val_top1_acc, m.val_top5_acc, val_tps);
  eval_split(model, (fs::path(data_dir) / "test.kcds").string(), seq_len, use_sse41, pool,
             m.test_loss, m.test_perplexity, m.test_top1_acc, m.test_top5_acc, test_tps);
  m.eval_tokens_per_sec = (val_tps > 0.0) ? val_tps : test_tps;

  // Controlled static programming & English generation diagnostics (no host execution of code)
  RasmGenerator gen(model, tokenizer);
  GenerationOptions gopts;
  gopts.max_new_tokens = 24;
  gopts.greedy = true;
  gopts.use_sse41 = use_sse41;
  gopts.num_threads = num_threads;

  const std::vector<std::string> code_prompts = {
      "function sumArray(items) {", "int binary_search(const int* arr, int n) {",
      "export function clamp(value: number) {"};
  uint32_t balanced_ok = 0;
  uint32_t printable_ok = 0;
  double total_gen_ms = 0.0;
  uint64_t total_gen_toks = 0;

  for (const auto& p : code_prompts) {
    auto r = gen.generate(p, gopts);
    total_gen_ms += r.elapsed_ms;
    total_gen_toks += r.prompt_token_count + r.generated_tokens.size();
    if (check_brackets_balanced(p + r.generated_text)) ++balanced_ok;
  }

  const std::vector<std::string> eng_prompts = {
      "A binary search algorithm works by",
      "Unit testing verifies that a function"};
  for (const auto& p : eng_prompts) {
    auto r = gen.generate(p, gopts);
    total_gen_ms += r.elapsed_ms;
    total_gen_toks += r.prompt_token_count + r.generated_tokens.size();
    bool has_ascii_words = false;
    for (unsigned char c : r.generated_text) {
      if (std::isalpha(c)) {
        has_ascii_words = true;
        break;
      }
    }
    if (has_ascii_words) ++printable_ok;
  }

  m.code_syntax_balance_rate =
      static_cast<double>(balanced_ok) / static_cast<double>(code_prompts.size());
  m.code_completion_acc = m.test_top1_acc > 0.0 ? m.test_top1_acc : m.val_top1_acc;
  m.english_coherence_score =
      static_cast<double>(printable_ok) / static_cast<double>(eng_prompts.size());
  m.inference_ms_per_token =
      total_gen_toks > 0 ? total_gen_ms / static_cast<double>(total_gen_toks) : 0.0;
  m.peak_rss_mb = get_peak_rss_mb();
  m.success = true;
  return m;
}

std::vector<AblationResult> run_ablation_suite(const std::string& data_dir,
                                               const std::string& tokenizer_path,
                                               uint32_t max_steps, uint32_t num_threads) {
  ByteBPETokenizer tok;
  std::string err;
  uint32_t vocab_sz = 512;
  if (tok.load(tokenizer_path, err)) {
    vocab_sz = tok.vocab_size();
  }

  struct SuiteSpec {
    std::string name;
    MemoryMode mode;
    uint32_t slots;
    uint32_t top_k;
  };
  const std::vector<SuiteSpec> specs = {
      {"Exp A: Recurrent-Only", MemoryMode::None, 0, 0},
      {"Exp B: Dense Memory", MemoryMode::Dense, 32, 32},
      {"Exp C: Sparse Top-4", MemoryMode::SparseTopK, 32, 4},
      {"Exp D: Sparse Top-8", MemoryMode::SparseTopK, 32, 8},
  };

  std::vector<AblationResult> results;
  for (size_t idx = 0; idx < specs.size(); ++idx) {
    ExperimentConfig cfg;
    cfg.name = specs[idx].name;
    cfg.model.vocab_size = vocab_sz;
    cfg.model.embed_dim = 64;
    cfg.model.hidden_dim = 96;
    cfg.model.recurrent_layers = 1;
    cfg.model.memory_slots = specs[idx].slots;
    cfg.model.key_dim = 24;
    cfg.model.value_dim = 24;
    cfg.model.top_k = specs[idx].top_k;
    cfg.model.memory_mode = specs[idx].mode;

    cfg.training.batch_size = 4;
    cfg.training.seq_len = 48;
    cfg.training.grad_accum_steps = 2;
    cfg.training.max_steps = max_steps;
    cfg.training.warmup_steps = std::max<uint32_t>(2, max_steps / 6);
    cfg.training.eval_interval = max_steps;
    cfg.training.checkpoint_interval = max_steps;
    cfg.training.learning_rate = 0.001f;
    cfg.training.min_learning_rate = 0.0001f;
    cfg.training.seed = 42;
    cfg.training.num_threads = num_threads;
    cfg.training.use_sse41 = true;

    const std::string run_dir =
        (fs::path(data_dir) / ("ablation_tmp_" + std::to_string(idx))).string();
    TrainResult tr = run_training(cfg, data_dir, tokenizer_path, run_dir, "", true);

    RasmModel tmp_model(cfg.model);
    auto bd = tmp_model.compute_parameter_breakdown(cfg.training.batch_size, cfg.training.seq_len);

    AblationResult ar;
    ar.experiment_name = specs[idx].name;
    ar.memory_mode = memory_mode_to_string(specs[idx].mode);
    ar.top_k = specs[idx].top_k;
    ar.total_params = bd.total_params;
    ar.final_train_loss = tr.final_train_loss;
    ar.val_loss = tr.final_val_loss;
    ar.val_perplexity = tr.final_val_perplexity;
    ar.val_top1_acc = tr.final_val_top1;
    ar.val_top5_acc = tr.final_val_top5;
    ar.train_time_sec = tr.total_time_sec;
    ar.peak_rss_mb = tr.peak_rss_mb;
    ar.acc_per_100k_params =
        bd.total_params > 0 ? (ar.val_top1_acc / (static_cast<double>(bd.total_params) / 100000.0))
                            : 0.0;
    ar.acc_per_train_sec = tr.total_time_sec > 0.0 ? (ar.val_top1_acc / tr.total_time_sec) : 0.0;

    // Measure inference throughput on trained checkpoint
    if (tr.success && fs::exists(tr.latest_checkpoint)) {
      RasmModel loaded;
      CheckpointMetadata cm;
      std::string lerr;
      if (load_checkpoint(tr.latest_checkpoint, loaded, cm, nullptr, nullptr, lerr)) {
        RasmGenerator gen(loaded, tok);
        GenerationOptions go;
        go.max_new_tokens = 32;
        go.greedy = true;
        go.num_threads = num_threads;
        auto gr = gen.generate("function test(x) {", go);
        ar.inference_tok_per_sec = gr.tokens_per_sec;
      }
    }
    std::error_code ec;
    fs::remove_all(run_dir, ec);
    results.push_back(ar);
  }
  return results;
}

KernelBenchResult run_cpu_benchmarks(uint32_t iters, uint32_t threads) {
  KernelBenchResult b;
  b.sse41_supported = cpu_supports_sse41();
  b.threads = threads;

  const uint32_t rows = 512;
  const uint32_t cols = 192;
  DeterministicRNG rng(99);
  std::vector<float> W(static_cast<size_t>(rows) * cols);
  std::vector<float> x(cols);
  std::vector<float> bias(rows, 0.01f);
  std::vector<float> y_scalar(rows, 0.0f);
  std::vector<float> y_sse(rows, 0.0f);

  for (float& v : W) v = rng.normal(0.0f, 0.1f);
  for (float& v : x) v = rng.normal(0.0f, 0.1f);

  // Dot benchmark
  float acc_scalar = 0.0f;
  auto t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < iters * 200; ++it) {
    acc_scalar += dot_scalar(W.data(), x.data(), cols);
  }
  auto t1 = std::chrono::steady_clock::now();
  b.scalar_dot_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  float acc_sse = 0.0f;
  t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < iters * 200; ++it) {
    acc_sse += dot_sse41(W.data(), x.data(), cols);
  }
  t1 = std::chrono::steady_clock::now();
  b.sse41_dot_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  volatile float sink = acc_scalar + acc_sse;
  (void)sink;

  // Matvec benchmark
  t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < iters * 20; ++it) {
    matvec_add_scalar(W.data(), x.data(), bias.data(), y_scalar.data(), rows, cols);
  }
  t1 = std::chrono::steady_clock::now();
  b.scalar_matvec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < iters * 20; ++it) {
    matvec_add_sse41(W.data(), x.data(), bias.data(), y_sse.data(), rows, cols);
  }
  t1 = std::chrono::steady_clock::now();
  b.sse41_matvec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  for (uint32_t i = 0; i < rows; ++i) {
    b.max_numerical_diff = std::max(b.max_numerical_diff, std::fabs(y_scalar[i] - y_sse[i]));
  }

  // Full RASM forward sequence throughput comparison (scalar vs SSE4.1)
  ModelConfig mcfg;
  mcfg.vocab_size = 2048;
  mcfg.embed_dim = 128;
  mcfg.hidden_dim = 192;
  mcfg.memory_slots = 128;
  mcfg.key_dim = 48;
  mcfg.value_dim = 48;
  mcfg.top_k = 4;

  RasmModel model(mcfg);
  model.init_weights(rng);
  SequenceCache cache;
  std::vector<uint32_t> tokens(32);
  for (uint32_t i = 0; i < 32; ++i) tokens[i] = (i * 17 + 3) % mcfg.vocab_size;
  ThreadPool pool(threads);

  const uint32_t seq_iters = std::max<uint32_t>(4, iters / 5);
  t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < seq_iters; ++it) {
    model.forward_sequence(tokens.data(), 32, nullptr, cache, false, &pool);
  }
  t1 = std::chrono::steady_clock::now();
  double scalar_sec = std::chrono::duration<double>(t1 - t0).count();
  b.scalar_forward_tok_s = scalar_sec > 0.0 ? (seq_iters * 32.0 / scalar_sec) : 0.0;

  t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < seq_iters; ++it) {
    model.forward_sequence(tokens.data(), 32, nullptr, cache, true, &pool);
  }
  t1 = std::chrono::steady_clock::now();
  double sse_sec = std::chrono::duration<double>(t1 - t0).count();
  b.sse41_forward_tok_s = sse_sec > 0.0 ? (seq_iters * 32.0 / sse_sec) : 0.0;

  return b;
}

}  // namespace kenyacode
