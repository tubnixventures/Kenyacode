#include "checkpoint/checkpoint.hpp"
#include "core/config.hpp"
#include "core/math_ops.hpp"
#include "core/types.hpp"
#include "dataset/dataset_pipeline.hpp"
#include "inference/evaluator.hpp"
#include "inference/generator.hpp"
#include "model/rasm_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "training/grad_check.hpp"
#include "training/trainer.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace kenyacode;

namespace {

void print_usage() {
  std::cout << "KenyaCode (RASM — Recurrent Associative Sparse Model) CLI\n\n"
            << "Usage:\n"
            << "  kenyacode inspect [--config <path>] [--checkpoint <path>] [--json]\n"
            << "  kenyacode tokenizer train --data <dir> --out <path.kctok> [--vocab-size 8192] [--json]\n"
            << "  kenyacode tokenizer encode --tokenizer <path.kctok> --text <str> [--json]\n"
            << "  kenyacode tokenizer decode --tokenizer <path.kctok> --ids <1,2,3> [--json]\n"
            << "  kenyacode dataset prepare --input <dir> --out <dir> --tokenizer <path.kctok> [--seq-len 64] [--json]\n"
            << "  kenyacode train --config <path.json> --data <dir> --tokenizer <path.kctok> [--out-dir <dir>] [--resume <ckpt>] [--json]\n"
            << "  kenyacode evaluate --checkpoint <ckpt> --tokenizer <path.kctok> --data <dir> [--seq-len 64] [--json]\n"
            << "  kenyacode generate --checkpoint <ckpt> --tokenizer <path.kctok> --prompt <str> [--max-tokens 64] [--temp 0.8] [--top-k 20] [--greedy] [--json]\n"
            << "  kenyacode gradcheck [--mode sparse_topk|dense|none] [--json]\n"
            << "  kenyacode ablate --data <dir> --tokenizer <path.kctok> [--steps 30] [--threads 2] [--json]\n"
            << "  kenyacode bench [--iters 50] [--threads 2] [--json]\n";
}

bool has_flag(const std::vector<std::string>& args, const std::string& flag) {
  for (const auto& a : args) {
    if (a == flag) return true;
  }
  return false;
}

std::string get_arg(const std::vector<std::string>& args, const std::string& key,
                    const std::string& def = "") {
  for (size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] == key) return args[i + 1];
  }
  return def;
}

uint32_t get_u32(const std::vector<std::string>& args, const std::string& key, uint32_t def) {
  std::string v = get_arg(args, key);
  if (v.empty()) return def;
  return static_cast<uint32_t>(std::stoul(v));
}

float get_f32(const std::vector<std::string>& args, const std::string& key, float def) {
  std::string v = get_arg(args, key);
  if (v.empty()) return def;
  return std::stof(v);
}

int cmd_inspect(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const std::string ckpt_path = get_arg(args, "--checkpoint");
  const std::string cfg_path = get_arg(args, "--config", "configs/base.json");

  ExperimentConfig cfg;
  CheckpointMetadata ckpt_meta;
  bool from_ckpt = false;

  if (!ckpt_path.empty()) {
    std::string err;
    if (!inspect_checkpoint(ckpt_path, ckpt_meta, err)) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
    cfg.model = ckpt_meta.model_config;
    from_ckpt = true;
  } else {
    std::string err;
    if (!load_experiment_config(cfg_path, cfg, err)) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
  }

  RasmModel model(cfg.model);
  auto bd = model.compute_parameter_breakdown(cfg.training.batch_size, cfg.training.seq_len,
                                              cfg.training.compact_optimizer,
                                              cfg.training.low_ram_activations);

  if (json_out) {
    std::cout << "{\n"
              << "  \"name\": \"" << json_escape(cfg.name) << "\",\n"
              << "  \"from_checkpoint\": " << (from_ckpt ? "true" : "false") << ",\n"
              << "  \"sse41_supported\": " << (cpu_supports_sse41() ? "true" : "false") << ",\n"
              << "  \"model\": {\n"
              << "    \"vocab_size\": " << cfg.model.vocab_size << ",\n"
              << "    \"embed_dim\": " << cfg.model.embed_dim << ",\n"
              << "    \"hidden_dim\": " << cfg.model.hidden_dim << ",\n"
              << "    \"memory_slots\": " << cfg.model.memory_slots << ",\n"
              << "    \"key_dim\": " << cfg.model.key_dim << ",\n"
              << "    \"value_dim\": " << cfg.model.value_dim << ",\n"
              << "    \"top_k\": " << cfg.model.top_k << ",\n"
              << "    \"memory_mode\": \"" << memory_mode_to_string(cfg.model.memory_mode) << "\"\n"
              << "  },\n"
              << "  \"breakdown\": {\n"
              << "    \"embedding_params\": " << bd.embedding_params << ",\n"
              << "    \"recurrent_params\": " << bd.recurrent_params << ",\n"
              << "    \"memory_params\": " << bd.memory_params << ",\n"
              << "    \"output_params\": " << bd.output_params << ",\n"
              << "    \"total_params\": " << bd.total_params << ",\n"
              << "    \"weight_bytes\": " << bd.weight_bytes << ",\n"
              << "    \"gradient_bytes\": " << bd.gradient_bytes << ",\n"
              << "    \"optimizer_state_bytes\": " << bd.optimizer_state_bytes << ",\n"
              << "    \"batch_activation_bytes\": " << bd.batch_activation_bytes << ",\n"
              << "    \"total_estimated_ram_bytes\": " << bd.total_estimated_ram_bytes << ",\n"
              << "    \"inference_int8_bytes\": " << bd.inference_int8_bytes << ",\n"
              << "    \"components\": [\n";
    for (size_t i = 0; i < bd.components.size(); ++i) {
      const auto& c = bd.components[i];
      std::cout << "      {\"component\":\"" << json_escape(c.component) << "\",\"shape\":\""
                << json_escape(c.shape_desc) << "\",\"params\":" << c.params
                << ",\"bytes\":" << c.bytes_fp32 << "}"
                << (i + 1 < bd.components.size() ? "," : "") << "\n";
    }
    std::cout << "    ]\n"
              << "  }\n";
    if (from_ckpt) {
      std::cout << "  ,\"checkpoint\": {\n"
                << "    \"step\": " << ckpt_meta.step << ",\n"
                << "    \"tokens_seen\": " << ckpt_meta.tokens_seen << ",\n"
                << "    \"best_val_loss\": " << ckpt_meta.best_val_loss << ",\n"
                << "    \"vocab_size\": " << ckpt_meta.tokenizer_meta.vocab_size << "\n"
                << "  }\n";
    }
    std::cout << "}\n";
    return 0;
  }

  std::cout << "KenyaCode RASM Inspection (" << cfg.name << ")\n"
            << "SSE4.1 CPU Support: " << (cpu_supports_sse41() ? "yes" : "no") << "\n"
            << "Memory Mode: " << memory_mode_to_string(cfg.model.memory_mode)
            << " (slots=" << cfg.model.memory_slots << ", top_k=" << cfg.model.effective_top_k()
            << ")\n\n"
            << std::left << std::setw(32) << "Component" << std::setw(14) << "Shape"
            << std::right << std::setw(12) << "Params" << std::setw(14) << "FP32 Bytes"
            << "\n------------------------------------------------------------------------\n";
  for (const auto& c : bd.components) {
    std::cout << std::left << std::setw(32) << c.component << std::setw(14) << c.shape_desc
              << std::right << std::setw(12) << c.params << std::setw(14) << c.bytes_fp32 << "\n";
  }
  std::cout << "------------------------------------------------------------------------\n"
            << "Total Trainable Parameters: " << bd.total_params << "\n"
            << "  Embeddings: " << bd.embedding_params << "\n"
            << "  Recurrent:  " << bd.recurrent_params << "\n"
            << "  Memory:     " << bd.memory_params << "\n"
            << "  Output:     " << bd.output_params << "\n"
            << "Memory Footprint Estimate (batch=" << cfg.training.batch_size
            << ", seq_len=" << cfg.training.seq_len << "):\n"
            << "  Weights (FP32):         " << (bd.weight_bytes / (1024.0 * 1024.0)) << " MiB\n"
            << "  Gradients (FP32):       " << (bd.gradient_bytes / (1024.0 * 1024.0)) << " MiB\n"
            << "  Optimizer AdamW (" << (cfg.training.compact_optimizer ? "BF16" : "FP32")
            << "):  " << (bd.optimizer_state_bytes / (1024.0 * 1024.0)) << " MiB\n"
            << "  Sequence Activations (" << (cfg.training.low_ram_activations ? "Low-RAM" : "Std")
            << "): " << (bd.batch_activation_bytes / (1024.0 * 1024.0)) << " MiB\n"
            << "  Total Estimated Train RAM: " << (bd.total_estimated_ram_bytes / (1024.0 * 1024.0))
            << " MiB\n"
            << "  Inference Weights (Int8):  " << (bd.inference_int8_bytes / (1024.0 * 1024.0))
            << " MiB\n";
  return 0;
}

int cmd_tokenizer(const std::vector<std::string>& args) {
  if (args.size() < 2) {
    print_usage();
    return 1;
  }
  const std::string sub = args[1];
  const bool json_out = has_flag(args, "--json");

  if (sub == "train") {
    const std::string data = get_arg(args, "--data", "data/raw");
    const std::string out = get_arg(args, "--out", "data/processed/vocab.kctok");
    const uint32_t vocab_sz = get_u32(args, "--vocab-size", 8192);
    const uint64_t max_bytes = get_u32(args, "--max-bytes", 10 * 1024 * 1024);

    ByteBPETokenizer tok;
    std::string err;
    if (!tok.train_from_path(data, vocab_sz, max_bytes, err) || !tok.save(out, err)) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
    if (json_out) {
      std::cout << "{\"ok\":true,\"vocab_size\":" << tok.vocab_size()
                << ",\"num_merges\":" << tok.num_merges() << ",\"vocab_crc32\":" << tok.vocab_crc32()
                << ",\"out\":\"" << json_escape(out) << "\"}\n";
    } else {
      std::cout << "Trained ByteBPE tokenizer: vocab_size=" << tok.vocab_size()
                << " merges=" << tok.num_merges() << " saved to " << out << "\n";
    }
    return 0;
  }

  if (sub == "encode") {
    const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
    const std::string text = get_arg(args, "--text");
    ByteBPETokenizer tok;
    std::string err;
    if (!tok.load(tok_path, err)) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
    auto ids = tok.encode(text, false, false);
    if (json_out) {
      std::cout << "{\"token_count\":" << ids.size() << ",\"ids\":[";
      for (size_t i = 0; i < ids.size(); ++i) {
        std::cout << ids[i] << (i + 1 < ids.size() ? "," : "");
      }
      std::cout << "],\"pieces\":[";
      for (size_t i = 0; i < ids.size(); ++i) {
        std::cout << "\"" << json_escape(tok.token_bytes(ids[i])) << "\""
                  << (i + 1 < ids.size() ? "," : "");
      }
      std::cout << "]}\n";
    } else {
      for (size_t i = 0; i < ids.size(); ++i) {
        std::cout << ids[i] << (i + 1 < ids.size() ? " " : "\n");
      }
    }
    return 0;
  }

  if (sub == "decode") {
    const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
    const std::string ids_str = get_arg(args, "--ids");
    ByteBPETokenizer tok;
    std::string err;
    if (!tok.load(tok_path, err)) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
    std::vector<uint32_t> ids;
    std::stringstream ss(ids_str);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) ids.push_back(static_cast<uint32_t>(std::stoul(item)));
    }
    std::string text = tok.decode(ids, false);
    if (json_out) {
      std::cout << "{\"text\":\"" << json_escape(text) << "\"}\n";
    } else {
      std::cout << text << "\n";
    }
    return 0;
  }

  print_usage();
  return 1;
}

int cmd_dataset(const std::vector<std::string>& args) {
  if (args.size() < 2 || args[1] != "prepare") {
    print_usage();
    return 1;
  }
  const bool json_out = has_flag(args, "--json");
  const std::string input = get_arg(args, "--input", "data/raw");
  const std::string out = get_arg(args, "--out", "data/processed");
  const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
  const uint32_t seq_len = get_u32(args, "--seq-len", 64);

  ByteBPETokenizer tok;
  std::string err;
  if (!tok.load(tok_path, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  DatasetStats st;
  if (!prepare_dataset_directory(input, out, tok, seq_len, st, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  const uint64_t total_b = st.swe_bytes + st.english_bytes;
  const double swe_pct = total_b > 0 ? (100.0 * static_cast<double>(st.swe_bytes) / total_b) : 0.0;
  const double eng_pct =
      total_b > 0 ? (100.0 * static_cast<double>(st.english_bytes) / total_b) : 0.0;
  if (json_out) {
    std::cout << "{\"ok\":true,\"total_files_seen\":" << st.total_files_seen
              << ",\"files_kept\":" << st.files_kept
              << ",\"files_corrupted_skipped\":" << st.files_corrupted_skipped
              << ",\"files_duplicate_skipped\":" << st.files_duplicate_skipped
              << ",\"secrets_redacted\":" << st.secrets_redacted << ",\"swe_percent\":" << swe_pct
              << ",\"english_percent\":" << eng_pct << ",\"train_tokens\":" << st.train_tokens
              << ",\"val_tokens\":" << st.val_tokens << ",\"test_tokens\":" << st.test_tokens
              << ",\"train_sequences\":" << st.train_sequences
              << ",\"val_sequences\":" << st.val_sequences
              << ",\"test_sequences\":" << st.test_sequences << "}\n";
  } else {
    std::cout << "Dataset prepared in " << out << "\n"
              << "  Files seen: " << st.total_files_seen << " kept: " << st.files_kept
              << " dup_skipped: " << st.files_duplicate_skipped
              << " corrupted_skipped: " << st.files_corrupted_skipped
              << " secrets_redacted: " << st.secrets_redacted << "\n"
              << "  Domain mix: " << swe_pct << "% SWE / " << eng_pct << "% English\n"
              << "  Tokens: train=" << st.train_tokens << " val=" << st.val_tokens
              << " test=" << st.test_tokens << "\n";
  }
  return 0;
}

int cmd_train(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const std::string cfg_path = get_arg(args, "--config", "configs/small.json");
  const std::string data_dir = get_arg(args, "--data", "data/processed");
  const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
  const std::string out_dir = get_arg(args, "--out-dir", "models/run_latest");
  const std::string resume = get_arg(args, "--resume");

  ExperimentConfig cfg;
  std::string err;
  if (!load_experiment_config(cfg_path, cfg, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  if (has_flag(args, "--max-steps")) {
    cfg.training.max_steps = get_u32(args, "--max-steps", cfg.training.max_steps);
  }
  if (has_flag(args, "--threads")) {
    cfg.training.num_threads = get_u32(args, "--threads", cfg.training.num_threads);
  }

  TrainResult res = run_training(cfg, data_dir, tok_path, out_dir, resume, json_out);
  if (!res.success) {
    std::cerr << "Training failed: " << res.error << "\n";
    return 1;
  }
  if (json_out) {
    std::cout << "{\n"
              << "  \"success\": true,\n"
              << "  \"final_step\": " << res.final_step << ",\n"
              << "  \"tokens_seen\": " << res.tokens_seen << ",\n"
              << "  \"total_time_sec\": " << res.total_time_sec << ",\n"
              << "  \"avg_tokens_per_sec\": " << res.avg_tokens_per_sec << ",\n"
              << "  \"final_train_loss\": " << res.final_train_loss << ",\n"
              << "  \"best_val_loss\": " << res.best_val_loss << ",\n"
              << "  \"final_val_loss\": " << res.final_val_loss << ",\n"
              << "  \"final_val_perplexity\": " << res.final_val_perplexity << ",\n"
              << "  \"final_val_top1\": " << res.final_val_top1 << ",\n"
              << "  \"final_val_top5\": " << res.final_val_top5 << ",\n"
              << "  \"peak_rss_mb\": " << res.peak_rss_mb << ",\n"
              << "  \"latest_checkpoint\": \"" << json_escape(res.latest_checkpoint) << "\",\n"
              << "  \"best_checkpoint\": \"" << json_escape(res.best_checkpoint) << "\",\n"
              << "  \"history\": [\n";
    for (size_t i = 0; i < res.history.size(); ++i) {
      const auto& h = res.history[i];
      std::cout << "    {\"step\":" << h.step << ",\"lr\":" << h.lr
                << ",\"train_loss\":" << h.train_loss << ",\"grad_norm\":" << h.grad_norm
                << ",\"tokens_per_sec\":" << h.tokens_per_sec << ",\"val_loss\":" << h.val_loss
                << ",\"val_perplexity\":" << h.val_perplexity << ",\"val_top1\":" << h.val_top1
                << ",\"rss_mb\":" << h.current_rss_mb << ",\"peak_rss_mb\":" << h.peak_rss_mb
                << "}" << (i + 1 < res.history.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
  } else {
    std::cout << "Training complete: steps=" << res.final_step
              << " time=" << res.total_time_sec << "s"
              << " tok/s=" << res.avg_tokens_per_sec
              << " final_loss=" << res.final_train_loss
              << " best_val_loss=" << res.best_val_loss
              << " ckpt=" << res.latest_checkpoint << "\n";
  }
  return 0;
}

int cmd_evaluate(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const std::string ckpt = get_arg(args, "--checkpoint", "models/run_latest/latest.kc");
  const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
  const std::string data_dir = get_arg(args, "--data", "data/processed");
  const uint32_t seq_len = get_u32(args, "--seq-len", 48);
  const uint32_t threads = get_u32(args, "--threads", 2);

  EvaluationMetrics m = evaluate_checkpoint(ckpt, tok_path, data_dir, seq_len, threads, true);
  if (!m.success) {
    std::cerr << "Evaluation failed: " << m.error << "\n";
    return 1;
  }
  if (json_out) {
    std::cout << "{\"success\":true,\"val_loss\":" << m.val_loss
              << ",\"val_perplexity\":" << m.val_perplexity
              << ",\"val_top1_acc\":" << m.val_top1_acc << ",\"val_top5_acc\":" << m.val_top5_acc
              << ",\"test_loss\":" << m.test_loss << ",\"test_perplexity\":" << m.test_perplexity
              << ",\"test_top1_acc\":" << m.test_top1_acc << ",\"test_top5_acc\":" << m.test_top5_acc
              << ",\"code_syntax_balance_rate\":" << m.code_syntax_balance_rate
              << ",\"english_coherence_score\":" << m.english_coherence_score
              << ",\"eval_tokens_per_sec\":" << m.eval_tokens_per_sec
              << ",\"inference_ms_per_token\":" << m.inference_ms_per_token
              << ",\"peak_rss_mb\":" << m.peak_rss_mb << "}\n";
  } else {
    std::cout << "Evaluation (" << ckpt << ")\n"
              << "  Val  loss=" << m.val_loss << " ppl=" << m.val_perplexity
              << " top1=" << m.val_top1_acc << " top5=" << m.val_top5_acc << "\n"
              << "  Test loss=" << m.test_loss << " ppl=" << m.test_perplexity
              << " top1=" << m.test_top1_acc << " top5=" << m.test_top5_acc << "\n"
              << "  Code syntax balance: " << m.code_syntax_balance_rate
              << " | English coherence: " << m.english_coherence_score << "\n"
              << "  Eval tok/s: " << m.eval_tokens_per_sec
              << " | Inference ms/tok: " << m.inference_ms_per_token
              << " | Peak RSS: " << m.peak_rss_mb << " MiB\n";
  }
  return 0;
}

int cmd_generate(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const std::string ckpt = get_arg(args, "--checkpoint", "models/run_latest/latest.kc");
  const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
  const std::string prompt_file = get_arg(args, "--prompt-file");
  const std::string prompt = get_arg(args, "--prompt", "function add(a, b) {");

  ByteBPETokenizer tok;
  std::string err;
  if (!tok.load(tok_path, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  const TokenizerMetadata tm = tok.metadata();
  RasmModel model;
  CheckpointMetadata cm;
  if (!load_checkpoint(ckpt, model, cm, nullptr, nullptr, err, &tm)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }

  GenerationOptions opts;
  opts.max_new_tokens = get_u32(args, "--max-tokens", 64);
  opts.temperature = get_f32(args, "--temp", 0.8f);
  opts.top_k = get_u32(args, "--top-k", 20);
  opts.top_p = get_f32(args, "--top-p", 0.9f);
  opts.repetition_penalty = get_f32(args, "--rep-penalty", 1.1f);
  opts.greedy = has_flag(args, "--greedy");
  opts.use_int8 = !has_flag(args, "--fp32");
  opts.num_threads = get_u32(args, "--threads", 2);
  opts.seed = get_u32(args, "--seed", 1234);

  RasmGenerator gen(model, tok);
  GenerationResult res = prompt_file.empty() ? gen.generate(prompt, opts)
                                             : gen.generate_from_file(prompt_file, opts);
  const double peak_rss = get_peak_rss_mb();

  if (json_out) {
    std::cout << "{\"prompt\":\"" << json_escape(res.prompt) << "\",\"generated_text\":\""
              << json_escape(res.generated_text) << "\",\"prompt_token_count\":"
              << res.prompt_token_count << ",\"prompt_char_count\":" << res.prompt_char_count
              << ",\"generated_token_count\":" << res.generated_tokens.size()
              << ",\"elapsed_ms\":" << res.elapsed_ms
              << ",\"tokens_per_sec\":" << res.tokens_per_sec
              << ",\"ms_per_token\":" << res.ms_per_token << ",\"peak_rss_mb\":" << peak_rss
              << "}\n";
  } else {
    std::cout << res.prompt << res.generated_text << "\n\n[" << res.prompt_token_count
              << " prompt tok (" << res.prompt_char_count << " chars), "
              << res.generated_tokens.size() << " new tok, " << res.tokens_per_sec << " tok/s, "
              << res.ms_per_token << " ms/tok, peak_rss=" << peak_rss << " MiB]\n";
  }
  return 0;
}

int cmd_gradcheck(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const std::string mode_str = get_arg(args, "--mode", "sparse_topk");
  const MemoryMode mode = memory_mode_from_string(mode_str);
  GradCheckReport rep = run_finite_difference_gradcheck(mode, 12);

  if (json_out) {
    std::cout << "{\n"
              << "  \"mode\": \"" << json_escape(rep.mode_name) << "\",\n"
              << "  \"all_passed\": " << (rep.all_passed ? "true" : "false") << ",\n"
              << "  \"optimizer_check_passed\": "
              << (rep.optimizer_check_passed ? "true" : "false") << ",\n"
              << "  \"entries\": [\n";
    for (size_t i = 0; i < rep.entries.size(); ++i) {
      const auto& e = rep.entries[i];
      std::cout << "    {\"tensor\":\"" << json_escape(e.tensor_name)
                << "\",\"checked\":" << e.params_checked
                << ",\"max_abs_err\":" << e.max_abs_error
                << ",\"max_rel_err\":" << e.max_rel_error
                << ",\"passed\":" << (e.passed ? "true" : "false") << "}"
                << (i + 1 < rep.entries.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
  } else {
    std::cout << "Finite-Difference Gradient Check (mode=" << rep.mode_name << ")\n";
    for (const auto& e : rep.entries) {
      std::cout << "  " << std::left << std::setw(8) << e.tensor_name
                << " checked=" << std::setw(3) << e.params_checked
                << " max_abs=" << std::setw(12) << e.max_abs_error
                << " max_rel=" << std::setw(12) << e.max_rel_error
                << (e.passed ? " [PASS]" : " [FAIL]") << "\n";
    }
    std::cout << "  AdamW step check: " << (rep.optimizer_check_passed ? "PASS" : "FAIL") << "\n"
              << "Overall: " << (rep.all_passed ? "PASS" : "FAIL") << "\n";
  }
  return rep.all_passed ? 0 : 1;
}

int cmd_ablate(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const std::string data_dir = get_arg(args, "--data", "data/processed");
  const std::string tok_path = get_arg(args, "--tokenizer", "data/processed/vocab.kctok");
  const uint32_t steps = get_u32(args, "--steps", 30);
  const uint32_t threads = get_u32(args, "--threads", 2);

  auto results = run_ablation_suite(data_dir, tok_path, steps, threads);
  if (json_out) {
    std::cout << "{\n  \"steps\": " << steps << ",\n  \"experiments\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      std::cout << "    {\"name\":\"" << json_escape(r.experiment_name)
                << "\",\"memory_mode\":\"" << json_escape(r.memory_mode)
                << "\",\"top_k\":" << r.top_k << ",\"total_params\":" << r.total_params
                << ",\"final_train_loss\":" << r.final_train_loss
                << ",\"val_loss\":" << r.val_loss
                << ",\"val_perplexity\":" << r.val_perplexity
                << ",\"val_top1_acc\":" << r.val_top1_acc
                << ",\"val_top5_acc\":" << r.val_top5_acc
                << ",\"acc_per_100k_params\":" << r.acc_per_100k_params
                << ",\"acc_per_train_sec\":" << r.acc_per_train_sec
                << ",\"train_time_sec\":" << r.train_time_sec
                << ",\"inference_tok_per_sec\":" << r.inference_tok_per_sec
                << ",\"peak_rss_mb\":" << r.peak_rss_mb << "}"
                << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
  } else {
    std::cout << "KenyaCode RASM Controlled Ablation Suite (steps=" << steps << ")\n";
    for (const auto& r : results) {
      std::cout << "  " << std::left << std::setw(24) << r.experiment_name
                << " params=" << std::setw(8) << r.total_params
                << " val_loss=" << std::setw(8) << r.val_loss
                << " top1=" << std::setw(8) << r.val_top1_acc
                << " time=" << r.train_time_sec << "s"
                << " inf_tok/s=" << r.inference_tok_per_sec << "\n";
    }
  }
  return 0;
}

int cmd_bench(const std::vector<std::string>& args) {
  const bool json_out = has_flag(args, "--json");
  const uint32_t iters = get_u32(args, "--iters", 50);
  const uint32_t threads = get_u32(args, "--threads", 2);

  KernelBenchResult b = run_cpu_benchmarks(iters, threads);
  if (json_out) {
    std::cout << "{\"sse41_supported\":" << (b.sse41_supported ? "true" : "false")
              << ",\"threads\":" << b.threads
              << ",\"scalar_dot_ms\":" << b.scalar_dot_ms
              << ",\"sse41_dot_ms\":" << b.sse41_dot_ms
              << ",\"scalar_matvec_ms\":" << b.scalar_matvec_ms
              << ",\"sse41_matvec_ms\":" << b.sse41_matvec_ms
              << ",\"scalar_forward_tok_s\":" << b.scalar_forward_tok_s
              << ",\"sse41_forward_tok_s\":" << b.sse41_forward_tok_s
              << ",\"max_numerical_diff\":" << b.max_numerical_diff << "}\n";
  } else {
    std::cout << "KenyaCode CPU Benchmarks (SSE4.1=" << (b.sse41_supported ? "yes" : "no")
              << ", threads=" << b.threads << ")\n"
              << "  dot    : scalar=" << b.scalar_dot_ms << "ms | sse41=" << b.sse41_dot_ms << "ms\n"
              << "  matvec : scalar=" << b.scalar_matvec_ms << "ms | sse41=" << b.sse41_matvec_ms
              << "ms (max_diff=" << b.max_numerical_diff << ")\n"
              << "  forward: scalar=" << b.scalar_forward_tok_s
              << " tok/s | sse41=" << b.sse41_forward_tok_s << " tok/s\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }
  std::vector<std::string> args;
  args.reserve(static_cast<size_t>(argc - 1));
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

  const std::string& cmd = args[0];
  if (cmd == "inspect") return cmd_inspect(args);
  if (cmd == "tokenizer") return cmd_tokenizer(args);
  if (cmd == "dataset") return cmd_dataset(args);
  if (cmd == "train") return cmd_train(args);
  if (cmd == "evaluate") return cmd_evaluate(args);
  if (cmd == "generate") return cmd_generate(args);
  if (cmd == "gradcheck") return cmd_gradcheck(args);
  if (cmd == "ablate") return cmd_ablate(args);
  if (cmd == "bench") return cmd_bench(args);

  print_usage();
  return 1;
}
