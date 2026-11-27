#pragma once

#include "core/rng.hpp"
#include "core/thread_pool.hpp"
#include "model/rasm_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace kenyacode {

struct GenerationOptions {
  uint32_t max_new_tokens = 64;
  float temperature = 0.8f;
  uint32_t top_k = 20;
  float top_p = 0.9f;
  float repetition_penalty = 1.1f;
  bool greedy = false;
  bool stop_on_eos = true;
  uint64_t seed = 1234;
  bool use_sse41 = true;
  bool use_int8 = true;
  uint32_t num_threads = 2;
};

struct GenerationResult {
  std::string prompt;
  std::string generated_text;
  std::vector<uint32_t> prompt_tokens;
  uint64_t prompt_token_count = 0;
  uint64_t prompt_char_count = 0;
  std::vector<uint32_t> generated_tokens;
  double elapsed_ms = 0.0;
  double tokens_per_sec = 0.0;
  double ms_per_token = 0.0;
};

class RasmGenerator {
 public:
  RasmGenerator(const RasmModel& model, const ByteBPETokenizer& tokenizer);

  void reset_state();
  void process_context(const std::vector<uint32_t>& tokens, bool use_sse41,
                       ThreadPool* pool = nullptr, bool use_int8 = false);
  uint32_t sample_next_token(const GenerationOptions& opts, DeterministicRNG& rng,
                             const std::vector<uint32_t>* recent_tokens = nullptr);

  GenerationResult generate(const std::string& prompt, const GenerationOptions& opts);
  GenerationResult generate_from_stream(std::istream& prompt_stream, const GenerationOptions& opts,
                                        const std::string& prompt_preview = "");
  GenerationResult generate_from_file(const std::string& path, const GenerationOptions& opts);

 private:
  const RasmModel& model_;
  const ByteBPETokenizer& tokenizer_;
  std::vector<float> h_state_;
  StepScratch scratch_;
  Int8RasmWeights int8_weights_;
  std::vector<uint8_t> allowed_sample_tokens_;
};

}  // namespace kenyacode
