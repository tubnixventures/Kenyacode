#include "inference/generator.hpp"

#include "core/math_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>

namespace kenyacode {

namespace {
bool is_printable_utf8_token(const std::string& bytes) {
  if (bytes.empty()) return false;
  const size_t n = bytes.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(bytes[i]);
    if (c < 0x80U) {
      if (c < 0x20U && c != '\n' && c != '\r' && c != '\t') return false;
      if (c == 0x7FU) return false;
      ++i;
      continue;
    }
    size_t seq = 0;
    if ((c & 0xE0U) == 0xC0U && c >= 0xC2U) {
      seq = 2;
    } else if ((c & 0xF0U) == 0xE0U) {
      seq = 3;
    } else if ((c & 0xF8U) == 0xF0U && c <= 0xF4U) {
      seq = 4;
    } else {
      return false;
    }
    if (i + seq > n) return false;
    for (size_t k = 1; k < seq; ++k) {
      if ((static_cast<unsigned char>(bytes[i + k]) & 0xC0U) != 0x80U) return false;
    }
    i += seq;
  }
  return true;
}
}  // namespace

RasmGenerator::RasmGenerator(const RasmModel& model, const ByteBPETokenizer& tokenizer)
    : model_(model), tokenizer_(tokenizer) {
  const uint32_t V = model_.config().vocab_size;
  allowed_sample_tokens_.assign(V, 0U);
  for (uint32_t tid = 0; tid < V; ++tid) {
    if (tid == ByteBPETokenizer::kEosId) {
      allowed_sample_tokens_[tid] = 1U;
      continue;
    }
    if (tokenizer_.is_special(tid)) {
      continue;
    }
    if (is_printable_utf8_token(tokenizer_.token_bytes(tid))) {
      allowed_sample_tokens_[tid] = 1U;
    }
  }
  reset_state();
}

void RasmGenerator::reset_state() {
  h_state_.assign(model_.config().hidden_dim, 0.0f);
  scratch_.prepare(model_.config());
}

void RasmGenerator::process_context(const std::vector<uint32_t>& tokens, bool use_sse41,
                                    ThreadPool* pool, bool use_int8) {
  if (use_int8 && !int8_weights_.ready) {
    int8_weights_ = model_.quantize_int8();
  }
  const size_t n = tokens.size();
  for (size_t i = 0; i < n; ++i) {
    const bool need_probs = false;
    const bool need_logits = (i + 1 == n);
    if (use_int8) {
      model_.step_inference_int8(int8_weights_, tokens[i], h_state_, scratch_, use_sse41, pool,
                                 need_probs, need_logits);
    } else {
      model_.step_inference(tokens[i], h_state_, scratch_, use_sse41, pool, need_probs, need_logits);
    }
  }
}

uint32_t RasmGenerator::sample_next_token(const GenerationOptions& opts, DeterministicRNG& rng,
                                          const std::vector<uint32_t>* recent_tokens) {
  const uint32_t V = model_.config().vocab_size;
  if (V == 0) return 0;

  // Apply light repetition penalty directly onto scratch_.probs buffer (leaving logits untouched)
  float* scores = scratch_.probs.data();
  std::copy(scratch_.logits.begin(), scratch_.logits.begin() + V, scores);
  for (uint32_t tid = 0; tid < V; ++tid) {
    if (tid < allowed_sample_tokens_.size() && allowed_sample_tokens_[tid] == 0U) {
      scores[tid] = -1e30f;
    }
  }
  if (recent_tokens != nullptr && opts.repetition_penalty > 1.0f) {
    const size_t start = recent_tokens->size() > 32 ? recent_tokens->size() - 32 : 0;
    for (size_t i = start; i < recent_tokens->size(); ++i) {
      const uint32_t tid = (*recent_tokens)[i];
      if (tid < V && (tid >= allowed_sample_tokens_.size() || allowed_sample_tokens_[tid] != 0U)) {
        scores[tid] = (scores[tid] > 0.0f) ? (scores[tid] / opts.repetition_penalty)
                                           : (scores[tid] * opts.repetition_penalty);
      }
    }
  }

  if (opts.greedy || opts.temperature <= 1e-4f) {
    uint32_t best_id = 0;
    float best_val = scores[0];
    for (uint32_t i = 1; i < V; ++i) {
      if (scores[i] > best_val) {
        best_val = scores[i];
        best_id = i;
      }
    }
    return best_id;
  }

  const uint32_t k = (opts.top_k > 0 && opts.top_k < V) ? opts.top_k : V;
  if (scratch_.sample_indices.size() < V) scratch_.sample_indices.resize(V);
  if (scratch_.sample_probs.size() < k) scratch_.sample_probs.resize(k);

  auto& indices = scratch_.sample_indices;
  std::iota(indices.begin(), indices.begin() + V, 0U);
  if (k < V) {
    std::partial_sort(indices.begin(), indices.begin() + k, indices.begin() + V,
                      [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
  } else {
    std::sort(indices.begin(), indices.begin() + V,
              [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
  }

  const float inv_temp = 1.0f / opts.temperature;
  float max_l = -1e30f;
  for (uint32_t i = 0; i < k; ++i) {
    const float v = scores[indices[i]] * inv_temp;
    if (v > max_l) max_l = v;
  }

  auto& probs = scratch_.sample_probs;
  double sum = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    const double p = std::exp(static_cast<double>(scores[indices[i]] * inv_temp - max_l));
    probs[i] = p;
    sum += p;
  }

  // Top-p (nucleus) truncation over sorted top-k probabilities
  uint32_t active_k = k;
  double active_sum = sum;
  if (opts.top_p > 0.0f && opts.top_p < 1.0f && sum > 0.0) {
    double cum = 0.0;
    const double cutoff = static_cast<double>(opts.top_p) * sum;
    for (uint32_t i = 0; i < k; ++i) {
      cum += probs[i];
      if (cum >= cutoff) {
        active_k = i + 1;
        active_sum = cum;
        break;
      }
    }
  }

  double u = static_cast<double>(rng.next_f32()) * active_sum;
  double acc = 0.0;
  for (uint32_t i = 0; i < active_k; ++i) {
    acc += probs[i];
    if (acc >= u) return indices[i];
  }
  return indices[active_k - 1];
}

GenerationResult RasmGenerator::generate_from_stream(std::istream& prompt_stream,
                                                     const GenerationOptions& opts,
                                                     const std::string& prompt_preview) {
  GenerationResult res;
  res.prompt = prompt_preview;
  reset_state();

  if (opts.use_int8 && !int8_weights_.ready) {
    int8_weights_ = model_.quantize_int8();
  }

  ThreadPool pool(opts.num_threads);
  DeterministicRNG rng(opts.seed);

  auto looks_like_code = [](const std::string& p) -> bool {
    if (p.find("Question:") != std::string::npos || p.find("Answer:") != std::string::npos) {
      return false;
    }
    const char* code_markers[] = {"function ", "export ", "const ", "let ", "class ",
                                  "interface ", "import ", "SELECT ", "CREATE ", "#include",
                                  "return ", "=>", "{", ";", "()"};
    for (const char* marker : code_markers) {
      if (p.find(marker) != std::string::npos) return true;
    }
    return false;
  };

  std::string head = prompt_preview;
  if (head.empty() && prompt_stream.good()) {
    char buf[512];
    prompt_stream.read(buf, sizeof(buf));
    const std::streamsize got = prompt_stream.gcount();
    if (got > 0) {
      head.assign(buf, static_cast<size_t>(got));
      prompt_stream.clear();
      prompt_stream.seekg(0, std::ios::beg);
    }
  }
  const uint32_t domain_tok =
      looks_like_code(head) ? ByteBPETokenizer::kCodeId : ByteBPETokenizer::kTextId;

  uint32_t ring_buf[32]{};
  uint32_t ring_count = 0;
  std::vector<uint32_t> recent_ring;
  recent_ring.reserve(64);
  auto push_recent = [&](uint32_t tok) {
    ring_buf[ring_count & 31U] = tok;
    ++ring_count;
  };

  const auto t0 = std::chrono::steady_clock::now();

  // Feed BOS first without computing logits, and defer domain_tok via 1-token buffer
  // so only the very final prompt token computes the V-dim output projection.
  const uint32_t bos_id = ByteBPETokenizer::kBosId;
  if (opts.use_int8) {
    model_.step_inference_int8(int8_weights_, bos_id, h_state_, scratch_, opts.use_sse41, nullptr,
                               false, false);
  } else {
    model_.step_inference(bos_id, h_state_, scratch_, opts.use_sse41, nullptr, false, false);
  }
  uint32_t pending_tok = domain_tok;
  res.prompt_token_count = 2;
  res.prompt_tokens.push_back(bos_id);
  res.prompt_tokens.push_back(domain_tok);
  push_recent(bos_id);
  push_recent(domain_tok);

  // Stream prompt tokens in fixed 64 KB chunks -> O(1) RAM regardless of 3M or 50M+ char context
  tokenizer_.encode_stream(
      prompt_stream,
      [&](const uint32_t* ids, size_t n) {
        for (size_t i = 0; i < n; ++i) {
          const uint32_t tid = ids[i];
          if (opts.use_int8) {
            model_.step_inference_int8(int8_weights_, pending_tok, h_state_, scratch_,
                                       opts.use_sse41, nullptr, false, false);
          } else {
            model_.step_inference(pending_tok, h_state_, scratch_, opts.use_sse41, nullptr, false,
                                  false);
          }
          pending_tok = tid;
          if (res.prompt_tokens.size() < 4096) {
            res.prompt_tokens.push_back(tid);
          }
          push_recent(tid);
        }
        res.prompt_token_count += n;
      },
      false, false, 65536);

  // Compute logits for the final prompt token
  if (opts.use_int8) {
    model_.step_inference_int8(int8_weights_, pending_tok, h_state_, scratch_, opts.use_sse41,
                               &pool, false, true);
  } else {
    model_.step_inference(pending_tok, h_state_, scratch_, opts.use_sse41, &pool, false, true);
  }

  // Copy the final <=32 prompt tokens from O(1) circular ring into recent_ring
  const uint32_t keep = std::min<uint32_t>(ring_count, 32U);
  const uint32_t ring_start = ring_count - keep;
  for (uint32_t k = 0; k < keep; ++k) {
    recent_ring.push_back(ring_buf[(ring_start + k) & 31U]);
  }

  for (uint32_t step = 0; step < opts.max_new_tokens; ++step) {
    uint32_t next_tok = sample_next_token(opts, rng, &recent_ring);
    if (opts.stop_on_eos && next_tok == ByteBPETokenizer::kEosId) {
      break;
    }
    res.generated_tokens.push_back(next_tok);
    recent_ring.push_back(next_tok);
    if (opts.use_int8) {
      model_.step_inference_int8(int8_weights_, next_tok, h_state_, scratch_, opts.use_sse41,
                                 &pool, false, true);
    } else {
      model_.step_inference(next_tok, h_state_, scratch_, opts.use_sse41, &pool, false, true);
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const uint64_t total_steps = res.prompt_token_count + res.generated_tokens.size();
  res.ms_per_token = total_steps > 0 ? res.elapsed_ms / static_cast<double>(total_steps) : 0.0;
  res.tokens_per_sec =
      res.elapsed_ms > 0.0 ? (static_cast<double>(total_steps) * 1000.0 / res.elapsed_ms) : 0.0;
  res.generated_text = tokenizer_.decode(res.generated_tokens, true);
  return res;
}

GenerationResult RasmGenerator::generate(const std::string& prompt, const GenerationOptions& opts) {
  std::istringstream iss(prompt);
  std::string preview = prompt.size() <= 512 ? prompt : (prompt.substr(0, 512) + "...");
  GenerationResult res = generate_from_stream(iss, opts, preview);
  res.prompt_char_count = prompt.size();
  return res;
}

GenerationResult RasmGenerator::generate_from_file(const std::string& path,
                                                   const GenerationOptions& opts) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    GenerationResult empty;
    return empty;
  }
  const std::streamoff fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  char head_buf[512];
  in.read(head_buf, sizeof(head_buf));
  const std::streamsize got = in.gcount();
  std::string preview =
      got > 0 ? std::string(head_buf, static_cast<size_t>(got)) : std::string();
  if (fsize > 512) preview += "...";
  in.clear();
  in.seekg(0, std::ios::beg);

  GenerationResult res = generate_from_stream(in, opts, preview);
  res.prompt_char_count = fsize > 0 ? static_cast<uint64_t>(fsize) : 0ULL;
  return res;
}

}  // namespace kenyacode
