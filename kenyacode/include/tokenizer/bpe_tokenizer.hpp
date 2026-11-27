#pragma once

#include <cstdint>
#include <functional>
#include <istream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kenyacode {

struct MergeRule {
  uint32_t left = 0;
  uint32_t right = 0;
  uint32_t result = 0;
};

struct TokenizerMetadata {
  uint32_t version = 1;
  uint32_t vocab_size = 262;
  uint32_t num_merges = 0;
  uint32_t vocab_crc32 = 0;
};

class ByteBPETokenizer {
 public:
  static constexpr uint32_t kPadId = 0;
  static constexpr uint32_t kBosId = 1;
  static constexpr uint32_t kEosId = 2;
  static constexpr uint32_t kUnkId = 3;
  static constexpr uint32_t kCodeId = 4;
  static constexpr uint32_t kTextId = 5;
  static constexpr uint32_t kNumSpecialTokens = 6;
  static constexpr uint32_t kBaseByteOffset = kNumSpecialTokens;  // 6..261
  static constexpr uint32_t kMinVocabSize = kBaseByteOffset + 256;  // 262

  ByteBPETokenizer();

  // Initialize base byte-level vocabulary (no learned merges yet).
  void init_base();

  // Train BPE merges deterministically from a corpus file or directory (streamed).
  bool train_from_path(const std::string& input_path, uint32_t target_vocab_size,
                       uint64_t max_bytes, std::string& err);

  // Train BPE merges deterministically from in-memory text samples (useful for unit tests).
  void train_from_texts(const std::vector<std::string>& texts, uint32_t target_vocab_size);

  std::vector<uint32_t> encode(const std::string& text, bool add_bos = false,
                               bool add_eos = false) const;

  uint64_t encode_stream(std::istream& in,
                         const std::function<void(const uint32_t*, size_t)>& on_chunk,
                         bool add_bos = false, bool add_eos = false,
                         size_t chunk_bytes = 65536) const;

  std::string decode(const std::vector<uint32_t>& ids, bool skip_special = true) const;

  std::string token_bytes(uint32_t id) const;
  bool is_special(uint32_t id) const { return id < kNumSpecialTokens; }

  uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_bytes_.size()); }
  uint32_t num_merges() const { return static_cast<uint32_t>(merges_.size()); }
  uint32_t vocab_crc32() const;
  TokenizerMetadata metadata() const;

  bool save(const std::string& path, std::string& err) const;
  bool load(const std::string& path, std::string& err);

  static std::vector<std::string> segment_text(const std::string& text);

 private:
  std::vector<std::string> special_names_;
  std::vector<std::string> id_to_bytes_;
  std::vector<MergeRule> merges_;
  std::unordered_map<uint64_t, uint32_t> pair_to_rank_;

  static uint64_t pack_pair(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
  }
  void encode_segment(const std::string& seg, std::vector<uint32_t>& out) const;
};

}  // namespace kenyacode
