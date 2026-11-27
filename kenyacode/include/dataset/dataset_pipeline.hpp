#pragma once

#include "core/rng.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace kenyacode {

enum class DomainType : uint8_t {
  SoftwareEngineering = 0,
  GeneralEnglish = 1
};

struct DatasetRecordMeta {
  std::string source_id;
  std::string license;
  std::string permitted_use;
  DomainType domain = DomainType::GeneralEnglish;
  std::string language = "en";
};

struct DatasetStats {
  uint64_t total_files_seen = 0;
  uint64_t files_kept = 0;
  uint64_t files_corrupted_skipped = 0;
  uint64_t files_duplicate_skipped = 0;
  uint64_t secrets_redacted = 0;

  uint64_t swe_bytes = 0;
  uint64_t english_bytes = 0;
  uint64_t train_tokens = 0;
  uint64_t val_tokens = 0;
  uint64_t test_tokens = 0;

  uint64_t train_sequences = 0;
  uint64_t val_sequences = 0;
  uint64_t test_sequences = 0;
};

struct SequenceBatch {
  uint32_t batch_size = 0;
  uint32_t seq_len = 0;
  std::vector<uint32_t> inputs;   // [batch_size * seq_len]
  std::vector<uint32_t> targets;  // [batch_size * seq_len]
  std::vector<uint8_t> masks;     // [batch_size * seq_len]
};

class StreamingSequenceReader {
 public:
  StreamingSequenceReader() = default;
  bool open(const std::string& bin_path, uint32_t seq_len, uint32_t pad_id, std::string& err);
  void close();

  uint64_t total_tokens() const { return total_tokens_; }
  uint64_t num_sequences() const { return num_sequences_; }
  uint32_t seq_len() const { return seq_len_; }

  void reset();
  bool read_batch(uint32_t batch_size, SequenceBatch& out, bool wrap_around = true);
  bool read_shuffled_batch(uint32_t batch_size, DeterministicRNG& rng, SequenceBatch& out);

 private:
  std::ifstream file_;
  uint64_t total_tokens_ = 0;
  uint64_t num_sequences_ = 0;
  uint64_t cursor_seq_ = 0;
  uint32_t seq_len_ = 64;
  uint32_t pad_id_ = 0;
  std::vector<uint32_t> stream_buf_;
};

// Pure preprocessing utilities (exposed for unit tests & pipeline)
bool is_corrupted_or_binary(const std::string& content);
std::string normalize_preserving_code(const std::string& content);
std::string scrub_secrets(const std::string& content, uint64_t& redactions_out);
uint64_t fnv1a_64(const std::string& text);
int assign_split_by_source(const std::string& source_id);  // 0=train (80%), 1=val (10%), 2=test (10%)

bool prepare_dataset_directory(const std::string& input_dir, const std::string& out_dir,
                               const ByteBPETokenizer& tokenizer, uint32_t seq_len,
                               DatasetStats& stats_out, std::string& err);

}  // namespace kenyacode
