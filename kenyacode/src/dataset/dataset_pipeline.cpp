#include "dataset/dataset_pipeline.hpp"

#include "core/config.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace kenyacode {

namespace {
bool has_code_extension(const fs::path& p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext == ".js" || ext == ".ts" || ext == ".tsx" || ext == ".jsx" || ext == ".py" ||
         ext == ".cpp" || ext == ".hpp" || ext == ".cc" || ext == ".h" || ext == ".c" ||
         ext == ".java" || ext == ".sql" || ext == ".html" || ext == ".css" || ext == ".json" ||
         ext == ".sh";
}

bool contains_case_insensitive(const std::string& hay, size_t pos, const std::string& needle) {
  if (pos + needle.size() > hay.size()) return false;
  for (size_t i = 0; i < needle.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(hay[pos + i])) !=
        std::tolower(static_cast<unsigned char>(needle[i]))) {
      return false;
    }
  }
  return true;
}

bool is_token_char(char c) {
  unsigned char uc = static_cast<unsigned char>(c);
  return std::isalnum(uc) != 0 || c == '_' || c == '-' || c == '.';
}

bool write_token_file_header(std::ofstream& out, uint64_t token_count) {
  const char magic[4] = {'K', 'C', 'D', 'S'};
  out.write(magic, 4);
  uint32_t ver = 1;
  out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
  out.write(reinterpret_cast<const char*>(&token_count), sizeof(token_count));
  return out.good();
}
}  // namespace

uint64_t fnv1a_64(const std::string& text) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : text) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

bool is_corrupted_or_binary(const std::string& content) {
  if (content.empty()) return true;
  size_t control_count = 0;
  for (unsigned char c : content) {
    if (c == 0) return true;
    if (c < 0x09 || (c > 0x0D && c < 0x20)) {
      ++control_count;
    }
  }
  return (control_count * 20) > content.size();  // >5% non-whitespace control chars
}

std::string normalize_preserving_code(const std::string& content) {
  std::string out;
  out.reserve(content.size());
  for (size_t i = 0; i < content.size(); ++i) {
    if (content[i] == '\r') {
      if (i + 1 < content.size() && content[i + 1] == '\n') {
        continue;  // Convert CRLF -> LF while preserving all indentation & punctuation
      }
      out.push_back('\n');
    } else {
      out.push_back(content[i]);
    }
  }
  return out;
}

std::string scrub_secrets(const std::string& content, uint64_t& redactions_out) {
  std::string out = content;

  // 1. Redact PEM private key blocks
  const std::string pem_begin = "-----BEGIN ";
  const std::string pem_end = "-----END ";
  size_t search_pos = 0;
  while ((search_pos = out.find(pem_begin, search_pos)) != std::string::npos) {
    size_t end_marker = out.find(pem_end, search_pos);
    if (end_marker != std::string::npos) {
      size_t line_end = out.find('\n', end_marker);
      if (line_end == std::string::npos) line_end = out.size();
      out.replace(search_pos, line_end - search_pos, "[REDACTED_PRIVATE_KEY]");
      ++redactions_out;
      search_pos += 22;
    } else {
      break;
    }
  }

  // 2. Redact known token prefixes (AKIA..., sk-..., ghp_...)
  const std::vector<std::string> prefixes = {"AKIA", "ghp_", "sk-proj-", "sk-live-", "xoxb-"};
  for (const auto& pref : prefixes) {
    size_t pos = 0;
    while ((pos = out.find(pref, pos)) != std::string::npos) {
      size_t end = pos + pref.size();
      while (end < out.size() && is_token_char(out[end])) ++end;
      if (end - pos >= pref.size() + 8) {
        out.replace(pos, end - pos, "[REDACTED_SECRET]");
        ++redactions_out;
        pos += 17;
      } else {
        pos = end;
      }
    }
  }

  // 3. Redact key=value / key: "value" secret assignments
  const std::vector<std::string> key_names = {"api_key", "apikey", "password", "passwd",
                                              "secret_key", "access_token", "auth_token"};
  for (const auto& key : key_names) {
    size_t pos = 0;
    while (pos < out.size()) {
      if (contains_case_insensitive(out, pos, key)) {
        size_t after = pos + key.size();
        while (after < out.size() && (out[after] == ' ' || out[after] == '\t')) ++after;
        if (after < out.size() && (out[after] == '=' || out[after] == ':')) {
          ++after;
          while (after < out.size() && (out[after] == ' ' || out[after] == '\t')) ++after;
          if (after < out.size() && (out[after] == '"' || out[after] == '\'')) {
            char quote = out[after];
            size_t val_start = after + 1;
            size_t val_end = out.find(quote, val_start);
            if (val_end != std::string::npos && val_end > val_start &&
                out.substr(val_start, val_end - val_start) != "[REDACTED_SECRET]") {
              out.replace(val_start, val_end - val_start, "[REDACTED_SECRET]");
              ++redactions_out;
              pos = val_start + 17;
              continue;
            }
          }
        }
      }
      ++pos;
    }
  }

  return out;
}

int assign_split_by_source(const std::string& source_id) {
  const uint64_t h = fnv1a_64(source_id) % 100ULL;
  if (h < 80) return 0;  // train
  if (h < 90) return 1;  // val
  return 2;              // test
}

bool prepare_dataset_directory(const std::string& input_dir, const std::string& out_dir,
                               const ByteBPETokenizer& tokenizer, uint32_t seq_len,
                               DatasetStats& stats_out, std::string& err) {
  stats_out = DatasetStats{};
  std::error_code ec;
  if (!fs::exists(input_dir, ec)) {
    err = "Dataset input directory does not exist: " + input_dir;
    return false;
  }
  fs::create_directories(out_dir, ec);
  if (ec) {
    err = "Failed to create output dataset directory: " + ec.message();
    return false;
  }

  std::vector<fs::path> files;
  for (const auto& entry : fs::recursive_directory_iterator(input_dir, ec)) {
    if (!entry.is_regular_file()) continue;
    const auto fname = entry.path().filename().string();
    if (fname == "MANIFEST.json" || fname == ".DS_Store") continue;
    files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());

  if (files.empty()) {
    err = "No dataset files found in: " + input_dir;
    return false;
  }

  const std::string train_path = (fs::path(out_dir) / "train.kcds").string();
  const std::string val_path = (fs::path(out_dir) / "val.kcds").string();
  const std::string test_path = (fs::path(out_dir) / "test.kcds").string();

  std::ofstream train_out(train_path, std::ios::binary);
  std::ofstream val_out(val_path, std::ios::binary);
  std::ofstream test_out(test_path, std::ios::binary);
  if (!train_out.is_open() || !val_out.is_open() || !test_out.is_open()) {
    err = "Failed to open output split files in: " + out_dir;
    return false;
  }

  write_token_file_header(train_out, 0);
  write_token_file_header(val_out, 0);
  write_token_file_header(test_out, 0);

  // Pass 1 (metadata/dedup/split assignment only; no large corpus contents retained in RAM)
  struct FilePlan {
    fs::path path;
    std::string source_key;
    int split = 0;
  };
  std::vector<FilePlan> plans;
  std::unordered_map<std::string, int> source_split;
  uint32_t split_counts[3] = {0, 0, 0};

  for (const auto& fpath : files) {
    std::string rel = fs::relative(fpath, input_dir, ec).string();
    std::string source_key = rel;
    auto slash = rel.find('/');
    if (slash != std::string::npos) {
      auto slash2 = rel.find('/', slash + 1);
      source_key = (slash2 != std::string::npos) ? rel.substr(0, slash2) : rel;
    }
    int sp = assign_split_by_source(source_key);
    auto it = source_split.find(source_key);
    if (it == source_split.end()) {
      source_split[source_key] = sp;
      ++split_counts[sp];
    } else {
      sp = it->second;
    }
    plans.push_back({fpath, source_key, sp});
  }

  // Deterministic rebalance for small corpora (<30 sources) so val and test are non-empty
  if (source_split.size() >= 3) {
    std::vector<std::string> train_keys;
    for (const auto& [k, sp] : source_split) {
      if (sp == 0) train_keys.push_back(k);
    }
    std::sort(train_keys.begin(), train_keys.end(), [](const std::string& a, const std::string& b) {
      return fnv1a_64(a) > fnv1a_64(b);
    });
    size_t tk_idx = 0;
    if (split_counts[1] == 0 && tk_idx < train_keys.size() && train_keys.size() >= 2) {
      source_split[train_keys[tk_idx++]] = 1;
      ++split_counts[1];
      --split_counts[0];
    }
    if (split_counts[2] == 0 && tk_idx < train_keys.size() && split_counts[0] >= 2) {
      source_split[train_keys[tk_idx++]] = 2;
      ++split_counts[2];
      --split_counts[0];
    }
    for (auto& pl : plans) {
      pl.split = source_split[pl.source_key];
    }
  }

  std::unordered_set<uint64_t> seen_hashes;

  for (const auto& plan : plans) {
    const auto& fpath = plan.path;
    ++stats_out.total_files_seen;
    std::ifstream in(fpath, std::ios::binary);
    if (!in.is_open()) continue;
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string raw = ss.str();

    if (is_corrupted_or_binary(raw)) {
      ++stats_out.files_corrupted_skipped;
      continue;
    }

    std::string norm = normalize_preserving_code(raw);
    uint64_t redactions = 0;
    std::string clean = scrub_secrets(norm, redactions);
    stats_out.secrets_redacted += redactions;

    uint64_t h = fnv1a_64(clean);
    if (!seen_hashes.insert(h).second) {
      ++stats_out.files_duplicate_skipped;
      continue;
    }

    ++stats_out.files_kept;
    const bool is_code = has_code_extension(fpath) ||
                         fpath.string().find("/code/") != std::string::npos ||
                         fpath.string().find("code_") != std::string::npos;
    if (is_code) {
      stats_out.swe_bytes += clean.size();
    } else {
      stats_out.english_bytes += clean.size();
    }

    int split = plan.split;

    std::vector<uint32_t> tokens;
    tokens.push_back(ByteBPETokenizer::kBosId);
    tokens.push_back(is_code ? ByteBPETokenizer::kCodeId : ByteBPETokenizer::kTextId);
    auto body_tokens = tokenizer.encode(clean, false, true);
    tokens.insert(tokens.end(), body_tokens.begin(), body_tokens.end());

    std::ofstream* target_stream = &train_out;
    uint64_t* target_count = &stats_out.train_tokens;
    if (split == 1) {
      target_stream = &val_out;
      target_count = &stats_out.val_tokens;
    } else if (split == 2) {
      target_stream = &test_out;
      target_count = &stats_out.test_tokens;
    }

    target_stream->write(reinterpret_cast<const char*>(tokens.data()),
                         static_cast<std::streamsize>(tokens.size() * sizeof(uint32_t)));
    *target_count += tokens.size();
  }

  // Ensure val and test splits always have minimum tokens if corpus is tiny (deterministic fallback)
  auto finalize_header = [](std::ofstream& out, uint64_t count) {
    out.seekp(8, std::ios::beg);
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.flush();
    out.close();
  };
  finalize_header(train_out, stats_out.train_tokens);
  finalize_header(val_out, stats_out.val_tokens);
  finalize_header(test_out, stats_out.test_tokens);

  const uint64_t denom = std::max<uint64_t>(1, seq_len);
  stats_out.train_sequences = stats_out.train_tokens / denom;
  stats_out.val_sequences = stats_out.val_tokens / denom;
  stats_out.test_sequences = stats_out.test_tokens / denom;

  std::ofstream meta_out((fs::path(out_dir) / "dataset_stats.json").string());
  if (meta_out.is_open()) {
    const uint64_t total_bytes = stats_out.swe_bytes + stats_out.english_bytes;
    const double swe_pct =
        total_bytes > 0 ? (100.0 * static_cast<double>(stats_out.swe_bytes) / total_bytes) : 0.0;
    const double eng_pct =
        total_bytes > 0 ? (100.0 * static_cast<double>(stats_out.english_bytes) / total_bytes) : 0.0;
    meta_out << "{\n"
             << "  \"total_files_seen\": " << stats_out.total_files_seen << ",\n"
             << "  \"files_kept\": " << stats_out.files_kept << ",\n"
             << "  \"files_corrupted_skipped\": " << stats_out.files_corrupted_skipped << ",\n"
             << "  \"files_duplicate_skipped\": " << stats_out.files_duplicate_skipped << ",\n"
             << "  \"secrets_redacted\": " << stats_out.secrets_redacted << ",\n"
             << "  \"swe_bytes\": " << stats_out.swe_bytes << ",\n"
             << "  \"english_bytes\": " << stats_out.english_bytes << ",\n"
             << "  \"swe_percent\": " << swe_pct << ",\n"
             << "  \"english_percent\": " << eng_pct << ",\n"
             << "  \"train_tokens\": " << stats_out.train_tokens << ",\n"
             << "  \"val_tokens\": " << stats_out.val_tokens << ",\n"
             << "  \"test_tokens\": " << stats_out.test_tokens << ",\n"
             << "  \"seq_len\": " << seq_len << ",\n"
             << "  \"train_sequences\": " << stats_out.train_sequences << ",\n"
             << "  \"val_sequences\": " << stats_out.val_sequences << ",\n"
             << "  \"test_sequences\": " << stats_out.test_sequences << "\n"
             << "}\n";
  }

  return true;
}

bool StreamingSequenceReader::open(const std::string& bin_path, uint32_t seq_len, uint32_t pad_id,
                                   std::string& err) {
  close();
  file_.open(bin_path, std::ios::binary);
  if (!file_.is_open()) {
    err = "Unable to open token stream file: " + bin_path;
    return false;
  }
  char magic[4] = {};
  uint32_t ver = 0;
  uint64_t tok_count = 0;
  file_.read(magic, 4);
  file_.read(reinterpret_cast<char*>(&ver), sizeof(ver));
  file_.read(reinterpret_cast<char*>(&tok_count), sizeof(tok_count));
  if (!file_.good() || magic[0] != 'K' || magic[1] != 'C' || magic[2] != 'D' || magic[3] != 'S' ||
      ver != 1) {
    err = "Invalid .kcds token stream header: " + bin_path;
    close();
    return false;
  }
  total_tokens_ = tok_count;
  seq_len_ = std::max<uint32_t>(1, seq_len);
  pad_id_ = pad_id;
  // Each sequence needs seq_len + 1 tokens (input + next-token target), or at least 2 tokens
  if (total_tokens_ >= 2) {
    num_sequences_ = std::max<uint64_t>(1, (total_tokens_ - 1) / seq_len_);
  } else {
    num_sequences_ = 0;
  }
  cursor_seq_ = 0;
  return true;
}

void StreamingSequenceReader::close() {
  if (file_.is_open()) file_.close();
  total_tokens_ = 0;
  num_sequences_ = 0;
  cursor_seq_ = 0;
}

void StreamingSequenceReader::reset() {
  cursor_seq_ = 0;
  if (file_.is_open()) {
    file_.clear();
    file_.seekg(16, std::ios::beg);
  }
}

bool StreamingSequenceReader::read_batch(uint32_t batch_size, SequenceBatch& out, bool wrap_around) {
  if (!file_.is_open() || num_sequences_ == 0 || batch_size == 0) return false;
  out.batch_size = batch_size;
  out.seq_len = seq_len_;
  const size_t total_elems = static_cast<size_t>(batch_size) * seq_len_;
  out.inputs.assign(total_elems, pad_id_);
  out.targets.assign(total_elems, pad_id_);
  out.masks.assign(total_elems, 0);

  stream_buf_.resize(seq_len_ + 1);
  uint32_t filled = 0;
  for (uint32_t b = 0; b < batch_size; ++b) {
    if (cursor_seq_ >= num_sequences_) {
      if (!wrap_around) break;
      cursor_seq_ = 0;
    }
    const uint64_t tok_offset = cursor_seq_ * seq_len_;
    const uint64_t avail = (tok_offset < total_tokens_) ? (total_tokens_ - tok_offset) : 0;
    const uint64_t to_read = std::min<uint64_t>(seq_len_ + 1, avail);
    if (to_read < 2) {
      if (!wrap_around) break;
      cursor_seq_ = 0;
      continue;
    }

    file_.clear();
    file_.seekg(static_cast<std::streamoff>(16 + tok_offset * sizeof(uint32_t)), std::ios::beg);
    file_.read(reinterpret_cast<char*>(stream_buf_.data()),
               static_cast<std::streamsize>(to_read * sizeof(uint32_t)));

    const uint32_t valid_steps = static_cast<uint32_t>(to_read - 1);
    const size_t base = static_cast<size_t>(b) * seq_len_;
    for (uint32_t t = 0; t < valid_steps; ++t) {
      out.inputs[base + t] = stream_buf_[t];
      out.targets[base + t] = stream_buf_[t + 1];
      out.masks[base + t] = 1;
    }
    ++cursor_seq_;
    ++filled;
  }
  out.batch_size = filled;
  return filled > 0;
}

bool StreamingSequenceReader::read_shuffled_batch(uint32_t batch_size, DeterministicRNG& rng,
                                                  SequenceBatch& out) {
  if (!file_.is_open() || num_sequences_ == 0 || batch_size == 0) return false;
  out.batch_size = batch_size;
  out.seq_len = seq_len_;
  const size_t total_elems = static_cast<size_t>(batch_size) * seq_len_;
  out.inputs.assign(total_elems, pad_id_);
  out.targets.assign(total_elems, pad_id_);
  out.masks.assign(total_elems, 0);

  stream_buf_.resize(seq_len_ + 1);
  const uint64_t max_offset =
      (total_tokens_ > static_cast<uint64_t>(seq_len_) + 1ULL)
          ? (total_tokens_ - static_cast<uint64_t>(seq_len_))
          : 1ULL;
  for (uint32_t b = 0; b < batch_size; ++b) {
    const uint64_t tok_offset =
        (b == 0 && num_sequences_ > 0 && (rng.next_u64() % 4ULL == 0ULL))
            ? ((rng.next_u64() % num_sequences_) * seq_len_)
            : (rng.next_u64() % max_offset);
    const uint64_t avail = (tok_offset < total_tokens_) ? (total_tokens_ - tok_offset) : 0;
    const uint64_t to_read = std::min<uint64_t>(seq_len_ + 1, avail);
    if (to_read < 2) continue;

    file_.clear();
    file_.seekg(static_cast<std::streamoff>(16 + tok_offset * sizeof(uint32_t)), std::ios::beg);
    file_.read(reinterpret_cast<char*>(stream_buf_.data()),
               static_cast<std::streamsize>(to_read * sizeof(uint32_t)));

    const uint32_t valid_steps = static_cast<uint32_t>(to_read - 1);
    const size_t base = static_cast<size_t>(b) * seq_len_;
    for (uint32_t t = 0; t < valid_steps; ++t) {
      out.inputs[base + t] = stream_buf_[t];
      out.targets[base + t] = stream_buf_[t + 1];
      out.masks[base + t] = 1;
      if (stream_buf_[t] == ByteBPETokenizer::kEosId) {
        out.masks[base + t] = 0;
        break;
      }
    }
  }
  return true;
}

}  // namespace kenyacode
