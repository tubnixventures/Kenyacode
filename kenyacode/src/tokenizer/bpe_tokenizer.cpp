#include "tokenizer/bpe_tokenizer.hpp"

#include "core/crc32.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace fs = std::filesystem;

namespace kenyacode {

namespace {
bool is_ascii_ident(unsigned char c) {
  return std::isalnum(c) != 0 || c == '_';
}

bool is_horiz_ws(unsigned char c) {
  return c == ' ' || c == '\t';
}

bool is_operator_punct(unsigned char c) {
  switch (c) {
    case '=':
    case '!':
    case '<':
    case '>':
    case '+':
    case '-':
    case '*':
    case '/':
    case '&':
    case '|':
    case ':':
    case '.':
      return true;
    default:
      return false;
  }
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
  buf.push_back(static_cast<uint8_t>(v & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

bool read_u32(const std::vector<uint8_t>& buf, size_t& off, uint32_t& out) {
  if (off + 4 > buf.size()) return false;
  out = static_cast<uint32_t>(buf[off]) |
        (static_cast<uint32_t>(buf[off + 1]) << 8) |
        (static_cast<uint32_t>(buf[off + 2]) << 16) |
        (static_cast<uint32_t>(buf[off + 3]) << 24);
  off += 4;
  return true;
}
}  // namespace

ByteBPETokenizer::ByteBPETokenizer() { init_base(); }

void ByteBPETokenizer::init_base() {
  special_names_ = {"<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|code|>", "<|text|>"};
  id_to_bytes_.clear();
  merges_.clear();
  pair_to_rank_.clear();

  id_to_bytes_.reserve(kMinVocabSize);
  for (const auto& name : special_names_) {
    id_to_bytes_.push_back(name);
  }
  for (uint32_t b = 0; b < 256; ++b) {
    id_to_bytes_.emplace_back(1, static_cast<char>(b));
  }
}

std::vector<std::string> ByteBPETokenizer::segment_text(const std::string& text) {
  std::vector<std::string> segs;
  const size_t n = text.size();
  size_t i = 0;
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (c == '\r' || c == '\n') {
      if (c == '\r' && i + 1 < n && text[i + 1] == '\n') {
        segs.emplace_back("\r\n");
        i += 2;
      } else {
        segs.emplace_back(1, static_cast<char>(c));
        ++i;
      }
    } else if (is_horiz_ws(c)) {
      size_t j = i + 1;
      while (j < n && is_horiz_ws(static_cast<unsigned char>(text[j])) && (j - i) < 16) {
        ++j;
      }
      segs.emplace_back(text.substr(i, j - i));
      i = j;
    } else if (is_ascii_ident(c)) {
      size_t j = i + 1;
      while (j < n && is_ascii_ident(static_cast<unsigned char>(text[j])) && (j - i) < 64) {
        ++j;
      }
      segs.emplace_back(text.substr(i, j - i));
      i = j;
    } else if (is_operator_punct(c)) {
      size_t j = i + 1;
      while (j < n && is_operator_punct(static_cast<unsigned char>(text[j])) && (j - i) < 4) {
        ++j;
      }
      segs.emplace_back(text.substr(i, j - i));
      i = j;
    } else if ((c & 0x80U) != 0) {
      // Group a valid UTF-8 multi-byte sequence if present, otherwise 1 raw byte (lossless)
      size_t seq_len = 1;
      if ((c & 0xE0U) == 0xC0U && i + 1 < n &&
          (static_cast<unsigned char>(text[i + 1]) & 0xC0U) == 0x80U) {
        seq_len = 2;
      } else if ((c & 0xF0U) == 0xE0U && i + 2 < n &&
                 (static_cast<unsigned char>(text[i + 1]) & 0xC0U) == 0x80U &&
                 (static_cast<unsigned char>(text[i + 2]) & 0xC0U) == 0x80U) {
        seq_len = 3;
      } else if ((c & 0xF8U) == 0xF0U && i + 3 < n &&
                 (static_cast<unsigned char>(text[i + 1]) & 0xC0U) == 0x80U &&
                 (static_cast<unsigned char>(text[i + 2]) & 0xC0U) == 0x80U &&
                 (static_cast<unsigned char>(text[i + 3]) & 0xC0U) == 0x80U) {
        seq_len = 4;
      }
      segs.emplace_back(text.substr(i, seq_len));
      i += seq_len;
    } else {
      segs.emplace_back(1, static_cast<char>(c));
      ++i;
    }
  }
  return segs;
}

void ByteBPETokenizer::train_from_texts(const std::vector<std::string>& texts,
                                        uint32_t target_vocab_size) {
  init_base();
  if (target_vocab_size <= kMinVocabSize) return;

  std::unordered_map<std::string, uint64_t> seg_counts;
  for (const auto& t : texts) {
    auto segs = segment_text(t);
    for (const auto& s : segs) {
      if (s.size() >= 2) {
        seg_counts[s] += 1;
      }
    }
  }

  struct WordEntry {
    std::vector<uint32_t> tokens;
    uint64_t count;
  };
  std::vector<WordEntry> words;
  words.reserve(seg_counts.size());

  // Sort segment keys deterministically so pair iteration order is reproducible
  std::vector<std::pair<std::string, uint64_t>> sorted_segs(seg_counts.begin(), seg_counts.end());
  std::sort(sorted_segs.begin(), sorted_segs.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  for (const auto& [seg, cnt] : sorted_segs) {
    WordEntry w;
    w.count = cnt;
    w.tokens.reserve(seg.size());
    for (unsigned char b : seg) {
      w.tokens.push_back(kBaseByteOffset + static_cast<uint32_t>(b));
    }
    words.push_back(std::move(w));
  }

  const uint32_t max_merges = target_vocab_size - kMinVocabSize;
  for (uint32_t step = 0; step < max_merges; ++step) {
    std::unordered_map<uint64_t, uint64_t> pair_freqs;
    for (const auto& w : words) {
      if (w.tokens.size() < 2) continue;
      for (size_t i = 0; i + 1 < w.tokens.size(); ++i) {
        pair_freqs[pack_pair(w.tokens[i], w.tokens[i + 1])] += w.count;
      }
    }
    if (pair_freqs.empty()) break;

    uint64_t best_pair = 0;
    uint64_t best_count = 0;
    for (const auto& [pair_key, freq] : pair_freqs) {
      if (freq > best_count || (freq == best_count && pair_key < best_pair)) {
        best_count = freq;
        best_pair = pair_key;
      }
    }
    if (best_count < 2) break;

    const uint32_t left = static_cast<uint32_t>(best_pair >> 32);
    const uint32_t right = static_cast<uint32_t>(best_pair & 0xFFFFFFFFULL);
    const uint32_t new_id = static_cast<uint32_t>(id_to_bytes_.size());

    MergeRule rule{left, right, new_id};
    merges_.push_back(rule);
    pair_to_rank_[best_pair] = step;
    id_to_bytes_.push_back(id_to_bytes_[left] + id_to_bytes_[right]);

    // Apply merge to active word entries
    for (auto& w : words) {
      if (w.tokens.size() < 2) continue;
      std::vector<uint32_t> merged;
      merged.reserve(w.tokens.size());
      size_t i = 0;
      while (i < w.tokens.size()) {
        if (i + 1 < w.tokens.size() && w.tokens[i] == left && w.tokens[i + 1] == right) {
          merged.push_back(new_id);
          i += 2;
        } else {
          merged.push_back(w.tokens[i]);
          ++i;
        }
      }
      w.tokens = std::move(merged);
    }
  }
}

bool ByteBPETokenizer::train_from_path(const std::string& input_path, uint32_t target_vocab_size,
                                       uint64_t max_bytes, std::string& err) {
  std::vector<fs::path> files;
  std::error_code ec;
  if (!fs::exists(input_path, ec)) {
    err = "Tokenizer training input path does not exist: " + input_path;
    return false;
  }
  if (fs::is_regular_file(input_path, ec)) {
    files.emplace_back(input_path);
  } else if (fs::is_directory(input_path, ec)) {
    for (const auto& entry : fs::recursive_directory_iterator(input_path, ec)) {
      if (!entry.is_regular_file()) continue;
      const auto fname = entry.path().filename().string();
      if (fname == "MANIFEST.json" || fname == ".DS_Store") continue;
      files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
  }

  if (files.empty()) {
    err = "No input files found for tokenizer training in: " + input_path;
    return false;
  }

  std::unordered_map<std::string, uint64_t> seg_counts;
  uint64_t bytes_read = 0;
  std::string line;
  for (const auto& fpath : files) {
    std::ifstream in(fpath, std::ios::binary);
    if (!in.is_open()) continue;
    while (std::getline(in, line)) {
      line.push_back('\n');
      bytes_read += line.size();
      auto segs = segment_text(line);
      for (const auto& s : segs) {
        if (s.size() >= 2) {
          seg_counts[s] += 1;
        }
      }
      if (max_bytes > 0 && bytes_read >= max_bytes) break;
    }
    if (max_bytes > 0 && bytes_read >= max_bytes) break;
  }

  init_base();
  if (target_vocab_size <= kMinVocabSize) return true;

  struct WordEntry {
    std::vector<uint32_t> tokens;
    uint64_t count;
  };
  std::vector<std::pair<std::string, uint64_t>> sorted_segs(seg_counts.begin(), seg_counts.end());
  std::sort(sorted_segs.begin(), sorted_segs.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  std::vector<WordEntry> words;
  words.reserve(sorted_segs.size());
  for (const auto& [seg, cnt] : sorted_segs) {
    WordEntry w;
    w.count = cnt;
    w.tokens.reserve(seg.size());
    for (unsigned char b : seg) {
      w.tokens.push_back(kBaseByteOffset + static_cast<uint32_t>(b));
    }
    words.push_back(std::move(w));
  }

  const uint32_t max_merges = target_vocab_size - kMinVocabSize;
  for (uint32_t step = 0; step < max_merges; ++step) {
    std::unordered_map<uint64_t, uint64_t> pair_freqs;
    for (const auto& w : words) {
      if (w.tokens.size() < 2) continue;
      for (size_t i = 0; i + 1 < w.tokens.size(); ++i) {
        pair_freqs[pack_pair(w.tokens[i], w.tokens[i + 1])] += w.count;
      }
    }
    if (pair_freqs.empty()) break;

    uint64_t best_pair = 0;
    uint64_t best_count = 0;
    for (const auto& [pair_key, freq] : pair_freqs) {
      if (freq > best_count || (freq == best_count && pair_key < best_pair)) {
        best_count = freq;
        best_pair = pair_key;
      }
    }
    if (best_count < 2) break;

    const uint32_t left = static_cast<uint32_t>(best_pair >> 32);
    const uint32_t right = static_cast<uint32_t>(best_pair & 0xFFFFFFFFULL);
    const uint32_t new_id = static_cast<uint32_t>(id_to_bytes_.size());

    merges_.push_back(MergeRule{left, right, new_id});
    pair_to_rank_[best_pair] = step;
    id_to_bytes_.push_back(id_to_bytes_[left] + id_to_bytes_[right]);

    for (auto& w : words) {
      if (w.tokens.size() < 2) continue;
      std::vector<uint32_t> merged;
      merged.reserve(w.tokens.size());
      size_t i = 0;
      while (i < w.tokens.size()) {
        if (i + 1 < w.tokens.size() && w.tokens[i] == left && w.tokens[i + 1] == right) {
          merged.push_back(new_id);
          i += 2;
        } else {
          merged.push_back(w.tokens[i]);
          ++i;
        }
      }
      w.tokens = std::move(merged);
    }
  }
  return true;
}

void ByteBPETokenizer::encode_segment(const std::string& seg, std::vector<uint32_t>& out) const {
  if (seg.empty()) return;
  if (seg.size() == 1 || merges_.empty()) {
    for (unsigned char b : seg) {
      out.push_back(kBaseByteOffset + static_cast<uint32_t>(b));
    }
    return;
  }

  std::vector<uint32_t> syms;
  syms.reserve(seg.size());
  for (unsigned char b : seg) {
    syms.push_back(kBaseByteOffset + static_cast<uint32_t>(b));
  }

  while (syms.size() >= 2) {
    uint32_t best_rank = std::numeric_limits<uint32_t>::max();
    size_t best_pos = syms.size();
    uint32_t best_result = 0;

    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      auto it = pair_to_rank_.find(pack_pair(syms[i], syms[i + 1]));
      if (it != pair_to_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = i;
        best_result = merges_[it->second].result;
      }
    }

    if (best_pos == syms.size()) break;
    syms[best_pos] = best_result;
    syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
  }

  out.insert(out.end(), syms.begin(), syms.end());
}

std::vector<uint32_t> ByteBPETokenizer::encode(const std::string& text, bool add_bos,
                                               bool add_eos) const {
  std::vector<uint32_t> ids;
  ids.reserve(text.size() + 2);
  if (add_bos) ids.push_back(kBosId);

  auto segs = segment_text(text);
  for (const auto& s : segs) {
    encode_segment(s, ids);
  }

  if (add_eos) ids.push_back(kEosId);
  return ids;
}

uint64_t ByteBPETokenizer::encode_stream(
    std::istream& in, const std::function<void(const uint32_t*, size_t)>& on_chunk, bool add_bos,
    bool add_eos, size_t chunk_bytes) const {
  const size_t read_sz = std::max<size_t>(4096, chunk_bytes);
  std::string buf(read_sz, '\0');
  std::string pending;
  pending.reserve(read_sz + 256);

  std::vector<uint32_t> chunk_ids;
  chunk_ids.reserve(read_sz);

  struct SegCacheEntry {
    uint64_t hash = 0;
    bool used = false;
    std::string seg;
    std::vector<uint32_t> ids;
  };
  constexpr size_t kCacheMask = 4095U;
  std::vector<SegCacheEntry> seg_cache(4096U);
  std::string tmp_seg_str;
  std::vector<uint32_t> tmp_seg_ids;
  uint64_t total_tokens = 0;

  auto fnv1a_sv = [](const char* p, size_t len) -> uint64_t {
    uint64_t h = 14695981039346656037ULL;
    for (size_t k = 0; k < len; ++k) {
      h ^= static_cast<uint8_t>(p[k]);
      h *= 1099511628211ULL;
    }
    return h;
  };

  auto emit_seg = [&](const char* ptr, size_t len) {
    if (len == 0) return;
    if (len == 1 || merges_.empty()) {
      for (size_t k = 0; k < len; ++k) {
        chunk_ids.push_back(kBaseByteOffset + static_cast<uint32_t>(static_cast<unsigned char>(ptr[k])));
      }
      return;
    }
    const uint64_t h = fnv1a_sv(ptr, len);
    SegCacheEntry& entry = seg_cache[static_cast<size_t>(h) & kCacheMask];
    if (entry.used && entry.hash == h && entry.seg.size() == len &&
        std::equal(entry.seg.begin(), entry.seg.end(), ptr)) {
      chunk_ids.insert(chunk_ids.end(), entry.ids.begin(), entry.ids.end());
      return;
    }
    tmp_seg_str.assign(ptr, len);
    tmp_seg_ids.clear();
    encode_segment(tmp_seg_str, tmp_seg_ids);
    chunk_ids.insert(chunk_ids.end(), tmp_seg_ids.begin(), tmp_seg_ids.end());
    if (len <= 64) {
      entry.used = true;
      entry.hash = h;
      entry.seg = tmp_seg_str;
      entry.ids = tmp_seg_ids;
    }
  };

  if (add_bos) {
    uint32_t bos = kBosId;
    if (on_chunk) on_chunk(&bos, 1);
    ++total_tokens;
  }

  while (in.good() || !pending.empty()) {
    bool eof_reached = false;
    if (in.good()) {
      in.read(buf.data(), static_cast<std::streamsize>(read_sz));
      const std::streamsize got = in.gcount();
      if (got > 0) {
        pending.append(buf.data(), static_cast<size_t>(got));
      }
      if (got < static_cast<std::streamsize>(read_sz) || in.eof()) {
        eof_reached = true;
      }
    } else {
      eof_reached = true;
    }

    if (pending.empty()) {
      if (eof_reached) break;
      continue;
    }

    size_t split_pos = pending.size();
    if (!eof_reached) {
      split_pos = 0;
      const size_t min_pos = pending.size() > 256 ? pending.size() - 256 : 0;
      for (size_t pos = pending.size(); pos > min_pos; --pos) {
        const unsigned char c = static_cast<unsigned char>(pending[pos - 1]);
        if (c == '\n' || c == ' ' || c == '\t') {
          split_pos = pos;
          break;
        }
      }
      if (split_pos == 0 && pending.size() > 128) {
        split_pos = pending.size() - 64;
      }
    }

    if (split_pos > 0) {
      chunk_ids.clear();
      const char* base = pending.data();
      size_t i = 0;
      while (i < split_pos) {
        const unsigned char c = static_cast<unsigned char>(base[i]);
        if (c == '\r' || c == '\n') {
          if (c == '\r' && i + 1 < split_pos && base[i + 1] == '\n') {
            emit_seg(base + i, 2);
            i += 2;
          } else {
            emit_seg(base + i, 1);
            ++i;
          }
        } else if (is_horiz_ws(c)) {
          size_t j = i + 1;
          while (j < split_pos && is_horiz_ws(static_cast<unsigned char>(base[j])) && (j - i) < 16) {
            ++j;
          }
          emit_seg(base + i, j - i);
          i = j;
        } else if (is_ascii_ident(c)) {
          size_t j = i + 1;
          while (j < split_pos && is_ascii_ident(static_cast<unsigned char>(base[j])) &&
                 (j - i) < 64) {
            ++j;
          }
          emit_seg(base + i, j - i);
          i = j;
        } else if (is_operator_punct(c)) {
          size_t j = i + 1;
          while (j < split_pos && is_operator_punct(static_cast<unsigned char>(base[j])) &&
                 (j - i) < 4) {
            ++j;
          }
          emit_seg(base + i, j - i);
          i = j;
        } else if ((c & 0x80U) != 0) {
          size_t seq_len = 1;
          if ((c & 0xE0U) == 0xC0U && i + 1 < split_pos &&
              (static_cast<unsigned char>(base[i + 1]) & 0xC0U) == 0x80U) {
            seq_len = 2;
          } else if ((c & 0xF0U) == 0xE0U && i + 2 < split_pos &&
                     (static_cast<unsigned char>(base[i + 1]) & 0xC0U) == 0x80U &&
                     (static_cast<unsigned char>(base[i + 2]) & 0xC0U) == 0x80U) {
            seq_len = 3;
          } else if ((c & 0xF8U) == 0xF0U && i + 3 < split_pos &&
                     (static_cast<unsigned char>(base[i + 1]) & 0xC0U) == 0x80U &&
                     (static_cast<unsigned char>(base[i + 2]) & 0xC0U) == 0x80U &&
                     (static_cast<unsigned char>(base[i + 3]) & 0xC0U) == 0x80U) {
            seq_len = 4;
          }
          emit_seg(base + i, seq_len);
          i += seq_len;
        } else {
          emit_seg(base + i, 1);
          ++i;
        }
      }

      pending.erase(0, split_pos);
      if (!chunk_ids.empty()) {
        if (on_chunk) on_chunk(chunk_ids.data(), chunk_ids.size());
        total_tokens += chunk_ids.size();
      }
    }

    if (eof_reached && pending.empty()) break;
  }

  if (add_eos) {
    uint32_t eos = kEosId;
    if (on_chunk) on_chunk(&eos, 1);
    ++total_tokens;
  }
  return total_tokens;
}

std::string ByteBPETokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special) const {
  std::string out;
  for (uint32_t id : ids) {
    if (id >= id_to_bytes_.size()) {
      if (!skip_special) out += "<|unk|>";
      continue;
    }
    if (is_special(id)) {
      if (!skip_special) out += id_to_bytes_[id];
      continue;
    }
    out += id_to_bytes_[id];
  }
  return out;
}

std::string ByteBPETokenizer::token_bytes(uint32_t id) const {
  if (id >= id_to_bytes_.size()) return "";
  return id_to_bytes_[id];
}

uint32_t ByteBPETokenizer::vocab_crc32() const {
  uint32_t crc = 0;
  uint32_t vs = vocab_size();
  crc = crc32_update(crc, &vs, sizeof(vs));
  for (const auto& m : merges_) {
    crc = crc32_update(crc, &m.left, sizeof(m.left));
    crc = crc32_update(crc, &m.right, sizeof(m.right));
  }
  return crc;
}

TokenizerMetadata ByteBPETokenizer::metadata() const {
  TokenizerMetadata meta;
  meta.version = 1;
  meta.vocab_size = vocab_size();
  meta.num_merges = num_merges();
  meta.vocab_crc32 = vocab_crc32();
  return meta;
}

bool ByteBPETokenizer::save(const std::string& path, std::string& err) const {
  std::vector<uint8_t> buf;
  buf.reserve(16 + merges_.size() * 8);
  buf.push_back('K');
  buf.push_back('C');
  buf.push_back('T');
  buf.push_back('K');
  write_u32(buf, 1U);
  write_u32(buf, vocab_size());
  write_u32(buf, num_merges());
  for (const auto& m : merges_) {
    write_u32(buf, m.left);
    write_u32(buf, m.right);
  }
  uint32_t crc = crc32_compute(buf.data(), buf.size());
  write_u32(buf, crc);

  fs::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
  }
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary);
    if (!out.is_open()) {
      err = "Unable to write tokenizer file: " + tmp;
      return false;
    }
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out.good()) {
      err = "Failed flushing tokenizer file: " + tmp;
      return false;
    }
  }
  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) {
    err = "Failed renaming temporary tokenizer file: " + ec.message();
    return false;
  }
  return true;
}

bool ByteBPETokenizer::load(const std::string& path, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    err = "Unable to open tokenizer file: " + path;
    return false;
  }
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (buf.size() < 20) {
    err = "Tokenizer file too small or truncated: " + path;
    return false;
  }
  if (buf[0] != 'K' || buf[1] != 'C' || buf[2] != 'T' || buf[3] != 'K') {
    err = "Invalid tokenizer magic header";
    return false;
  }
  uint32_t expected_crc = 0;
  size_t crc_off = buf.size() - 4;
  read_u32(buf, crc_off, expected_crc);
  uint32_t actual_crc = crc32_compute(buf.data(), buf.size() - 4);
  if (expected_crc != actual_crc) {
    err = "Tokenizer checksum mismatch (file corrupted)";
    return false;
  }

  size_t off = 4;
  uint32_t version = 0, target_vs = 0, n_merges = 0;
  if (!read_u32(buf, off, version) || !read_u32(buf, off, target_vs) ||
      !read_u32(buf, off, n_merges)) {
    err = "Malformed tokenizer header";
    return false;
  }
  if (version != 1) {
    err = "Unsupported tokenizer version";
    return false;
  }
  if (off + static_cast<size_t>(n_merges) * 8 != buf.size() - 4) {
    err = "Tokenizer payload length mismatch";
    return false;
  }

  init_base();
  for (uint32_t i = 0; i < n_merges; ++i) {
    uint32_t left = 0, right = 0;
    read_u32(buf, off, left);
    read_u32(buf, off, right);
    if (left >= id_to_bytes_.size() || right >= id_to_bytes_.size()) {
      err = "Invalid merge token ID in tokenizer file";
      return false;
    }
    uint32_t new_id = static_cast<uint32_t>(id_to_bytes_.size());
    merges_.push_back(MergeRule{left, right, new_id});
    pair_to_rank_[pack_pair(left, right)] = i;
    id_to_bytes_.push_back(id_to_bytes_[left] + id_to_bytes_[right]);
  }

  if (vocab_size() != target_vs) {
    err = "Tokenizer vocab size mismatch";
    return false;
  }
  return true;
}

}  // namespace kenyacode
