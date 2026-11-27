#include "checkpoint/checkpoint.hpp"

#include "core/crc32.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

namespace kenyacode {

namespace {
constexpr uint32_t kCheckpointVersion = 2;

class ByteWriter {
 public:
  std::vector<uint8_t> buf;

  void write_bytes(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    buf.insert(buf.end(), p, p + n);
  }
  void write_u8(uint8_t v) { buf.push_back(v); }
  void write_u16s(const uint16_t* data, size_t count) {
    if (count > 0) write_bytes(data, count * sizeof(uint16_t));
  }
  void write_u32(uint32_t v) { write_bytes(&v, sizeof(v)); }
  void write_u64(uint64_t v) { write_bytes(&v, sizeof(v)); }
  void write_f32(float v) { write_bytes(&v, sizeof(v)); }
  void write_floats(const float* data, size_t count) {
    if (count > 0) write_bytes(data, count * sizeof(float));
  }
};

class ByteReader {
 public:
  explicit ByteReader(const std::vector<uint8_t>& b) : buf_(b) {}

  bool read_bytes(void* out, size_t n) {
    if (off_ + n > buf_.size()) return false;
    std::memcpy(out, buf_.data() + off_, n);
    off_ += n;
    return true;
  }
  bool read_u8(uint8_t& v) { return read_bytes(&v, sizeof(v)); }
  bool read_u16s(uint16_t* out, size_t count) {
    if (count == 0) return true;
    return read_bytes(out, count * sizeof(uint16_t));
  }
  bool read_u32(uint32_t& v) { return read_bytes(&v, sizeof(v)); }
  bool read_u64(uint64_t& v) { return read_bytes(&v, sizeof(v)); }
  bool read_f32(float& v) { return read_bytes(&v, sizeof(v)); }
  bool read_floats(float* out, size_t count) {
    if (count == 0) return true;
    return read_bytes(out, count * sizeof(float));
  }
  size_t remaining() const { return buf_.size() - off_; }

 private:
  const std::vector<uint8_t>& buf_;
  size_t off_ = 0;
};

void write_model_config(ByteWriter& w, const ModelConfig& c) {
  w.write_u32(c.vocab_size);
  w.write_u32(c.embed_dim);
  w.write_u32(c.hidden_dim);
  w.write_u32(c.recurrent_layers);
  w.write_u32(c.memory_slots);
  w.write_u32(c.key_dim);
  w.write_u32(c.value_dim);
  w.write_u32(c.top_k);
  w.write_u8(static_cast<uint8_t>(c.memory_mode));
  w.write_f32(c.retrieval_temperature);
  w.write_u8(c.tied_embeddings ? 1U : 0U);
  w.write_u8(c.use_rmsnorm_residual ? 1U : 0U);
  w.write_u32(c.pad_id);
  w.write_u32(c.bos_id);
  w.write_u32(c.eos_id);
}

bool read_model_config(ByteReader& r, ModelConfig& c, uint32_t ver) {
  uint8_t mode = 0, tied = 1, rms = 0;
  if (!r.read_u32(c.vocab_size) || !r.read_u32(c.embed_dim) || !r.read_u32(c.hidden_dim) ||
      !r.read_u32(c.recurrent_layers) || !r.read_u32(c.memory_slots) || !r.read_u32(c.key_dim) ||
      !r.read_u32(c.value_dim) || !r.read_u32(c.top_k) || !r.read_u8(mode) ||
      !r.read_f32(c.retrieval_temperature) || !r.read_u8(tied)) {
    return false;
  }
  if (ver >= 2) {
    if (!r.read_u8(rms)) return false;
    c.use_rmsnorm_residual = (rms != 0);
  } else {
    c.use_rmsnorm_residual = false;
  }
  if (!r.read_u32(c.pad_id) || !r.read_u32(c.bos_id) || !r.read_u32(c.eos_id)) {
    return false;
  }
  if (mode > 2) return false;
  c.memory_mode = static_cast<MemoryMode>(mode);
  c.tied_embeddings = (tied != 0);
  return true;
}

bool read_and_verify_file(const std::string& path, std::vector<uint8_t>& buf, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    err = "Unable to open checkpoint file: " + path;
    return false;
  }
  buf.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  if (buf.size() < 24) {
    err = "Checkpoint file is truncated or too small: " + path;
    return false;
  }
  if (buf[0] != 'K' || buf[1] != 'C' || buf[2] != 'K' || buf[3] != 'P') {
    err = "Invalid checkpoint magic header (expected KCKP)";
    return false;
  }
  uint32_t expected_crc = 0;
  std::memcpy(&expected_crc, buf.data() + buf.size() - 4, sizeof(expected_crc));
  const uint32_t actual_crc = crc32_compute(buf.data(), buf.size() - 4);
  if (expected_crc != actual_crc) {
    err = "Checkpoint CRC32 mismatch — file is corrupted";
    return false;
  }
  buf.resize(buf.size() - 4);
  return true;
}
}  // namespace

bool save_checkpoint(const std::string& path, const RasmModel& model,
                     const TokenizerMetadata& tok_meta, const CheckpointMetadata& ckpt_meta,
                     const AdamWOptimizer* optimizer, const RNGState* rng_state,
                     std::string& err) {
  ByteWriter w;
  w.write_bytes("KCKP", 4);
  w.write_u32(kCheckpointVersion);

  // has_opt: 0 = none, 1 = FP32 AdamW, 2 = BF16 compact AdamW
  uint8_t has_opt = 0U;
  if (optimizer != nullptr) {
    has_opt = optimizer->is_compact() ? 2U : 1U;
  }
  const uint8_t has_rng = (rng_state != nullptr) ? 1U : 0U;
  w.write_u8(has_opt);
  w.write_u8(has_rng);

  write_model_config(w, model.config());

  w.write_u32(tok_meta.version);
  w.write_u32(tok_meta.vocab_size);
  w.write_u32(tok_meta.num_merges);
  w.write_u32(tok_meta.vocab_crc32);

  w.write_u64(ckpt_meta.step);
  w.write_u64(ckpt_meta.epoch);
  w.write_u64(ckpt_meta.tokens_seen);
  w.write_f32(ckpt_meta.best_val_loss);

  if (has_rng) {
    w.write_u64(rng_state->s0);
    w.write_u64(rng_state->s1);
  }

  auto slots = model.const_param_slots();
  uint64_t total_param_floats = 0;
  for (const auto& s : slots) total_param_floats += s.param->size();
  w.write_u64(total_param_floats);
  for (const auto& s : slots) {
    w.write_floats(s.param->data(), s.param->size());
  }

  if (has_opt == 1U) {
    w.write_u64(optimizer->step_count());
    const auto& ms = optimizer->m_states();
    const auto& vs = optimizer->v_states();
    const uint32_t n_tensors = static_cast<uint32_t>(ms.size());
    w.write_u32(n_tensors);
    for (uint32_t i = 0; i < n_tensors; ++i) {
      w.write_u64(ms[i].size());
      w.write_floats(ms[i].data(), ms[i].size());
      w.write_floats(vs[i].data(), vs[i].size());
    }
  } else if (has_opt == 2U) {
    w.write_u64(optimizer->step_count());
    const auto& mb = optimizer->m_bf16_states();
    const auto& vb = optimizer->v_bf16_states();
    const uint32_t n_tensors = static_cast<uint32_t>(mb.size());
    w.write_u32(n_tensors);
    for (uint32_t i = 0; i < n_tensors; ++i) {
      w.write_u64(mb[i].size());
      w.write_u16s(mb[i].data(), mb[i].size());
      w.write_u16s(vb[i].data(), vb[i].size());
    }
  }

  const uint32_t crc = crc32_compute(w.buf.data(), w.buf.size());
  w.write_u32(crc);

  fs::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
  }

  const std::string tmp_path = path + ".tmp";
  {
    std::ofstream out(tmp_path, std::ios::binary);
    if (!out.is_open()) {
      err = "Unable to open temporary checkpoint file for writing: " + tmp_path;
      return false;
    }
    out.write(reinterpret_cast<const char*>(w.buf.data()),
              static_cast<std::streamsize>(w.buf.size()));
    out.flush();
    if (!out.good()) {
      err = "Failed flushing temporary checkpoint file: " + tmp_path;
      return false;
    }
  }

  std::error_code ec;
  fs::rename(tmp_path, path, ec);
  if (ec) {
    err = "Atomic checkpoint rename failed: " + ec.message();
    return false;
  }
  return true;
}

bool inspect_checkpoint(const std::string& path, CheckpointMetadata& ckpt_meta_out,
                        std::string& err) {
  std::vector<uint8_t> buf;
  if (!read_and_verify_file(path, buf, err)) return false;

  ByteReader r(buf);
  char magic[4] = {};
  uint32_t ver = 0;
  uint8_t has_opt = 0, has_rng = 0;
  if (!r.read_bytes(magic, 4) || !r.read_u32(ver) || !r.read_u8(has_opt) || !r.read_u8(has_rng)) {
    err = "Malformed checkpoint header";
    return false;
  }
  if (ver != 1 && ver != kCheckpointVersion) {
    err = "Unsupported checkpoint format version: " + std::to_string(ver);
    return false;
  }

  ckpt_meta_out.format_version = ver;
  ckpt_meta_out.has_optimizer_state = (has_opt != 0);
  ckpt_meta_out.has_rng_state = (has_rng != 0);

  if (!read_model_config(r, ckpt_meta_out.model_config, ver)) {
    err = "Malformed model config in checkpoint";
    return false;
  }
  if (!r.read_u32(ckpt_meta_out.tokenizer_meta.version) ||
      !r.read_u32(ckpt_meta_out.tokenizer_meta.vocab_size) ||
      !r.read_u32(ckpt_meta_out.tokenizer_meta.num_merges) ||
      !r.read_u32(ckpt_meta_out.tokenizer_meta.vocab_crc32)) {
    err = "Malformed tokenizer metadata in checkpoint";
    return false;
  }
  if (!r.read_u64(ckpt_meta_out.step) || !r.read_u64(ckpt_meta_out.epoch) ||
      !r.read_u64(ckpt_meta_out.tokens_seen) || !r.read_f32(ckpt_meta_out.best_val_loss)) {
    err = "Malformed training metadata in checkpoint";
    return false;
  }
  return true;
}

bool load_checkpoint(const std::string& path, RasmModel& model, CheckpointMetadata& ckpt_meta_out,
                     AdamWOptimizer* optimizer_out, RNGState* rng_state_out, std::string& err,
                     const TokenizerMetadata* expected_tok) {
  std::vector<uint8_t> buf;
  if (!read_and_verify_file(path, buf, err)) return false;

  ByteReader r(buf);
  char magic[4] = {};
  uint32_t ver = 0;
  uint8_t has_opt = 0, has_rng = 0;
  if (!r.read_bytes(magic, 4) || !r.read_u32(ver) || !r.read_u8(has_opt) || !r.read_u8(has_rng)) {
    err = "Malformed checkpoint header";
    return false;
  }
  if (ver != 1 && ver != kCheckpointVersion) {
    err = "Unsupported checkpoint format version: " + std::to_string(ver);
    return false;
  }

  ckpt_meta_out.format_version = ver;
  ckpt_meta_out.has_optimizer_state = (has_opt != 0);
  ckpt_meta_out.has_rng_state = (has_rng != 0);

  if (!read_model_config(r, ckpt_meta_out.model_config, ver)) {
    err = "Malformed model config in checkpoint";
    return false;
  }
  if (!r.read_u32(ckpt_meta_out.tokenizer_meta.version) ||
      !r.read_u32(ckpt_meta_out.tokenizer_meta.vocab_size) ||
      !r.read_u32(ckpt_meta_out.tokenizer_meta.num_merges) ||
      !r.read_u32(ckpt_meta_out.tokenizer_meta.vocab_crc32)) {
    err = "Malformed tokenizer metadata in checkpoint";
    return false;
  }
  if (expected_tok != nullptr) {
    if (ckpt_meta_out.tokenizer_meta.vocab_size != expected_tok->vocab_size ||
        ckpt_meta_out.tokenizer_meta.vocab_crc32 != expected_tok->vocab_crc32) {
      err = "Checkpoint tokenizer mismatch (vocab_size or CRC32 incompatible)";
      return false;
    }
  }
  if (!r.read_u64(ckpt_meta_out.step) || !r.read_u64(ckpt_meta_out.epoch) ||
      !r.read_u64(ckpt_meta_out.tokens_seen) || !r.read_f32(ckpt_meta_out.best_val_loss)) {
    err = "Malformed training metadata in checkpoint";
    return false;
  }

  RNGState rng_st{};
  if (has_rng) {
    if (!r.read_u64(rng_st.s0) || !r.read_u64(rng_st.s1)) {
      err = "Malformed RNG state in checkpoint";
      return false;
    }
    if (rng_state_out) *rng_state_out = rng_st;
  }

  model.configure(ckpt_meta_out.model_config);
  auto slots = model.param_slots();
  uint64_t expected_param_count = 0;
  for (const auto& s : slots) expected_param_count += s.param->size();

  uint64_t stored_param_count = 0;
  if (!r.read_u64(stored_param_count) || stored_param_count != expected_param_count) {
    err = "Checkpoint parameter count mismatch";
    return false;
  }
  for (auto& s : slots) {
    if (!r.read_floats(s.param->data(), s.param->size())) {
      err = "Truncated parameter data in checkpoint";
      return false;
    }
  }

  if (has_opt != 0) {
    uint64_t adam_step = 0;
    uint32_t n_tensors = 0;
    if (!r.read_u64(adam_step) || !r.read_u32(n_tensors) || n_tensors != slots.size()) {
      err = "Incompatible optimizer state layout in checkpoint";
      return false;
    }
    if (optimizer_out != nullptr) {
      optimizer_out->set_step_count(adam_step);
      if (has_opt == 2U) {
        optimizer_out->set_compact(true);
        optimizer_out->m_states().clear();
        optimizer_out->v_states().clear();
        auto& mb = optimizer_out->m_bf16_states();
        auto& vb = optimizer_out->v_bf16_states();
        mb.resize(n_tensors);
        vb.resize(n_tensors);
        for (uint32_t i = 0; i < n_tensors; ++i) {
          uint64_t t_size = 0;
          if (!r.read_u64(t_size) || t_size != slots[i].param->size()) {
            err = "Optimizer tensor shape mismatch in checkpoint";
            return false;
          }
          mb[i].resize(t_size);
          vb[i].resize(t_size);
          if (!r.read_u16s(mb[i].data(), mb[i].size()) ||
              !r.read_u16s(vb[i].data(), vb[i].size())) {
            err = "Truncated compact optimizer buffer in checkpoint";
            return false;
          }
        }
      } else {
        optimizer_out->set_compact(false);
        optimizer_out->m_bf16_states().clear();
        optimizer_out->v_bf16_states().clear();
        auto& ms = optimizer_out->m_states();
        auto& vs = optimizer_out->v_states();
        ms.resize(n_tensors);
        vs.resize(n_tensors);
        for (uint32_t i = 0; i < n_tensors; ++i) {
          uint64_t t_size = 0;
          if (!r.read_u64(t_size) || t_size != slots[i].param->size()) {
            err = "Optimizer tensor shape mismatch in checkpoint";
            return false;
          }
          ms[i].resize(slots[i].param->rows(), slots[i].param->cols());
          vs[i].resize(slots[i].param->rows(), slots[i].param->cols());
          if (!r.read_floats(ms[i].data(), ms[i].size()) ||
              !r.read_floats(vs[i].data(), vs[i].size())) {
            err = "Truncated optimizer buffer in checkpoint";
            return false;
          }
        }
      }
    }
  }
  return true;
}

}  // namespace kenyacode
