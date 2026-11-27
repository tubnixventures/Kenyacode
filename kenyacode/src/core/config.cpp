#include "core/config.hpp"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace kenyacode {

namespace {
const JsonValue kNullJson{};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}

  JsonValue parse() {
    skip_ws();
    JsonValue v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("Unexpected trailing characters in JSON");
    }
    return v;
  }

 private:
  const std::string& s_;
  size_t pos_ = 0;

  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
    return s_[pos_];
  }

  char get() {
    char c = peek();
    ++pos_;
    return c;
  }

  JsonValue parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      JsonValue v;
      v.type = JsonValue::Type::String;
      v.str_val = parse_string();
      return v;
    }
    if (c == 't' || c == 'f') return parse_bool();
    if (c == 'n') return parse_null();
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
    throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
  }

  JsonValue parse_null() {
    if (s_.compare(pos_, 4, "null") != 0) throw std::runtime_error("Invalid null");
    pos_ += 4;
    return JsonValue{};
  }

  JsonValue parse_bool() {
    JsonValue v;
    v.type = JsonValue::Type::Bool;
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      v.bool_val = true;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      v.bool_val = false;
      return v;
    }
    throw std::runtime_error("Invalid boolean");
  }

  JsonValue parse_number() {
    size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    JsonValue v;
    v.type = JsonValue::Type::Number;
    v.num_val = std::stod(s_.substr(start, pos_ - start));
    return v;
  }

  std::string parse_string() {
    if (get() != '"') throw std::runtime_error("Expected '\"'");
    std::string out;
    while (pos_ < s_.size()) {
      char c = get();
      if (c == '"') return out;
      if (c == '\\') {
        char esc = get();
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > s_.size()) throw std::runtime_error("Bad \\u escape");
            unsigned int cp = std::stoul(s_.substr(pos_, 4), nullptr, 16);
            pos_ += 4;
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonValue parse_array() {
    get();  // '['
    JsonValue v;
    v.type = JsonValue::Type::Array;
    skip_ws();
    if (peek() == ']') {
      get();
      return v;
    }
    while (true) {
      v.arr_val.push_back(parse_value());
      skip_ws();
      char c = get();
      if (c == ']') break;
      if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
    }
    return v;
  }

  JsonValue parse_object() {
    get();  // '{'
    JsonValue v;
    v.type = JsonValue::Type::Object;
    skip_ws();
    if (peek() == '}') {
      get();
      return v;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
      v.obj_val[key] = parse_value();
      skip_ws();
      char c = get();
      if (c == '}') break;
      if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
    }
    return v;
  }
};
}  // namespace

const JsonValue& JsonValue::get(const std::string& key) const {
  if (type != Type::Object) return kNullJson;
  auto it = obj_val.find(key);
  if (it == obj_val.end()) return kNullJson;
  return it->second;
}

std::string JsonValue::as_string(const std::string& def) const {
  return type == Type::String ? str_val : def;
}

double JsonValue::as_number(double def) const {
  return type == Type::Number ? num_val : def;
}

uint32_t JsonValue::as_u32(uint32_t def) const {
  return type == Type::Number ? static_cast<uint32_t>(num_val) : def;
}

uint64_t JsonValue::as_u64(uint64_t def) const {
  return type == Type::Number ? static_cast<uint64_t>(num_val) : def;
}

bool JsonValue::as_bool(bool def) const {
  return type == Type::Bool ? bool_val : def;
}

JsonValue parse_json(const std::string& text) {
  JsonParser parser(text);
  return parser.parse();
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

bool load_experiment_config(const std::string& path, ExperimentConfig& out, std::string& err) {
  std::ifstream in(path);
  if (!in.is_open()) {
    err = "Unable to open config file: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  try {
    JsonValue root = parse_json(ss.str());
    if (!root.is_object()) {
      err = "Config root must be a JSON object";
      return false;
    }
    if (root.has("name")) out.name = root.get("name").as_string(out.name);
    if (root.has("model")) {
      const auto& m = root.get("model");
      out.model.vocab_size = m.get("vocab_size").as_u32(out.model.vocab_size);
      out.model.embed_dim = m.get("embed_dim").as_u32(out.model.embed_dim);
      out.model.hidden_dim = m.get("hidden_dim").as_u32(out.model.hidden_dim);
      out.model.recurrent_layers = m.get("recurrent_layers").as_u32(out.model.recurrent_layers);
      out.model.memory_slots = m.get("memory_slots").as_u32(out.model.memory_slots);
      out.model.key_dim = m.get("key_dim").as_u32(out.model.key_dim);
      out.model.value_dim = m.get("value_dim").as_u32(out.model.value_dim);
      out.model.top_k = m.get("top_k").as_u32(out.model.top_k);
      if (m.has("memory_mode")) {
        out.model.memory_mode = memory_mode_from_string(m.get("memory_mode").as_string("sparse_topk"));
      }
      out.model.retrieval_temperature =
          static_cast<float>(m.get("retrieval_temperature").as_number(out.model.retrieval_temperature));
      out.model.tied_embeddings = m.get("tied_embeddings").as_bool(out.model.tied_embeddings);
      out.model.use_rmsnorm_residual =
          m.get("use_rmsnorm_residual").as_bool(out.model.use_rmsnorm_residual);
      out.model.pad_id = m.get("pad_id").as_u32(out.model.pad_id);
      out.model.bos_id = m.get("bos_id").as_u32(out.model.bos_id);
      out.model.eos_id = m.get("eos_id").as_u32(out.model.eos_id);
    }
    if (root.has("training")) {
      const auto& t = root.get("training");
      out.training.batch_size = t.get("batch_size").as_u32(out.training.batch_size);
      out.training.seq_len = t.get("seq_len").as_u32(out.training.seq_len);
      out.training.grad_accum_steps = t.get("grad_accum_steps").as_u32(out.training.grad_accum_steps);
      out.training.max_steps = t.get("max_steps").as_u32(out.training.max_steps);
      out.training.warmup_steps = t.get("warmup_steps").as_u32(out.training.warmup_steps);
      out.training.eval_interval = t.get("eval_interval").as_u32(out.training.eval_interval);
      out.training.checkpoint_interval =
          t.get("checkpoint_interval").as_u32(out.training.checkpoint_interval);
      out.training.learning_rate =
          static_cast<float>(t.get("learning_rate").as_number(out.training.learning_rate));
      out.training.min_learning_rate =
          static_cast<float>(t.get("min_learning_rate").as_number(out.training.min_learning_rate));
      out.training.beta1 = static_cast<float>(t.get("beta1").as_number(out.training.beta1));
      out.training.beta2 = static_cast<float>(t.get("beta2").as_number(out.training.beta2));
      out.training.epsilon = static_cast<float>(t.get("epsilon").as_number(out.training.epsilon));
      out.training.weight_decay =
          static_cast<float>(t.get("weight_decay").as_number(out.training.weight_decay));
      out.training.grad_clip_norm =
          static_cast<float>(t.get("grad_clip_norm").as_number(out.training.grad_clip_norm));
      out.training.label_smoothing =
          static_cast<float>(t.get("label_smoothing").as_number(out.training.label_smoothing));
      out.training.seed = t.get("seed").as_u64(out.training.seed);
      out.training.num_threads = t.get("num_threads").as_u32(out.training.num_threads);
      out.training.use_sse41 = t.get("use_sse41").as_bool(out.training.use_sse41);
      out.training.compact_optimizer =
          t.get("compact_optimizer").as_bool(out.training.compact_optimizer);
      out.training.low_ram_activations =
          t.get("low_ram_activations").as_bool(out.training.low_ram_activations);
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("JSON config parse error: ") + ex.what();
    return false;
  }
}

bool save_experiment_config(const std::string& path, const ExperimentConfig& cfg, std::string& err) {
  std::ofstream out(path);
  if (!out.is_open()) {
    err = "Unable to write config file: " + path;
    return false;
  }
  out << "{\n"
      << "  \"name\": \"" << json_escape(cfg.name) << "\",\n"
      << "  \"model\": {\n"
      << "    \"vocab_size\": " << cfg.model.vocab_size << ",\n"
      << "    \"embed_dim\": " << cfg.model.embed_dim << ",\n"
      << "    \"hidden_dim\": " << cfg.model.hidden_dim << ",\n"
      << "    \"recurrent_layers\": " << cfg.model.recurrent_layers << ",\n"
      << "    \"memory_slots\": " << cfg.model.memory_slots << ",\n"
      << "    \"key_dim\": " << cfg.model.key_dim << ",\n"
      << "    \"value_dim\": " << cfg.model.value_dim << ",\n"
      << "    \"top_k\": " << cfg.model.top_k << ",\n"
      << "    \"memory_mode\": \"" << memory_mode_to_string(cfg.model.memory_mode) << "\",\n"
      << "    \"retrieval_temperature\": " << cfg.model.retrieval_temperature << ",\n"
      << "    \"tied_embeddings\": " << (cfg.model.tied_embeddings ? "true" : "false") << ",\n"
      << "    \"use_rmsnorm_residual\": " << (cfg.model.use_rmsnorm_residual ? "true" : "false")
      << ",\n"
      << "    \"pad_id\": " << cfg.model.pad_id << ",\n"
      << "    \"bos_id\": " << cfg.model.bos_id << ",\n"
      << "    \"eos_id\": " << cfg.model.eos_id << "\n"
      << "  },\n"
      << "  \"training\": {\n"
      << "    \"batch_size\": " << cfg.training.batch_size << ",\n"
      << "    \"seq_len\": " << cfg.training.seq_len << ",\n"
      << "    \"grad_accum_steps\": " << cfg.training.grad_accum_steps << ",\n"
      << "    \"max_steps\": " << cfg.training.max_steps << ",\n"
      << "    \"warmup_steps\": " << cfg.training.warmup_steps << ",\n"
      << "    \"eval_interval\": " << cfg.training.eval_interval << ",\n"
      << "    \"checkpoint_interval\": " << cfg.training.checkpoint_interval << ",\n"
      << "    \"learning_rate\": " << cfg.training.learning_rate << ",\n"
      << "    \"min_learning_rate\": " << cfg.training.min_learning_rate << ",\n"
      << "    \"beta1\": " << cfg.training.beta1 << ",\n"
      << "    \"beta2\": " << cfg.training.beta2 << ",\n"
      << "    \"epsilon\": " << cfg.training.epsilon << ",\n"
      << "    \"weight_decay\": " << cfg.training.weight_decay << ",\n"
      << "    \"grad_clip_norm\": " << cfg.training.grad_clip_norm << ",\n"
      << "    \"label_smoothing\": " << cfg.training.label_smoothing << ",\n"
      << "    \"seed\": " << cfg.training.seed << ",\n"
      << "    \"num_threads\": " << cfg.training.num_threads << ",\n"
      << "    \"use_sse41\": " << (cfg.training.use_sse41 ? "true" : "false") << ",\n"
      << "    \"compact_optimizer\": " << (cfg.training.compact_optimizer ? "true" : "false")
      << ",\n"
      << "    \"low_ram_activations\": " << (cfg.training.low_ram_activations ? "true" : "false")
      << "\n"
      << "  }\n"
      << "}\n";
  return true;
}

}  // namespace kenyacode
