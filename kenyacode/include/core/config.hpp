#pragma once

#include "core/types.hpp"

#include <map>
#include <string>
#include <vector>

namespace kenyacode {

struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bool_val = false;
  double num_val = 0.0;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::map<std::string, JsonValue> obj_val;

  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }
  bool has(const std::string& key) const {
    return type == Type::Object && obj_val.find(key) != obj_val.end();
  }
  const JsonValue& get(const std::string& key) const;
  std::string as_string(const std::string& def = "") const;
  double as_number(double def = 0.0) const;
  uint32_t as_u32(uint32_t def = 0) const;
  uint64_t as_u64(uint64_t def = 0) const;
  bool as_bool(bool def = false) const;
};

JsonValue parse_json(const std::string& text);
std::string json_escape(const std::string& s);

bool load_experiment_config(const std::string& path, ExperimentConfig& out, std::string& err);
bool save_experiment_config(const std::string& path, const ExperimentConfig& cfg, std::string& err);

}  // namespace kenyacode
