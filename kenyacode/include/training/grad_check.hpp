#pragma once

#include "core/types.hpp"

#include <string>
#include <vector>

namespace kenyacode {

struct GradCheckEntry {
  std::string tensor_name;
  uint32_t params_checked = 0;
  float max_abs_error = 0.0f;
  float max_rel_error = 0.0f;
  bool passed = false;
};

struct GradCheckReport {
  std::string mode_name;
  bool all_passed = false;
  std::vector<GradCheckEntry> entries;
  bool optimizer_check_passed = false;
};

GradCheckReport run_finite_difference_gradcheck(MemoryMode mode, uint32_t samples_per_tensor = 12);

}  // namespace kenyacode
