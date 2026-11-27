#include "dataset/dataset_pipeline.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace kenyacode;
namespace fs = std::filesystem;

int main() {
  // 1. Secret scrubbing while preserving code syntax
  uint64_t redactions = 0;
  std::string raw_code =
      "const api_key = \"sk-proj-1234567890abcdef\";\n"
      "const aws = \"AKIAIOSFODNN7EXAMPLE1\";\n"
      "function ok(x) {\n    return x * 2;\n}\n";
  std::string clean = scrub_secrets(raw_code, redactions);
  assert(redactions >= 2);
  assert(clean.find("sk-proj-1234567890abcdef") == std::string::npos);
  assert(clean.find("AKIAIOSFODNN7EXAMPLE1") == std::string::npos);
  assert(clean.find("function ok(x) {\n    return x * 2;\n}") != std::string::npos);

  // 2. Corruption detection
  assert(is_corrupted_or_binary(std::string("abc\0def", 7)));
  assert(!is_corrupted_or_binary("int main() { return 0; }\n"));

  // 3. Source-based deterministic split consistency
  assert(assign_split_by_source("repo_alpha/main.cpp") ==
         assign_split_by_source("repo_alpha/main.cpp"));

  // 4. Streaming directory preparation & deduplication
  const fs::path tmp_raw = "/tmp/kc_ds_test_raw";
  const fs::path tmp_out = "/tmp/kc_ds_test_out";
  fs::remove_all(tmp_raw);
  fs::remove_all(tmp_out);
  fs::create_directories(tmp_raw / "code");
  fs::create_directories(tmp_raw / "english");

  for (int i = 0; i < 6; ++i) {
    std::ofstream f(tmp_raw / "code" / ("mod_" + std::to_string(i) + ".js"));
    f << "function fn_" << i << "(x) {\n    return x + " << i << ";\n}\n";
  }
  // Duplicate file
  {
    std::ofstream f(tmp_raw / "code" / "mod_0_dup.js");
    f << "function fn_0(x) {\n    return x + 0;\n}\n";
  }
  for (int i = 0; i < 4; ++i) {
    std::ofstream f(tmp_raw / "english" / ("doc_" + std::to_string(i) + ".txt"));
    f << "Software architecture relies on modular interfaces and clear specifications number "
      << i << ".\n";
  }

  ByteBPETokenizer tok;
  tok.init_base();
  DatasetStats st;
  std::string err;
  assert(prepare_dataset_directory(tmp_raw.string(), tmp_out.string(), tok, 16, st, err));
  assert(st.files_duplicate_skipped == 1);
  assert(st.files_kept == 10);

  StreamingSequenceReader reader;
  assert(reader.open((tmp_out / "train.kcds").string(), 16, 0, err));
  SequenceBatch batch;
  assert(reader.read_batch(2, batch));
  assert(batch.batch_size == 2);
  assert(batch.inputs.size() == 32);
  assert(batch.targets[0] == batch.inputs[1]);

  fs::remove_all(tmp_raw);
  fs::remove_all(tmp_out);
  std::cout << "test_dataset passed\n";
  return 0;
}
