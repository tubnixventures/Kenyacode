#include "tokenizer/bpe_tokenizer.hpp"

#include <cassert>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace kenyacode;

int main() {
  // 1. Base byte-level lossless roundtrip (ASCII, code indentation, punctuation, UTF-8, invalid bytes)
  ByteBPETokenizer base_tok;
  const std::vector<std::string> samples = {
      "function sum(a, b) {\n    return a + b; // indentation & operators\n}\n",
      "export async function greet(name: string): Promise<string> {\n\treturn `Hello, ${name}!`;\n}\n",
      "SELECT id, name FROM users WHERE active = 1 AND score >= 95;\n",
      "Unicode check: Nairobi \xE2\x86\x92 KenyaCode \xF0\x9F\x9A\x80\n",
      std::string("Malformed UTF-8 & null byte: \xFF\xFE\x80\x00XYZ", 36)};

  for (const auto& s : samples) {
    auto ids = base_tok.encode(s, false, false);
    std::string decoded = base_tok.decode(ids, true);
    assert(decoded == s);
  }

  // 2. Special tokens BOS/EOS handling
  {
    auto ids = base_tok.encode("abc", true, true);
    assert(ids.front() == ByteBPETokenizer::kBosId);
    assert(ids.back() == ByteBPETokenizer::kEosId);
    assert(base_tok.decode(ids, true) == "abc");
  }

  // 3. Deterministic BPE training & compression check
  std::vector<std::string> corpus = {
      "function add(a, b) { return a + b; }\n",
      "function sub(a, b) { return a - b; }\n",
      "function mul(a, b) { return a * b; }\n",
      "function div(a, b) { return a / b; }\n",
      "    return function_result;\n",
      "    return function_result;\n"};

  ByteBPETokenizer tok1, tok2;
  tok1.train_from_texts(corpus, 320);
  tok2.train_from_texts(corpus, 320);
  assert(tok1.vocab_size() > ByteBPETokenizer::kMinVocabSize);
  assert(tok1.vocab_crc32() == tok2.vocab_crc32());

  for (const auto& s : samples) {
    auto ids = tok1.encode(s, false, false);
    assert(tok1.decode(ids, true) == s);
  }

  // Verify compression on repeated keyword
  auto raw_len = base_tok.encode("function return function", false, false).size();
  auto bpe_len = tok1.encode("function return function", false, false).size();
  assert(bpe_len < raw_len);

  // 4. Serialization roundtrip
  const std::string tmp_path = "/tmp/kenyacode_test_vocab.kctok";
  std::string err;
  assert(tok1.save(tmp_path, err));
  ByteBPETokenizer tok_loaded;
  assert(tok_loaded.load(tmp_path, err));
  assert(tok_loaded.vocab_crc32() == tok1.vocab_crc32());
  assert(tok_loaded.encode(corpus[0]) == tok1.encode(corpus[0]));
  std::filesystem::remove(tmp_path);

  // 5. Streaming encode_stream chunk-boundary parity check
  {
    std::string long_text;
    for (int r = 0; r < 300; ++r) {
      long_text += "function add(a, b) { return a + b; }\n";
    }
    auto expected = tok1.encode(long_text, true, true);
    std::istringstream iss(long_text);
    std::vector<uint32_t> streamed;
    uint64_t total = tok1.encode_stream(
        iss,
        [&](const uint32_t* ids, size_t n) { streamed.insert(streamed.end(), ids, ids + n); },
        true, true, 4096);
    assert(total == expected.size());
    assert(streamed == expected);
  }

  std::cout << "test_tokenizer passed (vocab_size=" << tok1.vocab_size() << ")\n";
  return 0;
}
