# Dataset Pipeline & Licensing Strategy

## Domain Distribution Hypothesis
- **65% Software Engineering & Programming**: JavaScript, TypeScript, Python, C++, Java, SQL, HTML, CSS, algorithms, data structures, REST APIs, testing, debugging, and code documentation.
- **35% General English**: Grammar, reading comprehension, summarization, technical explanation, and conversational clarity.

## Preprocessing Guarantees
1. **Code-Aware Normalization**: Normalizes `CRLF` to `LF` while preserving indentation, tabs, punctuation, operators, and brackets.
2. **Secret Scrubbing**: Redacts PEM private keys, API key prefixes (`AKIA`, `ghp_`, `sk-proj-`, `sk-live-`, `xoxb-`), and `password` / `api_key` / `access_token` assignments prior to tokenization.
3. **Corruption & Binary Filtering**: Rejects empty files, files with null bytes, and files exceeding 5% non-whitespace control characters.
4. **Deduplication**: Content-level 64-bit FNV-1a deduplication prevents duplicate files from inflating training or leaking across splits.
5. **Source-Level Splitting**: Splits deterministically (`80% train / 10% val / 10% test`) keyed by source/repository path so files from the same module/project do not leak across splits.
6. **Bounded Streaming Access**: Writes packed `.kcds` token streams and reads sequences on demand without loading entire corpora into RAM.
7. **Provenance & Licensing**: Every raw corpus folder must include a `MANIFEST.json` recording source, license, and permitted training use.
