# KenyaCode (RASM — Recurrent Associative Sparse Model)

KenyaCode is an independent, from-scratch C++20 neural language model research project investigating **RASM (Recurrent Associative Sparse Model)** for general English and software engineering on CPU-only hardware (specifically targeting an Intel Core i3-2120 with 2 physical cores, 12 GB DDR3, SSE4.1/4.2, and no AVX2).

## Core Principles
- **Zero external ML/numerical frameworks**: Custom tensors, custom BPE tokenizer, custom forward/backward/BPTT, custom AdamW optimizer, custom streaming dataset pipeline, custom `.kc` binary checkpoints, and custom inference runtime.
- **No pretrained weights**: All models initialize randomly and train from scratch.
- **Correctness before speed**: Verified with unit tests and finite-difference gradient checking across every parameter tensor.
- **Controlled ablations**: Recurrent-only vs. Dense Memory vs. Sparse Top-k Memory under identical tokenizers, splits, and optimization budgets.

## Build & Test

### With GNU Make
```bash
cd kenyacode
make all
make test
```

### With CMake
```bash
cd kenyacode
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

## CLI Usage
```bash
./build/kenyacode inspect --config configs/base.json
./build/kenyacode gradcheck
./build/kenyacode tokenizer train --data data/raw --out data/processed/vocab.kctok --vocab-size 8192
./build/kenyacode dataset prepare --input data/raw --out data/processed --tokenizer data/processed/vocab.kctok --seq-len 64
./build/kenyacode train --config configs/small.json --data data/processed --out-dir models/small_run
./build/kenyacode evaluate --checkpoint models/small_run/latest.kc --tokenizer data/processed/vocab.kctok --data data/processed
./build/kenyacode generate --checkpoint models/small_run/latest.kc --tokenizer data/processed/vocab.kctok --prompt "function add(a, b) {"
./build/kenyacode ablate --data data/processed --tokenizer data/processed/vocab.kctok --steps 30
./build/kenyacode bench --iters 50 --threads 2
```

## Documentation
- `docs/architecture.md` — RASM topology, shapes, and exact parameter counts
- `docs/mathematics.md` — Forward equations, BPTT, and discrete top-k gradient derivation
- `docs/training.md` — AdamW, LR schedule, gradient clipping, and stability checks
- `docs/dataset.md` — Streaming pipeline, secret scrubbing, deduplication, and licensing
- `docs/evaluation.md` — Language-model, programming, and English evaluation protocol
- `docs/benchmarks.md` — Kernel and ablation benchmarking methodology
