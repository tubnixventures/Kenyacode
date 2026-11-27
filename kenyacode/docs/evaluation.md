# Evaluation & Ablation Protocol

## Recorded Metrics
- **Language Modeling**: Training loss, validation loss, test loss, perplexity ($\exp(\text{loss})$), top-1 token accuracy, top-5 token accuracy.
- **Programming Diagnostics (Static / Safe)**: Bracket/brace syntax balance rate on generated completions, token completion accuracy on held-out code splits. Generated code is **never** executed directly on the host machine.
- **English Diagnostics**: Coherence checks on controlled English prompts, held-out validation/test perplexity.
- **Efficiency**: Accuracy per 100k parameters, accuracy per training second, inference throughput (tokens/sec), latency (ms/token), and peak RSS RAM (`VmHWM`).

## Controlled Ablation Suite (`kenyacode ablate`)
All ablations share the exact same tokenizer, dataset split, random seed, batch size, sequence length, and step budget:
- **Experiment A**: Recurrent-only baseline (`memory_mode = "none"`).
- **Experiment B**: Recurrent + Dense Memory (`memory_mode = "dense"`, all 32 slots weighted).
- **Experiment C**: Recurrent + Sparse Associative Memory (`memory_mode = "sparse_topk"`, `top_k = 4`).
- **Experiment D**: Alternative Sparse Retrieval Size (`memory_mode = "sparse_topk"`, `top_k = 8`).
