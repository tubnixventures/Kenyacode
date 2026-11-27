# KenyaCode — Engineering & Research Agent Guidelines

## Project Identity
- **Project**: KenyaCode
- **Architecture**: RASM (Recurrent Associative Sparse Model)
- **Language**: C++20 (Standard Library only; zero external ML, autodiff, or BLAS frameworks)
- **Target Hardware**: Intel Core i3-2120 (2 physical cores / 4 logical threads, 12 GB DDR3, SSE4.1/SSE4.2, **NO AVX2**, HDD storage)

## Strict Engineering Rules
1. **No External ML Libraries**: Never introduce PyTorch, TensorFlow, ONNX, GGML, llama.cpp, Eigen, OpenBLAS, or any downloaded weights.
2. **Hardware Compatibility**: Never require AVX2 or FMA instructions. Keep baseline scalar paths functional and verified; gate SSE4.1 paths behind compile/runtime checks.
3. **Mathematical Correctness First**: Run `kenyacode_tests` and `kenyacode gradcheck` before trusting any model or optimizer change. Finite-difference gradient checks must pass within documented FP32 tolerances.
4. **Discrete Top-k Gradient Discipline**: Top-k memory slot selection is discrete. Backpropagation computes exact gradients conditioned on the selected index set $S(t)$ and must document this explicitly.
5. **Memory & Storage Discipline**: Never load large corpora wholly into RAM. Use streaming dataset preparation and bounded buffers for HDD/12 GB RAM predictability.
6. **Empirical Honesty**: Report measured parameter counts, RAM, training time, perplexity, and accuracy across controlled ablations. Never fabricate or extrapolate unmeasured claims.
