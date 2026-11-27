# CPU Performance Engineering & Benchmarks

## Target Hardware Profile
- **CPU**: Intel Core i3-2120 (2 physical cores, 4 logical threads, Sandy Bridge)
- **SIMD**: SSE4.1 / SSE4.2 supported; **AVX2 is NOT available and NOT required**
- **RAM**: 12 GB DDR3
- **Storage**: HDD (buffered sequential/indexed sequence streaming)

## Engineering Choices
1. **Contiguous Row-Major Tensors**: All matrices are stored in contiguous `std::vector<float>` buffers with preallocated `SequenceCache` and `StepScratch` workspaces so forward/backward steps perform zero heap allocations.
2. **Runtime-Checked Optional SSE4.1**: Vector kernels (`dot`, `axpy`, `matvec_add`, `matvec_accum`, `matvec_t_accum`, `outer_accum`) live in a separate `-msse4.1` translation unit (`src/core/simd_sse41.cpp`) gated by `__builtin_cpu_supports("sse4.1")`. Baseline scalar code (`src/core/math_ops.cpp`) always compiles and runs identically within FP32 tolerance.
3. **Bounded Threading**: `ThreadPool` defaults to 2 threads (matching physical cores rather than oversubscribing 4 logical SMT threads on small hidden dimensions) and parallelizes only large vocabulary-scale projections (`rows >= 512`).

Run `./build/kenyacode bench --iters 50 --threads 2` to measure scalar vs. SSE4.1 kernel timings and full RASM forward throughput on the active CPU.
