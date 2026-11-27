# Training Engine Specification

## Optimization & Schedule
- **Optimizer**: Custom AdamW (`beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`, decoupled `weight_decay=0.01`).
  - Weight decay applies to 2D parameter matrices (`Wz, Uz, Wr, Ur, Wg, Ug, Wgm, Wq, K_mem, V_mem, Wo, Wm`) and is excluded from 1D biases and token embeddings `E`.
- **Learning-Rate Schedule**: Linear warmup for `warmup_steps`, followed by cosine decay from `learning_rate` (`0.0003`) to `min_learning_rate` (`0.00003`).
- **Gradient Clipping**: Global L2 norm clipping (`max_norm = 1.0`) across all parameter gradients after dividing accumulated gradients by the total valid (non-padded) token count.
- **Numerical Stability Checks**: Every step validates finiteness (`std::isfinite`) of gradient norms and updated parameters before committing.

## Gradient Checking Protocol
Run `./build/kenyacode gradcheck` (or `./build/test_rasm_gradcheck`) before training after any model modification. It checks central finite differences across every parameter group (`E`, `Wz/Uz/bz`, `Wr/Ur/br`, `Wg/Ug/Wgm/bg`, `Wq/bq/K_mem/V_mem`, `Wo/Wm/bo/bv`) in `none`, `dense`, and `sparse_topk` modes.

## Interruption & Resumption
Training writes atomic `.kc` checkpoints (`latest.kc` and `best.kc`) containing model weights, model config, tokenizer CRC metadata, step counter, AdamW `m`/`v` state tensors, and RNG state. Pass `--resume models/<run>/latest.kc` to continue training deterministically.
