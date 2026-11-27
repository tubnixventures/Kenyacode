# RASM — Recurrent Associative Sparse Model Architecture

## Overview
KenyaCode implements **RASM**, a CPU-first neural language model combining a single-layer gated recurrent state engine with a learned key-value associative memory bank accessed via top-$k$ sparse retrieval.

## Component Dimensions (Base Configuration)
| Component | Symbol | Initial Value |
|---|---|---|
| Vocabulary Size | $V$ | 8,192 |
| Embedding Dimension | $D_e$ | 128 |
| Hidden State Dimension | $D_h$ | 192 |
| Recurrent Layers | $L$ | 1 |
| Memory Slots | $M$ | 128 |
| Memory Key Dimension | $D_k$ | 48 |
| Memory Value Dimension | $D_v$ | 48 |
| Retrieved Memory Slots | $K$ | 4 |
| Precision | — | FP32 |
| Output Projection | — | Tied ($E \in \mathbb{R}^{V \times D_e}$) |

## Exact Parameter Count Derivation (Base Configuration)
- **Token Embeddings (Tied Input/Output)**: $E \in \mathbb{R}^{8192 \times 128} = 1,048,576$
- **Gated Recurrent Engine**:
  - Update gate ($W_z, U_z, b_z$): $192 \times 128 + 192 \times 192 + 192 = 61,632$
  - Reset gate ($W_r, U_r, b_r$): $192 \times 128 + 192 \times 192 + 192 = 61,632$
  - Candidate state ($W_g, U_g, W_{gm}, b_g$): $192 \times 128 + 192 \times 192 + 192 \times 48 + 192 = 70,848$
  - Recurrent subtotal: $194,112$
- **Learned Associative Sparse Memory**:
  - Query projection ($W_q, b_q$): $48 \times (192 + 128) + 48 = 15,408$
  - Memory keys ($K_{\text{mem}}$): $128 \times 48 = 6,144$
  - Memory values ($V_{\text{mem}}$): $128 \times 48 = 6,144$
  - Memory subtotal: $27,696$
- **Predictive Integration & Output Bias**:
  - Integration ($W_o, W_m, b_o$): $128 \times 192 + 128 \times 48 + 128 = 30,848$
  - Output bias ($b_v$): $8,192$
  - Output subtotal: $39,040$
- **Total Trainable Parameters**: **$1,309,424$** ($\approx 5.00\text{ MiB}$ FP32 weights, $\approx 5.00\text{ MiB}$ FP32 gradients, $\approx 10.00\text{ MiB}$ AdamW states).

Verify dynamically at any time via `./build/kenyacode inspect --config configs/base.json`.
