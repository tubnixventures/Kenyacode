# Mathematical Formulation & Backpropagation Through Time

## 1. Forward Equations at Timestep $t$

1. **Embedding Lookup**:
   $$e(t) = E[x(t)] \in \mathbb{R}^{D_e}$$

2. **Associative Memory Query & Top-$k$ Sparse Retrieval**:
   $$c(t) = [h(t-1); e(t)] \in \mathbb{R}^{D_h + D_e}, \quad q(t) = W_q c(t) + b_q \in \mathbb{R}^{D_k}$$
   $$s_j(t) = \frac{\langle q(t), K_{\text{mem}}[j] \rangle}{\sqrt{D_k}}, \quad j \in \{0, \dots, M-1\}$$
   $$S(t) = \text{TopK}(s(t), K) \quad (\text{deterministic tie-breaking on lowest slot index } j)$$
   $$a_j(t) = \frac{\exp((s_j(t) - s_{\max}(t)) / \tau)}{\sum_{l \in S(t)} \exp((s_l(t) - s_{\max}(t)) / \tau)}, \quad j \in S(t)$$
   $$m(t) = \sum_{j \in S(t)} a_j(t) V_{\text{mem}}[j] \in \mathbb{R}^{D_v}$$

3. **Gated Recurrent State Engine**:
   $$z(t) = \sigma(W_z e(t) + U_z h(t-1) + b_z)$$
   $$r(t) = \sigma(W_r e(t) + U_r h(t-1) + b_r)$$
   $$\tilde{h}(t) = r(t) \odot h(t-1)$$
   $$g(t) = \tanh(W_g e(t) + U_g \tilde{h}(t) + W_{gm} m(t) + b_g)$$
   $$h(t) = z(t) \odot h(t-1) + (1 - z(t)) \odot g(t)$$

4. **Predictive Integration & Tied Output**:
   $$u(t) = \tanh(W_o h(t) + W_m m(t) + b_o) \in \mathbb{R}^{D_e}$$
   $$\text{logits}(t) = E u(t) + b_v \in \mathbb{R}^V, \quad p(t) = \text{softmax}(\text{logits}(t))$$

## 2. Discrete Top-$k$ Gradient Treatment

Top-$k$ slot selection $S(t) = \text{TopK}(s(t), K)$ is piecewise constant almost everywhere and discontinuous at slot-ranking boundaries. During backward propagation:
- We **do not** fabricate a smooth derivative through the discrete argmax/top-$k$ index selection.
- Instead, we compute the **exact Jacobian conditioned on the selected index set $S(t)$**:
  - Gradients $\nabla_{V_{\text{mem}}[j]}$ and $\nabla_{K_{\text{mem}}[j]}$ are accumulated only for $j \in S(t)$.
  - Softmax gradients $\nabla_{s_j(t)} = \frac{a_j(t)}{\tau}(\nabla_{a_j(t)} - \sum_{l \in S(t)} a_l(t)\nabla_{a_l(t)})$ flow back to $q(t)$ and $K_{\text{mem}}[j]$ for $j \in S(t)$.
  - Unselected slots $j \notin S(t)$ receive zero gradient at step $t$.
- Finite-difference gradient checks hold $S(t)$ fixed across $\theta \pm \epsilon$ perturbations to verify exact analytical equivalence.
