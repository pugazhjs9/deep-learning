# Chapter 4 — Sequence Modeling & Embeddings

> RNN · BPTT · Vanishing/Exploding gradients · LSTM · GRU · Word2Vec · GloVe

---

## Quick Revision

| Idea | One-line summary |
|------|------------------|
| **Vanilla RNN** | h_t = tanh(W h_{t−1} + U x_t + b) — recurrent hidden state |
| **BPTT** | Unroll RNN in time, then regular backprop on the unrolled graph |
| **Vanishing gradient** | Repeated Jacobian multiplication with eigenvalues < 1 ⇒ grads → 0 |
| **Exploding gradient** | Same with eigenvalues > 1 ⇒ grads → ∞ (fix: gradient clipping) |
| **LSTM** | Forget, Input, Output gates + cell state c_t (additive carryover) |
| **GRU** | Update + Reset gates; no separate cell state |
| **Skip-gram** | Predict context words from center word |
| **CBOW** | Predict center word from average of context |
| **GloVe** | Factorize log of co-occurrence count matrix |
| **Cosine similarity** | uᵀv / (‖u‖‖v‖) — magnitude-invariant |
| **King − Man + Woman ≈ Queen** | Semantic relations as linear directions |

### MEMORY TRICK — LSTM gates "FIO + C"
**F**orget → **I**nput → **O**utput, with **C**andidate writing into the **C**ell state.
Diagram: 3 sigmoids + 1 tanh + 1 cell-state highway.

---

# Part A — Multiple Choice (10 Q)

---

## Q1. Why are FF nets bad for sequences?

### CONCEPT
Feed-forward nets have **fixed input dimensions** and **no temporal recurrence**. Each position would need its own weights — no parameter sharing. They can't easily handle variable-length input nor model order.

### ANSWER: **B.** Fixed input size; no parameter sharing across positions; can't exploit temporal order.

---

## Q2. Vanilla RNN recurrence

### CONCEPT
The standard vanilla RNN: hidden state at time t depends on previous hidden state and current input through a nonlinearity (tanh).
```
h_t = tanh(W·h_{t−1} + U·x_t + b)
```

### ANSWER: **A.** h_t = tanh(W h_{t−1} + U x_t + b).

---

## Q3. BPTT meaning

### CONCEPT — Backpropagation Through Time
"Unroll" the RNN over T time steps into a deep feed-forward graph (same weights shared across copies). Apply standard backprop on this graph; the gradient of the loss w.r.t. shared parameters = sum of gradients across all time-copies.

### ANSWER: **A.** Unrolling the RNN over the sequence and applying standard backprop.

---

## Q4. Vanilla RNN problems on long sequences

### CONCEPT
The Jacobian `∂h_t/∂h_{t-1}` is multiplied at every step. After T steps the product is `J^T`. If the dominant eigenvalue:
- **< 1** → product → 0 → **vanishing gradient** (early signal lost).
- **> 1** → product → ∞ → **exploding gradient**.

Both make long-range learning hard. Vanishing limits memory; exploding destabilizes training.

### ANSWER: **A, B, C** are true. D is false.

---

## Q5. LSTM forget gate role

### CONCEPT — LSTM cell
- `f_t = σ(W_f · [h_{t−1}, x_t] + b_f)` — forget gate: 0=erase, 1=keep.
- `c_t = f_t ⊙ c_{t−1} + i_t ⊙ č_t` — cell state update.
The forget gate decides how much of the **previous cell state c_{t−1}** survives.

### ANSWER: **A.** Controls fraction of previous cell state c_{t−1} retained.

---

## Q6. GRU vs LSTM differences

### CONCEPT
GRU has only 2 gates (update z, reset r). No separate cell state — hidden state h_t serves as memory. Fewer params (~75% of an LSTM with same hidden size). Both train with BPTT.

### ANSWER: **A, B, C** are true. D is false.

---

## Q7. Skip-gram objective

### CONCEPT
**Skip-gram**: given a center word, predict each surrounding context word.
**CBOW**: given context words (averaged), predict center word.

### ANSWER: **B.** Predict surrounding context words from the centre word.

---

## Q8. GloVe training objective

### CONCEPT — GloVe
GloVe factorizes the global co-occurrence count matrix X (Xᵢⱼ = how often word i appears near word j) such that:
```
w_iᵀ · w̃_j + b_i + b̃_j ≈ log X_ij
```
with weights f(X_ij) downweighting rare and frequent pairs. Hence "Global Vectors".

### ANSWER: **B.** Factorizing co-occurrence count matrix so wᵢᵀw̃ⱼ + bᵢ + b̃ⱼ ≈ log Xᵢⱼ.

---

## Q9. Cosine similarity advantages

### CONCEPT
Cosine sim = `uᵀv / (‖u‖‖v‖)`. Range [−1, 1]. Pure directional measure — magnitude doesn't matter.
- High-dim embeddings typically have similar norms; direction encodes meaning.
- Bounded, interpretable, easy to compute.

### ANSWER: **A, B, C** are true. D is false (Euclidean still computable).

---

## Q10. King − Man + Woman ≈ Queen

### CONCEPT
The "analogy" is the famous result that vector arithmetic encodes semantic relations: `v_king − v_man + v_woman ≈ v_queen`.
This suggests "royalty" and "gender" are approximately **linear directions** in embedding space.

### ANSWER: **B.** Word2Vec encodes certain semantic relations as approximately linear directions.

---

# Part B — Match the Following (5 Q)

---

## Q1. Sequence-modeling patterns

### CONCEPT — Five canonical patterns
```
1-to-1:  Image → label (regular classification)
1-to-N:  Image → caption (one in, many out)
N-to-1:  Sentence → sentiment (many in, one out)
N-to-N aligned: Sentence → POS tag per token (same length)
N-to-M (encoder-decoder): EN sentence → FR sentence (different lengths)
```

### ANSWER
| # | Pattern | Match |
|---|---------|-------|
| 1 | One-to-one | **B** Image classification |
| 2 | One-to-many | **A** Image caption |
| 3 | Many-to-one | **C** Sentence → sentiment |
| 4 | Many-to-many aligned | **E** Per-token POS |
| 5 | Many-to-many enc-dec | **D** Machine translation |

---

## Q2. LSTM internals

### CONCEPT — LSTM equations recap
```
f_t = σ(W_f [h_{t-1}, x_t] + b_f)         (forget)
i_t = σ(W_i [h_{t-1}, x_t] + b_i)         (input)
č_t = tanh(W_c [h_{t-1}, x_t] + b_c)      (candidate)
c_t = f_t ⊙ c_{t-1} + i_t ⊙ č_t           (cell state update)
o_t = σ(W_o [h_{t-1}, x_t] + b_o)         (output gate)
h_t = o_t ⊙ tanh(c_t)                     (hidden output)
```

### ANSWER
| # | Signal | Match |
|---|--------|-------|
| 1 | Forget gate f_t | **C** Controls retention of c_{t−1} |
| 2 | Input gate i_t | **D** How much candidate is written |
| 3 | Candidate č_t | **A** New info proposed |
| 4 | Cell state c_t | **B** Long-term memory |
| 5 | Output gate / h_t | **E** Filtered cell state shown out |

---

## Q3. GRU components

### CONCEPT — GRU equations
```
z_t = σ(W_z [h_{t-1}, x_t])                 (update)
r_t = σ(W_r [h_{t-1}, x_t])                 (reset)
ĥ_t = tanh(W [r_t ⊙ h_{t-1}, x_t])          (candidate)
h_t = (1−z_t) ⊙ h_{t-1} + z_t ⊙ ĥ_t         (convex mix)
```

### ANSWER
| # | Component | Match |
|---|-----------|-------|
| 1 | Update gate z_t | **C** How much new replaces old |
| 2 | Reset gate r_t | **A** How much past mixes into candidate |
| 3 | Candidate ĥ_t | **E** New proposed hidden state |
| 4 | New h_t | **B** Convex combination |
| 5 | Concat [h_{t-1}, x_t] | **D** Joint input for gates |

---

## Q4. Embedding methods

### ANSWER
| # | Method | Match |
|---|--------|-------|
| 1 | Skip-gram | **B** Predict context from center |
| 2 | CBOW | **A** Predict center from avg context |
| 3 | GloVe | **C** log X_ij approximation |
| 4 | Negative sampling | **D** Cheaper alternative to full softmax |
| 5 | t-SNE | **E** Visualization preserving local nbhds |

---

## Q5. Distance/similarity formulas

### CONCEPT
- Cosine: `uᵀv / (‖u‖‖v‖)`
- Euclidean: `√Σ(uᵢ−vᵢ)²`
- Dot product: `Σ uᵢvᵢ`
- Manhattan: `Σ|uᵢ−vᵢ|`
- NLL: `−Σ log p(yᵢ|xᵢ)`

### ANSWER
| # | Metric | Match |
|---|--------|-------|
| 1 | Cosine | **C** uᵀv / (‖u‖‖v‖) |
| 2 | Euclidean | **B** √Σ(uᵢ−vᵢ)² |
| 3 | Dot product | **D** Σuᵢvᵢ |
| 4 | Manhattan | **A** Σ\|uᵢ−vᵢ\| |
| 5 | NLL | **E** −Σ log p(yᵢ\|xᵢ) |

---

# Part C — Short Answer (5 Q)

---

## Q1. Parameter sharing in RNNs

### ANSWER
RNNs use the **same weights W, U, b at every time step**. This:
1. Drastically reduces parameter count (vs assigning per-position weights).
2. Lets the network **generalize across positions** — a pattern learned at t=3 can apply at t=100.
3. Allows handling of **variable-length** sequences (no fixed-size weight matrix per position).

---

## Q2. Why gradient clipping helps explosion not vanishing

### ANSWER
- **Exploding gradients** show up as huge gradient norms; **clipping** rescales them to a max threshold ⇒ stable update step.
- **Vanishing gradients** are *already tiny* — clipping doesn't grow them, it can only shrink. So clipping doesn't help vanishing; you need architectural fixes (LSTM/GRU/residual) instead.

---

## Q3. LSTM cell-state update equation

### ANSWER
```
c_t = f_t ⊙ c_{t-1} + i_t ⊙ č_t
```
**Why it mitigates vanishing**: the update is **additive**, not multiplicative through a nonlinearity. When f_t ≈ 1, c_t ≈ c_{t-1} + something — gradient flows through the cell-state "highway" with derivative ≈ 1, not shrinking with depth. This preserves long-range gradient signals.

---

## Q4. CBOW vs Skip-gram

### ANSWER
- **CBOW** averages context → faster training (one prediction per window), but tends to smooth out rare-word signals → less accurate on rare words.
- **Skip-gram** produces multiple training pairs per window (one per context word) → slower, but each rare word participates in many predictions → better quality for rare words.

Rule of thumb: small corpus / rare words → Skip-gram; huge corpus / common words → CBOW (faster).

---

## Q5. Why analogies sometimes fail

### ANSWER
1. **Frequency bias**: high-frequency words have norms / directions skewed by training data, distorting linear arithmetic.
2. **Polysemy**: a word like "bank" has multiple meanings collapsed into one vector — analogies break.
3. **Cultural/dataset bias**: e.g., "doctor − man + woman ≈ nurse" reflects training-data stereotypes, not semantic equivalence.

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) BPTT derivation

### Setup
- h_t = tanh(W h_{t-1} + U x_t)
- ŷ_t = V h_t
- L = Σ_t L_t(ŷ_t, y_t)

### Derivation of ∂L/∂W

For each time step τ, the loss L_τ depends on h_τ, which depends recursively on h_{τ-1}, h_{τ-2}, ..., h_0. So:
```
∂L/∂W = Σ_τ ∂L_τ/∂W
∂L_τ/∂W = Σ_{k≤τ} (∂L_τ/∂h_τ)·(∂h_τ/∂h_k)·(∂h_k/∂W)
```

The critical factor is:
```
∂h_τ/∂h_k = ∏_{t=k+1}^{τ} ∂h_t/∂h_{t-1}
          = ∏_{t=k+1}^{τ} diag(1 − tanh²(z_t)) · Wᵀ
```

This is a product of (τ−k) Jacobians.

### Vanishing/Exploding source
The product of Jacobians' eigenvalues:
- If all < 1 → product → 0 over many steps → **vanishing**.
- If any > 1 → product → ∞ → **exploding**.

The repeated multiplication by `W` (and tanh' factor in [0,1]) is the culprit.

---

## Q2. (5 pts) Full LSTM equations

### Equations (one time step)
Input: previous hidden h_{t-1}, previous cell c_{t-1}, current input x_t. Let `[h_{t-1}, x_t]` denote concatenation.

```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)      ← FORGET gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)      ← INPUT gate
č_t = tanh(W_c · [h_{t-1}, x_t] + b_c)   ← CANDIDATE
c_t = f_t ⊙ c_{t-1} + i_t ⊙ č_t          ← CELL STATE UPDATE
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)      ← OUTPUT gate
h_t = o_t ⊙ tanh(c_t)                    ← HIDDEN OUTPUT
```

### Why this beats vanilla RNN
- **Additive cell-state update** with f_t ≈ 1 ⇒ **gradient highway**: long-range dependencies preserved (no exponential decay).
- **Gates** provide learned forgetting / writing — model picks what's worth remembering vs discarding.
- **Decoupling memory (c) and exposed state (h)**: c carries persistent info, h is a filtered view per time step.

---

## Q3. (5 pts) GRU equations & vs LSTM

### GRU equations
```
z_t = σ(W_z · [h_{t-1}, x_t] + b_z)             ← UPDATE gate
r_t = σ(W_r · [h_{t-1}, x_t] + b_r)             ← RESET gate
ĥ_t = tanh(W · [r_t ⊙ h_{t-1}, x_t] + b)        ← CANDIDATE
h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ ĥ_t           ← CONVEX MIX
```

### Comparison

| Axis | LSTM | GRU |
|------|------|-----|
| Params | 4 gates' worth of weights (~4·(h+x)·h) | 3 (~3·(h+x)·h) → **~25% fewer** |
| Memory | Separate cell state c + hidden h | Single h doubles as memory |
| Empirical | Slightly better for very long sequences with rich dependencies | Often faster to train; comparable accuracy on most tasks |

GRU is a "simpler, faster" alternative; LSTM is a "more flexible, slightly heavier" choice. Empirically the gap is small.

---

## Q4. (5 pts) Skip-gram with Negative Sampling (SGNS)

### Concept
Original Skip-gram softmax over the full vocabulary V is expensive (O(|V|) per step). **Negative sampling** approximates by training **binary classifiers**: distinguish a true (center, context) pair from K **negative** sampled pairs.

### Loss for one (center c, true context w):
```
L_SGNS(c, w) = − log σ(v_wᵀ u_c) − Σ_{k=1}^K E_{w_k ~ P_n} [log σ(−v_{w_k}ᵀ u_c)]
```
where:
- `u_c` = center-word embedding.
- `v_w` = context-word embedding.
- σ = sigmoid.
- P_n = noise distribution (often unigram^0.75, downweighting frequent words).

### Why cheaper
- Full softmax: gradient touches **all |V|** rows of the output matrix per sample (O(|V|)).
- SGNS: each sample updates **1 positive + K negatives** = O(K), typically K = 5–20.
- Reduces per-sample cost by ~|V|/(K+1) — orders of magnitude (V ~ 10⁵, K ~ 5).

---

## Q5. (5 pts) Embedding geometry — analogies

### (a) Geometric assumptions enabling linear analogies

1. **Semantic relations correspond to (approximately) constant offsets**: the "gender" relation contributes a similar vector regardless of base word: v_king − v_queen ≈ v_man − v_woman ≈ "male→female" vector.
2. **Approximate linearity / parallelogram property** in embedding space: word pairs related by the same relation form parallel "translation vectors", making vector arithmetic meaningful.

### (b) Experiment using cosine similarity

```
Given vectors v_king, v_man, v_woman:
1. Compute target = v_king − v_man + v_woman.
2. For every word w in vocabulary, compute cos(target, v_w) excluding {king, man, woman}.
3. Return top-1 nearest word.
4. If the top-1 is "queen", the analogy holds.

Evaluate over a benchmark (e.g., the Mikolov analogy dataset of ~19k questions)
to compute analogy-accuracy. Quality embeddings (Word2Vec, GloVe) achieve
60–80% on syntactic+semantic analogies.
```

---

# Part E — Diagrams (5 Q)

---

## Q1. Vanilla RNN unrolled 3 steps

```
        x₁              x₂              x₃
        │               │               │
        ▼               ▼               ▼
   ┌────────┐       ┌────────┐       ┌────────┐
h₀→│ tanh   │ h₁ → │ tanh   │ h₂ → │ tanh   │ → h₃
   └────────┘       └────────┘       └────────┘
        │               │               │
        ▼               ▼               ▼
       ŷ₁              ŷ₂              ŷ₃

  Recurrence:  h_t = tanh(W h_{t-1} + U x_t)
  Output:      ŷ_t = V h_t

  Same parameters W, U, V shared at every time step.
```

---

## Q2. LSTM cell

```
                          c_{t-1}
                            │
                            │  (cell state highway)
                            ▼
                   ⊙────────────────⊕──────► c_t
                   │ f_t            │
                   │                │ i_t ⊙ č_t
   h_{t-1} ──┐    │                │
              ├──►σ─── f_t  ───────┘ |
   x_t    ──┤
              ├──►σ─── i_t  ────┐    │
              │                  ⊙───┘
              ├──► tanh─ č_t ───┘
              │
              ├──►σ─── o_t  ────┐
                                  ⊙───► h_t
              tanh(c_t)──────────┘
```

```mermaid
graph LR
   Cprev[c_{t-1}] --> Fmul((⊙))
   Ft[f_t σ] --> Fmul
   Fmul --> Cadd((+))
   It[i_t σ] --> Imul((⊙))
   Ct[č_t tanh] --> Imul
   Imul --> Cadd
   Cadd --> Ct_new[c_t]
   Ct_new --> Tanh[tanh]
   Ot[o_t σ] --> Omul((⊙))
   Tanh --> Omul
   Omul --> Ht[h_t]
```

---

## Q3. GRU cell

```
           h_{t-1}                              x_t
              │                                  │
              ├───┬─────────────────────────┐    │
              │   │                          │    │
              │   ▼                          ▼    ▼
              │  σ ── z_t                   σ ── r_t
              │   │                              │
              │   │     ┌────────────────────────┘
              │   │     │
              │   │     ⊙
              │   │     │
              │   │     ▼
              │   │   tanh ── ĥ_t
              │   │
              │   │     1−z_t        z_t
              │   ▼      │            │
              │   ⊙      │            ⊙
              │   │      ▼            │
              │   │      ⊕────────────┘
              │   │      │
              │   │      ▼
              └───┴─────► h_t
```

Key: `h_t = (1 − z_t)·h_{t-1} + z_t·ĥ_t` — convex combination of past and proposed.

---

## Q4. BPTT computational graph (3 steps)

```
x₁    x₂    x₃
 │     │     │
 ▼     ▼     ▼
h₀──►h₁──►h₂──►h₃
       │     │     │
       ▼     ▼     ▼
       ŷ₁    ŷ₂    ŷ₃
       │     │     │
       ▼     ▼     ▼
       L₁    L₂    L₃
                    │
              ←─────┘  gradient flows back:
              ∂L₃/∂h₃ → ∂L₃/∂h₂ → ∂L₃/∂h₁
                 (via product of Jacobians ∂h_t/∂h_{t-1})

The repeated Jacobian product is the source of vanishing/exploding gradients.
```

---

## Q5. Word2Vec analogy in 2-D

```
        queen ●  ───┐
                       │  ←──── translation vector
                       │       ≈ "male → female"
        king  ●  ───┘
         │
         │  ≈ "non-royal → royal"
         │
        man   ●  ───┐
                       │  ←──── same translation vector
        woman ●  ───┘

      v_king − v_man ≈ v_queen − v_woman
   ⇒  v_king − v_man + v_woman ≈ v_queen
```

Parallel arrows = same relation = same offset in embedding space.

---

## End of Chapter 4

Exam-ready takeaways:
1. **LSTM equations** (6 lines). Memorize — common 5-mark Q.
2. **Cell-state highway** = additive update with f_t = mitigates vanishing.
3. **GRU**: update + reset gates, no cell state.
4. **Skip-gram = context from center**, **CBOW = center from context**.
5. **Cosine sim**: bounded, magnitude-invariant; standard for word analogies.
