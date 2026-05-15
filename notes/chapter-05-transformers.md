# Chapter 5 — The Transformer Revolution

> Attention · Q/K/V · Multi-head · Positional Encoding · Causal Masking · Train vs Inference

---

## Quick Revision

| Idea | One-line summary |
|------|------------------|
| **Seq2Seq bottleneck** | Fixed-size context vector → fails on long inputs |
| **Bahdanau (additive)** | Score = vᵀ tanh(W₁s + W₂h) — MLP-based |
| **Luong (multiplicative)** | Score = sᵀWh — dot-product-based |
| **Scaled dot-product** | softmax(QKᵀ/√d_k)·V |
| **Multi-head** | h parallel attentions of dim d_k = d_model/h, then concat + W_O |
| **Positional encoding** | Sinusoidal sin/cos with varying frequencies |
| **Causal mask** | Add −∞ to forbidden logits before softmax |
| **Cross-attention** | Q from decoder, K/V from encoder |
| **LayerNorm** | Normalize across features per token (not batch) |
| **Teacher forcing** | Feed ground-truth tokens during training; parallel decoding |
| **KV-cache** | Cache K, V at inference to avoid recompute |

### MEMORY TRICK — Attention is "QKV-Soft-V"
**Q**uery says "what I want"; **K**ey says "what I have"; **V**alue is "the payload"; **Soft**max normalizes; multiply by **V** to mix.

### Transformer block sketch (memorize!)
```
Encoder block:                       Decoder block:
   x                                    y
   │                                    │
   ┌─→ Multi-Head Self-Attention        ┌─→ Masked Multi-Head Self-Attention
   │       │                            │       │
   └───→ Add & LayerNorm                └───→ Add & LayerNorm
            │                                    │
            ┌─→ Feed-Forward                     ┌─→ Cross-Attention (Q=dec, K,V=enc)
            │       │                            │       │
            └───→ Add & LayerNorm                └───→ Add & LayerNorm
                                                       │
                                                       ┌─→ Feed-Forward
                                                       │       │
                                                       └───→ Add & LayerNorm
```

---

# Part A — Multiple Choice (10 Q)

---

## Q1. Seq2Seq information bottleneck

### CONCEPT
Vanilla seq2seq encodes the whole source into one **fixed-size context vector** c. The decoder must read c at every step. Long inputs → c can't hold all info → degrades. Attention fixes this by letting the decoder read **all encoder states** dynamically.

### ANSWER: **B.** Compressing the entire source sentence into a single fixed-size context vector that the decoder must rely on.

---

## Q2. Bahdanau vs Luong

### CONCEPT
- **Bahdanau (additive)**: `score(s_t, h_i) = vᵀ tanh(W₁ s_t + W₂ h_i)` — a small MLP. Expressive but slow.
- **Luong (multiplicative)**: `score(s_t, h_i) = s_tᵀ W h_i` — bilinear / dot-product variants. Faster.

### ANSWER: **B.** How the alignment score is computed: a small MLP (Bahdanau) vs a dot product (Luong).

---

## Q3. Why divide by √d_k?

### CONCEPT
If Q, K entries are i.i.d. mean-0 variance-1, then `q·k = Σ qᵢkᵢ` has variance d_k. Large d_k ⇒ huge logits ⇒ softmax saturates (one weight ≈ 1, rest ≈ 0) ⇒ gradient vanishes. Dividing by √d_k keeps variance ≈ 1, so softmax operates in a healthy range.

### ANSWER: **B.** Prevent dot products growing in magnitude with d_k and pushing softmax into a low-gradient regime.

---

## Q4. Multi-Head Attention truths

### CONCEPT
MHA splits d_model into h heads of dim d_k = d_model/h. Each head has its own W_Q, W_K, W_V projections. Outputs concatenated and linearly projected by W_O.

```
head_i = Attention(X·W_Q^(i), X·W_K^(i), X·W_V^(i))
output = Concat(head₁,...,head_h) · W_O
```

Param count: roughly h·(3·d_model·d_k) + d_model·d_model ≈ 4·d_model² — same as single-head full attention.

### ANSWER: **A, B, D** are true. C is false — different heads can attend differently.

---

## Q5. Why add (not concatenate) positional encodings?

### CONCEPT
Sinusoidal positional encodings are full-dim vectors. **Adding** them to token embeddings keeps d_model unchanged and lets the network learn to disentangle "position" from "token identity" in the same d-dim space.

### ANSWER: **B.** Addition keeps embedding dimension unchanged and lets the network disentangle position from token identity.

---

## Q6. Causal masking implementation

### CONCEPT
For autoregressive decoding, token i must not attend to tokens at positions j > i. Implementation: add a mask matrix with **−∞** (or `−1e9`) at forbidden positions (j > i) **before softmax**. After softmax, exp(−∞) = 0 → those positions have zero weight.

### ANSWER: **B.** Add −∞ to pre-softmax logits at positions j > i so they become zero after softmax.

---

## Q7. Cross-attention differences

### CONCEPT
In the **decoder**:
- **Self-attention**: Q, K, V all from decoder; causal-masked.
- **Cross-attention**: Q from decoder (current state), K and V from **encoder** (the entire source). Not causal-masked — the whole source is visible.

### ANSWER: **A, B** are true. C is false (same scaling); D is false (cross-attn produces real output).

---

## Q8. LayerNorm vs BatchNorm

### CONCEPT
- **BatchNorm**: normalize each feature across the **batch** at training time. Bad for small batches and variable-length sequences.
- **LayerNorm**: normalize across the **feature dimension** for each token, independent of batch. Works with any batch size and any sequence length.

### ANSWER: **B.** Normalizes across feature dimension per token, independent of batch size and sequence length.

---

## Q9. Residual connections in transformers

### CONCEPT
Each sub-layer is wrapped as `x + Sublayer(x)`:
- Gradient flows directly through identity → no vanishing in deep stacks.
- Sublayer learns a **residual update**.
- Critical for stable training of 12, 24, or 96-layer transformers.

### ANSWER: **A, B, D** are true. C is false — residuals don't reduce parameters.

---

## Q10. Inference vs training

### CONCEPT
- **Training**: Teacher forcing feeds the entire ground-truth target sequence; the decoder processes it in **one parallel forward pass** (with causal mask).
- **Inference**: No ground truth; each next token depends on previously generated → **sequential / autoregressive**: predict one token, append, repeat until <EOS> or max length.

### ANSWER: **A.** Generate one token at a time, feeding each new token back as input until EOS or max length.

---

# Part B — Match the Following (5 Q)

---

## Q1. Attention components

### CONCEPT
Mental model:
- **Q**: "What am I looking for?" (current token's question)
- **K**: "What do I offer?" (each token's address tag)
- **V**: "Here's my payload" (each token's content)
- **softmax(QKᵀ/√d_k)**: similarity scores → weights
- **W_O**: mixes the concat of multi-head outputs

### ANSWER
| # | Component | Match |
|---|-----------|-------|
| 1 | Q | **B** "What am I looking for?" |
| 2 | K | **E** "How should I be addressed?" |
| 3 | V | **C** "Payload I carry" |
| 4 | softmax(QKᵀ/√d_k) | **A** Normalized attention weights |
| 5 | W_O | **D** Mixes multi-head outputs back |

---

## Q2. Attention variants

### ANSWER
| # | Variant | Match |
|---|---------|-------|
| 1 | Bahdanau (additive) | **B** vᵀ tanh(W₁s + W₂h) |
| 2 | Luong (multiplicative) | **E** sᵀWh |
| 3 | Scaled dot-product | **A** softmax(QKᵀ/√d_k)V |
| 4 | Multi-head attention | **C** Multiple parallel attentions concatenated |
| 5 | Cross-attention | **D** Q from decoder, K/V from encoder |

---

## Q3. Transformer block parts

### ANSWER
| # | Component | Match |
|---|-----------|-------|
| 1 | LayerNorm | **B** Stabilizes feature dimension |
| 2 | Residual connection | **E** Identity shortcut around sublayer |
| 3 | Position-wise FFN | **D** Two-layer MLP per token |
| 4 | Multi-Head Self-Attention | **A** Mixes information across tokens |
| 5 | Positional Encoding | **C** Provides token order info |

---

## Q4. Masking/attention modes

### ANSWER
| # | Mode | Match |
|---|------|-------|
| 1 | Causal mask | **B** Decoder self-attention (autoregressive) |
| 2 | Padding mask | **E** Both encoder & decoder, ignore PAD |
| 3 | Bidirectional self-attention | **D** Encoder-only (BERT) |
| 4 | Cross-attention | **C** Decoder attending to encoder |
| 5 | No mask + Q=K=V=encoder | **A** Encoder of encoder-decoder |

---

## Q5. Training/inference

### ANSWER
| # | Concept | Match |
|---|---------|-------|
| 1 | Teacher forcing | **B** Ground-truth previous tokens during training |
| 2 | Autoregressive decoding | **D** Generate one at a time, feed back |
| 3 | Greedy decoding | **A** Pick argmax each step |
| 4 | Beam search | **C** Top-k partial hypotheses by cumulative log-p |
| 5 | KV-cache | **E** Cache K, V per layer to avoid recompute |

---

# Part C — Short Answer (5 Q)

---

## Q1. Why does attention-based seq2seq scale better?

### ANSWER
Attention lets the decoder **query the encoder at every decoding step**, accessing **all encoder hidden states** instead of compressing the entire input into a single context vector. Each output token can look back at the most relevant source positions, so information loss does not grow with input length.

---

## Q2. Scaled dot-product formula

### ANSWER
```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
```
- `QKᵀ`: pairwise similarity scores between queries and keys.
- `/√d_k`: scaling — prevents large logits / saturation.
- `softmax`: normalize each query's scores → probability distribution over keys.
- `· V`: weighted sum of values according to the attention weights.

---

## Q3. Why are positional encodings necessary?

### ANSWER
Self-attention is **permutation-equivariant** — without position info, "the dog bit the man" and "the man bit the dog" produce identical outputs. Positional encodings inject token-order information into the embeddings so the network can use sequence structure.

---

## Q4. Self-attention complexity

### ANSWER
- **Time** and **memory** are both **O(n²·d)** in sequence length n (computing & storing the n×n attention matrix).
- This is the **bottleneck for long contexts** (e.g., 8k tokens → 64M attention entries per head per layer).
- Fixes: Flash Attention (IO-aware), sparse/local attention, linear attention approximations.

---

## Q5. Why is inference sequential?

### ANSWER
Each generated token depends on **all previously generated tokens**. You cannot generate token t without knowing token t−1, which is itself a model output. Training uses **teacher forcing** (ground truth available at every step → parallel), but at inference there's no ground truth — only the model's prior outputs → strictly sequential.

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) Variance of QKᵀ entry — derivation

### CONCEPT
Let `q_i, k_i` be i.i.d. zero-mean, unit-variance random variables. Then:
```
(QKᵀ)_{ij} = Σ_{ℓ=1}^{d_k} q_{iℓ} · k_{jℓ}

E[(QKᵀ)_{ij}] = Σ E[q_iℓ] · E[k_jℓ] = 0   (independence + zero mean)

Var((QKᵀ)_{ij}) = Σ Var(q_iℓ k_jℓ)
                = Σ E[q_iℓ²] E[k_jℓ²]   (since means are 0)
                = Σ 1·1 = d_k
```

### Why √d_k scaling is critical
Without scaling, large d_k ⇒ logits have huge standard deviation (√d_k). After softmax:
- One logit dominates → softmax output ≈ one-hot.
- **Gradient saturates to 0** (softmax derivative vanishes when weights are near 0 or 1).
- Training stalls.

Dividing by √d_k normalizes the variance back to 1, keeping softmax in a non-saturated regime where gradients can flow.

---

## Q2. (5 pts) Bahdanau vs Luong

### Formulas
```
Bahdanau (additive):    score(s, h) = vᵀ tanh(W₁s + W₂h)
Luong (multiplicative): score(s, h) = sᵀ W h          (general form)
                        score(s, h) = sᵀ h            (dot form)
```

### Comparison

| Axis | Bahdanau | Luong |
|------|----------|-------|
| Parameters | vᵀ, W₁, W₂ ⇒ more parameters | Single W (or none for pure dot) |
| Compute cost | One small MLP per (s, h) pair | Single matrix-vector + dot |
| GPU efficiency | Slower (sequential ops) | Fast — batched dot products |
| Expressivity | tanh nonlinearity → can express complex alignments | Linear/bilinear — but high dim usually enough |
| Modern use | Rare; influenced early NMT | Underlies scaled dot-product attention in Transformers |

Bahdanau is more **expressive per parameter** but slower. Luong's dot-product form became the foundation of Transformer attention.

---

## Q3. (5 pts) Why multi-head > single head with same params

### CONCEPT
Total parameters for h heads of dim d_k = d_model/h:
- Per head: 3·d_model·d_k weights = 3·d_model·(d_model/h).
- All heads: 3·d_model·d_model. Same as single-head full-dim attention.

### Why splitting helps
1. **Sub-space specialization**: each head projects into a different sub-space and attends to a different pattern (e.g., one head tracks syntax, another tracks coreference).
2. **Parallel attention patterns**: a single softmax can only express one "averaging" view; multiple heads allow multiple simultaneous focuses.
3. **Ensemble effect**: concatenating heads + W_O = soft ensemble of attention patterns within one layer.
4. **Lower-rank per head**: each head computes a lower-rank attention map, regularizing and improving generalization.

In short: **same params, more diverse attention patterns** → strictly more expressive than a single d_model-dim head.

---

## Q4. (5 pts) Sinusoidal positional encoding intuition

### Formula
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

### (a) Why multiple frequencies?
Different `i` give different frequencies:
- Low i (i=0) → small denominator → high-frequency oscillation → captures **short-range** position differences.
- High i → huge denominator → low-frequency oscillation → captures **long-range** position info.
A **basis of frequencies** lets the network resolve positions at all scales.

### (b) Why allows relative position via linear functions?
For any fixed offset k, `PE(pos+k)` is a **linear function** of `PE(pos)`:
```
[sin(α(pos+k)), cos(α(pos+k))] = R_α(k) · [sin(α·pos), cos(α·pos)]
```
where R_α(k) is a 2×2 rotation matrix depending only on k. So the model can compute relative offsets via linear projections — easy for attention to exploit.

### (c) Practical advantage over learned PE
Sinusoids **extrapolate to longer sequences** at inference than were seen during training (the function is defined for any pos). Learned positional embeddings are confined to the positions they've been trained on.

---

## Q5. (5 pts) Training vs Inference walkthrough

### Training step (translation: EN → FR)

1. **Encoder forward**: source tokens → embeddings + PE → stack of encoder blocks → encoder outputs (one vector per source token).
2. **Decoder forward (parallel)** with teacher forcing:
   - Input: shifted-right target tokens `<BOS> y₁ y₂ ... y_{T-1}` (the ground-truth target).
   - Each decoder block: masked self-attn (causal mask hides future) → cross-attn (Q=decoder state, K,V=encoder out) → FFN → residual + LN.
   - All T positions processed **in one forward pass**.
3. **Loss**: cross-entropy between decoder logits and shifted target `y₁ y₂ ... y_T`.
4. **Backprop** updates all weights.

### Inference step (no ground truth)
1. **Encoder forward**: same as training. Cache K_enc, V_enc (used in cross-attention).
2. **Decoder loop**: start with `<BOS>`.
3. For t = 1 to T_max:
   - Run decoder over `[<BOS>, y₁_hat, ..., y_{t-1}_hat]`.
   - **KV-cache**: don't recompute K,V for already-generated positions — store and reuse them.
   - Causal mask is implicit (we only see what's generated so far).
   - Sample / argmax next token y_t_hat.
   - Append y_t_hat. Stop if `<EOS>`.

### Three key levers
- **Teacher forcing**: enables parallel training.
- **Causal masking**: ensures training doesn't peek into future (matches inference behavior).
- **KV-cache**: makes inference O(T·d) per step (not O(T²)) — critical for fast generation.

---

# Part E — Diagrams (5 Q)

---

## Q1. Single attention head data flow

```
   Input X (n × d_model)
        │
        ├──► W_Q ──► Q  (n × d_k)
        ├──► W_K ──► K  (n × d_k)
        └──► W_V ──► V  (n × d_v)

        Q (n × d_k)   K (n × d_k)   V (n × d_v)
              │             │             │
              ▼             ▼             │
              Q · Kᵀ  (n × n)              │
                   │                       │
                  /√d_k                    │
                   │                       │
                  softmax                  │
                   │                       │
                   ▼                       │
              attn weights (n × n) ────────▼
                          │                │
                          ▼ matmul ◄───────┘
                          │
                          ▼
                  Output (n × d_v)
```

```mermaid
graph LR
   X --> WQ[W_Q] --> Q
   X --> WK[W_K] --> K
   X --> WV[W_V] --> V
   Q --> QK[QK^T / sqrt d_k]
   K --> QK
   QK --> SM[softmax]
   SM --> Out[matmul with V]
   V --> Out
   Out --> Output
```

---

## Q2. Encoder block (Post-LN, Vaswani 2017 style)

```
                input  x
                  │
                  ├─────────────┐  (residual skip)
                  ▼             │
        ┌──────────────────┐    │
        │ Multi-Head Self- │    │
        │  Attention       │    │
        └──────────────────┘    │
                  │             │
                  ⊕◄────────────┘
                  │
                  ▼
            LayerNorm
                  │
                  ├─────────────┐
                  ▼             │
        ┌──────────────────┐    │
        │ Feed-Forward     │    │
        │  (Linear → ReLU  │    │
        │   → Linear)      │    │
        └──────────────────┘    │
                  │             │
                  ⊕◄────────────┘
                  │
                  ▼
            LayerNorm
                  │
                  ▼
              output
```

---

## Q3. Decoder block

```
              input  y (target embed + PE)
                  │
                  ├─────────────┐ (residual)
                  ▼             │
        ┌──────────────────┐    │
        │  Masked          │    │
        │  Multi-Head      │    │
        │  Self-Attention  │    │
        │  (causal mask)   │    │
        └──────────────────┘    │
                  │             │
                  ⊕◄────────────┘
                  │
                  ▼
            LayerNorm
                  │
                  ├─────────────┐ (residual)
                  ▼             │
        ┌──────────────────┐    │
        │ Cross-Attention  │   K, V  ◄─── from encoder
        │ (Q=dec, K,V=enc) │
        └──────────────────┘    │
                  │             │
                  ⊕◄────────────┘
                  │
                  ▼
            LayerNorm
                  │
                  ├─────────────┐ (residual)
                  ▼             │
        ┌──────────────────┐    │
        │  Feed-Forward    │    │
        └──────────────────┘    │
                  │             │
                  ⊕◄────────────┘
                  │
                  ▼
            LayerNorm
                  │
                  ▼
              output
```

---

## Q4. 5×5 causal attention mask

```
        Key position →  1   2   3   4   5
Query
position
   1            [    ✓   ×   ×   ×   ×  ]   ← token 1 sees only itself
   2            [    ✓   ✓   ×   ×   ×  ]
   3            [    ✓   ✓   ✓   ×   ×  ]
   4            [    ✓   ✓   ✓   ✓   ×  ]
   5            [    ✓   ✓   ✓   ✓   ✓  ]   ← token 5 sees everything

  ✓ = allowed (lower triangular)
  × = blocked (add −∞ before softmax → weight becomes 0)
```

Mathematically the mask M has M_ij = 0 if j ≤ i, else −∞; logits are `QKᵀ/√d_k + M`.

---

## Q5. Sinusoidal positional encoding heatmap

```
dim index i →
  0   2   4   6   8  ...  d-2     (rows: low → high i)
┌────────────────────────────────────────┐
│ ░░▓▓░░▓▓░░▓▓░░▓▓░░▓▓░░▓▓░░▓▓░░▓▓░░▓▓░░│ ← pos=0:  high-freq sin/cos
│ ▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒│
│ ▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓▒▒░░▓▓│
│ ░░▒▒▓▓░░▒▒▓▓░░▒▒▓▓░░▒▒▓▓░░▒▒▓▓░░▒▒▓▓░░│
│                                        │
│       (low i changes rapidly with pos) │
│       (high i barely changes)          │
└────────────────────────────────────────┘
                  ↓ pos increases
```

Left columns (small i) oscillate very fast → distinguish nearby positions.
Right columns (large i) oscillate slowly → encode coarse, global position.

---

## End of Chapter 5

Exam-ready takeaways:
1. **Attention formula**: `softmax(QKᵀ/√d_k)V`. Memorize letter-perfect.
2. **Variance of QKᵀ = d_k** → justifies √d_k scaling.
3. **Multi-head**: same params, multiple attention sub-spaces.
4. **Sinusoidal PE**: multiple frequencies; linear relative-position relationship.
5. **Train (parallel + teacher forcing) vs Infer (sequential + KV-cache)**.
