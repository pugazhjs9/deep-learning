# Chapter 7 — Vision & Generative Modeling

> Vision Transformers (ViT) · Inductive bias · Autoencoders (Vanilla, DAE, Sparse, Contractive) · VAE

---

## Quick Revision

| Idea | One-line summary |
|------|------------------|
| **ViT** | Split image into patches → linear-project → transformer encoder |
| **Patch size 16** | 224×224 → 14×14 = **196 tokens** (+ 1 [CLS] = 197) |
| **[CLS] token** | Learnable token whose final embedding = image representation for classification |
| **ViT inductive bias** | Weak — no locality, no translation equivariance (must learn it from data) |
| **CNN inductive bias** | Strong — local, weight-shared, translation equivariant |
| **Autoencoder** | Encoder → bottleneck z → Decoder; minimize reconstruction loss |
| **DAE** | Train to reconstruct **clean x from corrupted x̂** |
| **Sparse AE** | L1 or KL penalty on hidden activations |
| **Contractive AE** | Penalty on Frobenius norm of encoder Jacobian |
| **VAE** | Probabilistic encoder q(z\|x), decoder p(x\|z); maximize ELBO |
| **Reparameterization** | z = μ + σ⊙ε; gradients flow through μ, σ |
| **Posterior collapse** | Decoder ignores z; q(z\|x) ≈ p(z) |

### MEMORY TRICK — "VDS-C-V" autoencoder family
**V**anilla → **D**enoising → **S**parse → **C**ontractive → **V**ariational (each adds a constraint).

---

# Part A — Multiple Choice (10 Q)

---

## Q1. ViT tokenization

### CONCEPT
ViT splits a HxW image into non-overlapping P×P patches:
- 224×224 with P=16 → 14×14 = 196 patches.
Each patch is flattened (P²·C = 16·16·3 = 768) and linearly projected to d_model.
A learnable **[CLS] token** is prepended; positional embeddings are added; then standard transformer encoder.

### ANSWER: **B.** Split into fixed-size patches, flatten each, linearly project to a d-dim embedding.

---

## Q2. Token count for 224×224, P=16

### CONCEPT
Number of patches = (H/P) × (W/P) = (224/16) × (224/16) = 14 × 14 = **196**.

### ANSWER: **C. 196**.

---

## Q3. ViT vs CNN

### CONCEPT
- ViT has **weak inductive bias**: no built-in locality or translation equivariance → must learn spatial structure from data.
- CNNs encode locality + weight sharing → very data-efficient.
- ViT uses **global self-attention** from layer 1 → every patch can attend to every other.
- On small datasets, CNNs win; ViT needs ImageNet-21k or JFT pretraining to match.

### ANSWER: **A, B, C** are true. D is false.

---

## Q4. [CLS] token role

### CONCEPT
The [CLS] token is a **learnable embedding** prepended to the patch sequence. After encoder, its final hidden state aggregates information from all patches (via self-attention) and is fed to the classification head. Inherited from BERT.

### ANSWER: **B.** Learnable token whose final hidden state = global image representation.

---

## Q5. Autoencoder definition

### CONCEPT
- **Unsupervised**: no labels needed.
- Learns to map input → low-D latent z → reconstruction x̂.
- Loss: `‖x − x̂‖²` (or cross-entropy for binary inputs).
- The **bottleneck** forces compression → meaningful features.

### ANSWER: **B.** Unsupervised model that learns to reconstruct inputs through a low-dimensional bottleneck.

---

## Q6. Denoising Autoencoder (DAE)

### CONCEPT
Training: corrupt input (Gaussian noise, dropout, masking) → x̂. Model must reconstruct **clean x** from x̂.
Loss: `‖x − f(x̂)‖²`.
This forces learning **robust, manifold-aligned** representations.

### ANSWER: **B.** Reconstruct clean input from corrupted version.

---

## Q7. Sparse Autoencoder

### CONCEPT
Add a penalty that encourages **sparse hidden activations**:
- **L1 penalty**: `λ ‖z‖₁`.
- **KL to Bernoulli**: target average activation ρ (small) per unit; penalize deviations.
- Network learns to use few hidden units per input → dictionary-style features.

### ANSWER: **A.** Penalize latent activations (L1 or KL to low-mean Bernoulli).

---

## Q8. Contractive Autoencoder (CAE)

### CONCEPT
Regularize by **Frobenius norm of encoder Jacobian**:
```
L = ‖x − x̂‖² + λ · ‖J_f(x)‖_F²,   J_f(x) = ∂z/∂x
```
This penalizes how much z changes for tiny input perturbations → **local invariance** → robust features.

### ANSWER: **B.** Penalize ‖J_f(x)‖_F², encouraging local invariance.

---

## Q9. VAE differences from vanilla AE

### CONCEPT — VAE
- Encoder outputs **distribution parameters** (μ, log σ²) of q(z|x), not a deterministic point.
- Latent sampled via **reparameterization**: z = μ + σ⊙ε, ε ~ N(0, I).
- Loss = **ELBO**: reconstruction term + KL(q(z|x) ‖ p(z)).
- Can **generate** new samples by sampling z ~ p(z) and decoding.

### ANSWER: **A, B, C** are true. D is false (VAE *can* generate).

---

## Q10. Why reparameterization?

### CONCEPT
Sampling `z ~ N(μ, σ²)` is non-differentiable — backprop can't flow through a sampling op.
Trick: `z = μ + σ·ε`, ε ~ N(0,I). Now z is a **deterministic function of (μ, σ)** plus an independent random variable ε. Gradients flow through μ and σ.

### ANSWER: **B.** Moves stochastic sampling out of gradient path so backprop can flow through μ and σ.

---

# Part B — Match the Following (5 Q)

---

## Q1. ViT components

### ANSWER
| # | Component | Match |
|---|-----------|-------|
| 1 | Patch embedding | **A** Linear projection of flattened patches |
| 2 | [CLS] token | **E** Learnable token = whole-image rep |
| 3 | Positional embedding | **B** Adds spatial-position info |
| 4 | Transformer encoder | **C** Stack of self-attention + FFN |
| 5 | MLP head | **D** Classification layer on [CLS] |

---

## Q2. Architecture inductive biases

### CONCEPT
| Architecture | Inductive bias |
|--------------|----------------|
| CNN | Local connectivity, translation equivariance, hierarchical |
| RNN | Sequential / temporal |
| Vanilla ViT | Weak — learns from data |
| Hybrid CNN-ViT | Local features then global attention |
| Graph NN | Permutation equivariance over neighbors |

### ANSWER
| # | Architecture | Match |
|---|--------------|-------|
| 1 | CNN | **B** Local, translation equivariant, hierarchical |
| 2 | RNN | **A** Sequential / temporal |
| 3 | Vanilla ViT | **D** Weak; learns spatial structure from data |
| 4 | Hybrid CNN-ViT | **E** Local features early, global attention later |
| 5 | Graph NN | **C** Permutation equivariance over nbhrs |

---

## Q3. Autoencoder variants

### ANSWER
| # | Variant | Match |
|---|---------|-------|
| 1 | Vanilla AE | **B** Bottleneck reconstruction, no extra penalty |
| 2 | DAE | **A** Reconstruct from corrupted input |
| 3 | Sparse AE | **C** Sparsity penalty on latents |
| 4 | Contractive AE | **E** Penalty on ‖J_f(x)‖² |
| 5 | VAE | **D** Probabilistic encoder; ELBO |

---

## Q4. VAE quantities

### CONCEPT
- `q_φ(z|x)`: **approximate posterior** produced by encoder.
- `p(z)`: **prior** (usually N(0, I)).
- `p_θ(x|z)`: **decoder likelihood** — generates x given z.
- `KL(q ‖ p)`: regularizer pulling posterior toward prior.
- `E_q[log p_θ(x|z)]`: reconstruction term of ELBO.

### ANSWER
| # | Quantity | Match |
|---|----------|-------|
| 1 | q_φ(z\|x) | **B** Approximate posterior |
| 2 | p(z) | **C** Prior |
| 3 | p_θ(x\|z) | **A** Decoder likelihood |
| 4 | KL(q ‖ p) | **D** Regularizer toward prior |
| 5 | E_q[log p_θ(x\|z)] | **E** Reconstruction term |

---

## Q5. Generative modeling concepts

### ANSWER
| # | Concept | Match |
|---|---------|-------|
| 1 | Latent space | **B** Continuous low-D data rep |
| 2 | Reparameterization | **C** z = μ + σε |
| 3 | Posterior collapse | **E** Decoder ignores z |
| 4 | ELBO | **A** Lower bound on log p(x) |
| 5 | Disentanglement | **D** Independent factors of variation |

---

# Part C — Short Answer (5 Q)

---

## Q1. Why ViT needs more data than CNN

### ANSWER
A CNN has **strong built-in inductive bias** — locality and weight sharing — that match natural-image statistics out of the box. ViT has **no such bias**; it must **learn** translation equivariance, locality, and hierarchy purely from data. With small datasets there isn't enough signal to learn these, so ViT underperforms. With huge pretraining corpora (e.g., JFT-300M, ImageNet-21k), ViT matches or beats CNNs.

---

## Q2. Purpose of the bottleneck

### ANSWER
The bottleneck (a layer with dimension smaller than input) **forces compression** — the encoder must throw away redundant information and retain only what's essential to reconstruct x. This squeezes out useful, compact representations that often correspond to the data's intrinsic structure (manifold dimensions).

---

## Q3. Role of the prior p(z) = N(0, I)

### ANSWER
The prior **regularizes** the latent space:
- Forces encoder outputs to be **near the origin and roughly unit-variance** → well-behaved geometry.
- Enables **generation**: sample z ~ N(0, I), decode → new sample.
- Imposes structure that improves **interpolation** (latent space is connected/smooth).

---

## Q4. Posterior collapse

### ANSWER
**Posterior collapse** = the VAE's approximate posterior `q(z|x) ≈ p(z)` for all x, meaning **z carries no information about x**. The decoder learns to ignore z and reconstruct x autonomously (e.g., autoregressive decoder is too powerful). The KL term forces q toward the prior; if the decoder doesn't *need* z, the easiest solution is to make q match p exactly → loss term gets zeroed cheaply.

---

## Q5. Why DAE learns the data manifold

### ANSWER
By training to **map corrupted inputs back to clean inputs**, the DAE implicitly learns to **project onto the data manifold** — the low-dimensional surface where real data lives. Noise pushes a point off the manifold; the model learns the inverse "snap-back" direction. The gradient of reconstruction error w.r.t. input approximates the **score function** of the data distribution, encoding manifold geometry.

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) ViT vs CNN inductive bias

| Axis | CNN | ViT |
|------|-----|-----|
| Weight sharing | Yes — same kernel slides over image | None at the patch-attention level (W_Q, W_K, W_V apply per-token, but no spatial sharing of attention patterns) |
| Locality | Yes — small receptive fields early, grow with depth | None — every patch can attend to every other from layer 1 |
| Translation equivariance | Yes (up to padding) | None built-in (must be learned from data + augmentation) |
| Hierarchy | Yes — pooling layers create multi-scale features | Flat — uniform token sequence through all layers |
| Data efficiency | High — works well from ~10k images | Low — needs 10M+ for from-scratch competitive training; pretraining solves it |

### Recommendation
- **Small datasets / domain-specific data**: use CNNs (or hybrid CNN-ViT).
- **Large datasets / cross-domain transfer**: ViT pretrained on massive corpora often wins — fewer assumptions, more flexible.
- **Medical imaging, small custom datasets**: CNN typically wins.
- **General-purpose vision, billion-image transfer**: ViT family (DeiT, Swin) is state-of-the-art.

---

## Q2. (5 pts) ViT-Base parameter count

### Setup
Image 224×224, patch 16×16, d_model = 768.

### (a) Tokens including [CLS]
- Patches: (224/16)² = 14² = **196**.
- Plus [CLS] = **197 tokens**.

### (b) Patch projection
- Flatten patch: 16·16·3 = 768.
- Linear projection: 768 → 768.
- Weights: 768 × 768 = **589,824 params**.
- Bias: 768.
- **Total: 590,592 params** (≈ 0.59M).

### (c) Learned positional embedding table
- One embedding per token (including [CLS]) of dim 768.
- 197 × 768 = **151,296 params** (≈ 0.15M).

### Summary
- Patch projection: ~0.59 M
- Pos. embed table: ~0.15 M
- Plus transformer encoder (~85 M for ViT-Base) and MLP head dominate.

---

## Q3. (5 pts) Vanilla AE ≈ PCA; how DAE differs

### Vanilla linear AE ≈ PCA
Setup: encoder `z = Wx`, decoder `x̂ = W' z`, both linear. MSE loss `‖x − W'Wx‖²` on centered data with covariance C.

Optimal solution (Bourlard & Kamp, 1988): the row space of W spans the **top-k eigenvectors of C** — exactly what PCA finds. With orthonormal constraint, W's rows = top-k principal components, and `W' = Wᵀ`.

Informal argument: minimizing MSE = maximizing captured variance in the latent → top-k variance directions.

### DAE with isotropic Gaussian noise differs
DAE trains on (x̂ = x + η, x) with η ~ N(0, σ²I). Even for a linear DAE, the objective changes:
```
E_{x, η} ‖x − W'W(x + η)‖² = ‖x − W'Wx‖² + σ² · ‖W'W‖_F²
```
The extra `σ² ‖W'W‖_F²` term is a **shrinkage penalty** that biases toward small-norm projections. In the linear case, DAE is equivalent to ridge-regularized PCA. Nonlinear DAE goes further: it learns features that **denoise toward the data manifold** — features not aligned with simple variance, but with manifold geometry. This often produces more useful representations for downstream tasks.

---

## Q4. (5 pts) ELBO derivation

### Start: log-likelihood
```
log p_θ(x) = log ∫ p_θ(x, z) dz
```
Multiply and divide by q_φ(z|x) (Jensen-friendly trick):
```
log p_θ(x) = log ∫ q_φ(z|x) · [p_θ(x, z) / q_φ(z|x)] dz
           = log E_{q_φ} [p_θ(x, z) / q_φ(z|x)]
```
Apply **Jensen's inequality** (log is concave):
```
log p_θ(x) ≥ E_{q_φ(z|x)} [log p_θ(x, z) / q_φ(z|x)]
            = E_{q_φ}[log p_θ(x|z)] + E_{q_φ}[log p(z)] − E_{q_φ}[log q_φ(z|x)]
            = E_{q_φ}[log p_θ(x|z)] − KL(q_φ(z|x) ‖ p(z))
```

### ELBO
```
ELBO(x; θ, φ) = E_{q_φ(z|x)} [log p_θ(x|z)]  −  KL( q_φ(z|x) ‖ p(z) )
                └──── reconstruction ────┘    └────── regularizer ──────┘
```

### Gap between log p(x) and ELBO
```
log p_θ(x) − ELBO = KL( q_φ(z|x) ‖ p_θ(z|x) ) ≥ 0
```
The bound is tight when q matches the true posterior. Maximizing ELBO simultaneously maximizes a lower bound on the data log-likelihood and pushes q closer to the true posterior.

---

## Q5. (5 pts) Closed-form Gaussian KL

### Setup
q(z) = N(μ, σ²I), p(z) = N(0, I), both d-dimensional.

### Derivation
For two diagonal Gaussians in d dims, KL splits per-coordinate (independence):
```
KL(N(μ,σ²I) ‖ N(0,I)) = Σ_{i=1}^d KL(N(μ_i, σ_i²) ‖ N(0, 1))
```
Use the 1-D Gaussian KL formula:
```
KL(N(μ, σ²) ‖ N(0, 1)) = ½ · (μ² + σ² − 1 − log σ²)
```
Sum over d dimensions:
```
KL(q ‖ p) = ½ · Σ_{i=1}^d (μ_i² + σ_i² − 1 − log σ_i²)
```

### Interpretation of each term
- **μ_i²**: penalizes drifting from origin (mean should stay near 0).
- **σ_i²**: penalizes variance growth (don't spread too wide).
- **−1**: constant offset to make KL=0 when μ=0, σ=1.
- **−log σ_i²**: penalizes **shrinking variance to 0** (prevents over-confident posteriors, which would deterministic-encode x).

This term is differentiable in μ, σ → enables direct gradient updates of the encoder.

---

# Part E — Diagrams (5 Q)

---

## Q1. ViT pipeline

```
Image (224×224×3)
       │
       │ split into 16×16 patches
       ▼
   [P₁][P₂][P₃]...[P_196]    (196 patches)
       │
       │ flatten + linear projection (each → 768-D vector)
       ▼
   [E₁][E₂][E₃]...[E_196]
       │
       │ prepend [CLS] token + add positional embeddings
       ▼
   [CLS][E₁+pe₁][E₂+pe₂]...[E_196+pe_196]   (197 tokens)
       │
       ▼
   ┌──────────────────────────┐
   │  Transformer Encoder     │
   │   (N stacked blocks of   │
   │   MHSA + FFN + residuals)│
   └──────────────┬───────────┘
                  │ take [CLS] output
                  ▼
   ┌──────────────────────────┐
   │  MLP head (Linear→softmax)│
   └──────────────┬───────────┘
                  ▼
            class probabilities
```

```mermaid
graph TD
   Img[Image 224x224] --> Patches[196 patches 16x16]
   Patches --> Flat[Flatten + Linear Project to 768-D]
   Flat --> Add[+ CLS token + Pos Embed]
   Add --> Enc[Transformer Encoder Blocks]
   Enc --> Cls[Take CLS embedding]
   Cls --> MLP[MLP head]
   MLP --> Out[Class probabilities]
```

---

## Q2. Vanilla autoencoder

```
              ┌─ ENCODER ─┐         ┌─ DECODER ─┐
              │           │         │           │
   x  ──►  [ Linear → ReLU → Linear ] ── z ── [ Linear → ReLU → Linear ]  ──►  x̂
                                       (latent)
                                       bottleneck

                       Loss = ‖x − x̂‖²
```

---

## Q3. Denoising autoencoder

```
   clean  x  ───────────────────────────────────────┐
                                                     │
                  + Gaussian noise / mask            │
                                                     │
   noisy  x̂ ──► [ Encoder ] ──► z ──► [ Decoder ] ── x̂_recon
                                                     │
                                                     │
                                       Loss = ‖x − x̂_recon‖²
                                            (using CLEAN x as target)
```

Noise only enters the input pipeline; the loss is always measured against clean x.

---

## Q4. VAE with reparameterization

```
        x
        │
        ▼
   ┌─────────────────┐
   │    Encoder      │
   └─────────────────┘
       │       │
       ▼       ▼
       μ      log σ²
       │       │
       │       ▼
       │      σ = exp(½ log σ²)
       │       │
       │       │   ε ~ N(0, I)
       │       │       │
       │       ▼       │
       │       ⊙       │
       │       │       │
       └───►   ⊕   ◄───┘
               │
               ▼
              z = μ + σ⊙ε
               │
               ▼
       ┌─────────────────┐
       │    Decoder      │
       └─────────────────┘
               │
               ▼
              x̂

   Loss:  −ELBO = ‖x − x̂‖² + KL(N(μ, σ²) ‖ N(0, I))
```

```mermaid
graph TD
   X[x] --> Enc[Encoder]
   Enc --> Mu[μ]
   Enc --> Sigma[log σ²]
   Sigma --> S[σ]
   Eps[ε ~ N 0 1] --> Mul((⊙))
   S --> Mul
   Mul --> Add((+))
   Mu --> Add
   Add --> Z[z]
   Z --> Dec[Decoder]
   Dec --> Xhat[x̂]
```

---

## Q5. 2-D latent space interpolation

```
  z₂
   │
   │      ● z_b (encoded image B)
   │         \
   │          \      ●  ●  ●  ●        ← linear interpolations
   │           \    /
   │            \  /
   │             ●            z_t = (1−t)·z_a + t·z_b
   │            /
   │           /
   │          /
   │         /
   │      ● z_a (encoded image A)
   └───────────────────────────► z₁

  Decoding each z_t:

   x_a  ─►  ─►  ─►  ─►  ─►  ─►  x_b
   img    smooth morph through latent space    img
```

The smoothness of decoded reconstructions along the line from z_a to z_b is a hallmark of a well-trained VAE — the prior + KL term keep the latent space continuous and meaningful.

---

## End of Chapter 7

Exam-ready takeaways:
1. **ViT**: 196 tokens (14×14) for 224×224, P=16, plus [CLS] = 197.
2. **ViT vs CNN**: ViT has **weak inductive bias** → needs more data.
3. **AE family**: vanilla → DAE (corrupt input) → Sparse (penalize z) → Contractive (penalize Jacobian) → VAE (probabilistic + ELBO).
4. **ELBO** = recon − KL. **Reparameterization** z = μ + σε for differentiability.
5. **Closed-form Gaussian KL**: ½·Σ(μ² + σ² − 1 − log σ²). Memorize.

---

# 🎓 Final Exam Strategy (across all chapters)

1. **First 30 min** — answer all MCQ + match-following (quick wins).
2. **Diagrams** — practice U-Net, ResNet block, LSTM cell, VAE, ViT pipeline, Transformer encoder/decoder on paper at least **3× each**.
3. **Memorize formulas**:
   - Conv output: `⌊(H+2p−k)/s⌋+1`
   - He init: `2/n_in`
   - Attention: `softmax(QKᵀ/√d_k)V`
   - ELBO: `E_q[log p(x|z)] − KL(q‖p)`
   - Gaussian KL: `½ Σ (μ² + σ² − 1 − log σ²)`
4. **Mnemonics in your head**:
   - **DROWN** (regularizers): Dropout, Reg, Old-stop, Weight-decay, Noise/Augment
   - **FIO+C** (LSTM): Forget, Input, Output + Candidate
   - **QKV-Soft-V** (attention)
   - **PRO** (RLHF): Pretrain → RLHF → Out

Good luck — you've got this. 🚀
