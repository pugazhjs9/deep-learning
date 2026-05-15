# Chapter 3 — Optimization & Architecture

> Optimizers · Backprop · CNNs · AlexNet/VGG/ResNet · U-Net · Inception · R-CNN

---

## Quick Revision

| Idea | One-line summary |
|------|------------------|
| **SGD** | Vanilla mini-batch gradient descent |
| **Momentum** | EMA of past gradients → smooths oscillation, accelerates |
| **Nesterov** | Look-ahead momentum (gradient at projected point) |
| **AdaGrad** | Per-param LR from accumulated squared gradients (decays) |
| **RMSProp** | Per-param LR from **EMA** of squared gradients (no over-decay) |
| **Adam** | Momentum + RMSProp + bias correction |
| **He init** | Var(W) = 2/n_in (for ReLU) |
| **Xavier** | Var(W) = 1/n_in (for tanh/sigmoid) |
| **Conv output size** | ⌊(H + 2p − k)/s⌋ + 1 |
| **Dilation** | Skips between kernel taps → larger receptive field, same param count |
| **Residual block** | y = x + F(x) — identity shortcut |
| **Transposed conv** | Learnable upsampling (not exact inverse) |

### Architecture mnemonic — "ALL VIRGINS RIDE UNICORNS"
- **A**lexNet (2012) — first deep GPU CNN, ReLU + dropout
- **L**eNet (1998) — earliest CNN (digits)
- **V**GG (2014) — only 3×3 convs, very deep, simple
- **I**nception/GoogLeNet — parallel branches + 1×1 bottlenecks
- **R**esNet (2015) — skip connections, 100+ layers
- **U**-Net — encoder/decoder + skips for segmentation

---

# Part A — Multiple Choice (10 Q)

---

## Q1. Non-convex vs convex loss surface

### CONCEPT — Convex vs non-convex
- **Convex**: a single global minimum; any local min is global. Easy to optimize.
- **Non-convex** (deep nets): multiple **local minima**, **saddle points** (gradient zero but neither min nor max), **plateaus** (almost zero gradient over wide region). GD still works empirically (escape via momentum / noise / overparam).

### ANSWER: **B.** Multiple local minima, saddle points, and plateaus rather than a single global minimum.

---

## Q2. Momentum update intuition

### CONCEPT — Momentum
Momentum maintains an **exponentially-weighted moving average** (EMA) of past gradients:
```
v_t = β v_{t-1} + (1−β) ∇L(w_t)
w_{t+1} = w_t − η v_t
```
This:
- **Smooths** noisy oscillations across directions where gradients flip sign.
- **Accelerates** along consistent directions (gradients accumulate).
- Visualized as a "heavy ball" rolling down the loss surface.

### ANSWER: **A.** It accumulates an EMA of past gradients, smoothing oscillation and accelerating along consistent directions.

---

## Q3. Adam statements

### CONCEPT — Adam = Momentum + RMSProp + bias correction
```
m_t = β₁ m_{t-1} + (1−β₁) g_t          ← first moment (mean of grads, like momentum)
v_t = β₂ v_{t-1} + (1−β₂) g_t²          ← second moment (mean of squared grads, like RMSProp)
m̂_t = m_t / (1 − β₁^t)                  ← bias correction
v̂_t = v_t / (1 − β₂^t)
w_{t+1} = w_t − η · m̂_t / (√v̂_t + ε)
```
Bias correction matters early when m_t, v_t start at 0 and are biased toward 0.

### ANSWER: **A, B, D** are true.
- A ✓ Maintains EMAs of grad and grad².
- B ✓ Bias correction.
- C ✗ No optimizer guarantees global min on non-convex losses.
- D ✓ Adam = Momentum + RMSProp.

---

## Q4. He initialization

### CONCEPT — Activation variance
If signals shrink or blow up across layers, training fails. **He init**: weights ~ N(0, 2/n_in). Factor of **2** compensates for ReLU killing half the units (so half the variance). For tanh, **Xavier**: Var = 1/n_in (or 2/(n_in+n_out) Glorot version).

### ANSWER: **B.** With ReLU (which zeros half the inputs), 2/n_in scaling preserves activation variance across layers.

---

## Q5. Conv output size formula

### CONCEPT — Memorize this!
```
output_size = ⌊ (input + 2·padding − kernel) / stride ⌋ + 1
```
Holds independently for H and W.

### ANSWER: **B.** ⌊(H + 2p − k)/s⌋ + 1 × ⌊(W + 2p − k)/s⌋ + 1.

---

## Q6. CNN advantages over FC

### CONCEPT
- **Local connectivity**: each unit only sees a small spatial neighborhood → fewer params.
- **Weight sharing**: same kernel applied at every position → **translation equivariance**.
- **Spatial structure** preserved through layers (vs flattened in FC).
- "Always faster" is false — depends on size/hardware.

### ANSWER: **A, B, C** are true. D is false.

---

## Q7. Dilation

### CONCEPT — Dilated convolution
A dilation factor d inserts (d−1) zero gaps between kernel taps:
```
d=1 (normal):  [a b c]                — covers 3 inputs
d=2:           [a _ b _ c]            — covers 5 inputs, same 3 params
d=3:           [a _ _ b _ _ c]        — covers 7 inputs
```
Effective receptive field grows **multiplicatively** with d, without adding parameters.

### ANSWER: **B.** Enlarges receptive field without adding parameters by skipping d−1 positions between taps.

---

## Q8. Shattered-gradients problem

### CONCEPT
Balduzzi et al. (2017): in very deep plain feed-forward nets, gradients at nearby inputs become **uncorrelated** (look like white noise) as depth grows — destroying useful gradient signal. ResNet's skip connections preserve gradient correlation.

### ANSWER: **B.** Correlation between gradients at nearby inputs decays exponentially with depth, making them noise-like.

---

## Q9. Residual block facts

### CONCEPT — Residual learning
```
y = x + F(x)
```
- Identity shortcut **passes gradient back unimpeded** through the `+x` branch.
- If the optimal layer is the identity, F can simply learn 0 (easy).
- Enabled 100+ layer networks (ResNet-152) to train without degradation.
- Parameter count: only +F(x)'s params; the shortcut is parameter-free.

### ANSWER: **A, B, C** are true. D is false (skip is parameter-free).

---

## Q10. Transposed convolution

### CONCEPT — Upsampling that learns
"Transposed conv" (often called "deconv" loosely) inserts zeros between input pixels, then applies a regular conv — effectively learning an upsampling kernel.
- It is **NOT** the mathematical inverse of a forward conv (different operation).
- Used in encoder-decoder networks (U-Net, segmentation) to recover spatial resolution.

### ANSWER: **B.** Up-samples feature maps while learning the up-sampling kernel.

---

# Part B — Match the Following (5 Q)

---

## Q1. Optimizers

### CONCEPT — One-line each
- **SGD**: plain mini-batch GD.
- **Momentum/Nesterov**: EMA of grads → acceleration.
- **AdaGrad**: per-param LR ∝ 1/√(Σ g²) — accumulates forever → can over-decay.
- **RMSProp**: EMA of g² instead of sum → fixes AdaGrad's decay.
- **Adam**: combines first-moment EMA (momentum) and second-moment EMA (RMSProp) with bias correction.

### ANSWER
| # | Optimizer | Match |
|---|-----------|-------|
| 1 | SGD | **C** Vanilla mini-batch GD |
| 2 | Momentum/Nesterov | **E** EMA of gradients |
| 3 | AdaGrad | **B** Accumulated squared grads |
| 4 | RMSProp | **A** EMA of squared grads |
| 5 | Adam | **D** Both moments + bias correction |

---

## Q2. Loss-surface features

### CONCEPT — Hessian classifies critical points
At a critical point (∇L=0), look at Hessian eigenvalues:
- All positive → local min.
  - Small eigenvalues → **flat minimum** (good generalization).
  - Large eigenvalues → **sharp minimum**.
- All negative → local max.
- Mixed signs → **saddle point**.
- Tiny gradient over a region → **plateau** (slow progress, not strictly critical).

### ANSWER
| # | Feature | Match |
|---|---------|-------|
| 1 | Local minimum | **E** Hessian PSD, lowest in nbhd |
| 2 | Saddle point | **A** Mixed-sign eigenvalues |
| 3 | Plateau | **B** Tiny gradient over a wide region |
| 4 | Sharp minimum | **D** Large eigenvalues |
| 5 | Flat minimum | **C** Small eigenvalues, often good generalization |

---

## Q3. CNN architectures

### CONCEPT — Memorize this table for life
| Net | Year | Key innovation | Depth |
|-----|------|----------------|-------|
| LeNet-5 | 1998 | First CNN (digits) | 7 |
| **AlexNet** | 2012 | ReLU + dropout + GPU; broke ImageNet | 8 |
| **VGG-16/19** | 2014 | Stack 3×3 convs only; very deep, simple | 16/19 |
| **GoogLeNet (Inception)** | 2014 | Parallel branches, 1×1 bottlenecks | 22 |
| **ResNet** | 2015 | Residual skips → 152 layers train! | 50/101/152 |
| **U-Net** | 2015 | Encoder-decoder + skips for segmentation | n/a |

### ANSWER
| # | Architecture | Match |
|---|--------------|-------|
| 1 | AlexNet | **D** First GPU-trained large CNN, ReLU + dropout |
| 2 | VGG | **C** 3×3 stacks, very deep & simple |
| 3 | Inception | **A** Multi-scale parallel branches + 1×1 bottlenecks |
| 4 | ResNet | **E** Identity skip → 100+ layers |
| 5 | U-Net | **B** Symmetric encoder-decoder for segmentation |

---

## Q4. Upsampling methods

### CONCEPT
- **Nearest neighbor**: copy pixel into a k×k block. No learning.
- **Bilinear**: weighted avg of 4 nearest pixels.
- **Transposed conv**: learnable upsampling kernel.
- **Unpooling**: places values at remembered max-pool indices; rest zero.
- **Pixel shuffle (sub-pixel conv)**: r² channels → reshape into r×r spatial → no information loss.

### ANSWER
| # | Method | Match |
|---|--------|-------|
| 1 | Nearest neighbor | **B** Replicate pixel into k×k block |
| 2 | Bilinear | **D** Weighted avg of 4 neighbors |
| 3 | Transposed conv | **A** Learnable up-sampling kernel |
| 4 | Unpooling | **E** Place values at remembered indices |
| 5 | Pixel shuffle | **C** Reorder channels → spatial |

---

## Q5. Vision tasks ↔ archetypes

### CONCEPT
- Classification: 1 label per image → **ResNet/VGG**.
- Semantic segmentation: 1 class per pixel → **U-Net/FCN**.
- Object detection: bounding box + class → **Faster R-CNN/YOLO/SSD**.
- Instance segmentation: pixel mask per object → **Mask R-CNN**.
- Generation: synthesize images → **GAN/VAE/Diffusion**.

### ANSWER
| # | Task | Match |
|---|------|-------|
| 1 | Classification | **C** ResNet/VGG |
| 2 | Semantic segmentation | **A** U-Net/FCN |
| 3 | Object detection | **E** Faster R-CNN/YOLO/SSD |
| 4 | Instance segmentation | **B** Mask R-CNN |
| 5 | Image generation | **D** GAN/VAE/Diffusion |

---

# Part C — Short Answer (5 Q)

---

## Q1. Why mini-batch SGD over full-batch GD?

### ANSWER
1. **Memory**: full batch requires entire dataset in memory; impossible for ImageNet-scale.
2. **Compute throughput**: mini-batches utilize GPU parallelism without diminishing returns.
3. **Noise = regularizer**: stochastic gradients add beneficial noise that helps escape sharp minima and saddle points, often improving generalization.

---

## Q2. Chain rule in backprop

### ANSWER
For a composition `y = f(g(x))`, `dy/dx = (dy/dg)·(dg/dx)`. Backprop applies the chain rule **layer by layer in reverse**: gradients flow backwards through each operation, multiplying local Jacobians. Each parameter's gradient is computed by accumulating products of partial derivatives along all paths from output loss to that parameter.

---

## Q3. Why does max-pool exponentially grow receptive field?

### ANSWER
Each 2×2 max-pool with stride 2 **doubles** the effective input region a unit "sees" because each subsequent conv operates on lower-resolution maps. Stacked: after L pool layers, an output unit's receptive field grows ~`2^L` × initial RF. So a few pools push global context efficiently.

---

## Q4. Shattered gradient and ResNet's cure

### ANSWER
In very deep plain nets, gradients at nearby inputs **decorrelate exponentially with depth** — they look like white noise (shattered) and lose signal. ResNet adds **identity shortcuts** `y = x + F(x)`. The gradient of L w.r.t. earlier layers gets an extra **unchanged path** (`∂L/∂x_{ℓ-1} = ∂L/∂y · (I + ∂F/∂x)`), preserving correlation and enabling 100+ layer training.

---

## Q5. Semantic vs instance segmentation vs object detection

### ANSWER
- **Object detection**: predicts **bounding boxes** + class label per object. Doesn't separate touching objects pixel-wise.
- **Semantic segmentation**: assigns a class label to every **pixel**, but multiple instances of the same class are merged (all "people" share one mask).
- **Instance segmentation**: combines both — per-pixel masks **and** separate IDs for each instance (Mask R-CNN style).

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) Backprop on a tiny network

### Setup
- `z = wx + b`
- `h = σ(z)` where σ(z) = 1/(1+e⁻ᶻ); σ'(z) = σ(z)(1−σ(z)).
- `ŷ = vh`
- `L = ½(ŷ − y)²`

### Forward
1. z = wx + b
2. h = σ(z)
3. ŷ = vh
4. L = ½(ŷ − y)²

### Backward via chain rule

**∂L/∂ŷ** = (ŷ − y)

**∂L/∂v** = ∂L/∂ŷ · ∂ŷ/∂v = (ŷ − y) · h

**∂L/∂h** = ∂L/∂ŷ · ∂ŷ/∂h = (ŷ − y) · v

**∂L/∂z** = ∂L/∂h · ∂h/∂z = (ŷ − y) · v · σ(z)(1 − σ(z))
       = (ŷ − y) · v · h · (1 − h)

**∂L/∂w** = ∂L/∂z · ∂z/∂w = (ŷ − y) · v · h(1−h) · x

**∂L/∂b** = ∂L/∂z · ∂z/∂b = (ŷ − y) · v · h(1−h) · 1
                          = (ŷ − y) · v · h(1−h)

### Final summary
```
δ_out = (ŷ − y)
∂L/∂v = δ_out · h
δ_z   = δ_out · v · h(1−h)
∂L/∂w = δ_z · x
∂L/∂b = δ_z
```

---

## Q2. (5 pts) He vs Xavier initialization

### Setup
`a^(ℓ+1) = ReLU(W^(ℓ) a^(ℓ))`, weights iid zero-mean variance σ².

### Variance propagation
For a fully-connected layer with `n_in` inputs:
```
Var(z_i) = n_in · σ² · Var(a)
```
For ReLU, half the inputs are zero on average (assume symmetric distribution):
```
Var(ReLU(z)) = ½ · Var(z) = ½ · n_in · σ² · Var(a)
```
We want `Var(a^(ℓ+1)) = Var(a^(ℓ))`:
```
½ · n_in · σ² = 1   ⇒   σ² = 2/n_in    ← He init ✓
```

### Xavier `σ² = 1/n_in` consequences
Xavier was derived assuming tanh-like activations (no zeroing effect). For ReLU:
```
Var(a^(ℓ+1)) = ½ · n_in · (1/n_in) · Var(a^(ℓ)) = ½ Var(a^(ℓ))
```
Variance **halves every layer** → signals **decay exponentially** with depth → vanishing activations and vanishing gradients. He init's factor of 2 corrects this.

---

## Q3. (5 pts) Receptive field arithmetic

### Concept
Receptive field of a unit = the input region whose pixels can influence it.

Recursive formula:
```
RF_out = RF_in + (k − 1) · jump_in
jump_out = jump_in · s
```
Start: RF₀ = 1, jump₀ = 1.

### Layer-by-layer
| Layer | k | s | RF after | jump after |
|-------|---|---|----------|------------|
| Conv 3×3 s=1 | 3 | 1 | 1 + (3−1)·1 = **3** | 1 |
| Conv 3×3 s=1 | 3 | 1 | 3 + 2·1 = **5** | 1 |
| MaxPool 2×2 s=2 | 2 | 2 | 5 + (2−1)·1 = **6** | 2 |
| Conv 3×3 s=1 | 3 | 1 | 6 + 2·2 = **10** | 2 |
| Conv 3×3 s=1 | 3 | 1 | 10 + 2·2 = **14** | 2 |
| MaxPool 2×2 s=2 | 2 | 2 | 14 + 1·2 = **16** | 4 |
| Conv 3×3 s=1 | 3 | 1 | 16 + 2·4 = **24** | 4 |

**Receptive field of a final output unit = 24 × 24 input pixels.**

---

## Q4. (5 pts) ResNet identity-mapping argument

### CONCEPT
- **Plain block**: `y = F(x; θ)`. To represent the identity function, F must learn `F(x) = x` — non-trivial; requires nonzero θ.
- **Residual block**: `y = x + F(x; θ)`. To represent identity, just need F(x) = 0 → drive θ → 0 (initialization is already near 0!).

### Why this helps deep networks
1. **Optimization**: identity is the "default" of a residual block (init weights to near 0). Each layer needs only learn a small *correction*.
2. **Gradient flow**: gradients `∂L/∂x_ℓ = ∂L/∂x_{ℓ+1}(I + ∂F/∂x)` always include the +I term → no vanishing of the gradient signal.
3. **Degradation problem solved**: in plain deep nets, deeper models did worse than shallower ones because earlier layers couldn't learn identity easily. ResNet eliminated this.

### Practical impact
ResNet-152 trains stably and **outperforms** ResNet-34 — a result impossible with plain nets at that depth.

---

## Q5. (5 pts) R-CNN family evolution

### CONCEPT — Three sequential bottlenecks fixed

```
R-CNN (2014)
  ├── Selective search proposes ~2000 region candidates
  ├── Each region resized + run separately through CNN  ← BOTTLENECK: 2000 CNN passes!
  └── SVM classifier + bbox regressor per region

Fast R-CNN (2015)
  ├── Single CNN pass over full image → feature map
  ├── For each region, RoI Pool extracts a fixed-size feature
  ├── FC + softmax + bbox regressor (end-to-end trained)
  └── BOTTLENECK left: region proposals (selective search) still external + slow!

Faster R-CNN (2015)
  ├── Region Proposal Network (RPN) inside the CNN
  │   shares features with detector → proposals come "for free"
  └── End-to-end trainable. ~5 fps practical.
```

### Bottleneck-by-bottleneck summary
| Version | Bottleneck → Innovation |
|---------|-------------------------|
| **R-CNN** | 2000 separate forward passes → **slow** |
| **Fast R-CNN** | Solved by RoI Pool over single shared feature map; left selective-search proposals slow |
| **Faster R-CNN** | Solved proposals via **RPN** sharing features → fully end-to-end |

### Later relatives
- **Mask R-CNN**: + per-region mask branch (instance segmentation).
- **YOLO/SSD**: single-stage detectors trading some accuracy for speed.

---

# Part E — Diagrams (5 Q)

---

## Q1. 2-D convolution: 3×3 kernel on 5×5 input, stride 1

```
Input (5×5)          Kernel (3×3)        Output (3×3)
┌──────────┐         ┌────┐               ┌──────┐
│■ ■ ■ • • │         │ k k k │             │ o ○ o │   ← top-left output
│■ ■ ■ • • │   *     │ k k k │       =     │ o o o │
│■ ■ ■ • •│         │ k k k │             │ o o o │
│• • • • • │         └────┘               └──────┘
│• • • • • │
└──────────┘
■ = 3×3 patch under the kernel
○ = corresponding output cell
```

The kernel slides over the input; each output cell = elementwise multiply + sum of one 3×3 patch.

---

## Q2. Residual block

```
        x ──────────────────┐  (identity skip)
        │                   │
        ▼                   │
     [Conv 3×3]             │
        │                   │
     [BN, ReLU]             │
        │                   │
     [Conv 3×3]             │
        │                   │
     [BN]                   │
        │                   │
        ▼                   │
        ⊕ ◄─────────────────┘
        │
     [ReLU]
        │
        ▼
        y = ReLU(x + F(x))
```

```mermaid
graph TD
   X[x] --> C1[Conv 3x3 + BN + ReLU]
   C1 --> C2[Conv 3x3 + BN]
   X -.identity.-> Add
   C2 --> Add((+))
   Add --> R[ReLU]
   R --> Y[y]
```

---

## Q3. U-Net skeleton

```
   Input
    │
    ▼
 ┌────┐                                  ┌────┐
 │ E1 │──────────────skip────────────────▶ D1 │──► Output
 └────┘                                  └────┘
   │  ↓ pool                              ↑  ↑ upsample
 ┌────┐                                  ┌────┐
 │ E2 │──────────────skip────────────────▶ D2 │
 └────┘                                  └────┘
   │  ↓ pool                              ↑  ↑ upsample
 ┌────┐                                  ┌────┐
 │ E3 │──────────────skip────────────────▶ D3 │
 └────┘                                  └────┘
   │  ↓ pool                              ↑
 ┌──────────┐                                
 │Bottleneck│ ────────────────────────────┘
 └──────────┘
```

- **Left (contracting)**: convs + pool, doubles channels, halves resolution.
- **Right (expanding)**: transposed convs (or upsample+conv), doubles resolution.
- **Skip connections**: concatenate same-resolution encoder feats → decoder for fine-detail recovery.

---

## Q4. SGD vs Momentum on elongated valley

```
Elongated valley contours (think narrow canyon):

   SGD (vanilla):                   SGD + Momentum:
       ╱─⬆─╲                            ╱─⬆─╲
      /  ╲  \                          /  ╲  \
     /╲ ╱  ╲ \                        /     \ \
    / ╲╱    ╲ \                      /  →→→  \ \
   /  ╱╲    ╱  \                    /  →→→→→  \ \
  /─────────────                   /────────────
 zigzag, slow             smooth, fast along valley
```

Vanilla SGD oscillates side-to-side across steep walls; momentum dampens the perpendicular oscillation and accelerates along the long axis.

---

## Q5. Computational graph for f(x,y) = (x+y)·y, x=2, y=3

### Forward
```
     x=2 ──┐
            ╲
             ⊕  ─── a = x+y = 5
            ╱            │
     y=3 ──┘             ╲
                          ⊗  ─── f = a·y = 15
                         ╱
     y=3 ────────────────┘
```

### Backward
```
∂f/∂a = y = 3
∂f/∂y (direct from ⊗) = a = 5

a = x+y  ⇒  ∂a/∂x = 1, ∂a/∂y = 1

∂f/∂x = (∂f/∂a)(∂a/∂x) = 3·1 = 3
∂f/∂y = (∂f/∂a)(∂a/∂y) + 5 = 3·1 + 5 = 8
```

```mermaid
graph LR
   X[x=2] --> Add((+))
   Y[y=3] --> Add
   Add -->|a=5| Mul((*))
   Y --> Mul
   Mul -->|f=15| F[Output]
```

---

## End of Chapter 3

Exam-ready recall:
1. **Conv size**: `⌊(H+2p−k)/s⌋+1`. Memorize.
2. **He init = 2/n_in** (ReLU). **Xavier = 1/n_in** (tanh).
3. **R-CNN evolution**: 2000 passes → RoI Pool → RPN.
4. **U-Net** = encoder-decoder + skips. Draw it three times.
5. **Adam = Momentum + RMSProp + bias correction.**
