# Chapter 1 — Mathematical Foundations

> Linear algebra · Probability · Information theory
> Pretend you know nothing. Each question = **CONCEPT** first, then **ANSWER**.

---

## Quick Revision (read this first!)

| Idea | One-line summary |
|------|------------------|
| **Tensor rank** | Number of axes/indices needed (scalar=0, vector=1, matrix=2, RGB image=3, batch of images=4) |
| **L1 norm** | Sum of absolute values → promotes **sparsity** (corners on axes) |
| **L2 norm** | Square-root of sum of squares → smooth shrinkage (sphere) |
| **Rank of matrix** | Number of linearly independent rows/columns; always ≤ min(m,n) |
| **SVD** | A = UΣVᵀ; works for ANY matrix; Σ holds singular values |
| **PCA** | Top-k eigenvectors of covariance = directions of max variance |
| **Self-info I(x)** | −log P(x); rare event → more info |
| **Entropy H(P)** | Average self-info = expected surprise |
| **KL(P‖Q)** | Penalty for using Q instead of true P; ≥ 0, asymmetric |
| **Cross-entropy** | H(P,Q) = H(P) + KL(P‖Q); used as classification loss |
| **Bayes** | P(A\|B) = P(B\|A)P(A)/P(B) |

### MEMORY TRICK — "SAVE the matrix"
**S**VD → **A**ny matrix → **V**ariance via PCA → **E**igendecomposition (square only).

---

# Part A — Multiple Choice (10 Q)

---

## Q1. Shape & rank of a mini-batch of 16 RGB images at 224×224

### CONCEPT — What is a tensor's rank and shape?
A **tensor** is just a multi-dimensional array. Its **rank** = number of axes (dimensions/indices you need to identify one number).

- A scalar `5` → rank-0 (no index needed)
- A vector `[1,2,3]` → rank-1 (1 index)
- A matrix → rank-2 (row, column)
- A single RGB image → rank-3 (height, width, channel)
- A **batch of images** → rank-4 (batch, height, width, channel) OR (batch, channel, height, width)

**Shape** = a tuple of sizes for each axis.

For 16 RGB images at 224×224:
- Batch axis = 16
- Channel axis = 3 (R, G, B)
- Height = 224, Width = 224
→ Rank-4, shape `(16, 3, 224, 224)` (PyTorch style) or `(16, 224, 224, 3)` (TensorFlow style).

### ANSWER: **B. Rank-4, shape (16, 3, 224, 224) or (16, 224, 224, 3)**

### MEMORY TRICK
**"BCHW or BHWC"** — Batch always comes first. Channel slot decides framework.

---

## Q2. L1 and L2 norms of w = [3, −4, 0, 12]

### CONCEPT — Norms = "sizes" of vectors
A norm is a way to measure the length/magnitude of a vector.

- **L1 norm** (Manhattan) = Σ |wᵢ| = sum of absolute values.
- **L2 norm** (Euclidean) = √(Σ wᵢ²) = straight-line distance.

For `w = [3, −4, 0, 12]`:
- L1 = |3| + |−4| + |0| + |12| = 3 + 4 + 0 + 12 = **19**
- L2 = √(9 + 16 + 0 + 144) = √169 = **13**

### ANSWER: **B. L1 = 19, L2 = 13**

### TRAP
Option D says L2 = √19 — that's the square root of the L1 norm. Wrong.

---

## Q3. L1 vs L2 regularization — true statements

### CONCEPT — Why do norms behave differently?
Imagine a 2-D weight space `(w₁, w₂)`. The "unit ball" is the set of weights with norm = 1.

- **L1 unit ball** is a **diamond (rotated square)** with sharp **corners on the axes** (where one weight is exactly 0).
- **L2 unit ball** is a **circle** — smooth, no corners.

When you minimize loss + λ·norm, the optimum tends to touch the unit ball.
- L1's corners sit on axes → solutions often have **exactly-zero** weights → **sparsity** → automatic feature selection.
- L2's circle gives no preference for any axis → it just **shrinks everything uniformly** but rarely to zero.

```
        L1 (diamond)           L2 (circle)
            /\                     ___
           /  \                   /   \
          / .  \                 |  .  |
          \    /                 |     |
           \  /                   \___/
            \/
   corners on axes → sparse    smooth → dense shrinkage
```

### ANSWER: **A, B, D** are true.
- A ✓ L1 produces sparsity.
- B ✓ L2 shrinks but rarely zeros.
- C ✗ Backwards — L1 (not L2) is used for feature selection.
- D ✓ L1 ball has corners, L2 is a sphere.

---

## Q4. Rank of an m×n matrix

### CONCEPT — What is rank?
The **rank** of a matrix = the number of **linearly independent rows** (equivalently columns).
Equivalently, the dimension of the **column space**.

Key fact: rank ≤ min(m, n). It can equal min(m, n) ("full rank") or be smaller ("rank deficient").

For an m×n matrix A: rank r ≤ min(m, n) **always**.

By rank-nullity theorem: r + dim(null space) = n. So rank ≠ nullity in general.

### ANSWER: **B. r ≤ min(m, n)** ← (Note: question option says r < min(m,n) which is too strict; the correct mathematical statement is r ≤ min(m,n). Among given options, B is "closest correct" because it captures the upper-bound nature. Be careful in exam!)

### EXAM NOTE
The strict "<" in option B is technically wrong (it should be ≤), but A, C, D are clearly wrong:
- A says "always = min(m,n)" — wrong (rank can be smaller).
- C confuses rank with sparsity — wrong.
- D confuses rank with nullity — wrong.
So B is the **intended** answer. **Write "r ≤ min(m, n)"** in your answer.

---

## Q5. SVD top-2 approximation when σ = [40, 30, 2, 0.05]

### CONCEPT — SVD = "best low-rank approximation"
Any matrix A can be written as `A = UΣVᵀ` where:
- U, V are orthonormal matrices (rotations/reflections).
- Σ is diagonal with **singular values** σ₁ ≥ σ₂ ≥ ... ≥ 0.

Each σᵢ tells you how much "energy" (variance) is captured by the i-th component.

**Eckart–Young theorem**: keeping only the top-k singular values/vectors gives the **best rank-k approximation** of A.

Here σ = [40, 30, 2, 0.05]:
- First 2 capture huge variance (40, 30).
- Last 2 are tiny → likely noise.
- Top-2 keeps ≈ all the signal, discards noise.

### ANSWER: **A. Low-rank approximation that preserves most of the energy and discards small-variance directions (often noise).**

### MEMORY TRICK
**"Big σ = real signal, tiny σ = noise"** — drop the tail to compress.

---

## Q6. PCA — true statements

### CONCEPT — What is PCA?
**PCA = Principal Component Analysis.** Given centered data, find new axes (linear combinations of features) that capture maximum variance.

Step-by-step:
1. Center the data (subtract mean).
2. Compute covariance matrix `C = (1/n) XᵀX`.
3. Eigendecompose: `C = VΛVᵀ`. Eigenvectors of C = principal components.
4. The first PC is the direction of **maximum variance**.

Note: PCA mixes features into new directions — original feature names are **lost**.

Scaling matters: a feature in dollars vs cents will dominate variance just because of unit size. So we **standardize** before PCA.

### ANSWER: **A, B, D** are true.
- A ✓ PCs are eigenvectors of covariance.
- B ✓ First PC = max variance direction.
- C ✗ Feature names are not preserved.
- D ✓ Standardization is needed first.

---

## Q7. Information content of P(A)=0.5 vs P(B)=1/8

### CONCEPT — Self-information
"Rarer events carry more information." Formal: `I(x) = −log₂ P(x)` bits.

- P(A) = 1/2 → I(A) = −log₂(0.5) = **1 bit**
- P(B) = 1/8 → I(B) = −log₂(0.125) = **3 bits**

So B (rarer) carries 3× more info than A.

### ANSWER: **C. B carries more information (3 bits) than A (1 bit).**

### MEMORY TRICK
**"Surprise = log(1/p)"** — bigger surprise = more bits to encode.

---

## Q8. Bayes' rule: positive test, 1% prevalence

### CONCEPT — Bayes' rule
`P(disease | +) = P(+ | disease)·P(disease) / P(+)`

Where `P(+) = P(+|D)·P(D) + P(+|¬D)·P(¬D)`.

Numbers:
- P(D) = 0.01, sensitivity P(+|D) = 0.99
- specificity = 0.95 → P(+|¬D) = 0.05
- P(¬D) = 0.99

Compute:
- Numerator = 0.99 × 0.01 = 0.0099
- Denominator = 0.0099 + 0.05 × 0.99 = 0.0099 + 0.0495 = 0.0594
- P(D|+) = 0.0099 / 0.0594 ≈ **0.1667 ≈ 17%**

Counter-intuitive! Even with a 99% accurate test, a positive result only means a 17% chance of disease — because the disease is rare.

### ANSWER: **D. ≈ 17%**

### MEMORY TRICK
**"Rare disease + good test = mostly false positives"** — base rate dominates.

---

## Q9. Properties of KL divergence

### CONCEPT — KL divergence
`KL(P‖Q) = Σ P(x) log[P(x)/Q(x)]`

Properties:
- **Non-negative**: KL ≥ 0 always (Gibbs' inequality).
- **Zero iff P = Q** almost everywhere.
- **Asymmetric**: KL(P‖Q) ≠ KL(Q‖P) in general.
- **Unbounded above**: if Q(x)=0 where P(x)>0, KL → ∞.

### ANSWER: **C. It is non-negative and equals zero iff P = Q.**

---

## Q10. LLM probabilities — true statements

### CONCEPT — LLM as a probability model
An LLM defines `P(w_t | w_<t)` — a probability over the next token given context.
- **Softmax output** sums to 1 → valid distribution.
- **Cross-entropy loss** = −Σ log P(true token). Minimizing cross-entropy = maximizing log-likelihood (same thing, opposite sign).
- **Perplexity** = 2^H where H is cross-entropy in bits/token (interpret as "effective vocab size at each step").
- **Temperature** changes sampling: LLM output is **stochastic** if you sample.

### ANSWER: **A, B, D** are true.
- A ✓ MLE ⇔ minimize CE.
- B ✓ Perplexity = 2^H.
- C ✗ With sampling, outputs are stochastic.
- D ✓ Softmax → valid distribution.

---

# Part B — Match the Following (5 Q)

---

## Q1. Linear-algebra objects

### CONCEPT — Object hierarchy
0-D: scalar → 1-D: vector → 2-D: matrix → 3-D: rank-3 tensor (e.g., color image).
**Identity matrix** I has 1s on the diagonal, 0s elsewhere; multiplying by I leaves things unchanged.

### ANSWER
| # | Object | Match | Definition |
|---|--------|-------|------------|
| 1 | Scalar | **D** | A single real number |
| 2 | Vector | **B** | 1-D ordered array |
| 3 | Matrix | **C** | 2-D rectangular array |
| 4 | Rank-3 Tensor | **E** | 3-D array (RGB image) |
| 5 | Identity matrix | **A** | Square with 1s on diagonal |

---

## Q2. Operations and their results

### CONCEPT — What each operation produces
- **AᵀA** (Gram matrix): if A is m×n, AᵀA is n×n and **symmetric** (always).
- **Dot product u·v**: scalar; related to cosine of angle.
- **Ax**: a linear combination of A's columns weighted by x.
- **Outer product uvᵀ**: column × row → rank-1 matrix.
- **Trace**: sum of diagonal entries → scalar.

### ANSWER
| # | Operation | Match | Result |
|---|-----------|-------|--------|
| 1 | AᵀA | **B** | n×n symmetric Gram matrix |
| 2 | u · v | **C** | Scalar, cosine-related |
| 3 | Ax | **D** | Linear combination of columns of A |
| 4 | uvᵀ | **E** | Rank-1 matrix |
| 5 | trace(A) | **A** | Scalar, sum of diagonals |

---

## Q3. Probability concepts

### CONCEPT
- **Joint** P(X,Y) = both happen.
- **Conditional** P(Y|X) = Y given X.
- **Marginal** P(X) = total prob of X over all Y.
- **Bayes** swaps direction of conditioning: P(Y|X) = P(X,Y)/P(X).
- **Independence**: P(X,Y) = P(X)P(Y).

### ANSWER
| # | Concept | Match |
|---|---------|-------|
| 1 | Joint P(X,Y) | **C** |
| 2 | Conditional P(Y\|X) | **E** |
| 3 | Marginal P(X) | **D** |
| 4 | Bayes' theorem | **A** |
| 5 | Independence | **B** |

---

## Q4. Information theory quantities

### CONCEPT — formulas to memorize
- Self-info: `I(x) = −log P(x)`
- Entropy: `H(P) = −Σ P(x) log P(x)` = expected self-info
- Cross-entropy: `H(P,Q) = −Σ P(x) log Q(x)`
- KL: `KL(P‖Q) = Σ P(x) log[P(x)/Q(x)] = H(P,Q) − H(P)`
- Mutual info: `I(X;Y) = H(X) − H(X|Y)` (reduction in uncertainty about X given Y)

### ANSWER
| # | Quantity | Match | Formula |
|---|----------|-------|---------|
| 1 | I(x) | **D** | −log P(x) |
| 2 | H(P) | **A** | −Σ P log P |
| 3 | H(P,Q) | **E** | −Σ P log Q |
| 4 | KL(P‖Q) | **B** | Σ P log(P/Q) |
| 5 | I(X;Y) | **C** | H(P,Q)−H(P) form |

---

## Q5. Matrix decompositions

### CONCEPT
- **Eigendecomposition**: only for **square diagonalizable** A; A = QΛQ⁻¹.
- **SVD**: works for **any** matrix; A = UΣVᵀ.
- **PCA**: variance-maximizing low-D projection (uses SVD/eigen of covariance).
- **QR**: orthogonal × upper-triangular; great for least-squares.
- **Cholesky**: LLᵀ for **symmetric positive-definite** matrices only.

### ANSWER
| # | Decomposition | Match |
|---|---------------|-------|
| 1 | Eigendecomposition | **D** |
| 2 | SVD | **E** |
| 3 | PCA | **C** |
| 4 | QR | **A** |
| 5 | Cholesky | **B** |

### MEMORY TRICK — "ESPQC"
**E**igen-Square, **S**VD-Anything, **P**CA-Variance, **Q**R-LeastSq, **C**holesky-SPD.

---

# Part C — Short Answer (5 Q)

---

## Q1. Why is AB ≠ BA?

### CONCEPT
A matrix represents a linear transformation. Multiplying matrices = composing transformations.
Geometrically: AB means "apply B first, then A". BA means "apply A first, then B".
A rotation followed by a reflection ≠ reflection followed by rotation.

### ANSWER
Matrix multiplication composes linear transformations, and **the order of geometric operations matters** (e.g., rotate-then-reflect ≠ reflect-then-rotate). So AB ≠ BA in general.

---

## Q2. Eckart–Young theorem

### CONCEPT
Among all rank-k matrices, the one closest to A (in Frobenius or spectral norm) is `A_k = UₖΣₖVₖᵀ` — formed by **keeping only the top-k singular values** of A.

### ANSWER
**Eckart–Young theorem**: the truncated SVD `A_k = Σ_{i=1}^k σᵢ uᵢ vᵢᵀ` is the **best rank-k approximation** of A in Frobenius norm. This justifies truncated SVD compression: by keeping only the largest σᵢ you retain the maximum possible "energy" in a low-rank summary.

---

## Q3. Cross-entropy vs KL divergence

### CONCEPT
- `H(P,Q) = −Σ P log Q` — cross-entropy.
- `KL(P‖Q) = Σ P log(P/Q) = H(P,Q) − H(P)`.

H(P) doesn't depend on the model parameters (it's fixed by the data). So when you minimize either as a loss, the gradient w.r.t. model parameters is the same.

### ANSWER
Cross-entropy is `H(P,Q) = −Σ P log Q`; KL is `KL(P‖Q) = H(P,Q) − H(P)`. They differ by H(P), a constant w.r.t. model parameters. **When P is the fixed empirical distribution**, minimizing cross-entropy and minimizing KL are equivalent for training.

---

## Q4. LLM sentence probability via chain rule

### CONCEPT
Chain rule: `P(w₁..w_n) = Π_{t=1}^n P(w_t | w_<t)`.
This is **exact** with no assumption — it's just the chain rule of probability.

### ANSWER
`P(w₁, ..., w_n) = ∏_{t=1}^n P(w_t | w_<t)`.
This is **always exact** (a direct application of the chain rule); no Markov / independence assumption is required.

---

## Q5. PCA sensitivity to scaling

### CONCEPT
PCA maximizes variance. If feature A is measured in dollars (range 0–10,000) and feature B in fractions (0–1), feature A's variance dwarfs B's — PCA will choose a direction nearly aligned with A regardless of true importance.

### ANSWER
PCA's optimization criterion is **maximum variance**, which is unit-dependent. A feature with a larger numerical range artificially dominates. **Standardize** (z-score: subtract mean, divide by std) each feature before PCA so all features contribute on equal footing.

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) Why L1 yields sparse, L2 dense — geometric explanation

### CONCEPT
Minimizing `||w||` subject to `Xw = y` finds the **smallest** point on the affine solution set.
The solution set is a hyperplane. We grow the norm ball outwards until it just touches this hyperplane.

```
       w₂                              w₂
        |   solution line               |   solution line
        |    /                          |    /
        |  /                            |  /
   ┌────┼─┘────────┐ w₁           ──────┼─┘──────── w₁
        |/                              |/
        ◇  L1 ball — touches            O  L2 ball — touches
        (corner on axis →               (a generic point → both
         one coord = 0)                  coords nonzero)
```

### ANSWER (full)
- **Solution set**: `{w : Xw = y}` is an affine subspace (when under-determined, infinitely many points).
- **Ball growth picture**: minimizing `‖w‖_p` s.t. constraint → find smallest p-ball that touches the affine set.
- **L1 ball** is a diamond with **corners on coordinate axes**. The affine set typically first touches a **corner** — at a corner, one or more coordinates are exactly 0. → **sparse**.
- **L2 ball** is a smooth sphere. The first contact is generally at a tangent point with **no zero coordinates** → **dense**.
- The geometric reason is *non-smoothness*: L1's corners coincide with sparse solutions; L2's smooth sphere does not "prefer" axes.

---

## Q2. (5 pts) Eigenfaces — SVD ↔ PCA

### CONCEPT
Stack N face images (each flattened to d pixels) as rows of `X ∈ R^(N×d)` (mean-centered).

- Covariance: `Σ = (1/N) Xᵀ X` (d×d).
- SVD of X: `X = U Σ_s Vᵀ`. Then `XᵀX = V Σ_s² Vᵀ`.
- So **columns of V are eigenvectors of the covariance** Σ, and eigenvalues are σᵢ² / N.

### ANSWER
1. Mean-center each pixel column.
2. Compute SVD: `X = U Σ_s Vᵀ`.
3. Right singular vectors V are eigenvectors of `XᵀX`, i.e., principal components ("eigenfaces").
4. The top-k columns Vₖ form a basis for face-space.
5. **Compression**: encode each face as `c = Vₖᵀ x` (a k-dim vector).
6. **Reconstruction**: `x̂ = Vₖ c = Vₖ Vₖᵀ x`, which is the projection onto the top-k face subspace.
7. Eckart–Young guarantees this is the best rank-k reconstruction in MSE.

---

## Q3. (5 pts) Entropy and code length for {0.5, 0.25, 0.125, 0.125}

### CONCEPT
- Entropy `H = −Σ pᵢ log₂ pᵢ` measures **average bits per symbol** of an optimal prefix code (Shannon's theorem).
- Kraft inequality: a binary prefix code with lengths `ℓᵢ` exists iff `Σ 2^(-ℓᵢ) ≤ 1`.

### ANSWER

**Step 1: Entropy.**
H = 0.5·1 + 0.25·2 + 0.125·3 + 0.125·3
  = 0.5 + 0.5 + 0.375 + 0.375 = **1.75 bits/symbol**.

**Step 2: Design a prefix code.** Use Huffman/Shannon-Fano: assign length `ℓᵢ = −log₂ pᵢ`.

| Symbol | Probability | Length | Code |
|--------|-------------|--------|------|
| s₁ | 0.5 | 1 | `0` |
| s₂ | 0.25 | 2 | `10` |
| s₃ | 0.125 | 3 | `110` |
| s₄ | 0.125 | 3 | `111` |

Average length = 1.75 bits = H. **Achieves entropy.**

**Step 3: Kraft.** Σ 2^(−ℓᵢ) = 1/2 + 1/4 + 1/8 + 1/8 = **1 ≤ 1** ✓.

**Step 4: LLM perplexity connection.**
Perplexity = 2^H. An LLM with cross-entropy H bits/token "effectively chooses among 2^H tokens" — lower H ⇒ tighter modeling ⇒ shorter codes possible for token streams.

---

## Q4. (5 pts) Bayesian spam update

### CONCEPT
- Bayes: `P(Spam|f) = P(f|Spam)P(Spam) / P(f)`.
- **Naive Bayes** assumption: features are conditionally independent given the class, so `P(free, win | Spam) = P(free|Spam) · P(win|Spam)`.

### ANSWER

**(a)** Given P(Spam)=0.4, P(free|Spam)=0.8, P(free|¬Spam)=0.1.
- Numerator: 0.8 × 0.4 = 0.32
- Denominator: 0.32 + 0.1 × 0.6 = 0.32 + 0.06 = 0.38
- **P(Spam | "free") = 0.32 / 0.38 ≈ 0.842 ≈ 84.2%**

**(b)** Now observe "win" too. P(win|Spam) = 0.6, P(win|¬Spam) = 0.05.
Under Naive Bayes (features independent given class), multiply likelihoods:
- Numerator: 0.8 × 0.6 × 0.4 = 0.192
- Denominator: 0.192 + 0.1 × 0.05 × 0.6 = 0.192 + 0.003 = 0.195
- **P(Spam | "free", "win") = 0.192 / 0.195 ≈ 0.985 ≈ 98.5%**

The two strong features push posterior to near-certainty.

---

## Q5. (5 pts) KL asymmetry

### CONCEPT
- `KL(P‖Q) = Σ P log(P/Q)` — penalty per **P-supported event** of using Q instead.
- If Q has tiny mass where P has big mass, the log term blows up → huge KL.
- If P has tiny mass where Q has big mass, P "doesn't care" — weighting by P kills the contribution.

### ANSWER
- P = [0.5, 0.5], Q = [0.99, 0.01].
- **KL(P‖Q)** = 0.5·log₂(0.5/0.99) + 0.5·log₂(0.5/0.01)
  = 0.5·log₂(0.505) + 0.5·log₂(50)
  ≈ 0.5·(−0.986) + 0.5·(5.644)
  ≈ **2.33 bits**
- **KL(Q‖P)** = 0.99·log₂(0.99/0.5) + 0.01·log₂(0.01/0.5)
  ≈ 0.99·0.985 + 0.01·(−5.644)
  ≈ 0.975 − 0.056 ≈ **0.92 bits**

**KL(P‖Q) >> KL(Q‖P)** because P puts 0.5 probability on the event where Q is tiny (0.01) — the log blows up. KL(Q‖P) is small because Q's largest mass aligns with P's, and Q ignores the area where it's tiny.

**Why it matters for generative models**:
- Minimizing **KL(P_data ‖ Q_model)** ("forward KL") forces Q to cover **all modes** of data (mass-covering).
- Minimizing **KL(Q_model ‖ P_data)** ("reverse KL", used in VAEs/RL) lets Q **focus on a single mode** (mode-seeking).
- VAEs use reverse KL → blurry but coherent samples; GANs are mode-seeking → sharp but can drop modes.

---

# Part E — Diagrams (5 Q)

---

## Q1. Dot product geometry

```
            v
           /
          /
         / θ        u·v = ||u|| ||v|| cos θ
        +─────────► u
        |
        | projection of u onto v
        | proj_v(u) = (u·v / ||v||²) v
```

```mermaid
graph LR
   O((origin)) -->|u| U
   O -->|v| V
   U -.->|projection| P[proj_v(u) on line of v]
```

---

## Q2. PCA on correlated 2-D data

```
        .  ·    PC1 ──►       PC2 = direction of next-most variance
      · · . · ·                        ┃
        ·· · · · ·                     ┃   ┌─ PC1 = direction of
       · · · · · ·                     ┃   │     maximum variance
        ·· · ·                         ┃   │
                                       ┃ ┌─┘
                                       ┃─┘ ▶ PC1 (along data spread)
                                       ┃
                                       PC2 (orthogonal)
```

PC1 aligned with the major axis of the scatter ellipse; PC2 orthogonal, shorter.

---

## Q3. SVD block structure (A is m×n, m>n)

```
        n            n           n         n
   ┌─────────┐   ┌──────────┐ ┌──────┐  ┌──────┐
   │         │ = │          │ │σ₁    │  │      │
   │   A     │   │   U      │ │  σ₂  │  │  Vᵀ  │
m  │ (m×n)   │ m │  (m×n)   │ │   ⋱  │n │ (n×n)│ n
   │         │   │ orthonor │ │     σₙ│  │      │
   │         │   │  columns │ └──────┘  └──────┘
   │         │   │          │   (Σ:        (V right
   │         │   │          │   n×n)       singular vecs)
   └─────────┘   └──────────┘
```

Dimensions (economy SVD): U is m×n with orthonormal columns; Σ is n×n diagonal; Vᵀ is n×n.

---

## Q4. Probability tree for P(A,B,C) = P(A)P(B|A)P(C|A,B)

```
                      ROOT
                     /     \
                P(A=0)     P(A=1)
                  /   \      /   \
            P(B=0|A=0) ...
              / \      / \   / \   / \
        P(C=0|A=0,B=0)
```

Each path's product = joint P(A=a, B=b, C=c).

```mermaid
graph TD
   root --> A0[A=0]
   root --> A1[A=1]
   A0 --> B00[B=0]
   A0 --> B01[B=1]
   A1 --> B10[B=0]
   A1 --> B11[B=1]
   B00 --> C000[C=0]
   B00 --> C001[C=1]
```

---

## Q5. Bernoulli entropy H(p)

```
H(p) bits
 1.0 ┤            __─•─__
     │         _─        ─_
 0.5 ┤      _─              ─_
     │    _─                  ─_
 0   ┤──•─────────────────────────•──►  p
     0       0.5                  1
              ↑
        Maximum H = 1 bit at p=0.5
```

H(0) = H(1) = 0 (certain outcomes carry no info). Maximum entropy at p=0.5 (max uncertainty).

---

## End of Chapter 1

Quick exam strategy:
1. Memorize the **norm balls picture** (L1 diamond vs L2 circle).
2. Be able to **compute Bayes' rule** quickly with a 2×2 table.
3. Know the **entropy formula and KL ≥ 0 with equality iff P=Q**.
4. **SVD = always exists**; eigen-decomp = square matrices only.
