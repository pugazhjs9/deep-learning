# Chapter 2 — Neural Network Fundamentals

> Shallow vs deep nets · Universal Approximation · Overfitting · Regularization

---

## Quick Revision (read this first!)

| Idea | One-line summary |
|------|------------------|
| **UAT** | One hidden layer + non-linear activation = can approximate any continuous function (given enough width) |
| **Linearity** | Stack of linear layers without activation = a single linear map (depth wasted) |
| **Linear regions (ReLU)** | A ReLU net is piecewise-linear; deep nets have **exponentially** more regions than shallow |
| **Underfit** | Both train and val loss high |
| **Overfit** | Train loss low, val loss high, big gap |
| **Double descent** | After enough capacity, val loss can drop *again* past the interpolation threshold |
| **L2 / weight decay** | Adds λ‖w‖² → shrinks weights smoothly |
| **L1** | Adds λ‖w‖₁ → sparse weights |
| **Dropout** | Randomly zero units with prob p; like training an ensemble |
| **Early stopping** | Halt before weights grow → similar effect as L2 |
| **Data augmentation** | Generate plausible new examples (flips, crops, mixup) |
| **Inductive bias** | Built-in architectural assumption (e.g., CNN = translation equivariance) |

### MEMORY TRICK — "DROWN" regularizers
**D**ropout, **R**egularization (L1/L2), **O**ld-stopping (early stop), **W**eight-decay, **N**oise/Augmentation.

---

# Part A — Multiple Choice (10 Q)

---

## Q1. What does UAT state?

### CONCEPT — Universal Approximation Theorem
**Cybenko (1989), Hornik (1991)**: A feed-forward neural network with a **single hidden layer**, a **non-linear (squashing) activation**, and **enough hidden units** can approximate any continuous function on a compact set to **arbitrary accuracy**.

Key qualifications:
- "Continuous" — discontinuous functions excluded.
- "Compact domain" — bounded region.
- "Sufficient width" — width may be exponentially large in input dim.
- Says **nothing** about *trainability*; gradient descent may not find the right weights.

### ANSWER: **B.** A feed-forward network with a single hidden layer of sufficient width and a non-linear activation can approximate any continuous function on a compact domain to arbitrary accuracy.

---

## Q2. Caveats of UAT

### CONCEPT — Where UAT silent
- **Width** may be huge.
- **Optimization** not guaranteed (UAT is existence, not constructive).
- Without **non-linearity** the network collapses to a linear map.
- Says nothing about **generalization** — UAT lets you fit ANY function, including overfit-noise.

### ANSWER: **A, B, C** are true caveats.
- A ✓ width may explode.
- B ✓ GD not guaranteed to find the weights.
- C ✓ without nonlinearity, network collapses.
- D ✗ UAT does not say "won't overfit" — quite the opposite.

---

## Q3. Linear deep network ŷ = W₃W₂W₁x

### CONCEPT — Composition of linear maps
Linear maps compose to linear maps: if no activation in between, `W₃·W₂·W₁ = W` (a single matrix).

Depth without nonlinearity ⇒ wasted; one matrix can capture it all.

### ANSWER: **A.** Equivalent to ŷ = Wx where W = W₃W₂W₁.

---

## Q4. Linear regions of ReLU nets

### CONCEPT — ReLU partitions space
ReLU(x) = max(0, x). Each ReLU unit splits the input space along a hyperplane (active vs inactive). With n units → up to 2ⁿ activation patterns (= linear regions).

Single layer: regions grow ~polynomially with width.
**Deep network**: regions multiply across layers → **exponential growth in depth**.

### ANSWER: **B.** Exponentially with depth.

### MEMORY TRICK
"**Depth folds, width unfolds**" — depth multiplies regions, width adds them.

---

## Q5. Overfitting symptoms

### CONCEPT — Overfit vs Underfit
- **Underfit**: model too weak → train AND val loss both high.
- **Overfit**: model too strong → train loss ≈ 0, val loss high; gap grows with epochs; the model is memorizing noise.

### ANSWER: **A, B, D** are true.
- A ✓ classic overfit signature.
- B ✓ widening gap = overfit progressing.
- C ✗ that's underfit.
- D ✓ overfit = memorizing noise.

---

## Q6. L2 penalty as λ → ∞

### CONCEPT
Loss = data-loss + λ‖w‖². As λ → ∞, weights forced to 0 → model outputs constant → **massive underfitting**.

### ANSWER: **B.** All weights driven to zero → underfit in the limit.

---

## Q7. Dropout mechanism

### CONCEPT — Dropout
During training, each hidden unit is zeroed with probability p, independently per forward pass. At inference, all units active (and outputs are scaled — "inverted dropout").
This:
- Prevents **co-adaptation** (units can't rely on a specific buddy).
- Acts as an **ensemble** of thinned subnets.

### ANSWER: **A.** Randomly zeroing each unit's activation with probability p during training, forcing redundancy.

---

## Q8. Why early stopping ≈ L2

### CONCEPT
At init, weights are tiny. SGD pushes them outward over time. **Stop early** → weights stay small → similar effect to penalizing ‖w‖². This is provable in linear regression: the iterates of GD with early stopping match ridge-regression solutions for a related λ.

### ANSWER: **B.** Stopping before weights grow keeps ‖w‖ small, mirroring an L2 penalty.

---

## Q9. Valid regularizers

### CONCEPT — Many ways to regularize
Anything that **reduces effective capacity** or **adds beneficial noise** counts:
- L1/L2 penalty, dropout, early stopping.
- **Data augmentation** = generate more plausible data.
- **Noise injection** in inputs / weights / labels.
- **Reducing model size** (fewer params/layers).

What's NOT a regularizer: cranking up the learning rate (that destabilizes training, not regularizes).

### ANSWER: **A, B, C** are valid regularizers. D is not.

---

## Q10. "Space folding"

### CONCEPT — Folding metaphor
Imagine modular arithmetic: two distant input regions can be **mapped to the same hidden-space region**. A linear output layer can then separate this folded hidden space even if the original input wasn't linearly separable. Each ReLU "fold" is a piecewise-linear bend in the input → hidden mapping.

### ANSWER: **A.** Hidden units map different input regions onto overlapping hidden representations, so a final linear classifier suffices.

---

# Part B — Match the Following (5 Q)

---

## Q1. Network components

### CONCEPT
- Input layer: raw features.
- Hidden layer: learned representations.
- Output layer: task predictions.
- Activation: introduces nonlinearity.
- Loss: error w.r.t. targets.

### ANSWER
| # | Component | Match |
|---|-----------|-------|
| 1 | Input layer | **B** Receives raw features |
| 2 | Hidden layer | **E** Learns intermediate representations |
| 3 | Output layer | **A** Produces predictions |
| 4 | Activation | **C** Introduces non-linearity |
| 5 | Loss | **D** Quantifies prediction error |

---

## Q2. Fitting regimes

### CONCEPT
- **Underfit** ↔ high train + high val.
- **Good fit** ↔ low train, low val, small gap.
- **Overfit** ↔ very low train, high val, large gap.
- **Double descent** ↔ U-curve then second descent past interpolation threshold.
- **Memorization** ↔ zero train loss by lookup; bad generalization.

### ANSWER
| # | Regime | Match |
|---|--------|-------|
| 1 | Underfitting | **B** |
| 2 | Good fit | **A** |
| 3 | Overfitting | **D** |
| 4 | Double descent | **C** |
| 5 | Memorization | **E** |

---

## Q3. Regularization mechanisms

### ANSWER
| # | Technique | Match |
|---|-----------|-------|
| 1 | L2 weight decay | **C** Adds ‖w‖² penalty |
| 2 | L1 penalty | **A** Drives weights toward 0, sparsity |
| 3 | Dropout | **E** Random masking |
| 4 | Early stopping | **B** Halt before ‖w‖ grows |
| 5 | Data augmentation | **D** Plausible new examples |

---

## Q4. Capacity concepts

### CONCEPT
- **Width** = units per layer.
- **Depth** = number of layers.
- **Linear regions** = pieces of a ReLU net's piecewise-linear function.
- **Effective capacity** = functions the model can plausibly fit given finite data.
- **Inductive bias** = built-in assumptions (CNN ⇒ locality + translation equivariance).

### ANSWER
| # | Concept | Match |
|---|---------|-------|
| 1 | Width | **D** Units per layer |
| 2 | Depth | **A** Number of layers |
| 3 | Linear regions | **B** Pieces of piecewise-linear function |
| 4 | Effective capacity | **E** Plausibly learnable function class |
| 5 | Inductive bias | **C** Built-in architectural assumptions |

---

## Q5. Loss functions

### CONCEPT
- **MSE** ↔ regression with Gaussian noise (MLE).
- **Binary cross-entropy** ↔ 2-class with sigmoid output.
- **Categorical cross-entropy** ↔ K-class with softmax output.
- **Hinge loss** ↔ SVM-style margin classification.
- **KL divergence** ↔ distribution matching (VAE, distillation).

### ANSWER
| # | Loss | Match |
|---|------|-------|
| 1 | MSE | **B** Regression |
| 2 | Binary CE | **D** Two-class sigmoid |
| 3 | Categorical CE | **A** Multi-class softmax |
| 4 | Hinge | **E** SVM-like margin |
| 5 | KL divergence | **C** Distribution matching |

---

# Part C — Short Answer (5 Q)

---

## Q1. Why is non-linearity essential?

### ANSWER
Without a non-linear activation, every layer is a linear map; their composition is **still a single linear map**. The network's expressivity collapses to that of one linear layer regardless of depth — it can only model linearly separable problems. Non-linear activations (ReLU, sigmoid, tanh) introduce **kinks/curves**, giving the model the ability to fit non-linear decision boundaries.

---

## Q2. Two practical advantages of depth over width

### ANSWER
1. **Compositional efficiency**: deep networks compose simple features into complex ones (edges → textures → parts → objects). Many functions need exponentially fewer parameters when expressed deep rather than wide.
2. **Exponentially more linear regions**: with ReLU, depth multiplies region count, allowing fine-grained partitioning of input space with manageable parameter counts.

---

## Q3. Train loss vs validation loss

### ANSWER
- **Training loss** measures fit on data the model has *seen and updated against*.
- **Validation loss** measures fit on held-out data the model has *never updated against*.
We monitor both because train loss tells us whether the model is **learning**, while val loss tells us whether it is **generalizing**. A diverging pair (train ↓, val ↑) is the classic **overfit** signal.

---

## Q4. Bias-variance trade-off and double descent

### CONCEPT
- Classical view: ↑ model complexity → ↓ bias, ↑ variance → val error follows a U-curve.
- **Double descent**: in modern over-parameterized models, past the *interpolation threshold* (where the model perfectly fits the training set), val error often **decreases again** as complexity grows further.

### ANSWER
Classical bias-variance: total error = bias² + variance + noise; increasing capacity reduces bias but raises variance, so val error follows a U-shape. **Double descent** shows that, beyond the interpolation threshold, even more capacity can *re-decrease* val error — overturning the simple U-curve intuition.

---

## Q5. Why data augmentation reduces overfitting

### ANSWER
Augmentation creates **plausible, label-preserving variations** (flips, crops, color jitter, mixup) — effectively enlarging the training set. The model is forced to learn **features invariant to these transformations**, which generalize better. Equivalently, it injects noise that prevents memorization of exact training pixels.

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) XOR and the need for hidden layers

### CONCEPT
XOR is not linearly separable in the original (x₁, x₂) plane:

```
     x₂
   1 │  •(0,1)=1     ○(1,1)=0
     │
   0 │  ○(0,0)=0     •(1,0)=1
     └────────────► x₁
        0        1
```

No straight line separates the two `•` from the two `○`.

### Construction — 2 hidden ReLU units

Let
- h₁ = ReLU(x₁ + x₂ − 0.5)     ← active if either input is 1
- h₂ = ReLU(x₁ + x₂ − 1.5)     ← active only if both inputs are 1
- ŷ = h₁ − 2·h₂

| x₁ | x₂ | x₁+x₂−0.5 | h₁ | x₁+x₂−1.5 | h₂ | ŷ = h₁ − 2h₂ |
|----|----|-----------|----|-----------|----|--------------|
| 0  | 0  | −0.5      | 0  | −1.5      | 0  | 0  |
| 0  | 1  |  0.5      | 0.5| −0.5      | 0  | 0.5 ≈ 1 ✓ |
| 1  | 0  |  0.5      | 0.5| −0.5      | 0  | 0.5 ≈ 1 ✓ |
| 1  | 1  |  1.5      | 1.5|  0.5      | 0.5| 1.5 − 1 = 0.5 |

You can scale weights to get clean 0/1 outputs.

### Geometric interpretation
The hidden layer **transforms** input space so (0,1) and (1,0) get mapped to one region while (0,0) and (1,1) get mapped to another — making a single linear classifier in hidden space sufficient.

---

## Q2. (5 pts) Counting linear regions — depth vs width

### CONCEPT
- Shallow ReLU layer with n units in d-D input ⇒ regions ~ polynomial in n (degree d).
- Deep ReLU net with L layers of n units ⇒ regions grow ~ exponentially in L: `Ω((n/d)^((L−1)d) · n^d)`.

### ANSWER (plain English)
Width adds regions **linearly to polynomial** (n more cuts in input space).
Depth **multiplies** regions: each new layer can fold each existing region into many sub-regions.

**Implication**: For complex piecewise functions, depth is **dramatically more parameter-efficient** than width. A deep model can express functions a shallow model would need exponential width to match.
This explains why modern DL emphasizes depth — but width still matters for representational diversity within each layer.

---

## Q3. (5 pts) Bias-variance decomposition

### CONCEPT
Let y₀ = f(x₀) + ε, E[ε]=0, Var(ε)=σ². D denotes random training set; D̂(x₀) = predictor.

`E_D[(y₀ − D̂(x₀))²] = (E_D[D̂(x₀)] − f(x₀))² + E_D[(D̂(x₀) − E_D[D̂(x₀)])²] + σ²`
            `=         Bias²(D̂(x₀))               +    Variance(D̂(x₀))      +  Noise`

### Derivation sketch
Add and subtract E_D[D̂]:
```
(y₀ − D̂)² = (f(x₀) + ε − D̂)²
          = (f − E_D[D̂] + E_D[D̂] − D̂ + ε)²
Take E_D and expand; cross-terms vanish because:
  E_D[ε(...) ] = 0  (ε independent of D)
  E_D[(E_D[D̂] − D̂)] = 0
Result:
  Bias² = (f − E_D[D̂])²
  Variance = E_D[(D̂ − E_D[D̂])²]
  Noise = σ² (irreducible)
```

### What regularization reduces
Regularization (L2, dropout, early stop) reduces **variance** at the cost of possibly raising **bias**. Noise σ² is irreducible — no model can do anything about it.

---

## Q4. (5 pts) Weight decay = MAP under Gaussian prior

### CONCEPT
- MLE: maximize p(D|w) ⇒ minimize NLL `L(w)`.
- MAP: maximize p(w|D) ∝ p(D|w)·p(w) ⇒ minimize `L(w) − log p(w)`.

### ANSWER
Assume Gaussian prior `w ~ N(0, σ_w² I)`. Then
```
−log p(w) = (1 / (2σ_w²)) ‖w‖² + const.
```
MAP objective:
```
L_MAP(w) = L(w) + λ ‖w‖², where λ = 1 / (2σ_w²)
```
This is **exactly L2 weight decay**.

**Relations**:
- Larger λ ⇔ tighter prior (smaller σ_w²) ⇔ stronger shrinkage.
- If the data noise is σ_data² and you write NLL = (1/(2σ_data²))·(MSE), then the ratio λ_effective = σ_data²/σ_w² captures the trade-off between data fit and prior pull.

---

## Q5. (5 pts) Dropout as an ensemble

### CONCEPT
With N dropoutable units, there are 2^N possible binary masks (each unit on/off). Each forward pass during training samples one mask → trains one thinned subnet (subnets share parameters).

### ANSWER
- Training = stochastic optimization over an exponentially large family of subnets that share weights.
- The full network's prediction at inference = **average over all possible masks**.
- Approximating the ensemble average: at inference, **use all units** (no dropout) and **multiply each unit's weights** (or equivalently the activations during train with "inverted dropout") by `(1 − p)`, the keep-rate. This recovers the **expected output** under the mask distribution to first order.

This is why dropout is described as an *implicit ensemble* of 2^N subnetworks with shared parameters.

---

# Part E — Diagrams (5 Q)

---

## Q1. XOR decision

```
   x₂
  1 ┤  • (0,1)=1        ○ (1,1)=0
    │
    │
  0 ┤  ○ (0,0)=0        • (1,0)=1
    └───────────────────────► x₁
       0                 1

  No single line separates •'s from ○'s.
  A 2-hidden-unit MLP can draw a curve / two half-planes intersected:

   x₂
    │  •          ○
    │   \       /
    │    \     /
    │     \   /
    │      \ /         decision boundary: two lines forming a wedge
    │       X
    │      / \
    │     /   \
    │    /     \
    │  ○         •
```

---

## Q2. Training vs validation curves

```
loss
  │
  │     train
  │ ╲       ╲
  │  ╲       ╲  validation
  │   ╲    ╱
  │    ╲ ╱  ← good fit  (early stop here)
  │     ╳
  │    ╱ ╲      ← overfit: val rises
  │   ╱   ╲___ train keeps falling
  └─────────────────────► epochs

 underfit  good   overfit
  ◄──────► ◄────► ◄──────►
```

---

## Q3. L1 vs L2 unit balls

```
       L1 (diamond)              L2 (circle)
            ◇                       ⬭
        ╱   │   ╲                 ╱ ─ ╲
       •────┼────•               │  ·  │      • = solution touches axis
        ╲   │   ╱                 ╲___╱       (sparse) for L1
            │
   Solution often lands       Solution interior to
   on a corner ⇒ sparse       circle ⇒ dense
```

---

## Q4. Dropout — full and thinned net

```
Full FC network:                  After one dropout mask:
   ●───●───●                          ●   ●───●
   ●╲ /●╲ /●                          ●╲   ╲ /●
   ● ╳ ● ╳ ●           ──►            ●   ●   ●  (zeroed units in gray)
   ●╱ \●╱ \●                          ●     ╲ ●
   ●───●───●                          ●   ●   ●
```

(Gray nodes represent dropped units; arrows in/out are removed for that pass.)

---

## Q5. Classical U-curve vs Double descent

```
val
loss
   │                   ___ classical bias-variance U-curve
   │   __─•─_         /    (peaks at interpolation threshold)
   │  /     \       /
   │_/       \    _/  ←  double descent: 2nd descent past threshold
   │          \__/
   └──────────────────────────► model capacity
                ↑
       Interpolation threshold
       (train loss reaches 0)
```

---

## End of Chapter 2

Exam-ready takeaways:
1. **No activation = no depth benefit.**
2. **Depth > width** for region count, but both matter.
3. Overfit = train↓, val↑. Fix with: more data, augmentation, dropout, L2, early stopping.
4. **L2 ≡ MAP with Gaussian prior**. Easy 5-mark question — memorize.
5. **Double descent** is the modern surprise.
