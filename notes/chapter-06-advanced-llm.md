# Chapter 6 — Advanced LLM Topics

> Transfer learning · Scaling laws · ZeRO · Flash Attention · Distillation · LoRA · RLHF

---

## Quick Revision

| Idea | One-line summary |
|------|------------------|
| **Transfer learning** | Pretrain on big corpus → fine-tune (or prompt) for downstream task |
| **Kaplan scaling laws** | Test loss = power-law in N (params), D (data), C (compute) |
| **Chinchilla** | Compute-optimal: D ≈ 20·N (most pre-2022 LLMs were under-trained) |
| **ZeRO-1/2/3** | Shard optimizer states / +grads / +params across workers |
| **Flash Attention** | IO-aware tiling — keeps tiles in SRAM, avoids n² writes to HBM |
| **Distillation** | Student matches teacher's soft outputs (often at high temperature) |
| **LoRA** | Freeze W₀; learn ΔW = BA with rank r ≪ min(d,k) |
| **RLHF pipeline** | SFT → Reward Model → PPO with KL penalty |
| **KL penalty in PPO** | Prevents policy from drifting from SFT model |

### MEMORY TRICK — "PRO" for RLHF
**P**retrain → **R**LHF (SFT → RM → PPO+KL) → **O**ut (aligned model).

### Parallelism cheat sheet
```
Data parallel:    each worker has full model, gradients all-reduced
Tensor parallel:  split a single layer's matmul across devices
Pipeline parallel: split model depth across stages; pass activations
ZeRO-3:           shard params + grads + opt-state across data-parallel workers
Sequence parallel: split long sequences across devices
```

---

# Part A — Multiple Choice (10 Q)

---

## Q1. Transfer learning in LLMs

### CONCEPT
Modern LLMs: pretrain on massive general corpus (next-token prediction) → adapt to downstream via fine-tuning, instruction-tuning, or zero/few-shot prompting. Saves data and compute.

### ANSWER: **B.** Reusing a model pretrained on a large general-purpose corpus and then fine-tuning (or prompting) for a downstream task.

---

## Q2. Kaplan scaling laws

### CONCEPT
Kaplan et al. (2020): with sufficient regularization, **test loss follows a power-law** in:
- Parameters N: `L ∝ N^(-α)`
- Data tokens D: `L ∝ D^(-β)`
- Compute C: `L ∝ C^(-γ)`
This means: doubling resources gives **predictable** loss reduction, not plateau.

### ANSWER: **B.** Follows a power-law in model size, dataset size, and compute.

---

## Q3. Chinchilla compute-optimal ratio

### CONCEPT
Hoffmann et al. (2022, "Training Compute-Optimal Large Language Models"): for a fixed compute budget, **D ≈ 20·N** is optimal (about 20 training tokens per parameter). Pre-Chinchilla LLMs (e.g., GPT-3 had 175B params, only ~300B tokens → ratio ~1.7) were **under-trained** — could have been smaller-but-trained-longer for same loss.

### ANSWER: **C.** ≈ 20:1.

---

## Q4. ZeRO stages

### CONCEPT — Zero Redundancy Optimizer (DeepSpeed)
Default DP has every worker hold a full copy of model, gradients, optimizer state. ZeRO removes redundancy by **sharding** these across workers and gathering only when needed.
- **Stage 1**: shard optimizer states (e.g., Adam's m, v).
- **Stage 2**: shard optimizer + gradients.
- **Stage 3**: shard optimizer + gradients + parameters.

Stage 4 (data batches) is NOT a ZeRO stage.

### ANSWER: **A, B, C** are true. D is false.

---

## Q5. Flash Attention

### CONCEPT
Standard attention stores the full n×n attention matrix in **HBM (slow)**. Flash Attention reorders computation into **tiled blocks** that fit in fast **SRAM**, using a **streaming softmax** (tracks running max + normalizer) to compute O block-by-block. Same math, drastically less memory I/O → wall-clock speedup of 2–4×.

### ANSWER: **B.** Reordering computation into IO-aware tiles that keep partial results in SRAM, avoiding writes of the full n×n attention matrix to HBM.

---

## Q6. Knowledge distillation

### CONCEPT
**Teacher**: large pretrained model. **Student**: smaller model.
Student is trained to match teacher's **soft output distribution** (with elevated softmax temperature T to spread mass over alternatives). The "dark knowledge" in soft probabilities (relative similarities among non-target classes) carries more information than hard labels.

Often combined: `L = α·CE(student, soft_teacher) + (1−α)·CE(student, hard_labels)`.

### ANSWER: **B.** Match teacher's output distribution (soft targets), often at higher temperature, in addition to / instead of hard labels.

---

## Q7. LoRA properties

### CONCEPT — Low-Rank Adaptation (Hu et al., 2021)
Freeze pretrained W₀ ∈ ℝ^(d×k). Add low-rank update:
```
ΔW = B · A, where A ∈ ℝ^(r×k), B ∈ ℝ^(d×r), r ≪ min(d, k)
```
- Only A, B are trained (params: r·(d+k) vs d·k for full).
- W₀ stays frozen.
- Final layer behavior: `h = (W₀ + B·A)·x = W₀·x + B·(A·x)`.
- At inference, you can **merge**: `W_eff = W₀ + B·A`, then use W_eff directly (zero overhead).

### ANSWER: **A, B, C** are true. D is false.

---

## Q8. RLHF standard pipeline

### CONCEPT — InstructGPT pipeline
```
Step 1: SFT — Supervised Fine-Tuning on human demonstrations.
Step 2: Train Reward Model on human preference pairs (y_good, y_bad).
Step 3: PPO with KL penalty to keep policy near the SFT model.
```

### ANSWER: **B.**

---

## Q9. KL penalty in PPO

### CONCEPT
Objective: maximize `E[r(x, y)] − β·KL(π_θ ‖ π_SFT)`.
- **β too small**: policy drifts toward reward-hacking shortcuts; loses general language fluency.
- **β too large**: stays glued to SFT → no improvement.
The KL term **prevents catastrophic forgetting** and reward hacking.

### ANSWER: **A.** Prevents policy from drifting too far from the supervised model and from forgetting general language ability.

---

## Q10. Alignment goals

### CONCEPT — "HHH" framework (Anthropic): Helpful, Harmless, Honest.
- **Helpful**: satisfy user intent.
- **Harmless**: avoid dangerous outputs.
- **Honest**: calibrated, no confabulation.
Maximizing raw NLL is **not** an alignment goal (it's the pretraining objective).

### ANSWER: **A, B, C** are true. D is false.

---

# Part B — Match the Following (5 Q)

---

## Q1. Parallelism strategies

### CONCEPT
- **Data parallel**: each worker has full model; gradients all-reduced.
- **Tensor parallel**: split a single matmul across devices.
- **Pipeline parallel**: split model depth into stages.
- **ZeRO-3**: shard params/grads/opt-state across DP workers.
- **Sequence parallel**: split long sequences across devices.

### ANSWER
| # | Strategy | Match |
|---|----------|-------|
| 1 | Data parallel | **B** Full replicas; all-reduce gradients |
| 2 | Tensor parallel | **C** Split single layer's matmul |
| 3 | Pipeline parallel | **A** Split model along depth |
| 4 | ZeRO-3 | **D** Shard params + grads + opt state |
| 5 | Sequence parallel | **E** Split long sequences |

---

## Q2. Scaling-law concepts

### ANSWER
| # | Concept | Match |
|---|---------|-------|
| 1 | Power-law in N | **B** L ∝ N^(-α) |
| 2 | Power-law in D | **A** L ∝ D^(-β) |
| 3 | Power-law in C | **D** L ∝ C^(-γ) |
| 4 | Compute-optimal frontier | **C** Choose N, D jointly so D≈20N |
| 5 | Chinchilla insight | **E** Pre-2022 LLMs were under-trained |

---

## Q3. ZeRO stages / memory items

### ANSWER
| # | Stage | Match |
|---|-------|-------|
| 1 | Stage 0 | **E** Plain DP; everything replicated |
| 2 | ZeRO-1 | **A** Optimizer state sharded |
| 3 | ZeRO-2 | **B** Optimizer + grads sharded |
| 4 | ZeRO-3 | **C** Opt + grads + params sharded |
| 5 | Activation checkpoint | **D** Recompute activations in backward |

---

## Q4. PEFT methods

### CONCEPT
- **LoRA**: low-rank ΔW = BA.
- **Prefix tuning**: learned K/V prefix added at each transformer block.
- **Prompt tuning**: only embeddings of soft prompts trained.
- **Adapters**: small bottleneck MLPs inserted between transformer layers.
- **(IA)³**: learnable scaling vectors gating key/value/intermediate activations.

### ANSWER
| # | Method | Match |
|---|--------|-------|
| 1 | LoRA | **E** Low-rank product BA |
| 2 | Prefix tuning | **D** Learned K/V prefix per block |
| 3 | Prompt tuning | **B** Learned soft prompts at input only |
| 4 | Adapters | **A** Bottleneck MLP modules between layers |
| 5 | (IA)³ | **C** Learnable rescaling vectors |

---

## Q5. RLHF stages

### ANSWER
| # | Stage | Match |
|---|-------|-------|
| 1 | SFT | **C** Supervised fine-tune on demos |
| 2 | Reward model | **A** Trained on (x, y_good, y_bad) triples |
| 3 | Preference data | **B** Pairs ranked by humans |
| 4 | PPO + KL penalty | **D** Policy gradient with KL to reference |
| 5 | Reward hacking | **E** High reward, low real quality |

---

# Part C — Short Answer (5 Q)

---

## Q1. Why are scaling laws useful?

### ANSWER
Scaling laws let researchers **predict the loss** of a much larger run from small-scale experiments. This guides budget allocation:
- Choose N and D pair (e.g., Chinchilla-optimal).
- Estimate when diminishing returns set in.
- Avoid wasted compute on misallocated training runs.
They are essentially the "engineering blueprints" for frontier-scale training.

---

## Q2. Practical consequence of Chinchilla

### ANSWER
For fixed compute, **smaller-but-longer-trained** models beat **larger-but-under-trained** ones. Models like GPT-3 (175B) had too few training tokens for their size. Chinchilla (70B trained on 1.4T tokens) outperformed it. Practical effect: companies now train moderately sized models on much more data instead of just scaling parameters.

---

## Q3. Flash Attention speedup mechanism

### ANSWER
Flash Attention doesn't change the math — same softmax(QKᵀ/√d_k)V. It changes the **memory access pattern**:
- Standard attention writes the full n×n attention matrix to slow HBM.
- Flash Attention processes tiles of Q,K,V in fast SRAM with a **streaming-softmax algorithm** that tracks running max and denominator, never materializing the full matrix.
- Result: 2–4× wall-clock speedup and major memory savings — same results, faster.

---

## Q4. LoRA parameter savings

### CONCEPT
Original: d × k = d² parameters (if d=k).
LoRA: B (d×r) + A (r×k) = r(d+k) ≈ 2r·d parameters.

Savings ratio = `r(d+k) / (d·k)`. For d=k=4096, r=8 → savings = 8·8192 / 16.7M ≈ **0.4%**.

### ANSWER
For a d×k projection, LoRA needs `r·(d+k)` parameters vs `d·k`. For typical d=k=4096 and r=8, this is ~0.4% of the full matrix — a **250× reduction** in trainable parameters, dramatically lowering memory and storage for fine-tuned adapters.

---

## Q5. Why preference pairs, not absolute scores?

### ANSWER
Humans are **inconsistent at assigning absolute numerical scores** (rater drift, scale calibration issues). But **pairwise comparisons** ("is A better than B?") are reliable and cheap. The reward model is trained as a Bradley-Terry classifier:
```
P(y_good > y_bad | x) = σ(r(x, y_good) − r(x, y_bad))
```
This yields a stable, well-calibrated reward function.

---

# Part D — Long Answer (5 Q)

---

## Q1. (5 pts) Compute-optimal scaling

### CONCEPT
Empirical fit: `L(N, D) ≈ E + A/N^α + B/D^β`. Training compute: `C ≈ 6 · N · D`.

### Argument
Fix compute C → constraint `6ND = C`. Minimize L w.r.t. N (or D) subject to this.

Taking partial derivatives of L w.r.t. N and D:
```
∂L/∂N = −α A / N^(α+1)
∂L/∂D = −β B / D^(β+1)
```
At the optimum (with Lagrangian λ), we need:
```
α A / N^(α+1) / D  =  β B / D^(β+1) / N
⇔  α A · N^(-α) · D^(β) = β B · D^(-β) · N^(α) … etc.
```

When the exponents α, β are similar (Chinchilla measured them both ≈ 0.34), the optimum has **N and D growing at similar rates** with compute. Specifically:
```
N_opt ∝ C^(1/2),    D_opt ∝ C^(1/2)
```

### Chinchilla rule of thumb
**D ≈ 20 · N tokens per parameter** is the compute-optimal split for current-scale models. So if you have C = 6·N·D budget and pick N, set D = 20N (or equivalently N = √(C/120)).

---

## Q2. (5 pts) ZeRO-3 forward and backward walkthrough

### Setup
K data-parallel workers. Each worker stores **1/K of every parameter, gradient, and optimizer state**. Activations are full per-worker (it's data-parallel — each worker processes a different micro-batch).

### Forward pass of one layer's matmul
```
1. Each worker holds 1/K of the layer's parameters W locally.
2. Before compute: ALL-GATHER the parameter shards from all workers
   → every worker temporarily reconstructs the full W in memory.
3. Compute: y = W · x on its local micro-batch.
4. Free reconstructed W (keep only the 1/K shard).
```

### Backward pass
```
1. Need W for backward computation → ALL-GATHER again.
2. Compute local gradients dW on local micro-batch.
3. Reduce-scatter dW: each worker keeps only the 1/K of dW that corresponds
   to its shard of W. The reduction (sum across workers) happens during scatter.
4. Update local W shard using local optimizer state shard.
```

### Why memory drops by ~K
- Parameters: stored 1/K (gathered transiently).
- Gradients: stored 1/K.
- Optimizer states (m, v for Adam — twice the parameters!): stored 1/K.
Communication cost is higher than plain DP (extra gathers), but for memory-bound large-model training, ZeRO-3 is the only way to fit models that wouldn't otherwise.

---

## Q3. (5 pts) Flash Attention conceptual math

### Standard attention
```
S = QKᵀ / √d_k      (n × n)
A = softmax(S)      (n × n)
O = A · V           (n × d_v)
```
Memory: O(n²) for S and A.

### Flash Attention idea
Iterate over **tiles** of Q (size B_r) and K, V (size B_c). Maintain per-row running:
- `m_i`: running max of logits seen so far.
- `ℓ_i`: running normalizer (sum of exp(logits − m)).
- `O_i`: running weighted sum of values.

### Streaming-softmax update for a new tile
For each new K, V tile:
```
S_block = Q_tile · K_tile_ᵀ / √d_k
m_new = max(m_old, rowmax(S_block))
exp_old = exp(m_old − m_new)
exp_new = exp(S_block − m_new)

ℓ_new = ℓ_old · exp_old + rowsum(exp_new)
O_new = ((O_old · ℓ_old · exp_old) + exp_new · V_tile) / ℓ_new
```

### Why correct & faster
- Mathematically identical: max-rescaling guarantees numerically stable exp().
- Never materializes the full n×n S or A matrix in HBM — only tile-sized arrays in SRAM.
- The bandwidth (HBM reads/writes) drops by O(B_c) → 2–4× wall-clock speedup on real GPUs.

---

## Q4. (5 pts) LoRA — training and merged inference

### Training
- Base weights `W₀ ∈ ℝ^(d×k)` are **frozen** (gradient blocked).
- Add learnable low-rank adapters `A ∈ ℝ^(r×k)` and `B ∈ ℝ^(d×r)`.
- Initialize `A ~ Gaussian`, `B = 0` so initial ΔW = 0 (training starts from base).
- Forward: `h = W₀x + B(Ax)` ← matrix-vector product through low-rank path.
- Backward only updates `A, B` (and bias, layernorms, etc., if you choose).

### Merged inference (zero added cost)
After training:
```
W_eff = W₀ + B · A   ← compute once, store as a single matrix
```
At inference, just use `W_eff x` like any normal layer. **No extra matmul, no latency overhead** vs the base model.

### Storage benefit
- Pretrained model + many task-specific LoRA adapters can be stored separately.
- Adapters are tiny (e.g., 1–10 MB) vs the full model (10–100 GB).
- Switch task by swapping adapters and re-merging.

---

## Q5. (5 pts) PPO-RLHF objective

### Objective
```
max_θ  E_{x ~ D, y ~ π_θ(·|x)} [ r(x, y) − β · log( π_θ(y|x) / π_SFT(y|x) ) ]
```
Equivalent re-write:
```
max_θ  E[ r(x, y) ] − β · KL( π_θ(·|x) ‖ π_SFT(·|x) )
```

### Term roles
- **r(x, y)**: scalar reward from reward model (trained on human prefs). Pushes the policy toward outputs humans prefer.
- **KL penalty β · KL(π_θ ‖ π_SFT)**: keeps the new policy close to the supervised fine-tuned base. Acts as a regularizer against:
  - **Reward hacking**: exploiting RM artifacts to get high reward but low real quality.
  - **Catastrophic forgetting**: drifting away from general language fluency.

### Extremes
- **β → 0**: KL constraint vanishes → policy freely maximizes reward → reward hacking + nonsense + style collapse.
- **β → ∞**: KL constraint dominates → policy = π_SFT → no improvement from RLHF.

Typical β is tuned per task; values like 0.01–0.1 are common.

### Why PPO?
PPO (clipped surrogate) is on-policy and stable, with the clip preventing too-large policy updates per step. Combined with the KL penalty, it's the workhorse of modern RLHF.

---

# Part E — Diagrams (5 Q)

---

## Q1. Power-law: log-log L vs N

```
   log L
     │
     │   ●
     │     ●
     │       ●
     │         ●    ← linear on log-log axes
     │           ●      slope = −α (power-law exponent)
     │             ●
     │               ●
     │                 ●
     │                   ●____ irreducible loss floor E
     └─────────────────────────────► log N
```

Power-law: `L(N) = E + A·N^(−α)`. Straight line of slope −α on log-log axes (down to floor E).

---

## Q2. ZeRO partitioning across 4 workers

```
Stage 1 (opt state sharded):
  Worker 1: [P P P P] [G G G G] [O1 .. ..]
  Worker 2: [P P P P] [G G G G] [.. O2 ..]
  Worker 3: [P P P P] [G G G G] [.. .. O3]
  Worker 4: [P P P P] [G G G G] [.. .. .. O4]

Stage 2 (+ grads sharded):
  Worker 1: [P P P P] [G1 .. .. ..] [O1 .. .. ..]
  Worker 2: [P P P P] [.. G2 .. ..] [.. O2 .. ..]
  Worker 3: [P P P P] [.. .. G3 ..] [.. .. O3 ..]
  Worker 4: [P P P P] [.. .. .. G4] [.. .. .. O4]

Stage 3 (+ params sharded):
  Worker 1: [P1 .. .. ..] [G1 .. .. ..] [O1 .. .. ..]
  Worker 2: [.. P2 .. ..] [.. G2 .. ..] [.. O2 .. ..]
  Worker 3: [.. .. P3 ..] [.. .. G3 ..] [.. .. O3 ..]
  Worker 4: [.. .. .. P4] [.. .. .. G4] [.. .. .. O4]

P = full params, G = full grads, O = full opt state
P1..P4 = quarter-shards, etc.
```

---

## Q3. LoRA wiring for one matmul

```
Input x  ──┬──► [ W₀ (d × k) ]  ──┐         (frozen)
            │                       │
            │      ┌─► [ A (r × k) ] ──► [ B (d × r) ] ─┐
            └─────►│                                     │
                                                         ▼
                                                         ⊕  ── output h
                                                         ▲
                                                         │
                                ←──── direction of x · W₀
```

Or compactly:
```
h = W₀ · x  + B · (A · x)
       └───┬───┘       └─trainable: ΔW = BA, rank r────┘
       frozen
```

```mermaid
graph LR
   X[x] --> W0[W₀ frozen] --> Out((⊕))
   X --> A[A trainable] --> B[B trainable] --> Out
   Out --> H[h]
```

---

## Q4. RLHF three-stage pipeline

```
   ┌──────────────────┐
   │ Pretrained LM    │       (next-token prediction on big corpus)
   └────────┬─────────┘
            │ + (instruction, demonstration) pairs
            ▼
   ┌──────────────────┐
   │ SFT (supervised  │       Train via standard CE on demos
   │  fine-tuning)    │
   └────────┬─────────┘
            │
            ├─────────────────────────────────────┐
            │                                      │ samples
            ▼                                      ▼
   ┌──────────────────┐                  ┌──────────────────┐
   │ Reward Model     │ ◄────────────────│ Human preference │
   │ (Bradley-Terry)  │ trained on       │ pairs (y_good vs │
   │                  │ pref pairs       │      y_bad)      │
   └────────┬─────────┘                  └──────────────────┘
            │
            │ scalar reward r(x, y)
            ▼
   ┌──────────────────┐
   │ PPO + KL penalty │       max  E[r(x,y)] − β · KL(π_θ ‖ π_SFT)
   │ (policy = π_θ)   │
   └────────┬─────────┘
            │
            ▼
   ┌──────────────────┐
   │ Aligned LM       │       (helpful, harmless, honest)
   └──────────────────┘
```

---

## Q5. Knowledge distillation setup

```
                          input  x
                       ┌─────┴─────┐
                       │           │
                       ▼           ▼
              ┌───────────┐  ┌───────────┐
              │  Teacher  │  │  Student  │
              │ (frozen)  │  │ (training)│
              └─────┬─────┘  └─────┬─────┘
                    │ soft         │ soft
                    │ logits       │ logits
                    ▼              ▼
                 softmax(T)     softmax(T)
                    │              │
                    └─►  KL(p_T ‖ p_S)  ◄─┐
                                          │
                                          │
                                  α · L_distill
                                          +
                                  (1 − α) · CE(student, hard_y)
                                          │
                                          ▼
                                  Total loss → train student
```

Temperature T > 1 spreads teacher's probability mass over alternatives, exposing **dark knowledge**.

---

## End of Chapter 6

Exam-ready takeaways:
1. **Scaling laws are power laws**; Chinchilla says **D ≈ 20N**.
2. **ZeRO-1/2/3** = shard opt-state / +grads / +params.
3. **Flash Attention** = same math, IO-aware tiles in SRAM.
4. **LoRA** = freeze W₀; learn ΔW = BA at low rank; merge for free at inference.
5. **RLHF** = SFT → RM → PPO + KL. KL anchors policy to SFT.
