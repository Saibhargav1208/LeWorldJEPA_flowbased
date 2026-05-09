# Literature Review

## 1. The Paper We're Extending — LeWorldModel

**Paper:** LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels
**Authors:** Maes, Le Lidec, Scieur, LeCun, Balestriero — Mila, NYU, AMI Labs, Brown
**Link:** https://arxiv.org/abs/2603.19312

### Core Contribution
- First JEPA that trains stably end-to-end from raw pixels
- Two loss terms: prediction loss + SIGReg (Gaussian regularizer)
- Reduces hyperparameters from 6 (PLDM) to 1 (λ)
- 15M params, single GPU, 48× faster planning than foundation-model alternatives

### SIGReg: How It Works
- Takes random projections of latent embeddings
- Applies Epps-Pulley normality test to each projection
- Loss penalizes deviation from Gaussian in each projected direction
- Anti-collapse: Gaussian distribution can't be a delta function (point mass)

### SIGReg: Known Limitations (Our Opportunity)
- **Two-Room failure:** Authors explicitly state "SIGReg's Gaussian prior may be too strong for low-dimensional simple environments"
- **Fixed prior:** Cannot adapt to non-Gaussian latent geometries
- **No theoretical guarantee at scale:** Empirical anti-collapse, not provable
- **Global constraint:** Same Gaussian forced on all parts of state space

---

## 2. JEPA Background

**Paper:** A Path Towards Autonomous Machine Intelligence
**Author:** LeCun, 2022
**Link:** https://openreview.net/pdf?id=BZ5a1r-kVsf

### Core Idea
Instead of predicting raw pixels (expensive, noisy), predict **abstract representations** of future states:
```
Encoder: o_t → z_t
Predictor: (z_t, a_t) → ẑ_{t+1}
Loss: ||ẑ_{t+1} - z_{t+1}||²
```

### The Collapse Problem
Without regularization, the encoder learns to map everything to the same constant → prediction loss = 0 with no learning. All JEPA papers wrestle with this.

### I-JEPA, V-JEPA
- I-JEPA: Image JEPA with masking strategy to prevent collapse
- V-JEPA: Video JEPA, uses masked prediction in latent space
- Both require pretrained encoders or complex masking — LeWM eliminates these

---

## 3. Normalizing Flows — Our Tool

### RealNVP (Dinh et al., 2017)
**Link:** https://arxiv.org/abs/1605.08803
- Affine coupling layers: split z → transform half conditioned on other half
- Exact, tractable log-likelihood: log p(z) = log p_base(f(z)) + log|det J_f(z)|
- Log-det Jacobian computed cheaply via coupling structure
- **This is our base flow architecture**

### MAF — Masked Autoregressive Flow (Papamakarios et al., 2017)
**Link:** https://arxiv.org/abs/1705.07057
- More expressive than RealNVP
- Slower sampling (autoregressive) but faster density estimation
- Worth testing as an ablation

### Why Flows for Anti-Collapse?
- Collapse (all z → same point) → log p_flow(z) → -∞
- This is a **provable** guarantee: a flow cannot assign high probability to a degenerate distribution
- Unlike SIGReg which empirically discourages collapse

---

## 4. Key Baselines

### PLDM (Prior Latent Dynamics Model)
- Only other end-to-end JEPA world model before LeWM
- Uses 7 loss terms (vs LeWM's 2, vs our 2)
- LeWM outperforms PLDM on Push-T by 18%

### DINO-WM
- Uses frozen DINOv2 encoder (pretrained on 124M images)
- Avoids collapse by using pretrained features — not end-to-end
- LeWM matches DINO-WM without any pretraining
- **Our method should also match or exceed DINO-WM**

---

## 5. Related Work on Learned Priors in World Models

### World Models (Ha & Schmidhuber, 2018)
- VAE encoder + MDN-RNN dynamics model
- VAE uses KL divergence to fixed Gaussian — same limitation as SIGReg
- **Our flow prior is the generalization of VAE's fixed Gaussian**

### RSSM (Hafner et al., 2019 — Dreamer)
- Recurrent State Space Model with learned Gaussian prior
- Uses KL(posterior || prior) — prior is learned but constrained to Gaussian family
- **Our flow prior is more expressive — not restricted to Gaussian family**

### TDMPC2 (Hansen et al., 2023)
- Latent world model for continuous control
- No explicit anti-collapse regularization — relies on reconstruction
- Relevant as a control baseline

---

## 6. Research Gap Summary

| Problem | LeWM Solution | Our Improvement |
|---|---|---|
| Representation collapse | SIGReg (fixed Gaussian) | FLowReg (learned flow) |
| Task-adaptive prior | ❌ Not supported | ✅ Flow adapts per task |
| Two-Room failure | ❌ Known failure | ✅ Adaptive prior fixes this |
| Provable anti-collapse | ❌ Empirical only | ✅ Exact log-likelihood bound |
| Hyperparameters | 1 (λ) | 1 (λ) — same! |
