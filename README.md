# LeWorldJEPA — Flow-Based Regularizer for Stable JEPA World Models

> **Research Project:** Replacing LeWorldModel's fixed Gaussian regularizer (SIGReg) with a learned, task-adaptive normalizing flow regularizer — fixing LeWM's core failure modes while preserving its single-GPU efficiency.

---

## 🔥 Motivation

LeWorldModel (LeWM, LeCun et al. 2026) proved that JEPA world models can train stably end-to-end from raw pixels using just two loss terms. The key ingredient is **SIGReg** — a regularizer that enforces a fixed isotropic Gaussian distribution on the latent space to prevent representation collapse.

**But SIGReg has a critical flaw:**

> The fixed Gaussian prior is too rigid. It assumes every environment's latent geometry should look the same — isotropic, zero-mean, unit-variance. The authors themselves report that LeWM **underperforms on Two-Room** because *"SIGReg's Gaussian prior may be too strong for low-dimensional simple environments."*

This is not just a Two-Room problem. It's a fundamental limitation:
- Complex environments (autonomous driving, real robotics) have **highly non-Gaussian latent structures**
- The Gaussian constraint forces the model to spend capacity satisfying an artificial prior rather than learning the true data geometry
- It will likely **break at scale** when latent spaces need to encode richer, multimodal distributions

**Our fix:** Replace SIGReg's fixed Gaussian with a **learned normalizing flow** that adapts to the true latent distribution — task by task, environment by environment.

---

## 💡 Core Idea: Flow-Based Regularizer (FLowReg)

### SIGReg (LeWM original)
```
Regularization loss = distance(empirical latent distribution, fixed Gaussian)
```
- Fixed target: isotropic Gaussian N(0, I)
- Measured via: random projections + Epps-Pulley normality test
- Problem: One-size-fits-all prior

### FLowReg (Ours)
```
Regularization loss = -E[log p_flow(z)]
```
- **Learned target:** Normalizing flow p_flow(z) that adapts to the data
- **Same 2-loss-term simplicity** as LeWM
- **Provable anti-collapse:** Exact log-likelihood under flow → collapse = -∞ log-likelihood
- **Task-adaptive:** The flow learns the geometry that best suits each environment

---

## 🏗️ Architecture

```
Observation o_t  ──────────────────────────────────
                                                   │
                                              ┌────▼────┐
                                              │ Encoder │  (shared, trainable)
                                              └────┬────┘
                                                   │
                                              z_t (latent)
                                                   │
                              ┌────────────────────┼─────────────────────┐
                              │                    │                     │
                         ┌────▼────┐         ┌────▼─────┐         ┌────▼────┐
                         │Predictor│         │  FLowReg  │         │(future) │
                         │  f_θ    │         │ -log p(z) │         │         │
                         └────┬────┘         └──────────┘         └─────────┘
                              │
                         ẑ_{t+1}  (predicted next embedding)
                              │
                    ┌─────────▼──────────┐
                    │  Prediction Loss   │
                    │  ||ẑ_{t+1} - z_{t+1}||²  │
                    └────────────────────┘

Total Loss = L_pred + λ * L_flow
```

---

## 🆚 Comparison with LeWM

| Property | SIGReg (LeWM) | FLowReg (Ours) |
|---|---|---|
| Target distribution | Fixed Gaussian N(0,I) | Learned via normalizing flow |
| Anti-collapse guarantee | ✅ Empirical | ✅ Provable (exact log-likelihood) |
| Task-adaptive | ❌ No | ✅ Yes |
| Number of loss terms | 2 | 2 |
| Hyperparameters | 1 (λ) | 1 (λ) — same! |
| Fails on simple envs | ✅ Yes (Two-Room) | ❌ No (adaptive prior) |
| Scales to complex envs | ❓ Unknown | ✅ By design |
| Single GPU trainable | ✅ Yes | ✅ Yes |

---

## 📂 Repository Structure

```
LeWorldJEPA_flowbased/
│
├── README.md
├── requirements.txt
│
├── docs/
│   ├── literature_review.md        # JEPA, world models, normalizing flows
│   └── research_plan.md            # Methodology, experiments, timeline
│
├── src/
│   ├── models/
│   │   ├── encoder.py              # Shared CNN/ViT encoder
│   │   ├── predictor.py            # Latent dynamics predictor
│   │   ├── sigr eg.py              # SIGReg (baseline, from LeWM)
│   │   ├── flow_regularizer.py     # FLowReg — our core contribution
│   │   └── lewm_flow.py            # Full model: encoder + predictor + FLowReg
│   │
│   ├── training/
│   │   ├── trainer.py              # Training loop
│   │   └── losses.py               # Prediction loss + FLowReg loss
│   │
│   └── evaluation/
│       ├── collapse_metrics.py     # Representation collapse detection
│       ├── probing.py              # Physical quantity probing
│       └── planning.py             # MPC planning evaluation
│
└── experiments/
    ├── configs/
    │   ├── pusht_sigr eg.yaml      # LeWM baseline config
    │   ├── pusht_flowreg.yaml      # Our method config
    │   └── tworoom_flowreg.yaml    # Key experiment (LeWM fails here)
    └── scripts/
        ├── train.py
        └── evaluate.py
```

---

## 📐 Key Experiments

### Experiment 1: Fix the Two-Room Failure
LeWM underperforms on Two-Room (its stated limitation). FLowReg should fix this.

### Experiment 2: Anti-Collapse Guarantees
Show that FLowReg prevents collapse provably (via log-likelihood lower bound) vs SIGReg's empirical approach.

### Experiment 3: Complex Environments
Test on environments where the true latent distribution is multimodal or non-Gaussian — where SIGReg structurally cannot work.

### Experiment 4: Scaling Study
Does FLowReg remain stable as model size increases? SIGReg's behavior at scale is unknown.

### Ablations
| Config | Regularizer | Environments |
|---|---|---|
| LeWM baseline | SIGReg (fixed Gaussian) | All |
| No regularizer | None | All |
| **Ours** | **FLowReg (learned flow)** | **All** |
| Flow variant: RealNVP | RealNVP flow | All |
| Flow variant: MAF | Masked Autoregressive Flow | All |

---

## 📚 Key References

- **LeWM** — Maes, Le Lidec, LeCun et al. 2026. *LeWorldModel: Stable End-to-End JEPA from Pixels.* [arXiv:2603.19312](https://arxiv.org/abs/2603.19312)
- **JEPA** — LeCun, 2022. *A Path Towards Autonomous Machine Intelligence.* [Paper](https://openreview.net/pdf?id=BZ5a1r-kVsf)
- **RealNVP** — Dinh et al., 2017. *Density estimation using Real-valued Non-Volume Preserving transformations.* [arXiv:1605.08803](https://arxiv.org/abs/1605.08803)
- **MAF** — Papamakarios et al., 2017. *Masked Autoregressive Flow.* [arXiv:1705.07057](https://arxiv.org/abs/1705.07057)
- **DINO-WM** — 2024. JEPA with pretrained DINOv2 encoder. (Our key baseline)
- **PLDM** — 2024. Only other end-to-end JEPA alternative to LeWM.

---

## 🗺️ Roadmap

- [ ] Reproduce LeWM baseline (SIGReg) on Push-T and Two-Room
- [ ] Implement FLowReg (RealNVP-based)
- [ ] Train and compare on LeWM benchmark environments
- [ ] Verify Two-Room failure is fixed
- [ ] Ablation: flow architecture choices
- [ ] Scaling experiments
- [ ] Paper writing

---

## 👤 Author

**Saibhargav** | World Models & Foundation Models Research
