# Research Plan

## Title (Working)
**"FLowReg: Learned Normalizing Flow Regularization for Stable JEPA World Models"**

---

## One-Line Pitch
Replace LeWM's fixed Gaussian prior (SIGReg) with a learned normalizing flow, fixing its known failure modes while maintaining single-GPU efficiency and 2-loss-term simplicity.

---

## Problem Statement

LeWorldModel (LeWM) introduced SIGReg to prevent representation collapse in JEPA training. SIGReg enforces a fixed isotropic Gaussian on the latent space. But:

1. The Gaussian prior is wrong for most environments
2. The authors report failure on Two-Room due to this rigidity
3. SIGReg provides no provable collapse guarantee at scale
4. A fixed prior cannot adapt to the true latent geometry

**Our solution:** Replace the fixed Gaussian with a learned normalizing flow (FLowReg) that adapts to the data while still providing exact, provable anti-collapse guarantees.

---

## Research Questions

1. Does FLowReg fix LeWM's Two-Room failure?
2. Does FLowReg provide stronger anti-collapse guarantees than SIGReg?
3. Does FLowReg improve performance on environments where the true latent distribution is non-Gaussian?
4. Can we maintain LeWM's single-GPU efficiency with FLowReg?
5. Does FLowReg's adaptive prior improve scaling behavior?

---

## Methodology

### Phase 1: Reproduce LeWM Baseline
Reproduce LeWM's results on:
- Push-T (LeWM's strongest result)
- Two-Room (LeWM's stated failure)
- OGBench-Cube (3D environment)

This validates our codebase and establishes the baseline numbers.

### Phase 2: Implement FLowReg Variants
- **FLowReg-RealNVP:** Affine coupling layers (our primary method)
- **FLowReg-MAF:** Masked Autoregressive Flow (expressive, slower)
- **FLowReg-NSF:** Neural Spline Flow (most expressive)

### Phase 3: Key Experiments

#### Experiment 1: Two-Room Fix
- Environment: Two-Room navigation
- Compare: SIGReg vs FLowReg-RealNVP
- Expected: FLowReg fixes the failure LeWM reports

#### Experiment 2: Anti-Collapse Analysis
- Deliberately stress-test collapse prevention
- Use collapse metrics: dead dimensions, effective rank, cosine similarity
- Compare provable FLowReg guarantee vs empirical SIGReg

#### Experiment 3: Non-Gaussian Latent Environments
- Design environments where optimal latent distribution is clearly multimodal
- SIGReg structurally cannot handle this
- FLowReg should adapt

#### Experiment 4: Compute Overhead
- Measure wall-clock training time: SIGReg vs FLowReg
- Measure GPU memory: SIGReg vs FLowReg
- Target: FLowReg adds < 10% overhead (still "single GPU" story)

#### Experiment 5: Scaling
- Train LeWM at 15M, 50M, 150M parameters
- Does SIGReg remain stable? Does FLowReg remain stable?

### Phase 4: Ablations

| Config | Flow Type | n_flows | Environments |
|---|---|---|---|
| LeWM (baseline) | SIGReg | — | All |
| No regularizer | None | — | All |
| FLowReg-RealNVP-4 | RealNVP | 4 | All |
| **FLowReg-RealNVP-6 (ours)** | **RealNVP** | **6** | **All** |
| FLowReg-RealNVP-12 | RealNVP | 12 | All |
| FLowReg-MAF | MAF | 6 | All |

---

## Theoretical Analysis (Paper Section)

### Proposition 1: FLowReg is Anti-Collapse
**Claim:** Representation collapse is impossible under FLowReg.
**Proof sketch:** If all z_t → z*, then -log p_flow(z_t) → +∞ (a point mass has infinite negative log-likelihood under any continuous distribution). Therefore the loss → +∞, preventing collapse. ∎

### Proposition 2: FLowReg Generalizes SIGReg
**Claim:** SIGReg is a special case of FLowReg where the flow is a fixed identity (no learned parameters).
**Implication:** FLowReg is strictly more expressive.

---

## Expected Contributions

1. **FLowReg:** A learned normalizing flow regularizer that replaces SIGReg in JEPA training
2. **Theoretical guarantee:** Provable anti-collapse under FLowReg (vs empirical SIGReg)
3. **Two-Room fix:** Empirical evidence that adaptive prior resolves LeWM's stated failure
4. **Maintained efficiency:** FLowReg adds minimal compute overhead

---

## Timeline

| Phase | Task | Duration |
|---|---|---|
| 1 | Reproduce LeWM baseline | Week 1-2 |
| 2 | Implement FLowReg variants | Week 3-4 |
| 3 | Core experiments | Week 5-9 |
| 4 | Ablations & scaling | Week 10-12 |
| 5 | Theoretical analysis | Week 11-13 |
| 6 | Paper writing | Week 14-18 |

---

## Target Venues
- **ICLR 2027** — Primary (world models + representation learning)
- **NeurIPS 2026** — If timeline permits
- **ICML 2027** — Backup
