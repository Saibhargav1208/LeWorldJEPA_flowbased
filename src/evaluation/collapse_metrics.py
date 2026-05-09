"""
collapse_metrics.py

Metrics to detect and quantify representation collapse in JEPA latent spaces.

Representation collapse = all z vectors converge to the same point.
This is what SIGReg and FLowReg are designed to prevent.

We measure collapse via:
1. Dead dimensions: fraction of latent dims with near-zero variance
2. Effective rank: how many dimensions are actually being used
3. Cosine similarity: if all z are similar, collapse is occurring
4. FLowReg log-likelihood: collapsed z → -∞ log p_flow(z)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict


@torch.no_grad()
def compute_collapse_metrics(
    z: torch.Tensor,
    threshold: float = 0.01,
) -> Dict[str, float]:
    """
    Compute collapse metrics for a batch of latent vectors.

    Args:
        z: (B, D) batch of latent embeddings
        threshold: variance threshold for "dead" dimension detection

    Returns:
        dict of collapse metrics
    """
    B, D = z.shape

    # 1. Per-dimension variance
    var = z.var(dim=0)  # (D,)
    dead_dims = (var < threshold).float().mean().item()
    mean_var = var.mean().item()

    # 2. Effective rank (via singular values)
    _, s, _ = torch.linalg.svd(z - z.mean(dim=0), full_matrices=False)
    s = s / s.sum()  # normalize
    effective_rank = torch.exp(-(s * torch.log(s + 1e-8)).sum()).item()

    # 3. Average pairwise cosine similarity (high → collapse)
    z_norm = nn.functional.normalize(z, dim=-1)
    # Sample subset for efficiency
    idx = torch.randperm(B)[:min(B, 512)]
    z_sub = z_norm[idx]
    sim_matrix = z_sub @ z_sub.T
    # Exclude diagonal
    mask = ~torch.eye(len(z_sub), dtype=torch.bool, device=z.device)
    mean_cosine_sim = sim_matrix[mask].mean().item()

    return {
        "dead_dimensions_fraction": dead_dims,        # 0 = healthy, 1 = full collapse
        "mean_dimension_variance": mean_var,           # higher = more diverse
        "effective_rank": effective_rank,              # higher = more dimensions used
        "mean_pairwise_cosine_sim": mean_cosine_sim,  # lower = more diverse (0 = ideal)
    }


@torch.no_grad()
def flowreg_collapse_score(
    flow_reg,
    z: torch.Tensor,
) -> float:
    """
    Use FLowReg's log-likelihood as a collapse score.

    Collapsed representations → very low log-likelihood (near -∞)
    Healthy representations → higher log-likelihood

    Only applicable when using FLowReg (not SIGReg).
    """
    log_prob = flow_reg.log_prob(z)
    return log_prob.mean().item()
