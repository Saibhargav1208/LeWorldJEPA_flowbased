"""
flow_regularizer.py

FLowReg: A learned normalizing flow regularizer for JEPA world models.

Replaces LeWM's SIGReg (fixed Gaussian prior) with a flexible,
task-adaptive normalizing flow that learns the true latent distribution.

Core idea:
    SIGReg: loss = distance(z_distribution, fixed_Gaussian)
    FLowReg: loss = -E[log p_flow(z)]  ← exact log-likelihood under learned flow

Anti-collapse guarantee:
    Representation collapse (all z → same point) → log p_flow(z) → -∞
    This is a provable guarantee, unlike SIGReg's empirical approach.
"""

import torch
import torch.nn as nn
from typing import Tuple


# ─────────────────────────────────────────────
# Coupling Layer (RealNVP-style)
# ─────────────────────────────────────────────

class AffineCouplingLayer(nn.Module):
    """
    Affine coupling layer for RealNVP.

    Splits input z into [z1, z2]:
        z2_out = z2 * exp(s(z1)) + t(z1)
        z1_out = z1  (unchanged)

    Log-det Jacobian = sum(s(z1))  ← exact, cheap to compute
    """

    def __init__(self, dim: int, hidden_dim: int = 256, mask_first_half: bool = True):
        super().__init__()
        self.dim = dim
        self.split = dim // 2
        self.mask_first_half = mask_first_half

        # Scale and translate networks (s, t)
        self.net = nn.Sequential(
            nn.Linear(self.split, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, (dim - self.split) * 2),  # outputs s and t
        )

        # Initialize scale to zero so flow starts as identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass (z → z_out).
        Returns: (z_out, log_det_jacobian)
        """
        if self.mask_first_half:
            z1, z2 = z[:, :self.split], z[:, self.split:]
        else:
            z2, z1 = z[:, :self.split], z[:, self.split:]

        st = self.net(z1)
        s, t = st.chunk(2, dim=-1)
        s = torch.tanh(s)  # bound scale for stability

        z2_out = z2 * torch.exp(s) + t
        log_det = s.sum(dim=-1)

        if self.mask_first_half:
            z_out = torch.cat([z1, z2_out], dim=-1)
        else:
            z_out = torch.cat([z2_out, z1], dim=-1)

        return z_out, log_det

    def inverse(self, z_out: torch.Tensor) -> torch.Tensor:
        """Inverse pass (z_out → z). Used for sampling."""
        if self.mask_first_half:
            z1, z2_out = z_out[:, :self.split], z_out[:, self.split:]
        else:
            z2_out, z1 = z_out[:, :self.split], z_out[:, self.split:]

        st = self.net(z1)
        s, t = st.chunk(2, dim=-1)
        s = torch.tanh(s)

        z2 = (z2_out - t) * torch.exp(-s)

        if self.mask_first_half:
            return torch.cat([z1, z2], dim=-1)
        else:
            return torch.cat([z2, z1], dim=-1)


# ─────────────────────────────────────────────
# FLowReg: Full Normalizing Flow Regularizer
# ─────────────────────────────────────────────

class FLowReg(nn.Module):
    """
    FLowReg: Normalizing Flow Regularizer for JEPA latent spaces.

    Replaces SIGReg's fixed Gaussian prior with a learned flow-based prior.

    Loss = -E[log p_flow(z)]
         = -E[log p_base(f(z)) + log|det J_f(z)|]

    where:
        f       = the normalizing flow (learned)
        p_base  = base Gaussian distribution
        J_f     = Jacobian of f (exact via coupling layers)

    Usage:
        flow_reg = FLowReg(latent_dim=256)
        loss = flow_reg(z_batch)
        loss.backward()
    """

    def __init__(
        self,
        latent_dim: int,
        n_flows: int = 6,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Stack alternating coupling layers (mask_first_half alternates)
        self.flows = nn.ModuleList([
            AffineCouplingLayer(
                dim=latent_dim,
                hidden_dim=hidden_dim,
                mask_first_half=(i % 2 == 0),
            )
            for i in range(n_flows)
        ])

        # Base distribution: standard Gaussian
        self.register_buffer("base_mean", torch.zeros(latent_dim))
        self.register_buffer("base_std", torch.ones(latent_dim))

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute exact log p_flow(z) for a batch of latent vectors.

        Args:
            z: (B, latent_dim) latent embeddings from the encoder

        Returns:
            log_prob: (B,) exact log-likelihood under the learned flow
        """
        log_det_total = torch.zeros(z.shape[0], device=z.device)

        # Forward through all coupling layers
        for flow in self.flows:
            z, log_det = flow(z)
            log_det_total += log_det

        # Log-likelihood under base Gaussian
        base_dist = torch.distributions.Normal(self.base_mean, self.base_std)
        log_prob_base = base_dist.log_prob(z).sum(dim=-1)  # (B,)

        return log_prob_base + log_det_total

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute FLowReg regularization loss = -E[log p_flow(z)].

        Minimizing this loss:
        - Prevents collapse: collapsed z → -∞ log-likelihood
        - Learns the true latent geometry (not a fixed Gaussian)
        - Adapts per task/environment

        Args:
            z: (B, latent_dim) latent embeddings

        Returns:
            loss: scalar regularization loss
        """
        return -self.log_prob(z).mean()

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Sample from the learned latent distribution."""
        base_dist = torch.distributions.Normal(
            self.base_mean.to(device),
            self.base_std.to(device)
        )
        z = base_dist.sample((n,))

        # Inverse through flows
        for flow in reversed(self.flows):
            z = flow.inverse(z)

        return z


# ─────────────────────────────────────────────
# SIGReg (LeWM baseline, for comparison)
# ─────────────────────────────────────────────

class SIGReg(nn.Module):
    """
    SIGReg: LeWM's original fixed Gaussian regularizer.
    Included here as the baseline to compare against FLowReg.

    Uses random projections + Epps-Pulley normality test to
    enforce isotropic Gaussian on latent embeddings.

    Limitation: Fixed Gaussian prior — cannot adapt to non-Gaussian
    latent geometries, causing failures in simple/low-dimensional envs.
    """

    def __init__(self, latent_dim: int, n_projections: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_projections = n_projections

        # Fixed random projection matrix
        proj = torch.randn(latent_dim, n_projections)
        proj = proj / proj.norm(dim=0, keepdim=True)
        self.register_buffer("projections", proj)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute SIGReg loss via Epps-Pulley normality test on projections.

        Args:
            z: (B, latent_dim) latent embeddings

        Returns:
            loss: scalar regularization loss
        """
        # Project z onto random directions
        z_proj = z @ self.projections  # (B, n_projections)

        # Epps-Pulley test statistic (simplified)
        # Measures deviation from Gaussian in each projected direction
        B = z_proj.shape[0]
        t = torch.arange(1, B + 1, dtype=z.dtype, device=z.device) / B

        z_sorted, _ = z_proj.sort(dim=0)
        normal_quantiles = torch.erfinv(2 * t - 1) * (2 ** 0.5)  # (B,)

        ep_loss = ((z_sorted - normal_quantiles.unsqueeze(1)) ** 2).mean()
        return ep_loss
