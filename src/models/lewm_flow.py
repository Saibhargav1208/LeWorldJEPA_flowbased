"""
lewm_flow.py

Full LeWorldModel with FLowReg — the complete model architecture.

Architecture:
    Encoder f_enc: o_t → z_t
    Predictor f_pred: (z_t, a_t) → ẑ_{t+1}
    FLowReg: z_t → -log p_flow(z_t)

Total Loss:
    L = L_pred + λ * L_flow
      = ||ẑ_{t+1} - sg(z_{t+1})||² + λ * (-E[log p_flow(z_t)])

where sg() = stop-gradient (same as LeWM).
"""

import torch
import torch.nn as nn
from .flow_regularizer import FLowReg, SIGReg


# ─────────────────────────────────────────────
# Encoder
# ─────────────────────────────────────────────

class CNNEncoder(nn.Module):
    """
    Simple CNN encoder: pixels → latent vector z.
    Can be swapped for ViT for higher-resolution inputs.
    """

    def __init__(self, obs_channels: int = 3, latent_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(obs_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (B, C, H, W) pixel observations
        Returns:
            z: (B, latent_dim) latent embeddings
        """
        return self.net(obs)


# ─────────────────────────────────────────────
# Predictor
# ─────────────────────────────────────────────

class LatentPredictor(nn.Module):
    """
    Predicts next latent state given current latent + action.
    f_pred: (z_t, a_t) → ẑ_{t+1}
    """

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, latent_dim) current latent
            a: (B, action_dim) action taken
        Returns:
            z_next_pred: (B, latent_dim) predicted next latent
        """
        return self.net(torch.cat([z, a], dim=-1))


# ─────────────────────────────────────────────
# Full Model: LeWM + FLowReg
# ─────────────────────────────────────────────

class LeWMFlow(nn.Module):
    """
    LeWorldModel with FLowReg regularizer.

    Drop-in replacement for LeWM — same interface, same 2-loss-term
    simplicity, but with a learned flow prior instead of fixed Gaussian.

    Args:
        obs_channels:   Image channels (3 for RGB)
        latent_dim:     Latent space dimensionality
        action_dim:     Action space dimensionality
        n_flows:        Number of coupling layers in FLowReg
        flow_hidden:    Hidden dim inside flow coupling layers
        lambda_reg:     Weight of regularization loss (λ)
        use_sigr eg:    If True, use original SIGReg (for ablations/baselines)
    """

    def __init__(
        self,
        obs_channels: int = 3,
        latent_dim: int = 256,
        action_dim: int = 2,
        n_flows: int = 6,
        flow_hidden: int = 256,
        lambda_reg: float = 1.0,
        use_sigreg: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.lambda_reg = lambda_reg

        # Core components
        self.encoder = CNNEncoder(obs_channels, latent_dim)
        self.predictor = LatentPredictor(latent_dim, action_dim)

        # Regularizer: FLowReg (ours) or SIGReg (baseline)
        if use_sigreg:
            self.regularizer = SIGReg(latent_dim)
            self.reg_type = "sigreg"
        else:
            self.regularizer = FLowReg(latent_dim, n_flows, flow_hidden)
            self.reg_type = "flowreg"

    def forward(
        self,
        obs_t: torch.Tensor,
        action_t: torch.Tensor,
        obs_t1: torch.Tensor,
    ):
        """
        Full forward pass + loss computation.

        Args:
            obs_t:    (B, C, H, W) current observation
            action_t: (B, action_dim) action taken
            obs_t1:   (B, C, H, W) next observation

        Returns:
            loss:       Total loss (L_pred + λ * L_reg)
            loss_pred:  Prediction loss only
            loss_reg:   Regularization loss only
        """
        # Encode current and next observations
        z_t = self.encoder(obs_t)
        with torch.no_grad():
            z_t1 = self.encoder(obs_t1)  # stop-gradient on target (like LeWM)

        # Predict next latent
        z_t1_pred = self.predictor(z_t, action_t)

        # Prediction loss: MSE between predicted and actual next latent
        loss_pred = ((z_t1_pred - z_t1) ** 2).mean()

        # Regularization loss: prevent collapse
        loss_reg = self.regularizer(z_t)

        # Total loss
        loss = loss_pred + self.lambda_reg * loss_reg

        return loss, loss_pred, loss_reg

    @torch.no_grad()
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent (inference only)."""
        return self.encoder(obs)

    @torch.no_grad()
    def predict(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next latent given current latent + action (for MPC planning)."""
        return self.predictor(z, action)
