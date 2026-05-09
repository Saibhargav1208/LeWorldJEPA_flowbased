"""
trainer.py

Training loop for LeWM + FLowReg.
Tracks prediction loss and regularization loss separately for analysis.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional
import wandb

from src.models.lewm_flow import LeWMFlow


class Trainer:
    """
    Trainer for LeWMFlow (or SIGReg baseline).

    Designed to match LeWM's original training setup for fair comparison.
    """

    def __init__(
        self,
        model: LeWMFlow,
        lr: float = 3e-4,
        device: str = "cuda",
        use_wandb: bool = False,
        project_name: str = "LeWorldJEPA_flowbased",
    ):
        self.model = model.to(device)
        self.device = device
        self.use_wandb = use_wandb

        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000
        )

        if use_wandb:
            wandb.init(
                project=project_name,
                config={
                    "reg_type": model.reg_type,
                    "latent_dim": model.latent_dim,
                    "lambda_reg": model.lambda_reg,
                    "lr": lr,
                }
            )

    def train_epoch(self, dataloader: DataLoader) -> dict:
        """Run one training epoch. Returns loss dict."""
        self.model.train()

        total_loss = 0.0
        total_pred = 0.0
        total_reg = 0.0

        for batch in dataloader:
            obs_t   = batch["obs"].to(self.device)
            action  = batch["action"].to(self.device)
            obs_t1  = batch["next_obs"].to(self.device)

            self.optimizer.zero_grad()
            loss, loss_pred, loss_reg = self.model(obs_t, action, obs_t1)
            loss.backward()

            # Gradient clipping (same as LeWM)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            total_pred += loss_pred.item()
            total_reg  += loss_reg.item()

        n = len(dataloader)
        metrics = {
            "loss/total": total_loss / n,
            "loss/prediction": total_pred / n,
            "loss/regularization": total_reg / n,
        }

        if self.use_wandb:
            wandb.log(metrics)

        return metrics

    def train(
        self,
        dataloader: DataLoader,
        n_epochs: int,
        eval_every: int = 10,
        eval_fn: Optional[callable] = None,
    ):
        """Full training loop."""
        for epoch in range(n_epochs):
            metrics = self.train_epoch(dataloader)
            self.scheduler.step()

            print(
                f"Epoch {epoch+1}/{n_epochs} | "
                f"Loss: {metrics['loss/total']:.4f} | "
                f"Pred: {metrics['loss/prediction']:.4f} | "
                f"Reg [{self.model.reg_type}]: {metrics['loss/regularization']:.4f}"
            )

            if eval_fn and (epoch + 1) % eval_every == 0:
                eval_metrics = eval_fn(self.model)
                print(f"  Eval: {eval_metrics}")
                if self.use_wandb:
                    wandb.log({f"eval/{k}": v for k, v in eval_metrics.items()})
