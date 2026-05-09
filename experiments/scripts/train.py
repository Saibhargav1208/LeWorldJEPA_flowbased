"""
train.py

Entry point for training LeWMFlow.

Usage:
    # Train with FLowReg (ours)
    python experiments/scripts/train.py --env pusht --reg flowreg

    # Train with SIGReg (LeWM baseline)
    python experiments/scripts/train.py --env pusht --reg sigreg

    # Train with no regularizer (collapse sanity check)
    python experiments/scripts/train.py --env pusht --reg none
"""

import argparse
import torch
from src.models.lewm_flow import LeWMFlow
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="pusht",
                        choices=["pusht", "tworoom", "ogbench_cube"],
                        help="Environment to train on")
    parser.add_argument("--reg", type=str, default="flowreg",
                        choices=["flowreg", "sigreg", "none"],
                        help="Regularizer to use")
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--n_flows", type=int, default=6,
                        help="Number of coupling layers in FLowReg")
    parser.add_argument("--lambda_reg", type=float, default=1.0,
                        help="Regularization weight λ")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"\n{'='*50}")
    print(f"  LeWorldJEPA + FLowReg")
    print(f"  Env: {args.env} | Reg: {args.reg} | λ={args.lambda_reg}")
    print(f"{'='*50}\n")

    # Build model
    model = LeWMFlow(
        obs_channels=3,
        latent_dim=args.latent_dim,
        action_dim=2,           # Push-T: 2D action space
        n_flows=args.n_flows,
        lambda_reg=args.lambda_reg,
        use_sigreg=(args.reg == "sigreg"),
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params/1e6:.1f}M")
    print(f"Regularizer: {model.reg_type}\n")

    # TODO: Replace with actual dataset loading (LeWM uses HDF5 from HuggingFace)
    # dataloader = build_dataloader(args.env, args.batch_size)

    trainer = Trainer(
        model=model,
        lr=args.lr,
        device=args.device,
        use_wandb=args.wandb,
    )

    print("Ready to train. Load dataset and call trainer.train(dataloader, n_epochs=args.epochs)")
    print("\nDatasets available at: https://huggingface.co/collections/le-wm")
    print("Download and place .h5 files under $STABLEWM_HOME (~/.stable-wm/)")


if __name__ == "__main__":
    main()
