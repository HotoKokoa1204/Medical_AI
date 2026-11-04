"""Module: train_vae
Stage: Script
Author: KafuuChino
Date: 2026-11-04
Description: Standalone training script for unsupervised Tabular VAE representation
learning on hemodialysis clinical feature matrix, following ADR-0003.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add src to sys.path
sys_path_root = Path(__file__).resolve().parent.parent / "src"
if str(sys_path_root) not in sys.path:
    sys.path.insert(0, str(sys_path_root))

from agilab_lib.moe.vae import train_tabular_vae  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_vae")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the VAE training script.

    Returns:
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train Tabular VAE for Clinical Feature Representation (ADR-0003)."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/processed/train_cleaned_rolling_3yr.parquet",
        help="Path to cleaned training parquet cohort.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="models/checkpoints/tabular_vae.pt",
        help="Path where trained VAE checkpoint will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Number of training epochs (default: 40).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for training (default: 64).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute Tabular VAE training pipeline."""
    args = parse_args()
    logger.info("Starting Tabular VAE training with configuration: %s", vars(args))

    model, history = train_tabular_vae(
        data_path=args.data_path,
        checkpoint_path=args.checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )

    logger.info(
        "Successfully completed Tabular VAE training across %d epochs. "
        "Final loss: %.4f",
        args.epochs,
        history["loss"][-1],
    )


if __name__ == "__main__":
    main()
