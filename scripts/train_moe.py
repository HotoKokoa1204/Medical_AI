"""Module: train_moe
Stage: Script
Author: KafuuChino
Date: 2026-11-04
Description: Standalone training script for 5-Fold Stratified Group CV Gate
Meta-Training and OOF predictions generation, following ADR-0003 and Ticket #14.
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

from agilab_lib.moe.trainer import run_moe_pipeline  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_moe")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the MoE gate training script.

    Returns:
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="5-Fold CV MoE Gate Meta-Training and OOF Predictions (ADR-0003)."
    )
    parser.add_argument(
        "--train-data-path",
        type=str,
        default="data/processed/train_cleaned_rolling_3yr.parquet",
        help="Path to cleaned training feature parquet cohort.",
    )
    parser.add_argument(
        "--folds-data-path",
        type=str,
        default="data/processed/train_cv_folds.csv",
        help="Path to cross-validation folds CSV.",
    )
    parser.add_argument(
        "--oof-data-path",
        type=str,
        default="data/processed/model_predictions_oof.parquet",
        help="Path to 11 baseline models OOF predictions parquet.",
    )
    parser.add_argument(
        "--vae-checkpoint-path",
        type=str,
        default="models/checkpoints/tabular_vae.pt",
        help="Path to trained TabularVAE checkpoint.",
    )
    parser.add_argument(
        "--output-oof-path",
        type=str,
        default="data/processed/moe_predictions_oof.parquet",
        help="Path where MoE OOF predictions will be saved.",
    )
    parser.add_argument(
        "--output-checkpoint-path",
        type=str,
        default="models/checkpoints/moe_gate.pt",
        help="Path where trained MoE Gate checkpoint will be saved.",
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
        help="Mini-batch size for Adam optimizer (default: 64).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Adam L2 weight decay (default: 1e-4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute MoE Gate Meta-Training and artifact generation."""
    args = parse_args()
    logger.info("Starting MoE Gate training with configuration: %s", vars(args))

    result = run_moe_pipeline(
        train_data_path=args.train_data_path,
        folds_data_path=args.folds_data_path,
        oof_data_path=args.oof_data_path,
        vae_checkpoint_path=args.vae_checkpoint_path,
        output_oof_path=args.output_oof_path,
        output_checkpoint_path=args.output_checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    logger.info(
        "Successfully completed 5-fold CV MoE training and saved artifacts.\n"
        "Optimal Threshold T*: %.2f, OOF F1: %.4f\n"
        "Default Metrics: %s\n"
        "Optimal Metrics: %s",
        result["optimal_threshold"],
        result["oof_f1"],
        result["metrics_default"],
        result["metrics_optimal"],
    )


if __name__ == "__main__":
    main()
