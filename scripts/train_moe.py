"""Module: train_moe
Stage: Script
Author: KafuuChino
Date: 2026-11-04
Description: Unified CLI runner for 5-Fold Stratified Group CV Gate Meta-Training,
test-set generalization inference, and 7-metric clinical benchmark report generation
following ADR-0003 and Tickets #14 and #15.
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

from agilab_lib.moe.evaluator import run_moe_evaluation_pipeline  # noqa: E402
from agilab_lib.moe.trainer import resolve_path, run_moe_pipeline  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_moe")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the unified MoE CLI.

    Returns:
        Parsed CLI arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Unified MoE Gate Training and Test-Set Benchmark Suite."
    )

    # Training arguments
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
    parser.add_argument(
        "--force-train",
        action="store_true",
        default=False,
        help="Force re-training of MoE Gate even if checkpoint already exists.",
    )

    # Evaluation arguments
    parser.add_argument(
        "--evaluate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Execute test-set inference and benchmark reporting (default: True).",
    )
    parser.add_argument(
        "--test-data-path",
        type=str,
        default="data/processed/test_uncurated_rolling_3yr.parquet",
        help="Path to uncurated test feature parquet cohort.",
    )
    parser.add_argument(
        "--test-preds-path",
        type=str,
        default="data/processed/model_predictions_test.parquet",
        help="Path to 11 baseline models test predictions parquet.",
    )
    parser.add_argument(
        "--output-test-path",
        type=str,
        default="data/processed/moe_predictions_test.parquet",
        help="Path where MoE test predictions will be saved.",
    )
    parser.add_argument(
        "--benchmark-metrics-path",
        type=str,
        default="reports/benchmark_metrics.csv",
        help="Path to 11 baseline benchmark metrics CSV.",
    )
    parser.add_argument(
        "--output-metrics-path",
        type=str,
        default="reports/moe_metrics.csv",
        help="Path where combined MoE benchmark metrics CSV will be saved.",
    )
    parser.add_argument(
        "--output-summary-path",
        type=str,
        default="reports/moe_summary.md",
        help="Path where Markdown benchmark summary report will be saved.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        default=False,
        help="Disable mirroring artifacts to upstream AGILAB_MedicalAI repository.",
    )

    return parser.parse_args()


def main() -> None:
    """Execute complete unified MoE pipeline."""
    args = parse_args()
    logger.info("Initializing MoE Suite with configuration:\n%s", vars(args))

    # Step 1: VAE verification / load check
    resolved_vae = resolve_path(args.vae_checkpoint_path)
    if not resolved_vae.exists():
        raise FileNotFoundError(
            f"Pretrained TabularVAE checkpoint not found at: {resolved_vae}"
        )
    logger.info("Step 1: Verified TabularVAE checkpoint at %s", resolved_vae)

    # Step 2: Gate CV training & OOF prediction generation (if not present or forced)
    resolved_ckpt = resolve_path(args.output_checkpoint_path)
    resolved_oof = resolve_path(args.output_oof_path)
    needs_training = (
        args.force_train or not resolved_ckpt.exists() or not resolved_oof.exists()
    )

    if needs_training:
        logger.info(
            "Step 2: Training MoE Gating Network (epochs=%d, lr=%.1e)...",
            args.epochs,
            args.lr,
        )
        train_result = run_moe_pipeline(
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
            "Step 2 Complete: Gate CV meta-training finished. T*=%.2f, OOF F1=%.4f",
            train_result["optimal_threshold"],
            train_result["oof_f1"],
        )
    else:
        logger.info(
            "Step 2: MoE Gate checkpoint already exists at %s. Skipping training.",
            resolved_ckpt,
        )

    # Step 3 & 4: Test-set generalization inference & benchmark reporting
    if args.evaluate:
        logger.info("Step 3 & 4: Executing test inference and benchmark reporting...")
        eval_result = run_moe_evaluation_pipeline(
            test_data_path=args.test_data_path,
            test_preds_path=args.test_preds_path,
            vae_checkpoint_path=args.vae_checkpoint_path,
            gate_checkpoint_path=args.output_checkpoint_path,
            benchmark_metrics_path=args.benchmark_metrics_path,
            output_test_path=args.output_test_path,
            output_metrics_path=args.output_metrics_path,
            output_summary_path=args.output_summary_path,
            mirror_to_agilab=not args.no_mirror,
        )

        logger.info(
            "Successfully completed test-set evaluation and artifact generation!\n"
            "Optimal Decision Cutoff: T*=%.2f\n"
            "Test Default Metrics: %s\n"
            "Test Optimal Metrics: %s",
            eval_result["optimal_threshold"],
            eval_result["metrics_default"],
            eval_result["metrics_optimal"],
        )


if __name__ == "__main__":
    main()
