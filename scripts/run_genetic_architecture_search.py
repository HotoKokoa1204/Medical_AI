"""Module: run_genetic_architecture_search
Stage: Script
Author: KafuuChino
Date: 2026-11-22
Description: Unified CLI runner for Multi-Objective Genetic Architecture Search
(NSGA-II) over Dynamic Mixture of Experts (MoE), Pareto Champion extraction,
single-pass test cohort evaluation, and clinical benchmark report generation
according to ADR-0005 and Ticket #21.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Add src and project root to sys.path
sys_path_root = Path(__file__).resolve().parent.parent / "src"
if str(sys_path_root) not in sys.path:
    sys.path.insert(0, str(sys_path_root))

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from agilab_lib.moe.evaluator import (  # noqa: E402
    SubExpertGatingEvaluator,
    mirror_artifact_to_agilab,
)
from agilab_lib.moe.genetic import create_elite_seed_chromosomes  # noqa: E402
from agilab_lib.moe.search_orchestrator import (  # noqa: E402
    GeneticArchitectureSearchOrchestrator,
    generate_champion_markdown_report,
)
from agilab_lib.moe.trainer import resolve_path, save_moe_gate  # noqa: E402
from agilab_lib.moe.vae_cache import DynamicVAELatentCache  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("genetic_architecture_search")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the Genetic Architecture Search CLI.

    Returns:
        Parsed CLI arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "NSGA-II Multi-Objective Genetic Architecture Search for Dynamic MoE."
        )
    )

    # Data paths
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
        "--test-data-path",
        type=str,
        default="data/processed/test_uncurated_rolling_3yr.parquet",
        help="Path to untouched test feature parquet cohort.",
    )
    parser.add_argument(
        "--test-preds-path",
        type=str,
        default="data/processed/model_predictions_test.parquet",
        help="Path to 11 baseline models test predictions parquet.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="models/checkpoints/genetic_search",
        help="Directory to persist on-demand TabularVAE checkpoints.",
    )

    # Output paths
    parser.add_argument(
        "--output-history-path",
        type=str,
        default="reports/genetic_search_history.csv",
        help="Destination path for full evolutionary history CSV.",
    )
    parser.add_argument(
        "--output-summary-path",
        type=str,
        default="reports/genetic_search_champion_summary.md",
        help="Destination path for Champion Markdown summary report.",
    )
    parser.add_argument(
        "--output-checkpoint-path",
        type=str,
        default="models/checkpoints/genetic_champion_gating.pt",
        help="Destination path for Champion MoEGatingNetwork checkpoint.",
    )

    # Evolutionary search parameters
    parser.add_argument(
        "--pop-size",
        type=int,
        default=20,
        help="Population size N per generation (default: 20).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=10,
        help="Maximum number of evolutionary generations (default: 10).",
    )
    parser.add_argument(
        "--tournament-k",
        type=int,
        default=3,
        help="Tournament selection pool size (default: 3).",
    )
    parser.add_argument(
        "--p-crossover",
        type=float,
        default=0.8,
        help="Probability of crossover (default: 0.8).",
    )
    parser.add_argument(
        "--p-mutation",
        type=float,
        default=0.15,
        help="Probability of mutation (default: 0.15).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience in generations (default: 3).",
    )
    parser.add_argument(
        "--pr-auc-tolerance",
        type=float,
        default=1e-4,
        help="PR-AUC tolerance window for Brier score tie-breaker (default: 1e-4).",
    )
    parser.add_argument(
        "--seed-elites",
        action="store_true",
        default=True,
        help="Warm-start generation 0 with known clinical elite seeds (default: True).",
    )
    parser.add_argument(
        "--no-seed-elites",
        dest="seed_elites",
        action="store_false",
        help="Disable elite warm-start seeds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )

    # Gating training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Gating network training epochs per fold (default: 30).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for Adam optimizer (default: 64).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device ('cpu', 'cuda', or None for auto).",
    )

    # Quick test flag
    parser.add_argument(
        "--quick-test",
        action="store_true",
        default=False,
        help=(
            "Run fast verification with small population (4), 2 generations, "
            "and 2 epochs."
        ),
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        default=False,
        help="Disable mirroring artifacts to upstream AGILAB_MedicalAI repository.",
    )

    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute complete genetic architecture search, evaluation, and reporting pipeline.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Dictionary containing search summary and evaluation results.
    """
    if args.quick_test:
        logger.info(
            "QUICK TEST MODE ENABLED: Overriding pop_size=4, generations=2, epochs=2."
        )
        args.pop_size = 4
        args.generations = 2
        args.epochs = 2

    target_device = (
        torch.device(args.device)
        if args.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info("Using target execution device: %s", target_device)

    # 1. Resolve and load cohort datasets
    resolved_train = resolve_path(args.train_data_path)
    resolved_folds = resolve_path(args.folds_data_path)
    resolved_oof = resolve_path(args.oof_data_path)
    resolved_test = resolve_path(args.test_data_path)
    resolved_test_preds = resolve_path(args.test_preds_path)

    logger.info("Loading training cohort from: %s", resolved_train)
    df_train = pd.read_parquet(resolved_train)

    logger.info("Loading CV folds from: %s", resolved_folds)
    df_folds = pd.read_csv(resolved_folds)

    logger.info("Loading baseline OOF predictions from: %s", resolved_oof)
    df_oof = pd.read_parquet(resolved_oof)

    logger.info("Loading untouched test cohort from: %s", resolved_test)
    df_test = pd.read_parquet(resolved_test)

    logger.info("Loading baseline test predictions from: %s", resolved_test_preds)
    df_test_preds = pd.read_parquet(resolved_test_preds)

    logger.info(
        "Datasets loaded: N_train=%d, N_folds=%d, N_oof=%d, N_test=%d, N_test_preds=%d",
        len(df_train),
        len(df_folds),
        len(df_oof),
        len(df_test),
        len(df_test_preds),
    )

    # 2. Initialize Dynamic on-demand TabularVAE latent cache
    resolved_ckpt_dir = resolve_path(args.checkpoint_dir)
    logger.info(
        "Initializing DynamicVAELatentCache at: %s",
        resolved_ckpt_dir,
    )
    vae_cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=resolved_ckpt_dir,
        device=target_device,
        epochs=args.epochs if args.quick_test else 25,
        batch_size=128,
        lr=1e-3,
        hidden_dim=64,
    )

    # 3. Initialize Sub-Expert Gating Evaluator
    logger.info("Initializing SubExpertGatingEvaluator...")
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=vae_cache,
        device=target_device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # 4. Initialize and run Genetic Architecture Search Orchestrator
    orchestrator = GeneticArchitectureSearchOrchestrator(
        population_size=args.pop_size,
        generations=args.generations,
        tournament_k=args.tournament_k,
        p_crossover=args.p_crossover,
        p_mutation=args.p_mutation,
        patience=args.patience,
        pr_auc_tolerance=args.pr_auc_tolerance,
        seed=args.seed,
    )

    resolved_history_path = resolve_path(args.output_history_path)
    resolved_history_path.parent.mkdir(parents=True, exist_ok=True)

    seeds = create_elite_seed_chromosomes() if args.seed_elites else None

    logger.info("Executing Evolutionary Search Loop...")
    champion, pareto_front, history_df = orchestrator.run_search(
        evaluator=evaluator,
        seed_chromosomes=seeds,
        history_save_path=resolved_history_path,
    )

    # 5. Persist evolutionary history CSV
    history_df.to_csv(resolved_history_path, index=False)
    logger.info("Saved evolutionary search history to: %s", resolved_history_path)
    if not args.no_mirror:
        mirror_artifact_to_agilab(resolved_history_path, args.output_history_path)

    # 6. Evaluate Champion on untouched test cohort
    logger.info("Evaluating Champion on untouched test cohort (N=%d)...", len(df_test))
    eval_result = orchestrator.evaluate_champion_on_test(
        champion=champion,
        df_train=df_train,
        df_folds=df_folds,
        df_test=df_test,
        df_oof=df_oof,
        df_test_preds=df_test_preds,
        vae_cache=vae_cache,
        device=target_device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # 7. Generate and save Markdown Champion summary report
    markdown_report = generate_champion_markdown_report(eval_result)
    resolved_summary_path = resolve_path(args.output_summary_path)
    resolved_summary_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_path.write_text(markdown_report, encoding="utf-8")
    logger.info("Saved Champion Markdown report to: %s", resolved_summary_path)
    if not args.no_mirror:
        mirror_artifact_to_agilab(resolved_summary_path, args.output_summary_path)

    # 8. Persist Champion checkpoint
    resolved_ckpt_path = resolve_path(args.output_checkpoint_path)
    resolved_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_moe_gate(
        model=eval_result["final_model"],
        checkpoint_path=resolved_ckpt_path,
        optimal_threshold=eval_result["optimal_threshold"],
        oof_f1=eval_result["oof_f1"],
        expert_columns=eval_result["active_expert_columns"],
        metrics_default=eval_result["test_metrics_default"],
        metrics_optimal=eval_result["test_metrics_optimal"],
        extra_metadata={
            "champion": champion.to_dict(),
            "active_experts": eval_result["active_experts"],
            "expert_weights": eval_result["expert_weights"],
            "oof_metrics_default": eval_result["oof_metrics_default"],
            "oof_metrics_optimal": eval_result["oof_metrics_optimal"],
        },
    )
    logger.info("Saved Champion checkpoint to: %s", resolved_ckpt_path)
    if not args.no_mirror:
        mirror_artifact_to_agilab(resolved_ckpt_path, args.output_checkpoint_path)

    logger.info("=== Genetic Architecture Search Pipeline Finished Successfully ===")
    logger.info(
        "Champion PR-AUC: %.4f | Brier: %.4f | Optimal T*: %.2f | Test F1 (T*): %.4f",
        champion.fitness[0] if champion.fitness else 0.0,
        champion.fitness[1] if champion.fitness else 1.0,
        eval_result["optimal_threshold"],
        eval_result["test_metrics_optimal"]["f1_score"],
    )

    return {
        "champion": champion,
        "pareto_front": pareto_front,
        "history_df": history_df,
        "eval_result": eval_result,
        "markdown_report": markdown_report,
    }


def main() -> None:
    """Entry point for CLI execution."""
    args = parse_args()
    logger.info("CLI Arguments: %s", vars(args))
    run_pipeline(args)


if __name__ == "__main__":
    main()
