"""Module: visualize_moe
Stage: Script
Author: KafuuChino
Date: 2026-11-04
Description: Standalone CLI and generation pipeline for publication-ready MoE
ROC/PR comparative curves and clinical subgroup gating routing weight distributions.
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

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from agilab_lib.moe.evaluator import mirror_artifact_to_agilab  # noqa: E402
from agilab_lib.moe.trainer import resolve_path  # noqa: E402
from agilab_lib.moe.visualization import (  # noqa: E402
    plot_moe_gating_weights_distribution,
    plot_moe_roc_pr_comparison,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("visualize_moe")


def generate_moe_visualizations(
    moe_preds_path: str | Path = "data/processed/moe_predictions_test.parquet",
    test_preds_path: str | Path = "data/processed/model_predictions_test.parquet",
    test_data_path: str | Path = "data/processed/test_uncurated_rolling_3yr.parquet",
    roc_pr_output_path: str | Path = "reports/figures/moe_roc_pr_comparison.png",
    gating_output_path: (
        str | Path
    ) = "reports/figures/moe_gating_weights_distribution.png",
    dpi: int = 300,
    mirror_to_agilab: bool = True,
) -> tuple[Path, Path]:
    """Generate both MoE publication figures and mirror them to AGILAB_MedicalAI.

    Args:
        moe_preds_path: Path to MoE test predictions parquet.
        test_preds_path: Path to 11 baseline models test predictions parquet.
        test_data_path: Path to uncurated test features parquet.
        roc_pr_output_path: Output path for ROC/PR comparison figure.
        gating_output_path: Output path for gating routing distribution figure.
        dpi: Image resolution in dots per inch (default: 300).
        mirror_to_agilab: Whether to mirror generated PNGs to AGILAB_MedicalAI.

    Returns:
        Tuple of resolved Paths (roc_pr_figure_path, gating_figure_path).
    """
    resolved_moe_preds = resolve_path(moe_preds_path)
    resolved_test_preds = resolve_path(test_preds_path)
    resolved_test_data = resolve_path(test_data_path)

    logger.info("Loading test predictions from: %s", resolved_moe_preds)
    df_moe = pd.read_parquet(resolved_moe_preds)

    logger.info("Loading baseline predictions from: %s", resolved_test_preds)
    df_base = pd.read_parquet(resolved_test_preds)

    logger.info("Loading patient feature data from: %s", resolved_test_data)
    df_feat = pd.read_parquet(resolved_test_data)

    # 1. Generate ROC/PR comparative figure
    out_roc_pr = Path(roc_pr_output_path)
    out_roc_pr.parent.mkdir(parents=True, exist_ok=True)

    # Merge MoE probabilities with baseline model probabilities
    prob_cols = [c for c in df_base.columns if c.endswith("_prob")]
    merged_probs = pd.concat(
        [
            df_moe[["is_death_3yr", "moe_prob"]],
            df_base[prob_cols],
        ],
        axis=1,
    )

    logger.info(
        "Generating ROC and PR comparative curves at %s (dpi=%d)...",
        out_roc_pr,
        dpi,
    )
    fig_roc_pr = plot_moe_roc_pr_comparison(
        y_true=merged_probs["is_death_3yr"],
        probabilities=merged_probs,
        save_path=out_roc_pr,
        dpi=dpi,
    )
    plt.close(fig_roc_pr)

    # 2. Generate Gating Weights Distribution figure
    out_gating = Path(gating_output_path)
    out_gating.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating clinical subgroup gating distribution at %s (dpi=%d)...",
        out_gating,
        dpi,
    )
    fig_gating = plot_moe_gating_weights_distribution(
        moe_predictions=df_moe,
        feature_data=df_feat,
        save_path=out_gating,
        dpi=dpi,
    )
    plt.close(fig_gating)

    # 3. Mirror artifacts if requested
    if mirror_to_agilab:
        rel_roc = Path("reports/figures") / out_roc_pr.name
        rel_gate = Path("reports/figures") / out_gating.name
        mirror_artifact_to_agilab(out_roc_pr, rel_roc)
        mirror_artifact_to_agilab(out_gating, rel_gate)

    return out_roc_pr, out_gating


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for MoE visualization generation.

    Returns:
        argparse.Namespace with parsed options.
    """
    parser = argparse.ArgumentParser(
        description="Generate publication-grade MoE performance and gating figures."
    )
    parser.add_argument(
        "--moe-preds-path",
        type=str,
        default="data/processed/moe_predictions_test.parquet",
        help="Path to MoE test predictions parquet.",
    )
    parser.add_argument(
        "--test-preds-path",
        type=str,
        default="data/processed/model_predictions_test.parquet",
        help="Path to 11 baseline models test predictions parquet.",
    )
    parser.add_argument(
        "--test-data-path",
        type=str,
        default="data/processed/test_uncurated_rolling_3yr.parquet",
        help="Path to uncurated test cohort feature parquet.",
    )
    parser.add_argument(
        "--roc-pr-figure-path",
        type=str,
        default="reports/figures/moe_roc_pr_comparison.png",
        help="Output destination for ROC/PR comparison figure.",
    )
    parser.add_argument(
        "--gating-figure-path",
        type=str,
        default="reports/figures/moe_gating_weights_distribution.png",
        help="Output destination for gating weights distribution figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in dots per inch for saved figures (default: 300).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        default=False,
        help="Disable mirroring to upstream AGILAB_MedicalAI repository.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute MoE visualization script."""
    args = parse_args()
    logger.info("Initializing MoE visualization generation...")
    out_roc_pr, out_gating = generate_moe_visualizations(
        moe_preds_path=args.moe_preds_path,
        test_preds_path=args.test_preds_path,
        test_data_path=args.test_data_path,
        roc_pr_output_path=args.roc_pr_figure_path,
        gating_output_path=args.gating_figure_path,
        dpi=args.dpi,
        mirror_to_agilab=not args.no_mirror,
    )
    logger.info("Figures generated successfully:\n1. %s\n2. %s", out_roc_pr, out_gating)


if __name__ == "__main__":
    main()
