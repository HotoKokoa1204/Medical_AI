"""Module: test_moe_visualization
Stage: Test
Author: KafuuChino
Date: 2026-11-04
Description: Unit tests for MoE ROC/PR comparative curves and clinical subgroup
gating routing weight distribution visualization according to Ticket #16.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from agilab_lib.moe.evaluator import BASE_EXPERT_MODELS
from agilab_lib.moe.trainer import resolve_path
from agilab_lib.moe.visualization import (
    plot_moe_gating_weights_distribution,
    plot_moe_roc_pr_comparison,
)


@pytest.fixture
def synthetic_roc_pr_data() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate synthetic predictions for testing ROC/PR comparison plotting."""
    rng = np.random.default_rng(42)
    n_samples = 100
    y_true = rng.binomial(1, 0.2, size=n_samples)

    probabilities = {
        "MoE": np.clip(
            y_true * 0.6 + rng.uniform(0.1, 0.3, size=n_samples), 0.01, 0.99
        ),
        "CatBoost": np.clip(
            y_true * 0.55 + rng.uniform(0.1, 0.35, size=n_samples), 0.01, 0.99
        ),
        "Random Forest": np.clip(
            y_true * 0.5 + rng.uniform(0.1, 0.4, size=n_samples), 0.01, 0.99
        ),
        "SVM": np.clip(
            y_true * 0.52 + rng.uniform(0.1, 0.38, size=n_samples), 0.01, 0.99
        ),
        "Logistic Regression": np.clip(
            y_true * 0.45 + rng.uniform(0.1, 0.45, size=n_samples), 0.01, 0.99
        ),
    }
    return y_true, probabilities


@pytest.fixture
def synthetic_moe_gating_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic MoE predictions and patient feature data."""
    rng = np.random.default_rng(42)
    n_samples = 120

    # 11 gating weights normalized with softmax
    raw_logits = rng.normal(size=(n_samples, len(BASE_EXPERT_MODELS)))
    exp_logits = np.exp(raw_logits - np.max(raw_logits, axis=-1, keepdims=True))
    weights = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    moe_dict: dict[str, np.ndarray] = {
        "is_death_3yr": rng.binomial(1, 0.2, size=n_samples),
        "moe_prob": rng.uniform(0.05, 0.95, size=n_samples),
    }
    for idx, model in enumerate(BASE_EXPERT_MODELS):
        moe_dict[f"moe_weight_{model}"] = weights[:, idx]

    moe_df = pd.DataFrame(moe_dict)

    # Features: age and comorbidity flags
    comorb_cols = [
        "CHF_1",
        "MI_1",
        "Stroke_1",
        "Cancer_1",
        "Hypertension_1",
        "CAD_1",
    ]
    feat_dict: dict[str, np.ndarray] = {
        "age": rng.normal(loc=65.0, scale=12.0, size=n_samples),
    }
    for col in comorb_cols:
        feat_dict[col] = rng.binomial(1, 0.3, size=n_samples)

    feat_df = pd.DataFrame(feat_dict)
    return moe_df, feat_df


def test_plot_moe_roc_pr_comparison_creates_non_empty_png(
    synthetic_roc_pr_data: tuple[np.ndarray, dict[str, np.ndarray]],
    tmp_path: Path,
) -> None:
    """Test that plot_moe_roc_pr_comparison saves a non-empty PNG figure."""
    y_true, probabilities = synthetic_roc_pr_data
    save_path = tmp_path / "moe_roc_pr_comparison.png"

    fig = plot_moe_roc_pr_comparison(
        y_true=y_true,
        probabilities=probabilities,
        save_path=save_path,
        dpi=150,
    )

    assert isinstance(fig, plt.Figure)
    assert save_path.exists()
    assert save_path.stat().st_size > 1000
    # Must have 2 subplots (ROC and PR)
    assert len(fig.axes) == 2
    plt.close(fig)


def test_plot_moe_roc_pr_comparison_from_dataframe(
    tmp_path: Path,
) -> None:
    """Test plot_moe_roc_pr_comparison using combined DataFrame input."""
    rng = np.random.default_rng(42)
    n = 80
    df = pd.DataFrame(
        {
            "is_death_3yr": rng.binomial(1, 0.25, size=n),
            "moe_prob": rng.uniform(0.1, 0.9, size=n),
            "catboost_prob": rng.uniform(0.1, 0.9, size=n),
            "random_forest_prob": rng.uniform(0.1, 0.9, size=n),
            "svm_prob": rng.uniform(0.1, 0.9, size=n),
            "logistic_regression_prob": rng.uniform(0.1, 0.9, size=n),
        }
    )
    save_path = tmp_path / "df_comparison.png"

    fig = plot_moe_roc_pr_comparison(
        y_true=df["is_death_3yr"],
        probabilities=df,
        save_path=save_path,
        dpi=100,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 1000
    plt.close(fig)


def test_plot_moe_gating_weights_distribution_creates_non_empty_png(
    synthetic_moe_gating_data: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Test that plot_moe_gating_weights_distribution saves a non-empty PNG."""
    moe_df, feat_df = synthetic_moe_gating_data
    save_path = tmp_path / "moe_gating_weights_distribution.png"

    fig = plot_moe_gating_weights_distribution(
        moe_predictions=moe_df,
        feature_data=feat_df,
        save_path=save_path,
        dpi=150,
    )

    assert isinstance(fig, plt.Figure)
    assert save_path.exists()
    assert save_path.stat().st_size > 1000
    # Must have 3 subpanels: Overall, Age strata, Comorbidity strata
    assert len(fig.axes) >= 3
    plt.close(fig)


def test_plot_moe_gating_weights_distribution_combined_dataframe(
    synthetic_moe_gating_data: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Test plot_moe_gating_weights_distribution with pre-merged features."""
    moe_df, feat_df = synthetic_moe_gating_data
    combined_df = pd.concat([moe_df, feat_df], axis=1)
    save_path = tmp_path / "combined_distribution.png"

    fig = plot_moe_gating_weights_distribution(
        moe_predictions=combined_df,
        feature_data=None,
        save_path=save_path,
        dpi=100,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 1000
    plt.close(fig)


def test_actual_cohort_visualizations_if_available(tmp_path: Path) -> None:
    """Integration test using actual test cohort parquets if present on disk."""
    moe_path = resolve_path("data/processed/moe_predictions_test.parquet")
    base_path = resolve_path("data/processed/model_predictions_test.parquet")
    feat_path = resolve_path("data/processed/test_uncurated_rolling_3yr.parquet")

    if not (moe_path.exists() and base_path.exists() and feat_path.exists()):
        pytest.skip("Test parquet cohorts not found on disk.")

    df_moe = pd.read_parquet(moe_path)
    df_base = pd.read_parquet(base_path)
    df_feat = pd.read_parquet(feat_path)

    # 1. Test ROC/PR comparison
    roc_pr_out = tmp_path / "actual_roc_pr.png"
    merged_probs = pd.concat(
        [
            df_moe[["is_death_3yr", "moe_prob"]],
            df_base[[c for c in df_base.columns if c.endswith("_prob")]],
        ],
        axis=1,
    )
    fig1 = plot_moe_roc_pr_comparison(
        y_true=merged_probs["is_death_3yr"],
        probabilities=merged_probs,
        save_path=roc_pr_out,
        dpi=100,
    )
    assert roc_pr_out.exists()
    assert roc_pr_out.stat().st_size > 1000
    plt.close(fig1)

    # 2. Test gating weights distribution
    gating_out = tmp_path / "actual_gating.png"
    fig2 = plot_moe_gating_weights_distribution(
        moe_predictions=df_moe,
        feature_data=df_feat,
        save_path=gating_out,
        dpi=100,
    )
    assert gating_out.exists()
    assert gating_out.stat().st_size > 1000
    plt.close(fig2)
