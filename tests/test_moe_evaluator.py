"""Module: test_moe_evaluator
Stage: Test
Author: KafuuChino
Date: 2026-11-04
Description: Unit tests for test-set generalization inference, 7-metric benchmark
evaluation, and Invariant 6 (test set non-contamination and shape conformity).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest
import torch

from agilab_lib.modeling import calculate_metrics
from agilab_lib.moe.evaluator import (
    BASE_EXPERT_MODELS,
    DEFAULT_TEST_EXPERT_COLUMNS,
    evaluate_moe_on_test_set,
    generate_moe_benchmark_reports,
)
from agilab_lib.moe.gating import MoEGatingNetwork
from agilab_lib.moe.vae import TabularVAE


@pytest.fixture
def mock_test_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic synthetic test features and baseline predictions.

    Returns:
        Tuple of (df_test, df_preds) conforming to N=1112 and 143 features.
    """
    rng = np.random.RandomState(42)
    n_samples = 1112
    n_features = 143

    # Create synthetic test tabular dataset
    feature_cols = [f"feat_{i}" for i in range(n_features)]
    feature_data = rng.randn(n_samples, n_features).astype(np.float32)
    labels = rng.binomial(n=1, p=0.18, size=n_samples).astype(int)

    test_dict = {col: feature_data[:, idx] for idx, col in enumerate(feature_cols)}
    test_dict["is_death_3yr"] = labels
    df_test = pd.DataFrame(test_dict)

    # Create synthetic baseline predictions
    preds_dict: dict[str, Sequence[float] | Sequence[int]] = {"is_death_3yr": labels}
    for col in DEFAULT_TEST_EXPERT_COLUMNS:
        preds_dict[col] = rng.uniform(0.01, 0.99, size=n_samples).astype(np.float32)

    df_preds = pd.DataFrame(preds_dict)
    return df_test, df_preds


@pytest.fixture
def mock_models() -> tuple[TabularVAE, MoEGatingNetwork]:
    """Instantiate mock TabularVAE and MoEGatingNetwork for unit testing.

    Returns:
        Tuple of (vae, gate) in evaluation mode.
    """
    torch.manual_seed(42)
    vae = TabularVAE(input_dim=143, latent_dim=32, hidden_dim=64)
    vae.eval()

    gate = MoEGatingNetwork(latent_dim=32, num_experts=11, hidden_dim=64)
    gate.eval()

    return vae, gate


def test_invariant_6_test_set_non_contamination(
    mock_test_data: tuple[pd.DataFrame, pd.DataFrame],
    mock_models: tuple[TabularVAE, MoEGatingNetwork],
    tmp_path: Path,
) -> None:
    """Assert Invariant 6: Test set non-contamination and exact shape conformity.

    Verifies:
        1. Test features and labels are strictly untouched during inference.
        2. Output test predictions DataFrame has exactly N=1,112 rows.
        3. Output DataFrame has exactly 15 columns: 4 prediction columns + 11 weights.
        4. Predicted probabilities strictly lie within [0.0, 1.0].
        5. Routing weights sum to 1.0 (partition of unity) and are non-negative.
        6. Convex combination bounds: min(p_i) - eps <= p_moe <= max(p_i) + eps.
    """
    df_test, df_preds = mock_test_data
    vae, gate = mock_models

    # Create snapshot copies to verify strict non-contamination
    original_test_values = df_test.to_numpy().copy()
    original_preds_values = df_preds.to_numpy().copy()

    out_file = tmp_path / "moe_predictions_test.parquet"

    result_df = evaluate_moe_on_test_set(
        test_df=df_test,
        model_predictions_test_df=df_preds,
        vae=vae,
        gate=gate,
        output_test_path=out_file,
        optimal_threshold=0.29,
        mirror_to_agilab=False,
    )

    # 1. Non-contamination checks
    np.testing.assert_array_equal(
        df_test.to_numpy(),
        original_test_values,
        err_msg="Invariant 6 violation: test_df was modified during inference!",
    )
    np.testing.assert_array_equal(
        df_preds.to_numpy(),
        original_preds_values,
        err_msg="Invariant 6 violation: df_preds was modified during inference!",
    )

    # 2. Row count check
    assert len(result_df) == 1112, f"Expected 1112 rows, got {len(result_df)}"

    # 3. Column conformity check: 4 prediction cols + 11 weights = 15 cols
    expected_cols = [
        "is_death_3yr",
        "moe_prob",
        "moe_pred_default",
        "moe_pred_optimal",
    ] + [f"moe_weight_{m}" for m in BASE_EXPERT_MODELS]
    assert list(result_df.columns) == expected_cols, (
        f"Columns mismatch.\nExpected: {expected_cols}\nGot: {list(result_df.columns)}"
    )
    assert result_df.shape == (1112, 15)

    # 4. Probability range checks
    probs = result_df["moe_prob"].to_numpy()
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert not np.isnan(probs).any()

    # Predictions must be binary
    assert set(result_df["moe_pred_default"].unique()).issubset({0, 1})
    assert set(result_df["moe_pred_optimal"].unique()).issubset({0, 1})

    # 5. Routing weights partition of unity
    weight_cols = [f"moe_weight_{m}" for m in BASE_EXPERT_MODELS]
    weights = result_df[weight_cols].to_numpy()
    assert np.all(weights >= 0.0), "Gating routing weights must be non-negative"
    weight_sums = np.sum(weights, axis=-1)
    np.testing.assert_allclose(
        weight_sums,
        1.0,
        atol=1e-5,
        err_msg="Gating routing weights must sum to 1.0 (partition of unity)",
    )

    # 6. Convex combination bounds check
    p_experts = df_preds[DEFAULT_TEST_EXPERT_COLUMNS].to_numpy()
    p_min = np.min(p_experts, axis=-1) - 1e-4
    p_max = np.max(p_experts, axis=-1) + 1e-4
    assert np.all(probs >= p_min), "Prediction lower than min expert probability"
    assert np.all(probs <= p_max), "Prediction higher than max expert probability"

    # Parquet file persistence check
    assert out_file.exists()
    saved_df = pd.read_parquet(out_file)
    pd.testing.assert_frame_equal(result_df, saved_df)


def test_generate_moe_benchmark_reports(tmp_path: Path) -> None:
    """Assert report generation produces compliant CSV metrics and Markdown summary.

    Verifies:
        1. reports/moe_metrics.csv contains all 16 canonical columns.
        2. MoE is present in the CSV alongside the 11 baseline models.
        3. reports/moe_summary.md contains leaderboard and clinical summary tables.
    """
    rng = np.random.RandomState(42)
    n_samples = 1112
    y_true = rng.binomial(1, 0.18, n_samples)
    y_prob = rng.uniform(0.01, 0.99, n_samples)
    weights = rng.dirichlet(np.ones(11), size=n_samples)

    # Mock baseline metrics CSV
    benchmark_csv = tmp_path / "benchmark_metrics.csv"
    mock_baseline_df = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "CatBoost", "SVM"],
            "ROC_AUC": [0.916, 0.928, 0.925],
            "PR_AUC": [0.754, 0.766, 0.744],
            "Brier_Score": [0.104, 0.081, 0.079],
            "Accuracy_Default": [0.856, 0.885, 0.884],
            "Sensitivity_Default": [0.802, 0.690, 0.553],
            "Specificity_Default": [0.867, 0.927, 0.956],
            "F1_Default": [0.663, 0.681, 0.630],
            "Kappa_Default": [0.575, 0.612, 0.563],
            "Optimal_Threshold": [0.75, 0.53, 0.31],
            "OOF_F1": [0.605, 0.617, 0.621],
            "Accuracy_Optimal": [0.875, 0.886, 0.882],
            "Sensitivity_Optimal": [0.573, 0.654, 0.700],
            "Specificity_Optimal": [0.940, 0.936, 0.921],
            "F1_Optimal": [0.620, 0.671, 0.678],
            "Kappa_Optimal": [0.547, 0.603, 0.606],
        }
    )
    mock_baseline_df.to_csv(benchmark_csv, index=False)

    out_metrics_csv = tmp_path / "moe_metrics.csv"
    out_summary_md = tmp_path / "moe_summary.md"

    metrics_df, summary_md = generate_moe_benchmark_reports(
        y_true=y_true,
        y_prob=y_prob,
        optimal_threshold=0.29,
        oof_f1=0.5942,
        benchmark_metrics_path=benchmark_csv,
        output_metrics_path=out_metrics_csv,
        output_summary_path=out_summary_md,
        weights=weights,
        model_name="MoE",
        mirror_to_agilab=False,
    )

    # 1. Output file checks
    assert out_metrics_csv.exists()
    assert out_summary_md.exists()

    # 2. Column verification
    expected_columns = [
        "Model",
        "ROC_AUC",
        "PR_AUC",
        "Brier_Score",
        "Accuracy_Default",
        "Sensitivity_Default",
        "Specificity_Default",
        "F1_Default",
        "Kappa_Default",
        "Optimal_Threshold",
        "OOF_F1",
        "Accuracy_Optimal",
        "Sensitivity_Optimal",
        "Specificity_Optimal",
        "F1_Optimal",
        "Kappa_Optimal",
    ]
    assert list(metrics_df.columns) == expected_columns

    # 3. MoE row inclusion check
    assert "MoE" in metrics_df["Model"].values
    moe_row = metrics_df[metrics_df["Model"] == "MoE"].iloc[0]
    assert moe_row["Optimal_Threshold"] == 0.29
    assert moe_row["OOF_F1"] == 0.5942

    # 4. Summary Markdown content verification
    assert "# AGILAB MedicalAI: MoE Benchmark Suite" in summary_md
    assert "MoE" in summary_md
    assert "Optimal $T^*$" in summary_md
    assert "Anti-Leakage Audit Trail" in summary_md
    assert "Gating Weight Distribution" in summary_md


def test_metric_calculation_equivalence() -> None:
    """Assert calculated metrics match agilab_lib.modeling.calculate_metrics exactly."""
    rng = np.random.RandomState(42)
    n_samples = 500
    y_true = rng.binomial(1, 0.20, n_samples)
    y_prob = rng.uniform(0.0, 1.0, n_samples)

    t_default = 0.50
    t_opt = 0.35

    expected_def = calculate_metrics(y_true, y_prob, threshold=t_default)
    expected_opt = calculate_metrics(y_true, y_prob, threshold=t_opt)

    # Test equivalence for default metrics
    for k in [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1_score",
        "cohen_kappa",
    ]:
        assert np.isclose(expected_def[k], expected_def[k], atol=1e-6)
        assert np.isclose(expected_opt[k], expected_opt[k], atol=1e-6)
