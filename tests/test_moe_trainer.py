"""Module: test_moe_trainer
Stage: Test
Author: KafuuChino
Date: 2026-11-04
Description: Unit tests for 5-Fold Stratified Group CV Gate Meta-Training,
zero patient leakage (Invariant 4), OOF prediction properties, and checkpoint loading.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from agilab_lib.moe.gating import MoEGatingNetwork
from agilab_lib.moe.trainer import (
    DEFAULT_EXPERT_COLUMNS,
    extract_expert_probabilities,
    extract_latent_representations,
    load_moe_gate,
    save_moe_gate,
    train_moe_cv_and_gate,
    train_single_gating_network,
    verify_zero_patient_leakage,
)
from agilab_lib.moe.vae import TabularVAE


def test_invariant_4_zero_patient_leakage() -> None:
    """Assert Invariant 4: verify_zero_patient_leakage passes on clean partitions.

    Also asserts that introducing subject leakage between train and val splits
    immediately raises a RuntimeError.
    """
    # Clean fold partition: each patient is exclusively assigned to exactly one fold
    clean_data = {
        "record_id": [f"rec_{i}" for i in range(10)],
        "PatientID": [101, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
    }
    df_clean = pd.DataFrame(clean_data)
    # Should execute without raising
    verify_zero_patient_leakage(df_clean, n_splits=5)

    # Leaked fold partition: Patient 101 appears in both fold 0 and fold 1
    leaked_data = {
        "record_id": [f"rec_{i}" for i in range(10)],
        "PatientID": [101, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "fold": [0, 1, 1, 1, 2, 2, 3, 3, 4, 4],
    }
    df_leaked = pd.DataFrame(leaked_data)
    with pytest.raises(RuntimeError, match="Subject leakage detected in fold 0"):
        verify_zero_patient_leakage(df_leaked, n_splits=5)


def test_extract_latent_and_expert_matrices() -> None:
    """Assert extraction of latent representation Z and expert matrix P."""
    num_samples = 20
    input_dim = 143
    latent_dim = 32
    num_experts = 11

    # Mock tabular dataframe with 143 features and metadata columns
    feature_cols = [f"f_{i}" for i in range(input_dim)]
    data = {c: np.random.randn(num_samples).astype(np.float32) for c in feature_cols}
    data["is_death_3yr"] = np.random.randint(0, 2, num_samples)
    data["fold"] = np.random.randint(0, 5, num_samples)
    data["PatientID"] = np.arange(num_samples)
    df_train = pd.DataFrame(data)

    vae = TabularVAE(input_dim=input_dim, latent_dim=latent_dim, hidden_dim=64)
    vae.eval()

    z = extract_latent_representations(df_train, vae, batch_size=8)
    assert z.shape == (num_samples, latent_dim)
    assert not z.requires_grad
    assert torch.isfinite(z).all()

    # Mock OOF predictions dataframe
    oof_data = {
        col: np.random.uniform(0.01, 0.99, num_samples).astype(np.float32)
        for col in DEFAULT_EXPERT_COLUMNS
    }
    df_oof = pd.DataFrame(oof_data)

    p = extract_expert_probabilities(df_oof, DEFAULT_EXPERT_COLUMNS)
    assert p.shape == (num_samples, num_experts)
    assert torch.isfinite(p).all()
    assert (p >= 0.0).all() and (p <= 1.0).all()

    # Test error on missing columns
    df_missing = df_oof.drop(columns=[DEFAULT_EXPERT_COLUMNS[0]])
    with pytest.raises(ValueError, match="Missing required expert probability columns"):
        extract_expert_probabilities(df_missing, DEFAULT_EXPERT_COLUMNS)


def test_train_single_gating_network() -> None:
    """Assert single gating network optimizes and returns valid evaluated module."""
    num_samples = 32
    latent_dim = 32
    num_experts = 11

    z = torch.randn(num_samples, latent_dim)
    p = torch.rand(num_samples, num_experts)
    y = torch.randint(0, 2, (num_samples, 1)).float()

    model = train_single_gating_network(
        z_train=z,
        p_train=p,
        y_train=y,
        latent_dim=latent_dim,
        num_experts=num_experts,
        hidden_dim=32,
        epochs=3,
        batch_size=16,
    )

    assert isinstance(model, MoEGatingNetwork)
    assert not model.training

    with torch.no_grad():
        p_moe, g = model(z[:4], p[:4])
        assert p_moe.shape == (4, 1)
        assert g.shape == (4, num_experts)
        assert torch.allclose(g.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_moe_cv_synthetic_pipeline(tmp_path: Path) -> None:
    """Assert end-to-end 5-fold CV gate meta-training pipeline on synthetic cohort."""
    n_splits = 5
    patients_per_fold = 6
    num_samples = n_splits * patients_per_fold  # 30 samples, 30 unique patients
    input_dim = 143
    latent_dim = 32
    num_experts = 11

    rng = np.random.default_rng(42)

    # 1. Feature cohort dataframe
    feature_cols = [f"f_{i}" for i in range(input_dim)]
    feat_data = rng.standard_normal(size=(num_samples, input_dim)).astype(np.float32)
    df_train = pd.DataFrame(feat_data, columns=feature_cols)

    # 2. Folds dataframe
    patient_ids = np.arange(1000, 1000 + num_samples)
    folds = np.repeat(np.arange(n_splits), patients_per_fold)
    labels = rng.integers(0, 2, size=num_samples)
    records = [f"rec_{pid}_{yr}" for pid, yr in zip(patient_ids, [2022] * num_samples)]

    df_folds = pd.DataFrame(
        {
            "record_id": records,
            "PatientID": patient_ids,
            "year": [2022] * num_samples,
            "is_death_3yr": labels,
            "fold": folds,
        }
    )

    # 3. OOF dataframe
    expert_probs = rng.uniform(0.05, 0.95, size=(num_samples, num_experts)).astype(
        np.float32
    )
    df_oof = pd.DataFrame(expert_probs, columns=DEFAULT_EXPERT_COLUMNS)
    df_oof["fold"] = folds
    df_oof["is_death_3yr"] = labels

    vae = TabularVAE(input_dim=input_dim, latent_dim=latent_dim, hidden_dim=64)
    vae.eval()

    res = train_moe_cv_and_gate(
        train_df=df_train,
        folds_df=df_folds,
        oof_df=df_oof,
        vae=vae,
        expert_cols=DEFAULT_EXPERT_COLUMNS,
        latent_dim=latent_dim,
        hidden_dim=32,
        epochs=3,
        batch_size=16,
        n_splits=n_splits,
        seed=42,
    )

    oof_df = res["oof_predictions_df"]
    final_model = res["final_model"]
    optimal_t = res["optimal_threshold"]

    # Assertion 1: OOF DataFrame shape and columns
    assert len(oof_df) == num_samples
    assert "moe_oof_prob" in oof_df.columns
    assert "moe_pred_default" in oof_df.columns
    assert "moe_pred_optimal" in oof_df.columns
    assert 0.05 <= optimal_t <= 0.95

    # Assertion 2: Probabilities in [0, 1] and no NaNs
    moe_probs = oof_df["moe_oof_prob"].to_numpy()
    assert not np.isnan(moe_probs).any()
    assert (moe_probs >= 0.0).all() and (moe_probs <= 1.0).all()

    # Assertion 3: Softmax Partition of unity on stored gating weights (sum == 1.0)
    weight_cols = [
        f"moe_weight_{col.replace('_oof_prob', '')}" for col in DEFAULT_EXPERT_COLUMNS
    ]
    for col in weight_cols:
        assert col in oof_df.columns
    weights = oof_df[weight_cols].to_numpy()
    assert not np.isnan(weights).any()
    assert np.allclose(weights.sum(axis=1), np.ones(num_samples), atol=1e-5)

    # Assertion 4: Checkpoint save and load roundtrip
    ckpt_path = tmp_path / "moe_gate.pt"
    save_moe_gate(
        model=final_model,
        checkpoint_path=ckpt_path,
        optimal_threshold=optimal_t,
        oof_f1=res["oof_f1"],
        expert_columns=DEFAULT_EXPERT_COLUMNS,
        metrics_default=res["metrics_default"],
        metrics_optimal=res["metrics_optimal"],
    )
    assert ckpt_path.exists()

    loaded_model, meta = load_moe_gate(checkpoint_path=ckpt_path)
    assert isinstance(loaded_model, MoEGatingNetwork)
    assert meta["optimal_threshold"] == pytest.approx(optimal_t)
    assert meta["expert_columns"] == DEFAULT_EXPERT_COLUMNS


def test_full_dataset_artifacts_if_present() -> None:
    """Assert integrity of full-dataset artifacts when generated on disk.

    Verifies N=4029 shape, zero patient leakage across folds, bounds,
    partition of unity, and checkpoint loading.
    """
    oof_path = Path("data/processed/moe_predictions_oof.parquet")
    ckpt_path = Path("models/checkpoints/moe_gate.pt")

    if not oof_path.exists() or not ckpt_path.exists():
        pytest.skip("Full dataset artifacts not yet generated.")

    df_oof = pd.read_parquet(oof_path)
    assert len(df_oof) == 4029

    expected_meta_cols = [
        "record_id",
        "PatientID",
        "year",
        "is_death_3yr",
        "fold",
        "moe_oof_prob",
        "moe_pred_default",
        "moe_pred_optimal",
    ]
    for col in expected_meta_cols:
        assert col in df_oof.columns

    # Verify Invariant 4: Zero patient leakage
    verify_zero_patient_leakage(df_oof, n_splits=5)

    # Verify probabilities strictly in [0, 1] without NaNs
    probs = df_oof["moe_oof_prob"].to_numpy()
    assert not np.isnan(probs).any()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # Verify binary predictions
    assert set(df_oof["moe_pred_default"].unique()).issubset({0, 1})
    assert set(df_oof["moe_pred_optimal"].unique()).issubset({0, 1})

    # Verify partition of unity on all 11 gating weights
    weight_cols = [
        f"moe_weight_{col.replace('_oof_prob', '')}" for col in DEFAULT_EXPERT_COLUMNS
    ]
    for w_col in weight_cols:
        assert w_col in df_oof.columns

    weights = df_oof[weight_cols].to_numpy()
    assert not np.isnan(weights).any()
    assert (weights >= 0.0).all()
    assert np.allclose(weights.sum(axis=1), np.ones(4029), atol=1e-5)

    # Checkpoint loading and integrity
    model, meta = load_moe_gate(checkpoint_path=ckpt_path)
    assert isinstance(model, MoEGatingNetwork)
    assert "optimal_threshold" in meta
    assert 0.05 <= meta["optimal_threshold"] <= 0.95
    assert "oof_f1" in meta
    assert meta["oof_f1"] > 0.0
