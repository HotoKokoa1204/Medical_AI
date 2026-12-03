"""Module: test_evaluator
Stage: Test
Author: KafuuChino
Date: 2026-11-22
Description: Unit tests for SubExpertGatingEvaluator and 5-Fold OOF protocol
according to ADR-0005 and Ticket #20.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from agilab_lib.moe.evaluator import (
    BASE_EXPERT_MODELS,
    DEFAULT_EXPERT_COLUMNS,
    DEFAULT_TEST_EXPERT_COLUMNS,
    SubExpertGatingEvaluator,
    extract_expert_probabilities,
    save_moe_gate,
    train_single_gating_network,
    verify_zero_patient_leakage,
)
from agilab_lib.moe.gating import CLAMP_MAX, CLAMP_MIN, MoEGatingNetwork
from agilab_lib.moe.genetic import Chromosome
from agilab_lib.moe.vae_cache import DynamicVAELatentCache


@pytest.fixture
def synthetic_cohort_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic synthetic datasets for 5-fold CV evaluation testing.

    Returns:
        Tuple of (df_train, df_folds, df_oof) with N=100 samples and 5 folds.
    """
    rng = np.random.RandomState(42)
    n_samples = 100
    n_features = 143
    n_splits = 5

    # 1. df_train: 143 raw features + metadata
    feature_cols = [f"f_{i}" for i in range(n_features)]
    feature_data = rng.randn(n_samples, n_features).astype(np.float32)
    train_dict = {col: feature_data[:, idx] for idx, col in enumerate(feature_cols)}

    # Ensure zero patient leakage: 20 unique patients per fold
    patients = np.repeat(np.arange(n_samples // 2), 2)  # 50 patients, 2 records each
    folds = np.repeat(np.arange(n_splits), n_samples // n_splits)
    train_dict["PatientID"] = patients
    train_dict["fold"] = folds

    # Target: ~20% positive rate, guaranteed positives in every fold
    labels = np.zeros(n_samples, dtype=int)
    for f in range(n_splits):
        f_indices = np.where(folds == f)[0]
        # Choose 4 samples per fold as positive
        pos_chosen = rng.choice(f_indices, size=4, replace=False)
        labels[pos_chosen] = 1

    train_dict["is_death_3yr"] = labels
    train_dict["record_id"] = [f"rec_{i}" for i in range(n_samples)]
    df_train = pd.DataFrame(train_dict)

    # 2. df_folds: patient, fold, label metadata
    df_folds = pd.DataFrame(
        {
            "record_id": df_train["record_id"],
            "PatientID": df_train["PatientID"],
            "fold": df_train["fold"],
            "is_death_3yr": df_train["is_death_3yr"],
        }
    )

    # 3. df_oof: 11 baseline probability predictions
    oof_dict = {
        "record_id": df_train["record_id"],
        "fold": df_train["fold"],
        "is_death_3yr": df_train["is_death_3yr"],
    }
    for col in DEFAULT_EXPERT_COLUMNS:
        oof_dict[col] = rng.uniform(0.05, 0.95, size=n_samples).astype(np.float32)

    df_oof = pd.DataFrame(oof_dict)
    return df_train, df_folds, df_oof


@pytest.fixture
def mock_vae_cache(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> DynamicVAELatentCache:
    """Create mock DynamicVAELatentCache returning synthetic latents."""
    df_train, _, _ = synthetic_cohort_data
    n_samples = len(df_train)

    cache = MagicMock(spec=DynamicVAELatentCache)

    def _fake_get_latents(
        latent_dim: int, device: str | torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate deterministic synthetic latents for train and test."""
        torch.manual_seed(42 + latent_dim)
        z_train = torch.randn(n_samples, latent_dim, dtype=torch.float32)
        z_test = torch.randn(20, latent_dim, dtype=torch.float32)
        if device is not None:
            z_train = z_train.to(device)
            z_test = z_test.to(device)
        return z_train, z_test

    cache.get_latents.side_effect = _fake_get_latents
    return cache


def test_degenerate_zero_expert_returns_lethal_fitness(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert zero active experts returns lethal fitness (0.0, 1.0) safely."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
    )

    chromosome = Chromosome(
        expert_mask=(False,) * 11,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    fitness = evaluator.evaluate(chromosome)
    assert fitness == (0.0, 1.0)
    assert chromosome.fitness == (0.0, 1.0)
    # VAE cache should not even be queried for degenerate chromosome
    mock_vae_cache.get_latents.assert_not_called()


def test_single_expert_evaluation_clean_normalized_sigmoid(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert single active expert evaluates cleanly with normalized sigmoid routing."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
    )

    # Only first expert active
    mask = (True,) + (False,) * 10
    chromosome = Chromosome(
        expert_mask=mask,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    fitness = evaluator.evaluate(chromosome)
    pr_auc, brier = fitness

    assert isinstance(pr_auc, float)
    assert isinstance(brier, float)
    assert 0.0 <= pr_auc <= 1.0
    assert 0.0 <= brier <= 1.0
    assert chromosome.fitness == fitness
    mock_vae_cache.get_latents.assert_called_with(4)


def test_multi_expert_evaluation_and_clamping(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert multi-expert subset evaluates across 5 folds with clamped predictions."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
    )

    # 3 active experts (e.g. logistic regression, random forest, xgboost)
    mask = (True, False, False, False, True, False, False, False, True, False, False)
    chromosome = Chromosome(
        expert_mask=mask,
        latent_dim=8,
        hidden_dim=16,
        dropout_rate=0.15,
        learning_rate=2e-3,
        weight_decay=1e-3,
    )

    fitness = evaluator.evaluate(chromosome)
    pr_auc, brier = fitness

    assert isinstance(pr_auc, float)
    assert isinstance(brier, float)
    assert 0.0 <= pr_auc <= 1.0
    assert 0.0 <= brier <= 1.0
    assert chromosome.fitness == fitness
    mock_vae_cache.get_latents.assert_called_with(8)


def test_zero_patient_leakage_enforcement(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert Invariant 4: Patient leakage across folds raises RuntimeError."""
    df_train, df_folds, df_oof = synthetic_cohort_data

    # Introduce intentional patient leakage between fold 0 and fold 1
    leaked_folds = df_folds.copy()
    leaked_patient = leaked_folds.loc[leaked_folds["fold"] == 0, "PatientID"].iloc[0]
    fold_1_mask = leaked_folds["fold"] == 1
    first_fold_1_idx = leaked_folds[fold_1_mask].index[0]
    leaked_folds.loc[first_fold_1_idx, "PatientID"] = leaked_patient

    with pytest.raises(RuntimeError, match="Subject leakage detected"):
        SubExpertGatingEvaluator(
            df_train=df_train,
            df_folds=leaked_folds,
            df_oof=df_oof,
            vae_cache=mock_vae_cache,
            epochs=2,
            batch_size=32,
        )


def test_mismatched_expert_mask_raises_value_error(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert chromosome with expert mask length mismatch raises ValueError."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
    )

    # Mask of length 5 instead of 11
    chromosome = Chromosome(
        expert_mask=(True, False, True, False, True),
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    with pytest.raises(ValueError, match="expert_mask length"):
        evaluator.evaluate(chromosome)


def test_subexpert_evaluator_all_eleven_experts(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert evaluation with all 11 experts active executes properly."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
    )

    chromosome = Chromosome(
        expert_mask=(True,) * 11,
        latent_dim=6,
        hidden_dim=12,
        dropout_rate=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    fitness = evaluator.evaluate(chromosome)
    pr_auc, brier = fitness
    assert isinstance(pr_auc, float)
    assert isinstance(brier, float)
    assert 0.0 <= pr_auc <= 1.0
    assert 0.0 <= brier <= 1.0
    assert chromosome.fitness == fitness


def test_subexpert_evaluator_patient_id_in_df_train_only(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert PatientID in df_train without df_folds still validates leakage."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    df_folds_no_patient = df_folds.drop(columns=["PatientID"])

    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds_no_patient,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=1,
        batch_size=32,
    )

    chromosome = Chromosome(
        expert_mask=(
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        ),
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    fitness = evaluator.evaluate(chromosome)
    assert fitness[0] >= 0.0


def test_subexpert_evaluator_missing_target_raises(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert missing target column raises ValueError during initialization."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    df_train_no_target = df_train.drop(columns=["is_death_3yr"])
    df_folds_no_target = df_folds.drop(columns=["is_death_3yr"])
    df_oof_no_target = df_oof.drop(columns=["is_death_3yr"])

    with pytest.raises(ValueError, match="Target column 'is_death_3yr' not found"):
        SubExpertGatingEvaluator(
            df_train=df_train_no_target,
            df_folds=df_folds_no_target,
            df_oof=df_oof_no_target,
            vae_cache=mock_vae_cache,
        )


def test_subexpert_evaluator_custom_expert_cols() -> None:
    """Assert SubExpertGatingEvaluator supports custom expert column definitions."""
    n_samples = 40
    custom_cols = ["model_a_prob", "model_b_prob", "model_c_prob"]
    feature_cols = [f"feat_{i}" for i in range(143)]

    train_data = {
        c: np.random.randn(n_samples).astype(np.float32) for c in feature_cols
    }
    train_data["PatientID"] = np.repeat(np.arange(20), 2)
    train_data["fold"] = np.repeat(np.arange(5), 8)
    train_data["is_death_3yr"] = np.random.binomial(1, 0.25, n_samples)
    df_train = pd.DataFrame(train_data)
    # Ensure both classes exist
    df_train.loc[0, "is_death_3yr"] = 0
    df_train.loc[1, "is_death_3yr"] = 1

    df_folds = df_train[["PatientID", "fold", "is_death_3yr"]].copy()
    oof_data = {
        c: np.random.uniform(0.1, 0.9, n_samples).astype(np.float32)
        for c in custom_cols
    }
    oof_data["is_death_3yr"] = df_train["is_death_3yr"].values
    oof_data["fold"] = df_train["fold"].values
    df_oof = pd.DataFrame(oof_data)

    cache = MagicMock(spec=DynamicVAELatentCache)
    cache.get_latents.return_value = (
        torch.randn(n_samples, 4, dtype=torch.float32),
        torch.randn(10, 4, dtype=torch.float32),
    )

    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=cache,
        expert_cols=custom_cols,
        epochs=1,
        batch_size=16,
    )

    chromosome = Chromosome(
        expert_mask=(True, False, True),
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.0,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    fitness = evaluator.evaluate(chromosome)
    assert 0.0 <= fitness[0] <= 1.0
    assert 0.0 <= fitness[1] <= 1.0


def test_verify_zero_patient_leakage() -> None:
    """Assert Invariant 4: verify_zero_patient_leakage passes on clean partitions."""
    clean_data = {
        "record_id": [f"rec_{i}" for i in range(10)],
        "PatientID": [101, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
    }
    df_clean = pd.DataFrame(clean_data)
    verify_zero_patient_leakage(df_clean, n_splits=5)

    leaked_data = {
        "record_id": [f"rec_{i}" for i in range(10)],
        "PatientID": [101, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "fold": [0, 1, 1, 1, 2, 2, 3, 3, 4, 4],
    }
    df_leaked = pd.DataFrame(leaked_data)
    with pytest.raises(RuntimeError, match="Subject leakage detected in fold 0"):
        verify_zero_patient_leakage(df_leaked, n_splits=5)


def test_extract_expert_probabilities() -> None:
    """Assert extraction of expert matrix P and missing-column validation."""
    rng = np.random.default_rng(42)
    num_samples = 20
    oof_data = {
        col: rng.uniform(0.01, 0.99, num_samples).astype(np.float32)
        for col in DEFAULT_EXPERT_COLUMNS
    }
    df_oof = pd.DataFrame(oof_data)

    p = extract_expert_probabilities(df_oof, DEFAULT_EXPERT_COLUMNS)
    assert p.shape == (num_samples, len(DEFAULT_EXPERT_COLUMNS))
    assert torch.isfinite(p).all()
    assert (p >= 0.0).all() and (p <= 1.0).all()

    df_missing = df_oof.drop(columns=[DEFAULT_EXPERT_COLUMNS[0]])
    with pytest.raises(ValueError, match="Missing required expert probability columns"):
        extract_expert_probabilities(df_missing, DEFAULT_EXPERT_COLUMNS)


def test_train_single_gating_network() -> None:
    """Assert single gating network optimizes and returns valid evaluated module."""
    torch.manual_seed(42)
    num_samples = 32
    latent_dim = 4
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
        hidden_dim=8,
        epochs=3,
        batch_size=16,
        routing_activation="normalized_sigmoid",
    )

    assert isinstance(model, MoEGatingNetwork)
    assert not model.training

    with torch.no_grad():
        p_moe, g = model(z[:4], p[:4])
        assert p_moe.shape == (4, 1)
        assert g.shape == (4, num_experts)
        assert torch.allclose(g.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_save_moe_gate(tmp_path: Path) -> None:
    """Assert save_moe_gate persists state dict and calibration metadata cleanly."""
    model = MoEGatingNetwork(
        latent_dim=4,
        num_experts=3,
        hidden_dim=8,
        dropout_rate=0.1,
        routing_activation="normalized_sigmoid",
    )
    ckpt_path = tmp_path / "checkpoints" / "champion_gate.pt"
    expert_cols = DEFAULT_EXPERT_COLUMNS[:3]
    metrics_def = {"roc_auc": 0.91, "pr_auc": 0.75}
    metrics_opt = {"roc_auc": 0.91, "pr_auc": 0.75, "f1_score": 0.71}

    saved = save_moe_gate(
        model=model,
        checkpoint_path=ckpt_path,
        optimal_threshold=0.34,
        oof_f1=0.69,
        expert_columns=expert_cols,
        metrics_default=metrics_def,
        metrics_optimal=metrics_opt,
        extra_metadata={"active_experts": BASE_EXPERT_MODELS[:3]},
    )

    assert saved == ckpt_path
    assert ckpt_path.exists()

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["optimal_threshold"] == pytest.approx(0.34)
    assert payload["oof_f1"] == pytest.approx(0.69)
    assert payload["expert_columns"] == expert_cols
    assert payload["latent_dim"] == 4
    assert payload["num_experts"] == 3
    assert payload["hidden_dim"] == 8
    assert payload["routing_activation"] == "normalized_sigmoid"
    assert payload["metrics_default"] == metrics_def
    assert payload["metrics_optimal"] == metrics_opt
    assert payload["active_experts"] == BASE_EXPERT_MODELS[:3]
    assert "model_state_dict" in payload


def test_evaluate_oof_matches_evaluate_alias(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert evaluate_oof and evaluate share the exact same CV evaluation path."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
        seed=42,
    )

    mask = (True, True, False, False, True, False, False, False, False, True, True)
    c1 = Chromosome(
        expert_mask=mask,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.05,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    c2 = Chromosome(
        expert_mask=mask,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.05,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    fit_oof = evaluator.evaluate_oof(c1)
    fit_alias = evaluator.evaluate(c2)
    assert fit_oof == pytest.approx(fit_alias)
    assert c1.fitness == fit_oof
    assert c2.fitness == fit_alias


def test_evaluate_test_enforces_invariants_2_3_4_6(
    synthetic_cohort_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    mock_vae_cache: DynamicVAELatentCache,
) -> None:
    """Assert SubExpertGatingEvaluator.evaluate_test enforces Invariants 2, 3, 4, 6."""
    df_train, df_folds, df_oof = synthetic_cohort_data
    rng = np.random.RandomState(99)
    n_test = 20

    test_dict = {f"f_{i}": rng.randn(n_test).astype(np.float32) for i in range(143)}
    test_labels = rng.binomial(1, 0.25, size=n_test).astype(int)
    test_labels[0] = 0
    test_labels[1] = 1
    test_dict["PatientID"] = np.arange(5000, 5000 + n_test)
    test_dict["is_death_3yr"] = test_labels
    df_test = pd.DataFrame(test_dict)

    preds_dict: dict[str, np.ndarray] = {"is_death_3yr": test_labels}
    for col in DEFAULT_TEST_EXPERT_COLUMNS:
        preds_dict[col] = rng.uniform(0.05, 0.95, size=n_test).astype(np.float32)
    df_test_preds = pd.DataFrame(preds_dict)

    orig_test = df_test.copy()
    orig_preds = df_test_preds.copy()

    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=mock_vae_cache,
        epochs=2,
        batch_size=32,
        seed=42,
    )

    active_indices = [0, 1, 7, 9, 10]
    mask = tuple(i in active_indices for i in range(11))
    champion = Chromosome(
        expert_mask=mask,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.05,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    result = evaluator.evaluate_test(champion, df_test, df_test_preds)

    # Invariant 6: Test frames must remain strictly unmodified
    pd.testing.assert_frame_equal(df_test, orig_test)
    pd.testing.assert_frame_equal(df_test_preds, orig_preds)

    # Invariant 2: Routing weights partition of unity & non-negative
    weights = result["test_weights"]
    assert weights.shape == (n_test, len(active_indices))
    assert (weights >= 0.0).all()
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)

    # Invariant 3: Convex bounds and probability clamping
    preds = result["test_predictions"]
    active_test_cols = [DEFAULT_TEST_EXPERT_COLUMNS[i] for i in active_indices]
    p_active_np = df_test_preds[active_test_cols].to_numpy()
    assert np.all(preds >= p_active_np.min(axis=-1) - 1e-4)
    assert np.all(preds <= p_active_np.max(axis=-1) + 1e-4)
    assert np.all((preds >= CLAMP_MIN) & (preds <= CLAMP_MAX))

    # Invariant 6 violations
    with pytest.raises(RuntimeError, match="Invariant 6"):
        evaluator.evaluate_test(champion, df_test.iloc[:-1], df_test_preds)

    with pytest.raises(RuntimeError, match="Invariant 6"):
        evaluator.evaluate_test(
            champion, df_test.drop(columns=["is_death_3yr"]), df_test_preds
        )

    bad_preds = df_test_preds.copy()
    bad_preds["is_death_3yr"] = 1 - bad_preds["is_death_3yr"]
    with pytest.raises(RuntimeError, match="Invariant 6"):
        evaluator.evaluate_test(champion, df_test, bad_preds)

    # Invariant 4 violation if fold isolation is broken after construction
    leaked_folds = df_folds.copy()
    leaked_pid = leaked_folds.loc[leaked_folds["fold"] == 0, "PatientID"].iloc[0]
    first_f1_idx = leaked_folds[leaked_folds["fold"] == 1].index[0]
    leaked_folds.loc[first_f1_idx, "PatientID"] = leaked_pid
    evaluator.df_folds = leaked_folds
    with pytest.raises(RuntimeError, match="Subject leakage detected"):
        evaluator.evaluate_test(champion, df_test, df_test_preds)

    # Restore clean folds and verify zero-expert rejection
    evaluator.df_folds = df_folds
    zero_champ = Chromosome(
        expert_mask=(False,) * 11,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.05,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    with pytest.raises(ValueError, match="0 active experts"):
        evaluator.evaluate_test(zero_champ, df_test, df_test_preds)

    # Direct routing invariant guards (Invariant 2 and Invariant 3)
    with pytest.raises(RuntimeError, match="Invariant 2"):
        SubExpertGatingEvaluator._validate_routing_invariants(
            np.array([[0.3, 0.3]], dtype=np.float32),
            np.array([0.5], dtype=np.float32),
            np.array([[0.4, 0.6]], dtype=np.float32),
        )
    with pytest.raises(RuntimeError, match="Invariant 3"):
        SubExpertGatingEvaluator._validate_routing_invariants(
            np.array([[0.5, 0.5]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([[0.4, 0.6]], dtype=np.float32),
        )
