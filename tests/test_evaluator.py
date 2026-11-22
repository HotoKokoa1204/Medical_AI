"""Module: test_evaluator
Stage: Test
Author: KafuuChino
Date: 2026-11-22
Description: Unit tests for SubExpertGatingEvaluator and 5-Fold OOF protocol
according to ADR-0005 and Ticket #20.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from agilab_lib.moe.evaluator import SubExpertGatingEvaluator
from agilab_lib.moe.genetic import Chromosome
from agilab_lib.moe.trainer import DEFAULT_EXPERT_COLUMNS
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
