"""Module: test_vae_cache
Stage: Test
Author: KafuuChino
Date: 2026-11-22
Description: Unit tests for dynamic on-demand VAE latent cache, zero-compute
memory retrieval, checkpoint persistence, and anti-leakage invariants.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from agilab_lib.moe.vae import TabularVAE
from agilab_lib.moe.vae_cache import (
    EXCLUDED_TABULAR_COLUMNS,
    DynamicVAELatentCache,
)


@pytest.fixture
def synthetic_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic train and test DataFrames with mixed features."""
    rng = np.random.default_rng(42)
    n_train = 64
    n_test = 32
    num_cont = 10
    num_bin = 15

    cont_cols = [f"c_{i}" for i in range(num_cont)]
    bin_cols = [f"b_{i}" for i in range(num_bin)]
    feature_cols = cont_cols + bin_cols

    # Train DataFrame
    train_cont = rng.standard_normal(size=(n_train, num_cont)).astype(np.float32)
    train_bin = rng.integers(0, 2, size=(n_train, num_bin)).astype(np.float32)
    df_train = pd.DataFrame(
        np.hstack([train_cont, train_bin]),
        columns=feature_cols,
    )
    df_train["PatientID"] = [f"PID_{i}" for i in range(n_train)]
    df_train["index_date"] = "2020-01-01"
    df_train["First_HD_date"] = "2019-01-01"
    df_train["year"] = 2020
    df_train["fold"] = rng.integers(0, 5, size=n_train)
    df_train["is_death_3yr"] = rng.integers(0, 2, size=n_train)
    df_train["is_death"] = df_train["is_death_3yr"]

    # Test DataFrame (independent patient cohort)
    test_cont = rng.standard_normal(size=(n_test, num_cont)).astype(np.float32)
    test_bin = rng.integers(0, 2, size=(n_test, num_bin)).astype(np.float32)
    df_test = pd.DataFrame(
        np.hstack([test_cont, test_bin]),
        columns=feature_cols,
    )
    df_test["PatientID"] = [f"PID_{n_train + i}" for i in range(n_test)]
    df_test["index_date"] = "2021-01-01"
    df_test["First_HD_date"] = "2020-01-01"
    df_test["year"] = 2021
    df_test["is_death_3yr"] = rng.integers(0, 2, size=n_test)
    df_test["is_death"] = df_test["is_death_3yr"]

    return df_train, df_test


def test_excluded_tabular_columns() -> None:
    """Assert EXCLUDED_TABULAR_COLUMNS contains mandatory quarantine fields."""
    mandatory = {
        "PatientID",
        "index_date",
        "First_HD_date",
        "year",
        "fold",
        "is_death_3yr",
        "is_death",
    }
    assert mandatory.issubset(set(EXCLUDED_TABULAR_COLUMNS))


def test_cache_initialization(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert initialization separates features, detects types, and isolates targets."""
    df_train, df_test = synthetic_cohorts
    ckpt_dir = tmp_path / "checkpoints"

    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        epochs=2,
        batch_size=16,
    )

    # 10 continuous + 15 binary = 25 raw features
    assert len(cache.feature_cols) == 25
    assert cache.input_dim == 25
    assert len(cache.continuous_indices) == 10
    assert len(cache.binary_indices) == 15

    # Quarantined columns must never be present in feature_cols
    for col in EXCLUDED_TABULAR_COLUMNS:
        assert col not in cache.feature_cols

    assert ckpt_dir.exists()


def test_cache_missing_feature_column_in_test_raises(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert error is raised when test_df is missing required feature columns."""
    df_train, df_test = synthetic_cohorts
    df_test_corrupted = df_test.drop(columns=["c_0"])

    with pytest.raises(ValueError, match="missing .* required feature columns"):
        DynamicVAELatentCache(
            train_df=df_train,
            test_df=df_test_corrupted,
            checkpoint_dir=tmp_path / "checkpoints",
            device="cpu",
        )


def test_get_latents_on_demand_training_and_shapes(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert on-demand VAE fitting produces correct shapes, files, and tensors."""
    df_train, df_test = synthetic_cohorts
    ckpt_dir = tmp_path / "checkpoints"

    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        epochs=3,
        batch_size=16,
        hidden_dim=32,
    )

    latent_dim = 4
    z_train, z_test = cache.get_latents(latent_dim)

    # Output tensor shape assertions
    assert z_train.shape == (len(df_train), latent_dim)
    assert z_test.shape == (len(df_test), latent_dim)

    # Invariants: detached without gradients, finite values
    assert not z_train.requires_grad
    assert not z_test.requires_grad
    assert torch.isfinite(z_train).all()
    assert torch.isfinite(z_test).all()

    # On-disk checkpoint persistence assertion
    expected_ckpt = ckpt_dir / f"tabular_vae_{latent_dim}d.pt"
    assert expected_ckpt.exists()


def test_get_latents_memory_cache_hit_zero_compute(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert repeated get_latents calls return exact object references in 0 ms."""
    df_train, df_test = synthetic_cohorts
    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=tmp_path / "checkpoints",
        device="cpu",
        epochs=2,
        batch_size=16,
    )

    latent_dim = 6
    z_tr_1, z_te_1 = cache.get_latents(latent_dim)

    # Second call should be a cache hit returning identical tensor instances
    start_time = time.perf_counter()
    z_tr_2, z_te_2 = cache.get_latents(latent_dim)
    duration_sec = time.perf_counter() - start_time

    assert z_tr_1 is z_tr_2
    assert z_te_1 is z_te_2
    assert duration_sec < 0.01, f"Cache retrieval took {duration_sec}s, expected < 10ms"
    assert cache.is_cached_in_memory(latent_dim)


def test_get_latents_load_from_disk_checkpoint(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert fresh cache loads existing on-disk checkpoint without retraining."""
    df_train, df_test = synthetic_cohorts
    ckpt_dir = tmp_path / "checkpoints"

    cache_1 = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        epochs=2,
        batch_size=16,
    )

    latent_dim = 8
    z_tr_1, z_te_1 = cache_1.get_latents(latent_dim)

    ckpt_file = ckpt_dir / f"tabular_vae_{latent_dim}d.pt"
    assert ckpt_file.exists()
    initial_mtime = ckpt_file.stat().st_mtime

    # Instantiate a second fresh cache with empty in-memory cache
    cache_2 = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        epochs=10,  # Different epochs to verify checkpoint loading
    )

    assert not cache_2.is_cached_in_memory(latent_dim)
    assert cache_2.is_cached_on_disk(latent_dim)

    z_tr_2, z_te_2 = cache_2.get_latents(latent_dim)

    # Checkpoint file should not have been overwritten
    assert ckpt_file.stat().st_mtime == initial_mtime

    # Output representations must be identical (deterministic encoder evaluation)
    assert torch.allclose(z_tr_1, z_tr_2, atol=1e-5)
    assert torch.allclose(z_te_1, z_te_2, atol=1e-5)
    assert cache_2.is_cached_in_memory(latent_dim)


def test_multiple_latent_dimensions_independence(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert cache independently manages multiple latent dimensions."""
    df_train, df_test = synthetic_cohorts
    ckpt_dir = tmp_path / "checkpoints"

    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        epochs=2,
        batch_size=16,
    )

    dims = [2, 4, 8]
    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for d in dims:
        z_tr, z_te = cache.get_latents(d)
        assert z_tr.shape == (len(df_train), d)
        assert z_te.shape == (len(df_test), d)
        assert (ckpt_dir / f"tabular_vae_{d}d.pt").exists()
        results[d] = (z_tr, z_te)

    # Verify each dimension maintains its distinct tensor
    assert results[2][0].shape[1] == 2
    assert results[4][0].shape[1] == 4
    assert results[8][0].shape[1] == 8


def test_clear_memory_cache(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert clear_memory_cache clears RAM but preserves disk checkpoints."""
    df_train, df_test = synthetic_cohorts
    ckpt_dir = tmp_path / "checkpoints"

    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        epochs=2,
        batch_size=16,
    )

    latent_dim = 4
    cache.get_latents(latent_dim)
    assert cache.is_cached_in_memory(latent_dim)
    assert cache.is_cached_on_disk(latent_dim)

    cache.clear_memory_cache()
    assert not cache.is_cached_in_memory(latent_dim)
    assert cache.is_cached_on_disk(latent_dim)

    # Reloading loads from disk
    z_tr, z_te = cache.get_latents(latent_dim)
    assert z_tr.shape == (len(df_train), latent_dim)
    assert cache.is_cached_in_memory(latent_dim)


def test_invalid_latent_dim_raises(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert ValueError is raised for non-positive latent dimensions."""
    df_train, df_test = synthetic_cohorts
    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=tmp_path / "checkpoints",
        device="cpu",
    )

    with pytest.raises(ValueError, match="latent_dim must be a positive integer"):
        cache.get_latents(0)

    with pytest.raises(ValueError, match="latent_dim must be a positive integer"):
        cache.get_latents(-5)


def test_get_model(
    synthetic_cohorts: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Assert get_model returns the trained/loaded TabularVAE instance."""
    df_train, df_test = synthetic_cohorts
    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=tmp_path / "checkpoints",
        device="cpu",
        epochs=2,
        batch_size=16,
    )

    model = cache.get_model(5)
    assert isinstance(model, TabularVAE)
    assert model.latent_dim == 5
    assert not model.training


def test_cache_with_real_cohort_data(tmp_path: Path) -> None:
    """Assert DynamicVAELatentCache operates on real cohort parquet files."""
    train_path = Path("data/processed/train_cleaned_rolling_3yr.parquet")
    test_path = Path("data/processed/test_uncurated_rolling_3yr.parquet")

    if not train_path.exists() or not test_path.exists():
        pytest.skip("Real cohort parquet files not available in working directory")

    df_train = pd.read_parquet(train_path)
    df_test = pd.read_parquet(test_path)

    cache = DynamicVAELatentCache(
        train_df=df_train,
        test_df=df_test,
        checkpoint_dir=tmp_path / "checkpoints",
        device="cpu",
        epochs=1,
        batch_size=256,
    )

    assert len(cache.feature_cols) == 143
    assert cache.input_dim == 143

    z_train, z_test = cache.get_latents(4)
    assert z_train.shape == (4029, 4)
    assert z_test.shape == (1112, 4)
    assert not z_train.requires_grad
    assert not z_test.requires_grad
