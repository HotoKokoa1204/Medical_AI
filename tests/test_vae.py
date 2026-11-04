"""Module: test_vae
Stage: Test
Author: KafuuChino
Date: 2026-11-04
Description: Unit tests for Tabular VAE representation learning architecture,
loss computation, feature identification, and checkpointing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agilab_lib.moe.vae import (
    TabularVAE,
    compute_vae_loss,
    identify_feature_types,
    load_tabular_vae,
    train_tabular_vae,
)


def test_vae_forward_shapes() -> None:
    """Assert Invariant 1: (batch, 143) produces (batch, 32) latent and recon."""
    batch_size = 16
    input_dim = 143
    latent_dim = 32
    hidden_dim = 64

    model = TabularVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout_rate=0.1,
    )
    x = torch.randn(batch_size, input_dim)

    x_recon, mu, logvar = model(x)

    assert x_recon.shape == (batch_size, input_dim)
    assert mu.shape == (batch_size, latent_dim)
    assert logvar.shape == (batch_size, latent_dim)


def test_vae_deterministic_encode_without_gradients() -> None:
    """Assert Invariant 1b: extraction encode(x) returns mu without gradients."""
    batch_size = 8
    input_dim = 143
    latent_dim = 32

    model = TabularVAE(input_dim=input_dim, latent_dim=latent_dim)
    x = torch.randn(batch_size, input_dim, requires_grad=True)

    latent = model.encode(x)

    assert latent.shape == (batch_size, latent_dim)
    assert not latent.requires_grad
    assert latent.grad_fn is None

    # Determinism assertion: repeated invocations yield identical results
    latent_second = model.encode(x)
    assert torch.equal(latent, latent_second)


def test_reparameterize_trick_gradient_flow() -> None:
    """Assert reparameterize trick has expected shape and gradient flow."""
    model = TabularVAE(input_dim=143, latent_dim=32)
    mu = torch.randn(8, 32, requires_grad=True)
    logvar = torch.randn(8, 32, requires_grad=True)

    z = model.reparameterize(mu, logvar)

    assert z.shape == (8, 32)
    loss = z.sum()
    loss.backward()

    assert mu.grad is not None
    assert logvar.grad is not None
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(logvar.grad).all()


def test_elbo_loss_properties() -> None:
    """Assert ELBO loss produces non-negative, finite loss and valid gradients."""
    batch_size = 8
    input_dim = 143
    num_cont = 51
    num_bin = 92
    continuous_indices = list(range(num_cont))
    binary_indices = list(range(num_cont, input_dim))

    model = TabularVAE(input_dim=input_dim, latent_dim=32, hidden_dim=64)

    # Synthetic mixed feature tensor: continuous (standard normal) + binary ({0, 1})
    x_cont = torch.randn(batch_size, num_cont)
    x_bin = torch.randint(0, 2, (batch_size, num_bin)).float()
    x = torch.cat([x_cont, x_bin], dim=-1)

    x_recon, mu, logvar = model(x)
    loss, loss_dict = compute_vae_loss(
        x=x,
        x_recon=x_recon,
        mu=mu,
        logvar=logvar,
        continuous_indices=continuous_indices,
        binary_indices=binary_indices,
        beta=0.01,
    )

    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    assert "loss" in loss_dict
    assert "recon_loss" in loss_dict
    assert "mse_loss" in loss_dict
    assert "bce_loss" in loss_dict
    assert "kl_loss" in loss_dict
    assert all(np.isfinite(v) for v in loss_dict.values())
    assert all(v >= 0.0 for v in loss_dict.values())

    loss.backward()
    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_identify_feature_types() -> None:
    """Assert identify_feature_types accurately partitions feature types."""
    data = {
        "cont_1": [1.2, -0.5, 3.4, 0.0],
        "cont_2": [10.0, 20.0, 30.0, 40.0],
        "bin_1": [0, 1, 0, 1],
        "bin_2": [1.0, 0.0, 1.0, 0.0],
        "bin_3": [0, 0, 0, 0],
        "meta_label": [1, 0, 1, 0],
    }
    df = pd.DataFrame(data)
    feature_cols = ["cont_1", "cont_2", "bin_1", "bin_2", "bin_3"]

    cont_idx, bin_idx = identify_feature_types(df, feature_cols)

    assert cont_idx == [0, 1]
    assert bin_idx == [2, 3, 4]
    assert len(cont_idx) + len(bin_idx) == len(feature_cols)
    assert set(cont_idx).isdisjoint(set(bin_idx))


def test_train_tabular_vae_pipeline(tmp_path: Path) -> None:
    """Assert train_tabular_vae trains, tracks metrics, and saves checkpoint."""
    num_samples = 64
    num_cont = 51
    num_bin = 92
    feature_cols = [f"c_{i}" for i in range(num_cont)] + [
        f"b_{j}" for j in range(num_bin)
    ]

    rng = np.random.default_rng(42)
    cont_vals = rng.standard_normal(size=(num_samples, num_cont))
    bin_vals = rng.integers(0, 2, size=(num_samples, num_bin))

    df = pd.DataFrame(
        np.hstack([cont_vals, bin_vals]),
        columns=feature_cols,
    )
    df["is_death_3yr"] = rng.integers(0, 2, size=num_samples)
    df["fold"] = rng.integers(0, 5, size=num_samples)

    temp_data_path = tmp_path / "mock_train.parquet"
    df.to_parquet(temp_data_path)

    checkpoint_file = tmp_path / "checkpoints" / "tabular_vae.pt"

    epochs = 3
    model, history = train_tabular_vae(
        data_path=str(temp_data_path),
        checkpoint_path=str(checkpoint_file),
        epochs=epochs,
        batch_size=16,
        lr=1e-3,
        seed=42,
    )

    assert isinstance(model, TabularVAE)
    assert checkpoint_file.exists()
    assert len(history["loss"]) == epochs
    assert history["loss"][-1] < history["loss"][0]

    # Test roundtrip checkpoint loading
    loaded_model = load_tabular_vae(checkpoint_path=str(checkpoint_file), input_dim=143)
    x_test = torch.tensor(df[feature_cols].values[:4].astype(np.float32))

    orig_z = model.encode(x_test)
    loaded_z = loaded_model.encode(x_test)
    assert torch.allclose(orig_z, loaded_z, atol=1e-6)


def test_excluded_columns_definition() -> None:
    """Assert EXCLUDED_COLUMNS contains the quarantined metadata and target columns."""
    from agilab_lib.moe.vae import EXCLUDED_COLUMNS

    required = {"record_id", "PatientID", "year", "fold", "is_death_3yr", "is_death"}
    assert required.issubset(set(EXCLUDED_COLUMNS))
