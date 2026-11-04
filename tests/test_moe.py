"""Direct Invariant Test Suite for Tabular Mixture-of-Experts Architecture.

Implements and verifies all 6 mathematical invariants and contracts defined in
GitHub Issue #11 and ADR-0003:
- Invariant 1: VAE Latent Dimensionality & Reconstruction
- Invariant 2: Gate Softmax Partition of Unity
- Invariant 3: Convex Probability Bounds
- Invariant 4: Zero Patient Leakage
- Invariant 5: Numerical Stability under Extreme Inputs
- Invariant 6: Test Set Non-Contamination & Shape Conformity
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest
import torch

from agilab_lib.moe.evaluator import (
    BASE_EXPERT_MODELS,
    DEFAULT_TEST_EXPERT_COLUMNS,
    evaluate_moe_on_test_set,
)
from agilab_lib.moe.gating import (
    CLAMP_MAX,
    CLAMP_MIN,
    MoEGatingNetwork,
    compute_moe_loss,
)
from agilab_lib.moe.trainer import resolve_path, verify_zero_patient_leakage
from agilab_lib.moe.vae import TabularVAE


def test_invariant_1_vae_latent_dimensionality_and_reconstruction() -> None:
    """Invariant 1: Verify shape contracts and deterministic gradient-free encoding.

    Contracts:
        - (batch, 143) -> (batch, 32) latent mu/logvar and (batch, 143) reconstruction.
        - .encode(x) produces detached (batch, 32) tensor without gradients.
        - Repeated .encode(x) invocations yield identical deterministic outputs.
    """
    batch_size = 16
    input_dim = 143
    latent_dim = 32
    hidden_dim = 64

    vae = TabularVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout_rate=0.1,
    )
    x = torch.randn(batch_size, input_dim)

    # 1. Forward pass shapes
    x_recon, mu, logvar = vae(x)
    assert x_recon.shape == (batch_size, input_dim), (
        f"Expected reconstructed shape {(batch_size, input_dim)}, got {x_recon.shape}"
    )
    assert mu.shape == (batch_size, latent_dim), (
        f"Expected latent mean shape {(batch_size, latent_dim)}, got {mu.shape}"
    )
    assert logvar.shape == (batch_size, latent_dim), (
        f"Expected logvar shape {(batch_size, latent_dim)}, got {logvar.shape}"
    )

    # 2. Deterministic gradient-free encoding
    x_grad = torch.randn(batch_size, input_dim, requires_grad=True)
    z = vae.encode(x_grad)

    assert z.shape == (batch_size, latent_dim)
    assert not z.requires_grad, (
        "Encoded latent representation must not require gradients"
    )
    assert z.grad_fn is None, "Encoded latent representation must not have grad_fn"

    # Determinism across repeated calls
    z_repeat = vae.encode(x_grad)
    assert torch.equal(z, z_repeat), "Repeated encode(x) calls must be deterministic"


def test_invariant_2_gate_softmax_partition_of_unity() -> None:
    """Invariant 2: Assert gating weights sum to 1.0 +- 1e-5 and are non-negative.

    Ensures that for arbitrary input batches, output routing weights g(z, p)
    form a valid probability distribution on the 10-simplex Delta^10.
    """
    gate = MoEGatingNetwork(
        latent_dim=32, num_experts=11, hidden_dim=64, dropout_rate=0.15
    )
    gate.eval()

    for batch_size in [1, 5, 32, 128]:
        z = torch.randn(batch_size, 32)
        p = torch.rand(batch_size, 11)

        g = gate.compute_gating_weights(z, p)

        # Non-negativity
        assert (g >= 0.0).all(), (
            f"Gating weights contain negative values for batch {batch_size}"
        )

        # Partition of unity: sum_i g_i = 1.0 +- 1e-5
        sums = g.sum(dim=-1)
        expected = torch.ones(batch_size)
        assert torch.allclose(sums, expected, atol=1e-5), (
            f"Gating weights sum deviated from 1.0: {sums}"
        )


def test_invariant_3_convex_probability_bounds() -> None:
    """Invariant 3: Assert fused MoE prediction lies within clamped expert bounds.

    Asserts min(p_clamped) <= p_moe <= max(p_clamped) for every individual sample,
    guaranteeing strict convex combination bounds.
    """
    gate = MoEGatingNetwork(latent_dim=32, num_experts=11, hidden_dim=64)
    gate.eval()

    batch_size = 64
    z = torch.randn(batch_size, 32)
    p = torch.rand(batch_size, 11)

    p_moe, _ = gate(z, p)
    p_clamped = torch.clamp(p, min=CLAMP_MIN, max=CLAMP_MAX)

    min_bounds = p_clamped.min(dim=-1, keepdim=True).values
    max_bounds = p_clamped.max(dim=-1, keepdim=True).values

    assert (p_moe >= min_bounds - 1e-6).all(), (
        f"p_moe fell below minimum clamped expert bound by "
        f"{(min_bounds - p_moe).max().item()}"
    )
    assert (p_moe <= max_bounds + 1e-6).all(), (
        f"p_moe exceeded maximum clamped expert bound by "
        f"{(p_moe - max_bounds).max().item()}"
    )
    assert (p_moe >= 0.0).all() and (p_moe <= 1.0).all(), (
        "p_moe violated valid probability interval [0, 1]"
    )


def test_invariant_4_zero_patient_leakage() -> None:
    """Invariant 4: Assert zero patient identity intersection across 5 CV folds.

    Tests that train_cv_folds.csv strictly enforces subject-level isolation
    with empty intersection of unique patient IDs between train and validation splits.
    Also verifies that intentional leakage raises a RuntimeError.
    """
    folds_path = resolve_path("data/processed/train_cv_folds.csv")
    assert folds_path.exists(), f"CV folds file not found at {folds_path}"

    df_folds = pd.read_csv(folds_path)
    verify_zero_patient_leakage(
        df_folds, n_splits=5, patient_col="PatientID", fold_col="fold"
    )

    # Explicitly verify fold pair disjointness
    for fold in range(5):
        val_patients = set(df_folds[df_folds["fold"] == fold]["PatientID"])
        train_patients = set(df_folds[df_folds["fold"] != fold]["PatientID"])
        intersection = val_patients.intersection(train_patients)
        assert len(intersection) == 0, (
            f"Invariant 4 violation: Fold {fold} has {len(intersection)} "
            f"leaking patients: {list(intersection)[:5]}"
        )

    # Assert intentional leakage raises RuntimeError
    df_leaked = df_folds.copy()
    patient_to_leak = df_folds["PatientID"].iloc[0]
    leaked_row = df_folds[df_folds["PatientID"] == patient_to_leak].iloc[0].copy()
    leaked_row["fold"] = (int(leaked_row["fold"]) + 1) % 5
    df_leaked = pd.concat([df_leaked, pd.DataFrame([leaked_row])], ignore_index=True)

    with pytest.raises(RuntimeError, match="Subject leakage detected"):
        verify_zero_patient_leakage(
            df_leaked, n_splits=5, patient_col="PatientID", fold_col="fold"
        )


def test_invariant_5_numerical_stability_extreme_inputs() -> None:
    """Invariant 5: Assert numerical stability under degenerate and extreme inputs.

    Tests that degenerate probability vectors (0.0, 1.0) and extreme latents
    produce NO NaN and NO inf in gating weights, fused output, loss, or
    backward gradients.
    """
    gate = MoEGatingNetwork(
        latent_dim=32, num_experts=11, hidden_dim=64, dropout_rate=0.15
    )
    gate.train()

    # Degenerate cases: all 0.0, all 1.0, alternating 0.0/1.0, and extreme values
    extreme_p = torch.tensor(
        [
            [0.0] * 11,
            [1.0] * 11,
            [0.0, 1.0] * 5 + [0.0],
            [1.0, 0.0] * 5 + [1.0],
            [1e-8] * 11,
            [1.0 - 1e-8] * 11,
        ],
        dtype=torch.float32,
    )
    extreme_z = torch.tensor(
        [
            [-100.0] * 32,
            [100.0] * 32,
            [-10.0, 10.0] * 16,
            [10.0, -10.0] * 16,
            [0.0] * 32,
            [50.0] * 32,
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [[0.0], [1.0], [1.0], [0.0], [0.0], [1.0]], dtype=torch.float32
    )

    p_moe, g = gate(extreme_z, extreme_p)

    # Check forward outputs are finite
    assert torch.isfinite(g).all(), (
        "Gating weights contain NaN or inf under extreme inputs"
    )
    assert torch.isfinite(p_moe).all(), (
        "Fused prediction contains NaN or inf under extreme inputs"
    )

    # Compute loss and verify finiteness
    loss = compute_moe_loss(p_moe, targets)
    assert torch.isfinite(loss), f"Loss computed as NaN or inf: {loss.item()}"

    # Verify backward gradient flow has no NaN or inf
    loss.backward()
    for name, param in gate.named_parameters():
        assert param.grad is not None, f"Gradient is None for parameter {name}"
        assert torch.isfinite(param.grad).all(), (
            f"Gradient contains NaN or inf for parameter {name}"
        )


def test_invariant_6_test_set_non_contamination(tmp_path: Path) -> None:
    """Invariant 6: Assert test set non-contamination and shape conformity.

    Verifies:
        1. Test features (N=1,112) and labels are untouched during inference.
        2. Output test predictions DataFrame has exactly N=1,112 rows.
        3. Predicted probabilities strictly lie within [0.0, 1.0].
        4. Softmax routing weights sum to 1.0 and are non-negative.
        5. Prediction satisfies convex bounds against clamped expert predictions.
    """
    test_path = resolve_path("data/processed/test_uncurated_rolling_3yr.parquet")
    preds_path = resolve_path("data/processed/model_predictions_test.parquet")

    if test_path.exists() and preds_path.exists():
        df_test = pd.read_parquet(test_path)
        df_preds = pd.read_parquet(preds_path)
    else:
        # Synthetic fallback conforming to exact specification
        rng = np.random.RandomState(42)
        n_samples = 1112
        n_features = 143
        feat_cols = [f"feat_{i}" for i in range(n_features)]
        feat_data = rng.randn(n_samples, n_features).astype(np.float32)
        labels = rng.binomial(n=1, p=0.18, size=n_samples).astype(int)

        test_dict = {col: feat_data[:, idx] for idx, col in enumerate(feat_cols)}
        test_dict["is_death_3yr"] = labels
        df_test = pd.DataFrame(test_dict)

        preds_dict: dict[str, Sequence[float] | Sequence[int]] = {
            "is_death_3yr": labels
        }
        for col in DEFAULT_TEST_EXPERT_COLUMNS:
            preds_dict[col] = rng.uniform(0.01, 0.99, size=n_samples).astype(np.float32)
        df_preds = pd.DataFrame(preds_dict)

    original_test = df_test.copy()
    original_preds = df_preds.copy()

    vae = TabularVAE(input_dim=143, latent_dim=32, hidden_dim=64)
    gate = MoEGatingNetwork(latent_dim=32, num_experts=11, hidden_dim=64)
    vae.eval()
    gate.eval()

    out_file = tmp_path / "moe_predictions_test.parquet"
    result_df = evaluate_moe_on_test_set(
        test_df=df_test,
        model_predictions_test_df=df_preds,
        vae=vae,
        gate=gate,
        output_test_path=str(out_file),
        mirror_to_agilab=False,
    )

    # 1. Non-contamination checks
    assert df_test.equals(original_test), "Test features were modified during inference"
    assert df_preds.equals(original_preds), (
        "Baseline test predictions were modified during inference"
    )

    # 2. Shape conformity: exactly N=1,112 rows
    assert len(result_df) == 1112, f"Expected exactly 1112 rows, got {len(result_df)}"

    # 3. Probability bounds [0, 1]
    moe_probs = result_df["moe_prob"].to_numpy()
    assert (moe_probs >= 0.0).all() and (moe_probs <= 1.0).all(), (
        "Predicted probabilities violate [0, 1] bounds"
    )

    # 4. Gating weight partition of unity and non-negativity
    weight_cols = [f"moe_weight_{m}" for m in BASE_EXPERT_MODELS]
    weights = result_df[weight_cols].to_numpy()
    assert (weights >= 0.0).all(), "Gating weights contain negative values"
    weight_sums = weights.sum(axis=1)
    assert np.allclose(weight_sums, 1.0, atol=1e-5), (
        f"Gating weights do not sum to 1.0 +- 1e-5: "
        f"min={weight_sums.min()}, max={weight_sums.max()}"
    )

    # 5. Convex combination bounds
    expert_probs = df_preds[DEFAULT_TEST_EXPERT_COLUMNS].to_numpy()
    expert_clamped = np.clip(expert_probs, CLAMP_MIN, CLAMP_MAX)
    min_exp = expert_clamped.min(axis=1)
    max_exp = expert_clamped.max(axis=1)
    assert (moe_probs >= min_exp - 1e-5).all(), "moe_prob fell below clamped min expert"
    assert (moe_probs <= max_exp + 1e-5).all(), "moe_prob exceeded clamped max expert"
