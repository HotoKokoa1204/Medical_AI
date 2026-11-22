"""Module: trainer
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: 5-Fold Stratified Group Cross-Validation Meta-Training, Out-of-Fold
(OOF) prediction generation, optimal decision threshold calibration, and full-cohort
MoE Gating Network persistence according to ADR-0003 and Ticket #14.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any, Sequence, TypedDict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from agilab_lib.modeling import calculate_metrics, find_optimal_threshold
from agilab_lib.moe.gating import MoEGatingNetwork, compute_moe_loss
from agilab_lib.moe.vae import EXCLUDED_COLUMNS, TabularVAE, load_tabular_vae

logger = logging.getLogger(__name__)

# Canonical 11 baseline expert probability columns in fixed order
DEFAULT_EXPERT_COLUMNS: list[str] = [
    "logistic_regression_oof_prob",
    "knn_oof_prob",
    "gaussiannb_oof_prob",
    "decision_tree_oof_prob",
    "random_forest_oof_prob",
    "extra_trees_oof_prob",
    "adaboost_oof_prob",
    "gradient_boosting_oof_prob",
    "xgboost_oof_prob",
    "catboost_oof_prob",
    "svm_oof_prob",
]

# Quarantined metadata and target columns excluded from tabular VAE encoding
EXCLUDED_TABULAR_COLUMNS: tuple[str, ...] = EXCLUDED_COLUMNS


def resolve_path(path: str | Path) -> Path:
    """Resolve file path against current working directory or project root.

    Args:
        path: Relative or absolute path string or Path object.

    Returns:
        Resolved existing Path object or candidate path relative to cwd.
    """
    p = Path(path)
    if p.is_absolute() and p.exists():
        return p

    # 1. Direct relative to current working directory
    cwd_path = Path.cwd() / p
    if cwd_path.exists():
        return cwd_path

    # 2. Relative to project root (3 levels above src/agilab_lib/moe)
    project_root = Path(__file__).resolve().parents[3]
    project_path = project_root / p
    if project_path.exists():
        return project_path

    return cwd_path


def verify_zero_patient_leakage(
    df_folds: pd.DataFrame,
    n_splits: int = 5,
    patient_col: str = "PatientID",
    fold_col: str = "fold",
) -> None:
    """Assert Invariant 4: Zero patient identity leakage across cross-validation folds.

    Verifies that the set intersection of unique patient identifiers between
    the training split and validation split is empty for each fold partition.

    Args:
        df_folds: DataFrame containing patient identifiers and fold assignments.
        n_splits: Number of cross-validation folds (default 5).
        patient_col: Column name identifying unique patients (default 'PatientID').
        fold_col: Column name identifying fold partitions (default 'fold').

    Raises:
        RuntimeError: If any patient appears in both training and validation splits
            for any fold partition.
    """
    for fold_idx in range(n_splits):
        train_mask = df_folds[fold_col] != fold_idx
        val_mask = df_folds[fold_col] == fold_idx

        train_patients = set(df_folds.loc[train_mask, patient_col].unique())
        val_patients = set(df_folds.loc[val_mask, patient_col].unique())

        overlap = train_patients.intersection(val_patients)
        if len(overlap) > 0:
            raise RuntimeError(
                f"Subject leakage detected in fold {fold_idx}: "
                f"{len(overlap)} overlapping patients (Invariant 4 violation)."
            )


def extract_latent_representations(
    df: pd.DataFrame,
    vae: TabularVAE,
    feature_cols: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    batch_size: int = 256,
) -> torch.Tensor:
    """Extract deterministic latent representations Z from tabular features using VAE.

    Disables dropout and gradient computation, setting the VAE encoder to
    evaluation mode to extract 32-dimensional latent representations without
    gradient interference (ADR-0003).

    Args:
        df: Input DataFrame containing patient tabular features.
        vae: Pretrained TabularVAE model instance.
        feature_cols: Optional sequence of explicit feature column names. If None,
            automatically excludes EXCLUDED_TABULAR_COLUMNS.
        device: PyTorch device for extraction (default auto-detect).
        batch_size: Batch size for batched inference (default 256).

    Returns:
        Detached float32 Tensor of shape (N, latent_dim) containing embeddings Z.
    """
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in EXCLUDED_TABULAR_COLUMNS]

    feature_data = df[list(feature_cols)].to_numpy(dtype=np.float32)
    x_tensor = torch.tensor(feature_data, dtype=torch.float32)

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    vae = vae.to(target_device)
    vae.eval()

    latent_batches: list[torch.Tensor] = []
    num_samples = len(x_tensor)

    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            batch = x_tensor[start_idx : start_idx + batch_size].to(target_device)
            z_batch = vae.encode(batch)
            latent_batches.append(z_batch.cpu())

    return torch.cat(latent_batches, dim=0)


def extract_expert_probabilities(
    df_oof: pd.DataFrame,
    expert_cols: Sequence[str] | None = None,
) -> torch.Tensor:
    """Extract expert probability matrix P in fixed canonical baseline order.

    Args:
        df_oof: DataFrame containing baseline model out-of-fold probability predictions.
        expert_cols: Optional ordered list of expert probability column names.
            Defaults to DEFAULT_EXPERT_COLUMNS.

    Returns:
        Float32 Tensor of shape (N, num_experts) containing probability predictions.

    Raises:
        ValueError: If any required expert column is missing from df_oof.
    """
    cols = list(expert_cols if expert_cols is not None else DEFAULT_EXPERT_COLUMNS)
    missing = [c for c in cols if c not in df_oof.columns]
    if missing:
        raise ValueError(f"Missing required expert probability columns: {missing}")

    p_data = df_oof[cols].to_numpy(dtype=np.float32)
    return torch.tensor(p_data, dtype=torch.float32)


def train_single_gating_network(
    z_train: torch.Tensor,
    p_train: torch.Tensor,
    y_train: torch.Tensor,
    latent_dim: int = 32,
    num_experts: int = 11,
    hidden_dim: int = 64,
    dropout_rate: float = 0.15,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    routing_activation: str = "softmax",
    device: str | torch.device | None = None,
    seed: int = 42,
) -> MoEGatingNetwork:
    """Train a single MoEGatingNetwork on specified latent and probability inputs.

    Args:
        z_train: Latent representation tensor of shape (N_train, latent_dim).
        p_train: Base expert probabilities tensor of shape (N_train, num_experts).
        y_train: Target label tensor of shape (N_train, 1) or (N_train,).
        latent_dim: Dimension of latent space Z (default 32).
        num_experts: Number of base expert models (default 11).
        hidden_dim: Hidden dimension of gating network (default 64).
        dropout_rate: Dropout regularization rate (default 0.15).
        epochs: Number of training epochs (default 40).
        batch_size: Mini-batch size for Adam optimizer (default 64).
        lr: Learning rate for Adam optimizer (default 1e-3).
        weight_decay: L2 regularization penalty (default 1e-4).
        device: Device to train on (default auto-detect).
        seed: Random seed for reproducibility (default 42).

    Returns:
        Fitted MoEGatingNetwork module set to eval mode.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model = MoEGatingNetwork(
        latent_dim=latent_dim,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
        routing_activation=routing_activation,
    )
    model.to(target_device)

    dataset = TensorDataset(z_train, p_train, y_train.float().view(-1, 1))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    for _epoch in range(epochs):
        model.train()
        for z_b, p_b, y_b in loader:
            z_b = z_b.to(target_device)
            p_b = p_b.to(target_device)
            y_b = y_b.to(target_device)

            optimizer.zero_grad()
            p_moe, _ = model(z_b, p_b)
            loss = compute_moe_loss(p_moe, y_b)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


class MoETrainingResult(TypedDict):
    """Structured container for 5-fold CV MoE training results."""

    oof_predictions_df: pd.DataFrame
    final_model: MoEGatingNetwork
    optimal_threshold: float
    oof_f1: float
    metrics_default: dict[str, float]
    metrics_optimal: dict[str, float]


def train_moe_cv_and_gate(
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    vae: TabularVAE,
    expert_cols: Sequence[str] | None = None,
    latent_dim: int = 32,
    hidden_dim: int = 64,
    dropout_rate: float = 0.15,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    n_splits: int = 5,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> MoETrainingResult:
    """Execute 5-fold stratified group CV gate training and fit final full cohort gate.

    Enforces zero patient leakage (Invariant 4), generates full OOF predictions
    and gating weights, calibrates the optimal decision threshold T*, and
    fits a final gate network across all training records.

    Args:
        train_df: Training cohort DataFrame with 143 raw features.
        folds_df: Cross-validation fold partitions with 'fold' and 'PatientID'.
        oof_df: Out-of-fold probability predictions from baseline models.
        vae: Pretrained TabularVAE representation model.
        expert_cols: Sequence of expert probability column names.
        latent_dim: Latent representation dimensionality (default 32).
        hidden_dim: Gating backbone hidden dimension (default 64).
        dropout_rate: Dropout regularization rate (default 0.15).
        epochs: Training epochs per fold and for final refit (default 40).
        batch_size: Batch size for mini-batch SGD (default 64).
        lr: Learning rate for Adam (default 1e-3).
        weight_decay: L2 regularization penalty (default 1e-4).
        n_splits: Number of CV folds (default 5).
        seed: Random seed for reproducibility (default 42).
        device: Target execution device.

    Returns:
        MoETrainingResult containing OOF predictions DataFrame, final fitted model,
        calibrated optimal threshold, and full clinical metrics.
    """
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # 1. Invariant 4: Zero patient leakage assertion
    verify_zero_patient_leakage(folds_df, n_splits=n_splits)

    resolved_expert_cols = list(
        expert_cols if expert_cols is not None else DEFAULT_EXPERT_COLUMNS
    )
    num_experts = len(resolved_expert_cols)

    # 2. Extract latent representations Z and expert probability matrix P
    logger.info(
        "Extracting Tabular VAE latent representations Z (dim=%d)...",
        latent_dim,
    )
    z_all = extract_latent_representations(train_df, vae, device=target_device)
    p_all = extract_expert_probabilities(oof_df, resolved_expert_cols)
    y_all = torch.tensor(folds_df["is_death_3yr"].to_numpy(), dtype=torch.float32)

    num_samples = len(folds_df)
    moe_oof_prob = np.full(num_samples, np.nan, dtype=np.float32)
    oof_weights = np.full((num_samples, num_experts), np.nan, dtype=np.float32)

    # 3. 5-Fold Cross-Validation training loop
    logger.info("Starting %d-Fold Cross-Validation gate meta-training...", n_splits)
    for fold_idx in range(n_splits):
        train_mask = (folds_df["fold"] != fold_idx).to_numpy()
        val_mask = (folds_df["fold"] == fold_idx).to_numpy()

        val_indices = np.where(val_mask)[0]

        z_tr = z_all[train_mask]
        p_tr = p_all[train_mask]
        y_tr = y_all[train_mask]

        z_val = z_all[val_mask].to(target_device)
        p_val = p_all[val_mask].to(target_device)

        fold_model = train_single_gating_network(
            z_train=z_tr,
            p_train=p_tr,
            y_train=y_tr,
            latent_dim=latent_dim,
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device=target_device,
            seed=seed + fold_idx,
        )

        fold_model.eval()
        with torch.no_grad():
            p_val_moe, g_val = fold_model(z_val, p_val)
            moe_oof_prob[val_indices] = p_val_moe.cpu().squeeze(-1).numpy()
            oof_weights[val_indices] = g_val.cpu().numpy()

        logger.info(
            "Fold %d/%d completed. Val samples: %d",
            fold_idx + 1,
            n_splits,
            len(val_indices),
        )

    if np.isnan(moe_oof_prob).any():
        raise RuntimeError("NaN encountered in MoE OOF probability predictions.")
    if np.isnan(oof_weights).any():
        raise RuntimeError("NaN encountered in MoE OOF gating routing weights.")

    # 4. Optimal decision threshold calibration
    y_true_np = folds_df["is_death_3yr"].to_numpy(dtype=int)
    optimal_threshold, oof_f1 = find_optimal_threshold(
        y_true=y_true_np,
        y_prob=moe_oof_prob,
    )
    logger.info(
        "Optimal decision threshold calibrated on OOF predictions: T*=%.2f (F1=%.4f)",
        optimal_threshold,
        oof_f1,
    )

    moe_pred_default = (moe_oof_prob >= 0.50).astype(int)
    moe_pred_optimal = (moe_oof_prob >= optimal_threshold).astype(int)

    # 5. Compute clinical metrics
    metrics_default = calculate_metrics(y_true_np, moe_oof_prob, threshold=0.50)
    metrics_optimal = calculate_metrics(
        y_true_np, moe_oof_prob, threshold=optimal_threshold
    )

    # 6. Assemble OOF DataFrame
    oof_predictions_df = pd.DataFrame(
        {
            "record_id": folds_df["record_id"].to_numpy(),
            "PatientID": folds_df["PatientID"].to_numpy(),
            "year": folds_df["year"].to_numpy(),
            "is_death_3yr": y_true_np,
            "fold": folds_df["fold"].to_numpy(),
            "moe_oof_prob": moe_oof_prob,
            "moe_pred_default": moe_pred_default,
            "moe_pred_optimal": moe_pred_optimal,
        }
    )

    # Add 11 individual gating weights: moe_weight_<model>
    for idx, col in enumerate(resolved_expert_cols):
        model_name = col.replace("_oof_prob", "").replace("_prob", "")
        weight_col = f"moe_weight_{model_name}"
        oof_predictions_df[weight_col] = oof_weights[:, idx]

    # 7. Train final Gate on all training records
    logger.info("Training final MoE Gating Network on all %d samples...", num_samples)
    final_model = train_single_gating_network(
        z_train=z_all,
        p_train=p_all,
        y_train=y_all,
        latent_dim=latent_dim,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        device=target_device,
        seed=seed,
    )

    return {
        "oof_predictions_df": oof_predictions_df,
        "final_model": final_model,
        "optimal_threshold": float(optimal_threshold),
        "oof_f1": float(oof_f1),
        "metrics_default": metrics_default,
        "metrics_optimal": metrics_optimal,
    }


def save_moe_gate(
    model: MoEGatingNetwork,
    checkpoint_path: str | Path,
    optimal_threshold: float,
    oof_f1: float,
    expert_columns: list[str],
    metrics_default: dict[str, float] | None = None,
    metrics_optimal: dict[str, float] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save trained MoEGatingNetwork and calibration metadata to checkpoint file.

    Args:
        model: Trained MoEGatingNetwork module.
        checkpoint_path: File path where checkpoint will be saved.
        optimal_threshold: Calibrated optimal decision threshold T*.
        oof_f1: Best F1 score achieved on out-of-fold predictions.
        expert_columns: List of canonical expert probability column names.
        metrics_default: Optional clinical metrics dictionary under default
            cutoff (0.50).
        metrics_optimal: Optional clinical metrics dictionary under optimal
            cutoff (T*).
        extra_metadata: Optional dictionary with supplementary run metadata.

    Returns:
        Path to saved checkpoint file.
    """
    ckpt_path = Path(checkpoint_path)
    os.makedirs(ckpt_path.parent, exist_ok=True)

    metadata: dict[str, Any] = {
        "model_state_dict": model.cpu().state_dict(),
        "state_dict": model.cpu().state_dict(),
        "optimal_threshold": float(optimal_threshold),
        "oof_f1": float(oof_f1),
        "latent_dim": model.latent_dim,
        "num_experts": model.num_experts,
        "hidden_dim": model.hidden_dim,
        "dropout_rate": model.dropout_rate,
        "expert_columns": expert_columns,
        "metrics_default": metrics_default or {},
        "metrics_optimal": metrics_optimal or {},
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    torch.save(metadata, ckpt_path)
    logger.info("Saved MoEGatingNetwork checkpoint to %s", ckpt_path)
    return ckpt_path


def load_moe_gate(
    checkpoint_path: str | Path = "models/checkpoints/moe_gate.pt",
    latent_dim: int = 32,
    num_experts: int = 11,
    hidden_dim: int = 64,
    dropout_rate: float = 0.15,
    device: str | torch.device | None = None,
) -> tuple[MoEGatingNetwork, dict[str, Any]]:
    """Load trained MoEGatingNetwork and metadata from checkpoint file.

    Args:
        checkpoint_path: Path to PyTorch checkpoint.
        latent_dim: Dimensionality of latent embedding Z (default 32).
        num_experts: Number of base expert models (default 11).
        hidden_dim: Gating network hidden dimensionality (default 64).
        dropout_rate: Gating network dropout rate (default 0.15).
        device: Device to map model tensors onto.

    Returns:
        Tuple of (model, metadata_dict) where model is in evaluation mode.
    """
    resolved_path = resolve_path(checkpoint_path)
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint = torch.load(resolved_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict):
        l_dim = int(checkpoint.get("latent_dim", latent_dim))
        n_exp = int(checkpoint.get("num_experts", num_experts))
        h_dim = int(checkpoint.get("hidden_dim", hidden_dim))
        dr = float(checkpoint.get("dropout_rate", dropout_rate))
        routing_act = str(checkpoint.get("routing_activation", "softmax"))
    else:
        l_dim, n_exp, h_dim, dr = latent_dim, num_experts, hidden_dim, dropout_rate
        routing_act = "softmax"

    model = MoEGatingNetwork(
        latent_dim=l_dim,
        num_experts=n_exp,
        hidden_dim=h_dim,
        dropout_rate=dr,
        routing_activation=routing_act,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        metadata = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
        metadata = {}
    else:
        raise ValueError(f"Unrecognized checkpoint format in {checkpoint_path}")

    model.to(target_device)
    model.eval()
    return model, metadata


def run_moe_pipeline(
    train_data_path: str = "data/processed/train_cleaned_rolling_3yr.parquet",
    folds_data_path: str = "data/processed/train_cv_folds.csv",
    oof_data_path: str = "data/processed/model_predictions_oof.parquet",
    vae_checkpoint_path: str = "models/checkpoints/tabular_vae.pt",
    output_oof_path: str = "data/processed/moe_predictions_oof.parquet",
    output_checkpoint_path: str = "models/checkpoints/moe_gate.pt",
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> MoETrainingResult:
    """End-to-end execution of 5-fold CV gate meta-training pipeline.

    Loads datasets, loads pretrained TabularVAE, asserts zero patient leakage,
    trains fold gates, computes OOF predictions, calibrates threshold T*,
    fits full-cohort gate, and saves destination artifacts.

    Args:
        train_data_path: Path to cleaned training feature parquet.
        folds_data_path: Path to cross-validation folds CSV.
        oof_data_path: Path to baseline models OOF predictions parquet.
        vae_checkpoint_path: Path to trained TabularVAE checkpoint.
        output_oof_path: Destination path for MoE OOF predictions parquet.
        output_checkpoint_path: Destination path for trained gate checkpoint.
        epochs: Training epochs per fold and final gate (default 40).
        batch_size: Batch size for mini-batch SGD (default 64).
        lr: Learning rate for Adam (default 1e-3).
        weight_decay: L2 penalty for Adam (default 1e-4).
        seed: Random seed for reproducibility (default 42).

    Returns:
        MoETrainingResult dictionary.
    """
    resolved_train_path = resolve_path(train_data_path)
    resolved_folds_path = resolve_path(folds_data_path)
    resolved_oof_path = resolve_path(oof_data_path)
    resolved_vae_path = resolve_path(vae_checkpoint_path)

    logger.info("Loading train data from: %s", resolved_train_path)
    train_df = pd.read_parquet(resolved_train_path)

    logger.info("Loading CV folds from: %s", resolved_folds_path)
    folds_df = pd.read_csv(resolved_folds_path)

    logger.info("Loading baseline OOF predictions from: %s", resolved_oof_path)
    oof_df = pd.read_parquet(resolved_oof_path)

    logger.info("Loading TabularVAE from: %s", resolved_vae_path)
    vae = load_tabular_vae(checkpoint_path=str(resolved_vae_path), input_dim=143)

    result = train_moe_cv_and_gate(
        train_df=train_df,
        folds_df=folds_df,
        oof_df=oof_df,
        vae=vae,
        expert_cols=DEFAULT_EXPERT_COLUMNS,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
    )

    # Save OOF parquet
    oof_dest = Path(output_oof_path)
    os.makedirs(oof_dest.parent, exist_ok=True)
    result["oof_predictions_df"].to_parquet(oof_dest, index=False)
    logger.info("Saved MoE OOF predictions to %s", oof_dest)

    # Save Gate checkpoint
    save_moe_gate(
        model=result["final_model"],
        checkpoint_path=output_checkpoint_path,
        optimal_threshold=result["optimal_threshold"],
        oof_f1=result["oof_f1"],
        expert_columns=DEFAULT_EXPERT_COLUMNS,
        metrics_default=result["metrics_default"],
        metrics_optimal=result["metrics_optimal"],
    )

    # If upstream AGILAB_MedicalAI repo is present, mirror artifacts for integration
    project_root = Path(__file__).resolve().parents[3]
    agilab_root = next(
        (
            p / "AGILAB_MedicalAI"
            for p in [project_root, *project_root.parents]
            if (p / "AGILAB_MedicalAI").is_dir()
            and (p / "AGILAB_MedicalAI") != project_root
        ),
        None,
    )
    if agilab_root is not None:
        agilab_oof = agilab_root / output_oof_path
        agilab_ckpt = agilab_root / output_checkpoint_path
        os.makedirs(agilab_oof.parent, exist_ok=True)
        os.makedirs(agilab_ckpt.parent, exist_ok=True)
        try:
            shutil.copy2(oof_dest, agilab_oof)
            shutil.copy2(output_checkpoint_path, agilab_ckpt)
            logger.info("Mirrored artifacts to AGILAB_MedicalAI repository.")
        except Exception as e:
            logger.warning("Could not mirror artifacts to AGILAB_MedicalAI: %s", e)

    return result
