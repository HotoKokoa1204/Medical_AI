"""Module: evaluator
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Unified 5-Fold OOF and Test-Cohort Gating Evaluator, anti-leakage
validation, and gating training helpers for GA 2.0 Dynamic Mixture-of-Experts
according to ADR-0003 and ADR-0005.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss
from torch.utils.data import DataLoader, TensorDataset

from agilab_lib.modeling import calculate_metrics, find_optimal_threshold
from agilab_lib.moe.gating import (
    CLAMP_MAX,
    CLAMP_MIN,
    MoEGatingNetwork,
    compute_moe_loss,
)
from agilab_lib.moe.genetic import Chromosome
from agilab_lib.moe.vae_cache import DynamicVAELatentCache

logger = logging.getLogger(__name__)

# Canonical 11 baseline expert model names in fixed order
BASE_EXPERT_MODELS: list[str] = [
    "logistic_regression",
    "knn",
    "gaussiannb",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "adaboost",
    "gradient_boosting",
    "xgboost",
    "catboost",
    "svm",
]

# Canonical 11 baseline OOF probability columns in fixed order
DEFAULT_EXPERT_COLUMNS: list[str] = [
    f"{model}_oof_prob" for model in BASE_EXPERT_MODELS
]

# Canonical 11 baseline test probability columns in fixed order
DEFAULT_TEST_EXPERT_COLUMNS: list[str] = [
    f"{model}_prob" for model in BASE_EXPERT_MODELS
]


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

    cwd_path = Path.cwd() / p
    if cwd_path.exists():
        return cwd_path

    project_root = Path(__file__).resolve().parents[3]
    project_path = project_root / p
    if project_path.exists():
        return project_path

    return cwd_path


def get_agilab_mirror_root() -> Path | None:
    """Locate upstream AGILAB_MedicalAI repository root if present.

    Returns:
        Path to existing AGILAB_MedicalAI directory, or None if not found.
    """
    project_root = Path(__file__).resolve().parents[3]
    return next(
        (
            p / "AGILAB_MedicalAI"
            for p in [project_root, *project_root.parents]
            if (p / "AGILAB_MedicalAI").is_dir()
            and (p / "AGILAB_MedicalAI") != project_root
        ),
        None,
    )


def mirror_artifact_to_agilab(source_path: str | Path, rel_path: str | Path) -> None:
    """Mirror generated artifact to upstream AGILAB_MedicalAI repository.

    Args:
        source_path: Local path to source file.
        rel_path: Target relative path within AGILAB_MedicalAI.
    """
    agilab_root = get_agilab_mirror_root()
    if agilab_root is None:
        return

    dest = agilab_root / rel_path
    os.makedirs(dest.parent, exist_ok=True)
    try:
        shutil.copy2(source_path, dest)
        logger.info("Mirrored artifact to %s", dest)
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to mirror %s to AGILAB: %s", source_path, e)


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


def extract_expert_probabilities(
    df_probs: pd.DataFrame,
    expert_cols: Sequence[str] | None = None,
) -> torch.Tensor:
    """Extract expert probability matrix P in specified column order.

    Args:
        df_probs: DataFrame containing baseline model probability predictions.
        expert_cols: Optional ordered sequence of expert probability column names.
            Defaults to DEFAULT_EXPERT_COLUMNS.

    Returns:
        Float32 Tensor of shape (N, num_experts) containing probability predictions.

    Raises:
        ValueError: If any required expert column is missing from df_probs.
    """
    cols = list(expert_cols if expert_cols is not None else DEFAULT_EXPERT_COLUMNS)
    missing = [c for c in cols if c not in df_probs.columns]
    if missing:
        raise ValueError(f"Missing required expert probability columns: {missing}")

    p_data = df_probs[cols].to_numpy(dtype=np.float32)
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
        routing_activation: Routing activation function ('softmax',
            'normalized_sigmoid', 'weighted_average_sigmoid', or 'sigmoid').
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

    cpu_state_dict = model.cpu().state_dict()
    metadata: dict[str, Any] = {
        "model_state_dict": cpu_state_dict,
        "state_dict": cpu_state_dict,
        "optimal_threshold": float(optimal_threshold),
        "oof_f1": float(oof_f1),
        "latent_dim": model.latent_dim,
        "num_experts": model.num_experts,
        "hidden_dim": model.hidden_dim,
        "dropout_rate": model.dropout_rate,
        "routing_activation": model.routing_activation,
        "expert_columns": expert_columns,
        "metrics_default": metrics_default or {},
        "metrics_optimal": metrics_optimal or {},
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    torch.save(metadata, ckpt_path)
    logger.info("Saved MoEGatingNetwork checkpoint to %s", ckpt_path)
    return ckpt_path


@dataclass
class _CVGatingResult:
    """Internal container holding shared 5-fold CV gating outputs and tensors."""

    oof_preds: np.ndarray
    oof_weights: np.ndarray
    fold_models: list[MoEGatingNetwork]
    z_train: torch.Tensor
    z_test: torch.Tensor
    p_active: torch.Tensor


class SubExpertGatingEvaluator:
    """Dynamic Sub-Expert Gating Network Evaluator for OOF Search and Test Evaluation.

    Provides unified Stratified Group 5-Fold Out-of-Fold cross-validation
    evaluation (`evaluate_oof` / `evaluate`) and single-pass untouched test-cohort
    evaluation (`evaluate_test`) sharing the same underlying CV training loop
    according to ADR-0005.

    Guarantees:
        1. Degenerate Safety: Zero-expert masks return lethal fitness (0.0, 1.0)
           during OOF search and raise ValueError on test evaluation.
        2. Invariant 2: Routing weights are non-negative and sum to 1.0 +- 1e-5.
        3. Invariant 3: Fused probabilities lie within clamped convex expert bounds.
        4. Invariant 4: Zero patient leakage is asserted across CV folds.
        5. Invariant 6: Test cohort non-contamination, label identity, and shape
           conformity are strictly enforced during test evaluation.
    """

    def __init__(
        self,
        df_train: pd.DataFrame,
        df_folds: pd.DataFrame,
        df_oof: pd.DataFrame,
        vae_cache: DynamicVAELatentCache,
        device: str | torch.device | None = None,
        epochs: int = 30,
        batch_size: int = 64,
        expert_cols: Sequence[str] | None = None,
        n_splits: int = 5,
        seed: int = 42,
        patient_col: str = "PatientID",
        fold_col: str = "fold",
        target_col: str = "is_death_3yr",
    ) -> None:
        """Initialize SubExpertGatingEvaluator.

        Args:
            df_train: Training cohort DataFrame containing raw tabular features.
            df_folds: DataFrame containing patient identifiers and fold assignments.
            df_oof: Out-of-fold probability predictions from baseline models.
            vae_cache: Dynamic on-demand TabularVAE latent cache instance.
            device: Target torch device for training and inference.
            epochs: Gating network training epochs per fold (default 30).
            batch_size: Mini-batch size for Adam optimization (default 64).
            expert_cols: Optional sequence of expert probability column names.
                Defaults to DEFAULT_EXPERT_COLUMNS if all present, or auto-detected.
            n_splits: Number of cross-validation folds (default 5).
            seed: Random seed for fold reproducibility (default 42).
            patient_col: Column name identifying unique patients (default 'PatientID').
            fold_col: Column name identifying fold partitions (default 'fold').
            target_col: Column name identifying binary target (default 'is_death_3yr').

        Raises:
            RuntimeError: If subject leakage is detected across folds (Invariant 4).
            ValueError: If target or required columns are missing or lengths mismatch.
        """
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.df_train = df_train
        self.df_folds = df_folds
        self.df_oof = df_oof
        self.vae_cache = vae_cache
        self.epochs = epochs
        self.batch_size = batch_size
        self.n_splits = n_splits
        self.seed = seed
        self.patient_col = patient_col
        self.fold_col = fold_col
        self.target_col = target_col

        # Check dataset length conformity
        if not (len(self.df_train) == len(self.df_folds) == len(self.df_oof)):
            raise ValueError(
                f"Dataset length mismatch: df_train={len(self.df_train)}, "
                f"df_folds={len(self.df_folds)}, df_oof={len(self.df_oof)}"
            )

        # Invariant 4: Assert zero patient leakage across cross-validation folds
        self._verify_fold_isolation()

        # Resolve expert probability columns
        if expert_cols is not None:
            self.expert_cols = list(expert_cols)
        elif all(c in self.df_oof.columns for c in DEFAULT_EXPERT_COLUMNS):
            self.expert_cols = list(DEFAULT_EXPERT_COLUMNS)
        else:
            detected = [
                c
                for c in self.df_oof.columns
                if c.endswith("_oof_prob") or c.endswith("_prob")
            ]
            if detected:
                self.expert_cols = detected
            else:
                self.expert_cols = list(DEFAULT_EXPERT_COLUMNS)

        self.expert_names: list[str] = [
            col.replace("_oof_prob", "").replace("_prob", "")
            for col in self.expert_cols
        ]

        # Pre-extract expert probability matrix P of shape (N, num_experts)
        self.p_all = extract_expert_probabilities(self.df_oof, self.expert_cols)

        # Resolve target vector y
        if self.target_col in self.df_folds.columns:
            target_data = self.df_folds[self.target_col].to_numpy()
        elif self.target_col in self.df_oof.columns:
            target_data = self.df_oof[self.target_col].to_numpy()
        elif self.target_col in self.df_train.columns:
            target_data = self.df_train[self.target_col].to_numpy()
        else:
            raise ValueError(
                f"Target column '{self.target_col}' not found in any input datasets."
            )

        self.y_true = target_data.astype(int)
        self.y_all = torch.tensor(target_data, dtype=torch.float32)

    def _verify_fold_isolation(self) -> None:
        """Enforce Invariant 4 across cross-validation fold partitions."""
        if self.patient_col in self.df_folds.columns:
            verify_zero_patient_leakage(
                self.df_folds,
                n_splits=self.n_splits,
                patient_col=self.patient_col,
                fold_col=self.fold_col,
            )
        elif self.patient_col in self.df_train.columns:
            temp_folds = self.df_folds.copy()
            temp_folds[self.patient_col] = self.df_train[self.patient_col].values
            verify_zero_patient_leakage(
                temp_folds,
                n_splits=self.n_splits,
                patient_col=self.patient_col,
                fold_col=self.fold_col,
            )

    @staticmethod
    def _validate_routing_invariants(
        weights: np.ndarray,
        preds: np.ndarray,
        expert_probs: np.ndarray,
    ) -> None:
        """Enforce Invariant 2 (partition of unity) and Invariant 3 (convex bounds)."""
        if np.isnan(preds).any():
            raise RuntimeError("NaN encountered in MoE probability predictions.")
        if np.isnan(weights).any():
            raise RuntimeError("NaN encountered in MoE gating routing weights.")

        weight_sums = weights.sum(axis=-1)
        if not np.allclose(weight_sums, 1.0, atol=1e-5):
            raise RuntimeError(
                "Invariant 2 violation: Routing weights do not sum to 1.0."
            )
        if (weights < 0.0).any():
            raise RuntimeError(
                "Invariant 2 violation: Negative routing weights encountered."
            )

        p_min = expert_probs.min(axis=-1) - 1e-4
        p_max = expert_probs.max(axis=-1) + 1e-4
        if np.any(preds < p_min) or np.any(preds > p_max):
            raise RuntimeError(
                "Invariant 3 violation: MoE prediction outside convex expert bounds."
            )

    def _validate_test_cohort_invariants(
        self,
        df_test: pd.DataFrame,
        df_test_preds: pd.DataFrame,
    ) -> np.ndarray:
        """Enforce Invariant 6 on untouched test features and baseline predictions."""
        if len(df_test) != len(df_test_preds):
            raise RuntimeError(
                f"Invariant 6 violation: test feature length ({len(df_test)}) does not "
                f"match test predictions length ({len(df_test_preds)})."
            )
        if self.target_col not in df_test.columns:
            raise RuntimeError(
                f"Invariant 6 violation: '{self.target_col}' missing from test "
                "features."
            )
        if self.target_col not in df_test_preds.columns:
            raise RuntimeError(
                f"Invariant 6 violation: '{self.target_col}' missing from test "
                "predictions."
            )

        y_test_feat = df_test[self.target_col].to_numpy(dtype=int)
        y_test_pred = df_test_preds[self.target_col].to_numpy(dtype=int)
        if not np.array_equal(y_test_feat, y_test_pred):
            raise RuntimeError(
                "Invariant 6 violation: Ground truth labels in test features and "
                "baseline predictions do not match."
            )

        return y_test_feat

    def _run_cv_gating(
        self,
        chromosome: Chromosome,
        active_indices: Sequence[int],
    ) -> _CVGatingResult:
        """Run unified 5-fold CV gating training and out-of-fold inference.

        Args:
            chromosome: Candidate chromosome defining latent dim and gating config.
            active_indices: Non-empty sequence of active expert column indices.

        Returns:
            _CVGatingResult with OOF predictions, OOF weights, trained fold models,
            cached latents, and sliced active OOF expert probability tensor.
        """
        self._verify_fold_isolation()

        p_active = self.p_all[:, list(active_indices)]
        z_train, z_test = self.vae_cache.get_latents(chromosome.latent_dim)
        if z_train.shape[0] != len(self.df_folds):
            raise ValueError(
                f"Cached latent tensor row count ({z_train.shape[0]}) does not match "
                f"cohort sample count ({len(self.df_folds)})."
            )

        num_samples = len(self.df_folds)
        num_active = len(active_indices)
        oof_preds = np.full(num_samples, np.nan, dtype=np.float32)
        oof_weights = np.full((num_samples, num_active), np.nan, dtype=np.float32)
        fold_models: list[MoEGatingNetwork] = []

        for fold_idx in range(self.n_splits):
            train_mask = (self.df_folds[self.fold_col] != fold_idx).to_numpy()
            val_mask = (self.df_folds[self.fold_col] == fold_idx).to_numpy()
            val_indices = np.where(val_mask)[0]

            z_tr = z_train[train_mask]
            p_tr = p_active[train_mask]
            y_tr = self.y_all[train_mask]

            z_val = z_train[val_mask].to(self.device)
            p_val = p_active[val_mask].to(self.device)

            fold_model = train_single_gating_network(
                z_train=z_tr,
                p_train=p_tr,
                y_train=y_tr,
                latent_dim=chromosome.latent_dim,
                num_experts=num_active,
                hidden_dim=chromosome.hidden_dim,
                dropout_rate=chromosome.dropout_rate,
                epochs=self.epochs,
                batch_size=self.batch_size,
                lr=chromosome.learning_rate,
                weight_decay=chromosome.weight_decay,
                routing_activation="normalized_sigmoid",
                device=self.device,
                seed=self.seed + fold_idx,
            )

            fold_model.eval()
            with torch.no_grad():
                p_val_moe, w_val = fold_model(z_val, p_val)
                oof_preds[val_indices] = p_val_moe.detach().cpu().view(-1).numpy()
                oof_weights[val_indices] = w_val.detach().cpu().numpy()

            fold_models.append(fold_model)

        self._validate_routing_invariants(
            oof_weights, oof_preds, p_active.cpu().numpy()
        )
        oof_preds = np.clip(oof_preds, CLAMP_MIN, CLAMP_MAX)

        return _CVGatingResult(
            oof_preds=oof_preds,
            oof_weights=oof_weights,
            fold_models=fold_models,
            z_train=z_train,
            z_test=z_test,
            p_active=p_active,
        )

    def evaluate_oof(self, chromosome: Chromosome) -> tuple[float, float]:
        """Evaluate chromosome candidate architecture via 5-fold OOF cross-validation.

        Computes the active expert subset from chromosome.expert_mask. If no experts
        are active (degenerate genome), safely assigns lethal fitness (0.0, 1.0)
        without raising an exception. Otherwise, runs the shared 5-fold CV gating
        protocol, validates Invariants 2, 3, and 4, and computes PR-AUC and Brier score.

        Args:
            chromosome: Chromosome encoding expert mask and gating hyperparameters.

        Returns:
            Tuple of (pr_auc, brier_score) as Python floats.

        Raises:
            ValueError: If expert_mask length does not match candidate expert columns.
            RuntimeError: If subject leakage or routing invariant violation occurs.
        """
        indices = [i for i, m in enumerate(chromosome.expert_mask) if m]
        if len(indices) == 0:
            chromosome.fitness = (0.0, 1.0)
            return (0.0, 1.0)

        if len(chromosome.expert_mask) != self.p_all.shape[1]:
            raise ValueError(
                f"Chromosome expert_mask length ({len(chromosome.expert_mask)}) "
                f"does not match expert columns count ({self.p_all.shape[1]})."
            )

        cv_res = self._run_cv_gating(chromosome, indices)

        pr_auc = float(average_precision_score(self.y_true, cv_res.oof_preds))
        brier = float(brier_score_loss(self.y_true, cv_res.oof_preds))

        chromosome.fitness = (pr_auc, brier)
        return (pr_auc, brier)

    def evaluate(self, chromosome: Chromosome) -> tuple[float, float]:
        """Alias delegating to `evaluate_oof` for evolutionary search compatibility.

        Args:
            chromosome: Chromosome encoding expert mask and gating hyperparameters.

        Returns:
            Tuple of (pr_auc, brier_score) as Python floats.
        """
        return self.evaluate_oof(chromosome)

    def evaluate_test(
        self,
        chromosome: Chromosome,
        df_test: pd.DataFrame,
        df_test_preds: pd.DataFrame,
        test_expert_cols: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Execute single-pass untouched test-cohort evaluation for a chromosome.

        Runs the shared 5-fold CV gating training loop, calibrates optimal decision
        threshold T* on OOF predictions, ensembles all fold models on the test cohort,
        enforces Invariants 2, 3, 4, and 6, computes clinical metrics at default and
        calibrated thresholds, and fits a full-cohort representative gate model.

        Args:
            chromosome: Candidate or champion Chromosome to evaluate.
            df_test: Untouched test cohort tabular features DataFrame.
            df_test_preds: Baseline test probability predictions DataFrame.
            test_expert_cols: Optional sequence of test probability column names
                aligned with the evaluator's candidate experts.

        Returns:
            Dictionary containing evaluation metrics, calibrated threshold,
            predictions, routing weights, and trained models.

        Raises:
            ValueError: If champion has 0 active experts or column counts mismatch.
            RuntimeError: If Invariant 2, 3, 4, or 6 is violated.
        """
        if len(chromosome.expert_mask) != self.p_all.shape[1]:
            raise ValueError(
                f"Chromosome expert_mask length ({len(chromosome.expert_mask)}) "
                f"does not match expert columns count ({self.p_all.shape[1]})."
            )

        active_indices = [i for i, m in enumerate(chromosome.expert_mask) if m]
        if len(active_indices) == 0:
            raise ValueError("Champion has 0 active experts. Cannot evaluate.")

        # Invariant 4 and Invariant 6 validations before latent extraction or training
        self._verify_fold_isolation()
        y_test_arr = self._validate_test_cohort_invariants(df_test, df_test_preds)

        active_expert_names = [self.expert_names[i] for i in active_indices]
        active_oof_cols = [self.expert_cols[i] for i in active_indices]

        if test_expert_cols is not None:
            resolved_test_cols = list(test_expert_cols)
            if len(resolved_test_cols) != self.p_all.shape[1]:
                raise ValueError(
                    f"test_expert_cols length ({len(resolved_test_cols)}) does not "
                    f"match expert columns count ({self.p_all.shape[1]})."
                )
            active_test_cols = [resolved_test_cols[i] for i in active_indices]
        elif len(self.expert_names) == len(BASE_EXPERT_MODELS) and all(
            c in df_test_preds.columns for c in DEFAULT_TEST_EXPERT_COLUMNS
        ):
            active_test_cols = [DEFAULT_TEST_EXPERT_COLUMNS[i] for i in active_indices]
        else:
            active_test_cols = [
                f"{name}_prob"
                if f"{name}_prob" in df_test_preds.columns
                or self.expert_cols[i] not in df_test_preds.columns
                else self.expert_cols[i]
                for i, name in zip(active_indices, active_expert_names)
            ]

        p_test_active = extract_expert_probabilities(df_test_preds, active_test_cols)

        # Shared 5-fold gating CV training and OOF evaluation (Invariants 2, 3, 4)
        cv_res = self._run_cv_gating(chromosome, active_indices)
        if cv_res.z_test.shape[0] != len(df_test):
            raise RuntimeError(
                f"Invariant 6 violation: test latent row count "
                f"({cv_res.z_test.shape[0]}) does not match test feature length "
                f"({len(df_test)})."
            )

        # Threshold calibration exclusively on OOF predictions (Blinding Principle)
        optimal_threshold, oof_f1 = find_optimal_threshold(
            self.y_true, cv_res.oof_preds
        )
        oof_metrics_default = calculate_metrics(
            self.y_true, cv_res.oof_preds, threshold=0.50
        )
        oof_metrics_optimal = calculate_metrics(
            self.y_true, cv_res.oof_preds, threshold=optimal_threshold
        )

        # 5-Fold ensemble test cohort inference
        z_test_dev = cv_res.z_test.to(self.device)
        p_test_dev = p_test_active.to(self.device)

        fold_test_preds: list[np.ndarray] = []
        fold_test_weights: list[np.ndarray] = []

        for fold_model in cv_res.fold_models:
            fold_model.eval()
            with torch.no_grad():
                p_test_fold, w_test_fold = fold_model(z_test_dev, p_test_dev)
                fold_test_preds.append(p_test_fold.detach().cpu().view(-1).numpy())
                fold_test_weights.append(w_test_fold.detach().cpu().numpy())

        test_preds_ensemble = np.mean(fold_test_preds, axis=0)
        test_weights_ensemble = np.mean(fold_test_weights, axis=0)

        self._validate_routing_invariants(
            test_weights_ensemble, test_preds_ensemble, p_test_active.cpu().numpy()
        )
        test_preds_ensemble = np.clip(test_preds_ensemble, CLAMP_MIN, CLAMP_MAX)

        test_metrics_default = calculate_metrics(
            y_test_arr, test_preds_ensemble, threshold=0.50
        )
        test_metrics_optimal = calculate_metrics(
            y_test_arr, test_preds_ensemble, threshold=optimal_threshold
        )

        # Compute average routing weights per expert (0.0 for pruned experts)
        mean_active_weights = test_weights_ensemble.mean(axis=0)
        expert_weights: dict[str, float] = {}
        for expert_name in self.expert_names:
            if expert_name in active_expert_names:
                idx = active_expert_names.index(expert_name)
                expert_weights[expert_name] = float(mean_active_weights[idx])
            else:
                expert_weights[expert_name] = 0.0

        # Train representative full-cohort gate model
        final_model = train_single_gating_network(
            z_train=cv_res.z_train,
            p_train=cv_res.p_active,
            y_train=self.y_all,
            latent_dim=chromosome.latent_dim,
            num_experts=len(active_indices),
            hidden_dim=chromosome.hidden_dim,
            dropout_rate=chromosome.dropout_rate,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=chromosome.learning_rate,
            weight_decay=chromosome.weight_decay,
            routing_activation="normalized_sigmoid",
            device=self.device,
            seed=self.seed,
        )

        return {
            "champion": chromosome,
            "optimal_threshold": float(optimal_threshold),
            "oof_f1": float(oof_f1),
            "oof_metrics_default": oof_metrics_default,
            "oof_metrics_optimal": oof_metrics_optimal,
            "test_metrics_default": test_metrics_default,
            "test_metrics_optimal": test_metrics_optimal,
            "test_predictions": test_preds_ensemble,
            "test_weights": test_weights_ensemble,
            "expert_weights": expert_weights,
            "active_experts": active_expert_names,
            "active_expert_columns": active_oof_cols,
            "final_model": final_model,
            "fold_models": cv_res.fold_models,
            "oof_predictions": cv_res.oof_preds,
        }


__all__ = [
    "BASE_EXPERT_MODELS",
    "DEFAULT_EXPERT_COLUMNS",
    "DEFAULT_TEST_EXPERT_COLUMNS",
    "SubExpertGatingEvaluator",
    "extract_expert_probabilities",
    "get_agilab_mirror_root",
    "mirror_artifact_to_agilab",
    "resolve_path",
    "save_moe_gate",
    "train_single_gating_network",
    "verify_zero_patient_leakage",
]
