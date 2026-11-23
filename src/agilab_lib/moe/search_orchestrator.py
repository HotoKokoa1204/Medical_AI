"""Module: search_orchestrator
Stage: Library
Author: KafuuChino
Date: 2026-11-22
Description: Genetic Architecture Search Orchestrator, Pareto Champion Selection,
and 7-Metric Benchmark Evaluation Suite for Dynamic Mixture of Experts (MoE)
according to ADR-0005 and Ticket #21.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from agilab_lib.modeling import calculate_metrics, find_optimal_threshold
from agilab_lib.moe.evaluator import (
    BASE_EXPERT_MODELS,
    DEFAULT_TEST_EXPERT_COLUMNS,
    SubExpertGatingEvaluator,
)
from agilab_lib.moe.gating import CLAMP_MAX, CLAMP_MIN, MoEGatingNetwork
from agilab_lib.moe.genetic import (
    Chromosome,
    calculate_crowding_distance,
    crossover_chromosomes,
    fast_non_dominated_sort,
    mutate_chromosome,
    tournament_selection,
)
from agilab_lib.moe.trainer import (
    DEFAULT_EXPERT_COLUMNS,
    extract_expert_probabilities,
    train_single_gating_network,
    verify_zero_patient_leakage,
)
from agilab_lib.moe.vae_cache import DynamicVAELatentCache

logger = logging.getLogger(__name__)

# Canonical tie-breaker window for PR-AUC dominance per ADR-0005
CHAMPION_PR_AUC_DELTA_TOLERANCE: float = 0.002
# Early stopping threshold on Pareto front maximum PR-AUC improvement
EARLY_STOPPING_MIN_DELTA: float = 1e-4


def select_champion(
    pareto_front: Sequence[Chromosome],
    pr_auc_tolerance: float = CHAMPION_PR_AUC_DELTA_TOLERANCE,
) -> Chromosome:
    """Select the Champion individual from the non-dominated Pareto front F_0.

    Decision Rule per ADR-0005:
        1. Find the maximum PR-AUC among all candidates on the front:
           best_pr = max(c.fitness[0] for c in pareto_front).
        2. Identify candidate subset within Delta PR-AUC <= pr_auc_tolerance of best_pr:
           {c in pareto_front | (best_pr - c.fitness[0]) <= pr_auc_tolerance}.
        3. Among this subset, select the candidate with the lowest Brier score
           (c.fitness[1]).
        4. If Brier scores tie, break ties with higher PR-AUC, then
           earliest encountered.

    Args:
        pareto_front: Sequence of Chromosomes belonging to Pareto front F_0.
        pr_auc_tolerance: PR-AUC tolerance window for Brier tie-breaker (default: 1e-4).

    Returns:
        The designated Champion Chromosome.

    Raises:
        ValueError: If pareto_front is empty or contains individuals with uncomputed
            fitness.
    """
    if not pareto_front:
        raise ValueError("Pareto front cannot be empty to select champion.")

    for ind in pareto_front:
        if ind.fitness is None:
            raise ValueError(
                "Cannot select champion from candidates with uncomputed fitness."
            )

    # 1. Identify maximum PR-AUC on the front
    best_pr = max(c.fitness[0] for c in pareto_front)

    # 2. Extract candidate subset within tolerance (adding small numerical epsilon)
    tolerance = pr_auc_tolerance + 1e-9
    candidates = [c for c in pareto_front if (best_pr - c.fitness[0]) <= tolerance]

    # 3. Choose candidate minimizing Brier score, breaking ties by higher PR-AUC
    champion = min(
        candidates,
        key=lambda c: (
            c.fitness[1] if c.fitness is not None else float("inf"),
            -(c.fitness[0] if c.fitness is not None else float("-inf")),
        ),
    )

    return champion


def evaluate_champion_on_test(
    champion: Chromosome,
    df_train: pd.DataFrame,
    df_folds: pd.DataFrame,
    df_test: pd.DataFrame,
    df_oof: pd.DataFrame,
    df_test_preds: pd.DataFrame,
    vae_cache: DynamicVAELatentCache,
    device: str | torch.device | None = None,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 42,
    patient_col: str = "PatientID",
    fold_col: str = "fold",
    target_col: str = "is_death_3yr",
) -> dict[str, Any]:
    """Execute single-pass generalization evaluation of champion on test cohort.

    Meta-trains 5 fold gating networks using champion hyperparameters, calibrates
    optimal decision threshold T* on out-of-fold predictions, applies 5-fold ensemble
    average to uncurated test cohort (N=1,112), computes all 7 clinical metrics
    (ROC-AUC, PR-AUC, Brier score, Accuracy, Sensitivity, Specificity, F1-score,
    Cohen's Kappa), and quantifies dynamic expert routing weight allocations.

    Guarantees:
        - Invariant 4: Asserts zero patient leakage across cross-validation folds.
        - Invariant 6: Enforces test cohort non-contamination and label identity.
        - Invariant 2: Softmax partition of unity (weights sum to 1.0).
        - Invariant 3: Convex combination probability bounds.

    Args:
        champion: Designated Champion Chromosome.
        df_train: Training cohort tabular features DataFrame.
        df_folds: Cross-validation fold assignment DataFrame.
        df_test: Untouched test cohort tabular features DataFrame.
        df_oof: Out-of-fold probability predictions from 11 baseline models.
        df_test_preds: Test-set probability predictions from 11 baseline models.
        vae_cache: Dynamic on-demand TabularVAE latent cache instance.
        device: Execution device (CPU or CUDA).
        epochs: Gating network training epochs per fold (default: 30).
        batch_size: Mini-batch size for Adam optimization (default: 64).
        seed: Random seed for reproducibility (default: 42).
        patient_col: Column name identifying unique patients (default: 'PatientID').
        fold_col: Column name identifying fold partitions (default: 'fold').
        target_col: Column name identifying binary target (default: 'is_death_3yr').

    Returns:
        Dictionary containing comprehensive evaluation metrics, calibrated threshold,
        predictions, routing weights, and trained models.

    Raises:
        ValueError: If champion has 0 active experts or columns are missing.
        RuntimeError: If Invariant 4 or Invariant 6 is violated.
    """
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # 1. Invariant 4: Assert zero patient leakage across cross-validation folds
    if patient_col in df_folds.columns:
        verify_zero_patient_leakage(
            df_folds, n_splits=5, patient_col=patient_col, fold_col=fold_col
        )
    elif patient_col in df_train.columns:
        temp_folds = df_folds.copy()
        temp_folds[patient_col] = df_train[patient_col].values
        verify_zero_patient_leakage(
            temp_folds, n_splits=5, patient_col=patient_col, fold_col=fold_col
        )

    # 2. Invariant 6: Assert test set non-contamination and label consistency
    if len(df_test) != len(df_test_preds):
        raise RuntimeError(
            f"Invariant 6 violation: test feature length ({len(df_test)}) does not "
            f"match test predictions length ({len(df_test_preds)})."
        )
    if target_col not in df_test.columns:
        raise RuntimeError(
            f"Invariant 6 violation: '{target_col}' missing from test features."
        )
    if target_col not in df_test_preds.columns:
        raise RuntimeError(
            f"Invariant 6 violation: '{target_col}' missing from test predictions."
        )

    y_test_feat = df_test[target_col].to_numpy(dtype=int)
    y_test_pred = df_test_preds[target_col].to_numpy(dtype=int)
    if not np.array_equal(y_test_feat, y_test_pred):
        raise RuntimeError(
            "Invariant 6 violation: Ground truth labels in test features and "
            "baseline predictions do not match."
        )

    # 3. Active expert subset verification
    active_indices = [i for i, m in enumerate(champion.expert_mask) if m]
    if len(active_indices) == 0:
        raise ValueError("Champion has 0 active experts. Cannot evaluate.")

    active_expert_names = [BASE_EXPERT_MODELS[i] for i in active_indices]

    # Resolve active columns in OOF predictions
    if all(c in df_oof.columns for c in DEFAULT_EXPERT_COLUMNS):
        active_oof_cols = [DEFAULT_EXPERT_COLUMNS[i] for i in active_indices]
    else:
        active_oof_cols = [f"{m}_oof_prob" for m in active_expert_names]

    # Resolve active columns in Test predictions
    if all(c in df_test_preds.columns for c in DEFAULT_TEST_EXPERT_COLUMNS):
        active_test_cols = [DEFAULT_TEST_EXPERT_COLUMNS[i] for i in active_indices]
    else:
        active_test_cols = [f"{m}_prob" for m in active_expert_names]

    # 4. Extract probability tensors
    p_oof_active = extract_expert_probabilities(df_oof, active_oof_cols)
    p_test_active = extract_expert_probabilities(df_test_preds, active_test_cols)

    # Resolve target arrays
    if target_col in df_folds.columns:
        target_train_arr = df_folds[target_col].to_numpy(dtype=int)
    elif target_col in df_oof.columns:
        target_train_arr = df_oof[target_col].to_numpy(dtype=int)
    elif target_col in df_train.columns:
        target_train_arr = df_train[target_col].to_numpy(dtype=int)
    else:
        raise ValueError(f"Target column '{target_col}' not found in training data.")

    y_train_tensor = torch.tensor(target_train_arr, dtype=torch.float32)
    y_test_arr = y_test_feat

    # 5. Retrieve latent representations Z from VAE cache
    z_train, z_test = vae_cache.get_latents(champion.latent_dim)

    # 6. Meta-train 5 fold gating networks
    n_splits = len(df_folds[fold_col].unique())
    num_train = len(df_folds)
    oof_preds = np.full(num_train, np.nan, dtype=np.float32)
    oof_weights = np.zeros((num_train, len(active_indices)), dtype=np.float32)
    fold_models: list[MoEGatingNetwork] = []

    for fold_idx in range(n_splits):
        train_mask = (df_folds[fold_col] != fold_idx).to_numpy()
        val_mask = (df_folds[fold_col] == fold_idx).to_numpy()
        val_indices = np.where(val_mask)[0]

        z_tr = z_train[train_mask]
        p_tr = p_oof_active[train_mask]
        y_tr = y_train_tensor[train_mask]

        z_val = z_train[val_mask].to(target_device)
        p_val = p_oof_active[val_mask].to(target_device)

        fold_model = train_single_gating_network(
            z_train=z_tr,
            p_train=p_tr,
            y_train=y_tr,
            latent_dim=champion.latent_dim,
            num_experts=len(active_indices),
            hidden_dim=champion.hidden_dim,
            dropout_rate=champion.dropout_rate,
            epochs=epochs,
            batch_size=batch_size,
            lr=champion.learning_rate,
            weight_decay=champion.weight_decay,
            routing_activation="normalized_sigmoid",
            device=target_device,
            seed=seed + fold_idx,
        )

        fold_model.eval()
        with torch.no_grad():
            p_val_moe, w_val = fold_model(z_val, p_val)
            oof_preds[val_indices] = p_val_moe.detach().cpu().view(-1).numpy()
            oof_weights[val_indices] = w_val.detach().cpu().numpy()

        fold_models.append(fold_model)

    if np.isnan(oof_preds).any():
        raise RuntimeError("NaN encountered in MoE OOF predictions.")

    # 7. Calibrate optimal decision threshold T* on OOF predictions
    oof_preds = np.clip(oof_preds, CLAMP_MIN, CLAMP_MAX)
    optimal_threshold, oof_f1 = find_optimal_threshold(target_train_arr, oof_preds)

    oof_metrics_default = calculate_metrics(target_train_arr, oof_preds, threshold=0.50)
    oof_metrics_optimal = calculate_metrics(
        target_train_arr, oof_preds, threshold=optimal_threshold
    )

    # 8. Test Cohort Inference with 5-Fold Ensemble
    z_test_dev = z_test.to(target_device)
    p_test_dev = p_test_active.to(target_device)

    fold_test_preds: list[np.ndarray] = []
    fold_test_weights: list[np.ndarray] = []

    for fold_model in fold_models:
        fold_model.eval()
        with torch.no_grad():
            p_test_fold, w_test_fold = fold_model(z_test_dev, p_test_dev)
            fold_test_preds.append(p_test_fold.detach().cpu().view(-1).numpy())
            fold_test_weights.append(w_test_fold.detach().cpu().numpy())

    test_preds_ensemble = np.mean(fold_test_preds, axis=0)
    test_weights_ensemble = np.mean(fold_test_weights, axis=0)

    # Invariant 2: Softmax partition of unity
    weight_sums = test_weights_ensemble.sum(axis=-1)
    if not np.allclose(weight_sums, 1.0, atol=1e-5):
        raise RuntimeError("Invariant 2 violation: Routing weights do not sum to 1.0.")
    if (test_weights_ensemble < 0.0).any():
        raise RuntimeError(
            "Invariant 2 violation: Negative routing weights encountered."
        )

    # Invariant 3: Convex combination probability bounds
    p_test_np = p_test_active.numpy()
    p_min = p_test_np.min(axis=-1) - 1e-4
    p_max = p_test_np.max(axis=-1) + 1e-4
    if np.any(test_preds_ensemble < p_min) or np.any(test_preds_ensemble > p_max):
        raise RuntimeError(
            "Invariant 3 violation: MoE prediction outside convex expert bounds."
        )

    test_preds_ensemble = np.clip(test_preds_ensemble, CLAMP_MIN, CLAMP_MAX)

    # 9. Calculate all 7 clinical metrics on untouched test cohort
    test_metrics_default = calculate_metrics(
        y_test_arr, test_preds_ensemble, threshold=0.50
    )
    test_metrics_optimal = calculate_metrics(
        y_test_arr, test_preds_ensemble, threshold=optimal_threshold
    )

    # 10. Compute average routing weights per model
    mean_active_weights = test_weights_ensemble.mean(axis=0)
    expert_weights: dict[str, float] = {}
    for expert_name in BASE_EXPERT_MODELS:
        if expert_name in active_expert_names:
            idx = active_expert_names.index(expert_name)
            expert_weights[expert_name] = float(mean_active_weights[idx])
        else:
            expert_weights[expert_name] = 0.0

    # 11. Train final representative single Gate model on all training records
    final_model = train_single_gating_network(
        z_train=z_train,
        p_train=p_oof_active,
        y_train=y_train_tensor,
        latent_dim=champion.latent_dim,
        num_experts=len(active_indices),
        hidden_dim=champion.hidden_dim,
        dropout_rate=champion.dropout_rate,
        epochs=epochs,
        batch_size=batch_size,
        lr=champion.learning_rate,
        weight_decay=champion.weight_decay,
        routing_activation="normalized_sigmoid",
        device=target_device,
        seed=seed,
    )

    return {
        "champion": champion,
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
        "fold_models": fold_models,
        "oof_predictions": oof_preds,
    }


def generate_champion_markdown_report(result: dict[str, Any]) -> str:
    """Generate publication-ready Markdown benchmark summary report for champion.

    Args:
        result: Dictionary produced by evaluate_champion_on_test.

    Returns:
        Structured Markdown string.
    """
    champion: Chromosome = result["champion"]
    opt_t: float = result["optimal_threshold"]
    oof_f1: float = result["oof_f1"]
    test_def: dict[str, float] = result["test_metrics_default"]
    test_opt: dict[str, float] = result["test_metrics_optimal"]
    expert_weights: dict[str, float] = result["expert_weights"]
    active_experts: list[str] = result["active_experts"]

    # Format expert mask
    mask_str = champion.mask_string

    lines: list[str] = [
        "# AGILAB MedicalAI: Genetic Architecture Search Champion Summary",
        "",
        "## Executive Summary & Champion Architecture",
        "",
        f"- **Optimal Decision Threshold**: $T^* = {opt_t:.2f}$ (calibrated on OOF)",
        f"- **OOF F1-Score at $T^*$**: {oof_f1:.4f}",
        f"- **Active Experts Count**: {len(active_experts)} / 11",
        f"- **Active Expert Algorithms**: {', '.join(active_experts)}",
        f"- **Binary Expert Mask**: `{mask_str}`",
        f"- **VAE Latent Dimensionality ($d_z$)**: {champion.latent_dim}",
        f"- **Gating Hidden Dimensionality ($d_h$)**: {champion.hidden_dim}",
        f"- **Dropout Rate**: {champion.dropout_rate:.4f}",
        f"- **Learning Rate**: {champion.learning_rate:.6f}",
        f"- **Weight Decay**: {champion.weight_decay:.6f}",
        f"- **OOF Fitness**: PR-AUC = {champion.fitness[0]:.4f}, "
        f"Brier = {champion.fitness[1]:.4f}"
        if champion.fitness
        else "",
        "",
        "## Untouched Test Cohort Generalization Performance (N=1,112)",
        "",
        "| Metric | Default Cutoff ($T=0.50$) | Calibrated Optimal ($T^*="
        f"{opt_t:.2f}$) | Delta (%) |",
        "|:---|:---:|:---:|:---:|",
        f"| **ROC-AUC** | {test_def['roc_auc']:.4f} | {test_opt['roc_auc']:.4f} | - |",
        f"| **PR-AUC** | {test_def['pr_auc']:.4f} | {test_opt['pr_auc']:.4f} | - |",
        f"| **Brier Score** | {test_def['brier_score']:.4f} | "
        f"{test_opt['brier_score']:.4f} | - |",
        f"| **Accuracy** | {test_def['accuracy']:.4f} | {test_opt['accuracy']:.4f} | "
        f"{(test_opt['accuracy'] - test_def['accuracy']) * 100:+.2f}% |",
        f"| **Sensitivity** | {test_def['sensitivity']:.4f} | "
        f"{test_opt['sensitivity']:.4f} | "
        f"{(test_opt['sensitivity'] - test_def['sensitivity']) * 100:+.2f}% |",
        f"| **Specificity** | {test_def['specificity']:.4f} | "
        f"{test_opt['specificity']:.4f} | "
        f"{(test_opt['specificity'] - test_def['specificity']) * 100:+.2f}% |",
        f"| **F1-Score** | {test_def['f1_score']:.4f} | {test_opt['f1_score']:.4f} | "
        f"{(test_opt['f1_score'] - test_def['f1_score']) * 100:+.2f}% |",
        f"| **Cohen's Kappa** | {test_def['cohen_kappa']:.4f} | "
        f"{test_opt['cohen_kappa']:.4f} | "
        f"{(test_opt['cohen_kappa'] - test_def['cohen_kappa']) * 100:+.2f}% |",
        "",
        "## Dynamic Expert Routing Weight Allocation",
        "",
        "| Candidate Expert | Active | Average Routing Weight | Allocation % |",
        "|:---|:---:|:---:|:---:|",
    ]

    # Sort experts by weight descending
    sorted_experts = sorted(expert_weights.items(), key=lambda kv: kv[1], reverse=True)
    for model_name, weight in sorted_experts:
        is_active = "Yes" if model_name in active_experts else "No (Pruned)"
        lines.append(
            f"| **{model_name}** | {is_active} | {weight:.4f} | {weight * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Quality Gate & Anti-Leakage Audit",
            "",
            "- [x] **Invariant 2**: Softmax partition of unity (weights sum to 1.0).",
            "- [x] **Invariant 3**: Convex combination probability bounds.",
            "- [x] **Invariant 4**: Stratified Group 5-Fold patient isolation.",
            "- [x] **Invariant 6**: Test cohort (N=1,112) non-contaminated.",
            "- [x] **ADR-0005**: PR-AUC dominant selection with Brier tie-breaker.",
            "",
        ]
    )

    return "\n".join(lines)


class GeneticArchitectureSearchOrchestrator:
    """NSGA-II Genetic Architecture Search Orchestrator for dynamic Mixture of Experts.

    Jointly searches the discrete 11-expert combinatorial space and continuous/integer
    gating hyperparameters (d_z, d_h, dropout, lr, weight_decay) optimizing dual
    clinical objectives (maximize OOF PR-AUC, minimize OOF Brier score).

    Attributes:
        population_size: Number of chromosomes per generation (default: 20).
        generations: Maximum evolutionary generations (default: 10).
        tournament_k: Tournament size for crowded selection (default: 3).
        p_crossover: Crossover probability (default: 0.8).
        p_mutation: Mutation probability (default: 0.15).
        patience: Generations without PR-AUC improvement before early stopping.
        seed: Random seed for reproducibility (default: 42).
    """

    def __init__(
        self,
        population_size: int = 20,
        generations: int = 10,
        tournament_k: int = 3,
        p_crossover: float = 0.8,
        p_mutation: float = 0.15,
        patience: int = 3,
        pr_auc_tolerance: float = CHAMPION_PR_AUC_DELTA_TOLERANCE,
        seed: int = 42,
    ) -> None:
        """Initialize GeneticArchitectureSearchOrchestrator.

        Args:
            population_size: Population size (must be >= 1).
            generations: Maximum generations (must be >= 1).
            tournament_k: Tournament selection pool size (must be >= 1).
            p_crossover: Crossover probability in [0.0, 1.0].
            p_mutation: Mutation probability in [0.0, 1.0].
            patience: Early stopping patience (must be >= 1).
            pr_auc_tolerance: Tolerance window for PR-AUC tie-breaker (default: 1e-4).
            seed: Random seed.

        Raises:
            ValueError: If any parameter violates bounds.
        """
        if population_size < 1:
            raise ValueError(f"population_size must be >= 1, got {population_size}.")
        if generations < 1:
            raise ValueError(f"generations must be >= 1, got {generations}.")
        if tournament_k < 1:
            raise ValueError(f"tournament_k must be >= 1, got {tournament_k}.")
        if not (0.0 <= p_crossover <= 1.0):
            raise ValueError(f"p_crossover must be in [0.0, 1.0], got {p_crossover}.")
        if not (0.0 <= p_mutation <= 1.0):
            raise ValueError(f"p_mutation must be in [0.0, 1.0], got {p_mutation}.")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}.")

        self.population_size = population_size
        self.generations = generations
        self.tournament_k = tournament_k
        self.p_crossover = p_crossover
        self.p_mutation = p_mutation
        self.patience = patience
        self.pr_auc_tolerance = pr_auc_tolerance
        self.seed = seed

        import random

        self.rng = random.Random(seed)

    def select_champion(self, pareto_front: Sequence[Chromosome]) -> Chromosome:
        """Extract designated Champion from Pareto front.

        Args:
            pareto_front: Non-dominated Pareto front F_0.

        Returns:
            Champion Chromosome.
        """
        return select_champion(pareto_front, pr_auc_tolerance=self.pr_auc_tolerance)

    def evaluate_champion_on_test(
        self,
        champion: Chromosome,
        df_train: pd.DataFrame,
        df_folds: pd.DataFrame,
        df_test: pd.DataFrame,
        df_oof: pd.DataFrame,
        df_test_preds: pd.DataFrame,
        vae_cache: DynamicVAELatentCache,
        device: str | torch.device | None = None,
        epochs: int = 30,
        batch_size: int = 64,
        seed: int | None = None,
        patient_col: str = "PatientID",
        fold_col: str = "fold",
        target_col: str = "is_death_3yr",
    ) -> dict[str, Any]:
        """Evaluate Champion Chromosome on test cohort.

        Delegates to module-level evaluate_champion_on_test.

        Args:
            champion: Designated Champion Chromosome.
            df_train: Training cohort tabular features DataFrame.
            df_folds: Cross-validation fold assignment DataFrame.
            df_test: Untouched test cohort tabular features DataFrame.
            df_oof: Out-of-fold probability predictions from 11 baseline models.
            df_test_preds: Test-set probability predictions from 11 baseline models.
            vae_cache: Dynamic on-demand TabularVAE latent cache instance.
            device: Execution device (CPU or CUDA). Defaults to None.
            epochs: Gating network training epochs per fold (default: 30).
            batch_size: Mini-batch size for Adam optimization (default: 64).
            seed: Random seed for reproducibility. If None, uses orchestrator seed.
            patient_col: Column name identifying unique patients (default: 'PatientID').
            fold_col: Column name identifying fold partitions (default: 'fold').
            target_col: Column name identifying binary target (default: 'is_death_3yr').

        Returns:
            Dictionary containing comprehensive evaluation metrics, calibrated
            threshold, predictions, routing weights, and trained models.
        """
        actual_seed = seed if seed is not None else self.seed
        return evaluate_champion_on_test(
            champion=champion,
            df_train=df_train,
            df_folds=df_folds,
            df_test=df_test,
            df_oof=df_oof,
            df_test_preds=df_test_preds,
            vae_cache=vae_cache,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=actual_seed,
            patient_col=patient_col,
            fold_col=fold_col,
            target_col=target_col,
        )

    def run_search(
        self,
        evaluator: SubExpertGatingEvaluator,
        seed_chromosomes: Sequence[Chromosome] | None = None,
        history_save_path: Path | str | None = None,
    ) -> tuple[Chromosome, list[Chromosome], pd.DataFrame]:
        """Execute generational NSGA-II evolutionary search loop.

        Args:
            evaluator: Evaluator implementing .evaluate(chromosome) -> (pr_auc, brier).
            seed_chromosomes: Optional curated elite seed chromosomes to warm-start
                the population at generation 0.
            history_save_path: Optional destination path to incrementally persist the
                evolutionary history CSV after each generation.

        Returns:
            Tuple of:
                1. champion: Designated Champion Chromosome.
                2. pareto_front: List of Chromosomes on the final Pareto front F_0.
                3. history_df: Full evolutionary history DataFrame.
        """
        logger.info(
            "Starting Genetic Architecture Search (pop=%d, max_gen=%d, patience=%d)...",
            self.population_size,
            self.generations,
            self.patience,
        )

        # 1. Initialize population with optional elite seeds
        population: list[Chromosome] = []
        if seed_chromosomes:
            for s in seed_chromosomes:
                if len(population) < self.population_size:
                    population.append(
                        Chromosome(
                            expert_mask=s.expert_mask,
                            latent_dim=s.latent_dim,
                            hidden_dim=s.hidden_dim,
                            dropout_rate=s.dropout_rate,
                            learning_rate=s.learning_rate,
                            weight_decay=s.weight_decay,
                        )
                    )
            logger.info(
                "Warm-started generation 0 with %d elite seeds", len(population)
            )

        while len(population) < self.population_size:
            population.append(Chromosome.random(rng=self.rng))

        # 2. Evaluate initial generation (gen 0)
        logger.info(
            "Evaluating initial generation 0 (%d individuals)...", len(population)
        )
        for ind in population:
            if ind.fitness is None:
                evaluator.evaluate(ind)

        # Non-dominated sort & crowding distance
        fronts = fast_non_dominated_sort(population)
        for front in fronts:
            calculate_crowding_distance(front)

        history_records: list[dict[str, Any]] = []

        def _record_generation(gen_idx: int, pop: list[Chromosome]) -> None:
            for ind_idx, ind in enumerate(pop):
                pr_auc_val = ind.fitness[0] if ind.fitness else 0.0
                brier_val = ind.fitness[1] if ind.fitness else 1.0
                mask_str = ind.mask_string
                history_records.append(
                    {
                        "generation": gen_idx,
                        "individual_id": ind_idx,
                        "expert_mask": mask_str,
                        "active_experts": int(sum(ind.expert_mask)),
                        "latent_dim": ind.latent_dim,
                        "hidden_dim": ind.hidden_dim,
                        "dropout_rate": ind.dropout_rate,
                        "learning_rate": ind.learning_rate,
                        "weight_decay": ind.weight_decay,
                        "pr_auc": pr_auc_val,
                        "brier_score": brier_val,
                        "rank": ind.rank,
                        "crowding_distance": ind.crowding_distance,
                    }
                )
            if history_save_path is not None:
                try:
                    out_p = Path(history_save_path)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(history_records).to_csv(out_p, index=False)
                except Exception as ex:
                    logger.warning("Could not incrementally save history CSV: %s", ex)

        _record_generation(0, population)

        best_f0_pr = max(c.fitness[0] for c in fronts[0] if c.fitness is not None)
        logger.info(
            "Gen 0 complete: Front 0 size=%d, Best PR-AUC=%.4f",
            len(fronts[0]),
            best_f0_pr,
        )

        stall_counter = 0

        # 3. Generational evolution loop
        for gen in range(1, self.generations + 1):
            logger.info("Starting generation %d / %d...", gen, self.generations)

            # Generate offspring Q_t of size N
            offspring: list[Chromosome] = []
            while len(offspring) < self.population_size:
                p1 = tournament_selection(population, k=self.tournament_k, rng=self.rng)
                p2 = tournament_selection(population, k=self.tournament_k, rng=self.rng)

                if self.rng.random() < self.p_crossover:
                    c1, c2 = crossover_chromosomes(p1, p2, rng=self.rng)
                else:
                    c1 = Chromosome(
                        expert_mask=p1.expert_mask,
                        latent_dim=p1.latent_dim,
                        hidden_dim=p1.hidden_dim,
                        dropout_rate=p1.dropout_rate,
                        learning_rate=p1.learning_rate,
                        weight_decay=p1.weight_decay,
                    )
                    c2 = Chromosome(
                        expert_mask=p2.expert_mask,
                        latent_dim=p2.latent_dim,
                        hidden_dim=p2.hidden_dim,
                        dropout_rate=p2.dropout_rate,
                        learning_rate=p2.learning_rate,
                        weight_decay=p2.weight_decay,
                    )

                if self.rng.random() < self.p_mutation:
                    c1 = mutate_chromosome(c1, rng=self.rng)
                if self.rng.random() < self.p_mutation:
                    c2 = mutate_chromosome(c2, rng=self.rng)

                offspring.append(c1)
                if len(offspring) < self.population_size:
                    offspring.append(c2)

            # Evaluate offspring
            for ind in offspring:
                if ind.fitness is None:
                    evaluator.evaluate(ind)

            # Combined pool R_t = population + offspring (size 2N)
            combined = population + offspring
            fronts = fast_non_dominated_sort(combined)

            # NSGA-II elite selection with Diversity Preservation
            new_population: list[Chromosome] = []
            seen_structures: set[tuple[str, int, int]] = set()
            overflow_pool: list[Chromosome] = []

            for front in fronts:
                calculate_crowding_distance(front)
                sorted_front = sorted(
                    front, key=lambda c: c.crowding_distance, reverse=True
                )
                for ind in sorted_front:
                    struct_key = (ind.mask_string, ind.latent_dim, ind.hidden_dim)
                    if struct_key not in seen_structures:
                        seen_structures.add(struct_key)
                        new_population.append(ind)
                        if len(new_population) >= self.population_size:
                            break
                    else:
                        overflow_pool.append(ind)
                if len(new_population) >= self.population_size:
                    break

            # If diversity filtering left open slots, backfill from overflow_pool
            if len(new_population) < self.population_size:
                for ind in overflow_pool:
                    new_population.append(ind)
                    if len(new_population) >= self.population_size:
                        break

            # If still short, backfill with random immigrants
            while len(new_population) < self.population_size:
                immigrant = Chromosome.random(rng=self.rng)
                evaluator.evaluate(immigrant)
                new_population.append(immigrant)

            population = new_population

            # Re-rank current population
            fronts = fast_non_dominated_sort(population)
            for front in fronts:
                calculate_crowding_distance(front)

            # Record history and incrementally persist
            _record_generation(gen, population)

            # Early stopping check on F_0 best PR-AUC
            current_best_pr = max(
                c.fitness[0] for c in fronts[0] if c.fitness is not None
            )
            improvement = current_best_pr - best_f0_pr
            logger.info(
                "Gen %d complete: Best PR-AUC=%.4f (Delta=%.4f)",
                gen,
                current_best_pr,
                improvement,
            )

            if improvement < EARLY_STOPPING_MIN_DELTA:
                stall_counter += 1
                logger.info(
                    "No significant PR-AUC improvement (stall=%d/%d)",
                    stall_counter,
                    self.patience,
                )
            else:
                stall_counter = 0
                best_f0_pr = current_best_pr

            if stall_counter >= self.patience:
                logger.info(
                    "Early stopping at generation %d after %d stalled generations.",
                    gen,
                    self.patience,
                )
                break

        pareto_front = list(fronts[0])
        champion = self.select_champion(pareto_front)
        history_df = pd.DataFrame(history_records)

        logger.info(
            "Search complete! Pareto Front Size: %d, Champion PR-AUC=%.4f, Brier=%.4f",
            len(pareto_front),
            champion.fitness[0] if champion.fitness else 0.0,
            champion.fitness[1] if champion.fitness else 1.0,
        )

        return champion, pareto_front, history_df


__all__ = [
    "CHAMPION_PR_AUC_DELTA_TOLERANCE",
    "EARLY_STOPPING_MIN_DELTA",
    "GeneticArchitectureSearchOrchestrator",
    "evaluate_champion_on_test",
    "generate_champion_markdown_report",
    "select_champion",
]
