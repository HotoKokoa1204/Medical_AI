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
import random
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch

from agilab_lib.moe.evaluator import SubExpertGatingEvaluator
from agilab_lib.moe.genetic import (
    Chromosome,
    calculate_crowding_distance,
    crossover_chromosomes,
    fast_non_dominated_sort,
    mutate_chromosome,
    tournament_selection,
)
from agilab_lib.moe.vae_cache import DynamicVAELatentCache

logger = logging.getLogger(__name__)

# Canonical tie-breaker window for PR-AUC dominance per ADR-0005 (GA 2.0)
CHAMPION_PR_AUC_DELTA_TOLERANCE: float = 1e-4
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

    Delegates directly to `SubExpertGatingEvaluator.evaluate_test` so OOF search
    and final test evaluation share the exact same 5-fold CV gating loop and
    anti-leakage invariant checks.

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
        RuntimeError: If Invariant 2, 3, 4, or 6 is violated.
    """
    n_splits = (
        int(df_folds[fold_col].nunique())
        if fold_col in df_folds.columns and df_folds[fold_col].nunique() > 0
        else 5
    )
    evaluator = SubExpertGatingEvaluator(
        df_train=df_train,
        df_folds=df_folds,
        df_oof=df_oof,
        vae_cache=vae_cache,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        n_splits=n_splits,
        seed=seed,
        patient_col=patient_col,
        fold_col=fold_col,
        target_col=target_col,
    )
    return evaluator.evaluate_test(
        chromosome=champion,
        df_test=df_test,
        df_test_preds=df_test_preds,
    )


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
        population_size: Number of chromosomes per generation (default: 50).
        generations: Maximum evolutionary generations (default: 40).
        tournament_k: Tournament size for crowded selection (default: 3).
        p_crossover: Crossover probability (default: 0.85).
        p_mutation: Mutation probability (default: 0.20).
        patience: Generations without PR-AUC improvement before early stopping
            (default: 10).
        pr_auc_tolerance: Tolerance window for PR-AUC tie-breaker (default: 1e-4).
        seed: Random seed for reproducibility (default: 42).
    """

    def __init__(
        self,
        population_size: int = 50,
        generations: int = 40,
        tournament_k: int = 3,
        p_crossover: float = 0.85,
        p_mutation: float = 0.20,
        patience: int = 10,
        pr_auc_tolerance: float = CHAMPION_PR_AUC_DELTA_TOLERANCE,
        seed: int = 42,
    ) -> None:
        """Initialize GeneticArchitectureSearchOrchestrator.

        Args:
            population_size: Population size (must be >= 1, default: 50).
            generations: Maximum generations (must be >= 1, default: 40).
            tournament_k: Tournament selection pool size (must be >= 1).
            p_crossover: Crossover probability in [0.0, 1.0] (default: 0.85).
            p_mutation: Mutation probability in [0.0, 1.0] (default: 0.20).
            patience: Early stopping patience (must be >= 1, default: 10).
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

        self.rng = random.Random(seed)

    def select_champion(self, pareto_front: Sequence[Chromosome]) -> Chromosome:
        """Extract designated Champion from Pareto front.

        Args:
            pareto_front: Non-dominated Pareto front F_0.

        Returns:
            Champion Chromosome.
        """
        return select_champion(pareto_front, pr_auc_tolerance=self.pr_auc_tolerance)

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
