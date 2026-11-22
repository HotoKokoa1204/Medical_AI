"""Module: moe
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Mixture-of-Experts package for Tabular VAE Representation, Gating,
and Test-Set Benchmark Evaluation.
"""

from agilab_lib.moe.evaluator import (
    BASE_EXPERT_MODELS,
    BENCHMARK_METRIC_COLUMNS,
    DEFAULT_TEST_EXPERT_COLUMNS,
    MoEEvaluationResult,
    evaluate_moe_on_test_set,
    generate_moe_benchmark_reports,
    run_moe_evaluation_pipeline,
)
from agilab_lib.moe.gating import (
    CLAMP_MAX,
    CLAMP_MIN,
    MoEGatingNetwork,
    ResidualBlock,
    compute_moe_loss,
)
from agilab_lib.moe.genetic import (
    DROPOUT_RATE_BOUNDS,
    HIDDEN_DIM_BOUNDS,
    LATENT_DIM_BOUNDS,
    LEARNING_RATE_BOUNDS,
    WEIGHT_DECAY_BOUNDS,
    Chromosome,
    IntCallable,
    calculate_crowding_distance,
    crossover_chromosomes,
    crossover_sbx,
    crossover_uniform_binary,
    crowded_comparison,
    dominates,
    fast_non_dominated_sort,
    mutate_bitflip,
    mutate_chromosome,
    mutate_polynomial,
    tournament_selection,
)
from agilab_lib.moe.trainer import (
    DEFAULT_EXPERT_COLUMNS,
    EXCLUDED_TABULAR_COLUMNS,
    MoETrainingResult,
    extract_expert_probabilities,
    extract_latent_representations,
    load_moe_gate,
    run_moe_pipeline,
    save_moe_gate,
    train_moe_cv_and_gate,
    train_single_gating_network,
    verify_zero_patient_leakage,
)
from agilab_lib.moe.vae import (
    TabularVAE,
    compute_vae_loss,
    identify_feature_types,
    load_tabular_vae,
    train_tabular_vae,
)
from agilab_lib.moe.vae_cache import (
    DynamicVAELatentCache,
)
from agilab_lib.moe.visualization import (
    plot_moe_gating_weights_distribution,
    plot_moe_roc_pr_comparison,
)

__all__ = [
    "MoEGatingNetwork",
    "ResidualBlock",
    "compute_moe_loss",
    "CLAMP_MIN",
    "CLAMP_MAX",
    "TabularVAE",
    "compute_vae_loss",
    "identify_feature_types",
    "train_tabular_vae",
    "load_tabular_vae",
    "DynamicVAELatentCache",
    "DEFAULT_EXPERT_COLUMNS",
    "DEFAULT_TEST_EXPERT_COLUMNS",
    "BASE_EXPERT_MODELS",
    "BENCHMARK_METRIC_COLUMNS",
    "EXCLUDED_TABULAR_COLUMNS",
    "verify_zero_patient_leakage",
    "extract_latent_representations",
    "extract_expert_probabilities",
    "train_single_gating_network",
    "train_moe_cv_and_gate",
    "save_moe_gate",
    "load_moe_gate",
    "run_moe_pipeline",
    "MoETrainingResult",
    "evaluate_moe_on_test_set",
    "generate_moe_benchmark_reports",
    "run_moe_evaluation_pipeline",
    "MoEEvaluationResult",
    "plot_moe_roc_pr_comparison",
    "plot_moe_gating_weights_distribution",
    "Chromosome",
    "IntCallable",
    "LATENT_DIM_BOUNDS",
    "HIDDEN_DIM_BOUNDS",
    "DROPOUT_RATE_BOUNDS",
    "LEARNING_RATE_BOUNDS",
    "WEIGHT_DECAY_BOUNDS",
    "crossover_uniform_binary",
    "crossover_sbx",
    "crossover_chromosomes",
    "mutate_bitflip",
    "mutate_polynomial",
    "mutate_chromosome",
    "dominates",
    "fast_non_dominated_sort",
    "calculate_crowding_distance",
    "crowded_comparison",
    "tournament_selection",
]
