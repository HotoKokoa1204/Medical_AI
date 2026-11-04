"""Module: __init__
Stage: Library
Author: KafuuChino
Date: 2026-11-03
Description: AGILAB MedicalAI Core Library for Clean-Slate Hemodialysis Prognosis.
"""

from agilab_lib.modeling import (
    BenchmarkModelResult,
    BenchmarkSuiteResult,
    calculate_metrics,
    evaluate_model_cv_and_test,
    find_optimal_threshold,
    get_model_zoo,
    run_benchmark_suite,
)
from agilab_lib.moe import (
    CLAMP_MAX,
    CLAMP_MIN,
    MoEGatingNetwork,
    ResidualBlock,
    TabularVAE,
    compute_moe_loss,
    compute_vae_loss,
    identify_feature_types,
    load_tabular_vae,
    train_tabular_vae,
)
from agilab_lib.preprocessing import (
    CATEGORICAL_COLUMNS,
    COMORBIDITY_COLUMNS,
    CONSTANT_COLUMNS_TO_DROP,
    CV_FOLD_COLUMN,
    CV_N_SPLITS,
    CV_RANDOM_STATE,
    HIGH_MISSING_DROPS,
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN,
    LABEL_COLUMN_3YR,
    NUMERICAL_COLUMNS,
    TARGET_LEAKAGE_COLUMNS,
    build_preprocessor,
    engineer_features,
    load_longitudinal_cohort,
    partition_stratified_group_5fold,
    quarantine_target_leakage,
    split_patient_cohort,
)
from agilab_lib.visualization import (
    plot_benchmark_pr_curves,
    plot_benchmark_roc_curves,
    plot_top_feature_importance,
)

__all__ = [
    "TabularVAE",
    "compute_vae_loss",
    "identify_feature_types",
    "load_tabular_vae",
    "train_tabular_vae",
    "MoEGatingNetwork",
    "ResidualBlock",
    "compute_moe_loss",
    "CLAMP_MIN",
    "CLAMP_MAX",
    "load_longitudinal_cohort",
    "split_patient_cohort",
    "quarantine_target_leakage",
    "engineer_features",
    "build_preprocessor",
    "partition_stratified_group_5fold",
    "plot_benchmark_roc_curves",
    "plot_benchmark_pr_curves",
    "plot_top_feature_importance",
    "get_model_zoo",
    "find_optimal_threshold",
    "calculate_metrics",
    "evaluate_model_cv_and_test",
    "run_benchmark_suite",
    "BenchmarkModelResult",
    "BenchmarkSuiteResult",
    "TARGET_LEAKAGE_COLUMNS",
    "IDENTIFIER_COLUMNS",
    "CONSTANT_COLUMNS_TO_DROP",
    "HIGH_MISSING_DROPS",
    "LABEL_COLUMN",
    "LABEL_COLUMN_3YR",
    "CV_N_SPLITS",
    "CV_RANDOM_STATE",
    "CV_FOLD_COLUMN",
    "COMORBIDITY_COLUMNS",
    "CATEGORICAL_COLUMNS",
    "NUMERICAL_COLUMNS",
]
