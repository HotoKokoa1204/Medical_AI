"""Module: moe
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Mixture-of-Experts package for Tabular VAE Representation and Gating.
"""

from agilab_lib.moe.gating import (
    CLAMP_MAX,
    CLAMP_MIN,
    MoEGatingNetwork,
    ResidualBlock,
    compute_moe_loss,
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
    "DEFAULT_EXPERT_COLUMNS",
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
]
