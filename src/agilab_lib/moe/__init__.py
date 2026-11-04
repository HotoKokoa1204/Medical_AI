"""Module: __init__
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Mixture-of-Experts (MoE) representation learning and gating module.
"""

from agilab_lib.moe.vae import (
    TabularVAE,
    compute_vae_loss,
    identify_feature_types,
    load_tabular_vae,
    train_tabular_vae,
)

__all__ = [
    "TabularVAE",
    "compute_vae_loss",
    "identify_feature_types",
    "train_tabular_vae",
    "load_tabular_vae",
]
