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
]
