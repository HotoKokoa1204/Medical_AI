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

__all__ = [
    "MoEGatingNetwork",
    "ResidualBlock",
    "compute_moe_loss",
    "CLAMP_MIN",
    "CLAMP_MAX",
]
