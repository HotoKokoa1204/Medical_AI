"""Module: gating
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Dynamic Softmax Gating Network and Clamped Convex Fusion for Tabular MoE.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

CLAMP_MIN: float = 1e-4
CLAMP_MAX: float = 1.0 - 1e-4


class ResidualBlock(nn.Module):
    """Residual block with LayerNorm, ReLU, and Dropout.

    Backbone residual unit processing hidden representations with a skip connection:
    Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> LayerNorm -> Skip (+ x) -> ReLU.
    """

    def __init__(self, hidden_dim: int, dropout_rate: float = 0.15) -> None:
        """Initialize the ResidualBlock.

        Args:
            hidden_dim: Dimensionality of hidden representation.
            dropout_rate: Dropout probability.
        """
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through residual block.

        Args:
            x: Input tensor of shape (..., hidden_dim).

        Returns:
            Output tensor of shape (..., hidden_dim) with residual addition and ReLU.
        """
        residual = x
        out = self.fc1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.norm2(out)
        return self.relu(out + residual)


class MoEGatingNetwork(nn.Module):
    """Dynamic Softmax Gating Network for Tabular Mixture-of-Experts.

    Conditioned on the latent representation Z (from TabularVAE) and base expert
    probability predictions P, this network dynamically predicts routing weights
    across all experts to form a clamped convex probability fusion.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        num_experts: int = 11,
        hidden_dim: int = 64,
        dropout_rate: float = 0.15,
        routing_activation: str = "softmax",
    ) -> None:
        """Initialize MoEGatingNetwork.

        Args:
            latent_dim: Dimension of latent representation Z from VAE (default: 32).
            num_experts: Number of base expert models (default: 11).
            hidden_dim: Hidden dimension of gating network backbone (default: 64).
            dropout_rate: Dropout probability for regularization (default: 0.15).
            routing_activation: Routing activation function for gating weights.
                Choices: 'softmax', 'normalized_sigmoid',
                'weighted_average_sigmoid', 'sigmoid' (default: 'softmax').
        """
        super().__init__()
        valid_activations = (
            "softmax",
            "normalized_sigmoid",
            "weighted_average_sigmoid",
            "sigmoid",
        )
        if routing_activation.lower() not in valid_activations:
            raise ValueError(
                f"Unknown routing_activation: {routing_activation}. "
                f"Expected one of {valid_activations}"
            )
        self.latent_dim = latent_dim
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.routing_activation = routing_activation.lower()

        input_dim = latent_dim + num_experts
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.res_block = ResidualBlock(hidden_dim=hidden_dim, dropout_rate=dropout_rate)
        self.post_residual_dropout = nn.Dropout(dropout_rate)
        self.output_proj = nn.Linear(hidden_dim, num_experts)

        # Initialize output projection weights and biases:
        # Small normal values (std=0.001) and zero bias guarantee initial softmax
        # routing starts approximately uniform (1 / num_experts ~ 0.0909).
        nn.init.normal_(self.output_proj.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.output_proj.bias)

    def compute_raw_weights(self, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Compute raw unnormalized routing weights prior to division by sum.

        Args:
            z: Latent representation tensor of shape (batch_size, latent_dim).
            p: Base expert probability tensor of shape (batch_size, num_experts).

        Returns:
            Raw confidence weights tensor of shape (batch_size, num_experts).

        Raises:
            ValueError: If z or p features do not match configured dimensions.
        """
        if z.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected z dimension {self.latent_dim}, got {z.shape[-1]}"
            )
        if p.shape[-1] != self.num_experts:
            raise ValueError(
                f"Expected p dimension {self.num_experts}, got {p.shape[-1]}"
            )

        orig_device = z.device
        param_device = next(self.parameters()).device
        if z.device != param_device:
            z = z.to(param_device)
        if p.device != param_device:
            p = p.to(param_device)

        p_clamped = torch.clamp(p, min=CLAMP_MIN, max=CLAMP_MAX)
        x = torch.cat([z, p_clamped], dim=-1)
        h = self.input_proj(x)
        h = self.res_block(h)
        h = self.post_residual_dropout(h)
        logits = self.output_proj(h)

        if self.routing_activation == "softmax":
            weights = torch.softmax(logits, dim=-1)
        elif self.routing_activation in (
            "normalized_sigmoid",
            "weighted_average_sigmoid",
            "sigmoid",
        ):
            weights = torch.sigmoid(logits)
        else:
            raise ValueError(f"Unknown routing_activation: {self.routing_activation}")

        if orig_device != param_device:
            return weights.to(orig_device)
        return weights

    def compute_gating_weights(self, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Compute relative gating weights summing to 1.0 (partition of unity).

        Args:
            z: Latent representation tensor of shape (batch_size, latent_dim).
            p: Base expert probability tensor of shape (batch_size, num_experts).

        Returns:
            Gating weights tensor lying on probability simplex (sum to 1.0).
        """
        raw_w = self.compute_raw_weights(z, p)
        if self.routing_activation in (
            "normalized_sigmoid",
            "weighted_average_sigmoid",
        ):
            denom = torch.clamp(torch.sum(raw_w, dim=-1, keepdim=True), min=1e-8)
            return raw_w / denom
        return raw_w

    def forward(
        self, z: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform forward pass computing gating weights and convex prediction fusion.

        Under 'normalized_sigmoid' / 'weighted_average_sigmoid', computes the
        textbook weighted average:
            p_moe = sum(w_i * p_i) / sum(w_i)  where w_i = sigmoid(s_i)

        Args:
            z: Latent representation tensor of shape (batch_size, latent_dim).
            p: Base expert probability tensor of shape (batch_size, num_experts).

        Returns:
            Tuple of (p_moe, g):
                - p_moe: Clamped weighted average prediction of shape (batch_size, 1).
                - g: Effective routing weights of shape (batch_size, num_experts).
        """
        orig_device = z.device
        param_device = next(self.parameters()).device
        if z.device != param_device:
            z = z.to(param_device)
        if p.device != param_device:
            p = p.to(param_device)

        p_clamped = torch.clamp(p, min=CLAMP_MIN, max=CLAMP_MAX)
        w = self.compute_raw_weights(z, p)

        if self.routing_activation in (
            "normalized_sigmoid",
            "weighted_average_sigmoid",
        ):
            # User's textbook weighted average: Sum(w * p) / Sum(w)
            numerator = torch.sum(w * p_clamped, dim=-1, keepdim=True)
            denominator = torch.clamp(torch.sum(w, dim=-1, keepdim=True), min=1e-8)
            p_moe = numerator / denominator
            g = w / denominator
        else:
            p_moe = torch.sum(w * p_clamped, dim=-1, keepdim=True)
            g = w

        p_moe = torch.clamp(p_moe, min=CLAMP_MIN, max=CLAMP_MAX)

        if orig_device != param_device:
            return p_moe.to(orig_device), g.to(orig_device)
        return p_moe, g


def compute_moe_loss(
    p_moe: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute binary cross-entropy loss with logits on clamped MoE predictions.

    Converts probabilities to logits via logit(clamp(p_moe, 1e-4, 1 - 1e-4)) for
    numerical stability, preventing infinite or NaN values during optimization.

    Args:
        p_moe: MoE prediction tensor of shape (batch_size, 1) or (batch_size,).
        targets: Ground truth binary target tensor.
        pos_weight: Optional positive class weight tensor for imbalanced training.

    Returns:
        Scalar binary cross-entropy loss tensor.
    """
    p_clamped = torch.clamp(p_moe, min=CLAMP_MIN, max=CLAMP_MAX)
    logits = torch.log(p_clamped / (1.0 - p_clamped))
    aligned_targets = targets.view_as(logits).float()
    return F.binary_cross_entropy_with_logits(
        logits, aligned_targets, pos_weight=pos_weight
    )
