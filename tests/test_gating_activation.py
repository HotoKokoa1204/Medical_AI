"""Tests for MoEGatingNetwork routing activation modes.

Verifies mathematical invariants (partition of unity, non-negativity), numerical
stability, and gradient propagation for 'softmax', 'normalized_sigmoid', and
'sigmoid' gating routing mechanisms.
"""

from __future__ import annotations

import pytest
import torch

from agilab_lib.moe.gating import MoEGatingNetwork


@pytest.mark.parametrize(
    "activation",
    ["softmax", "normalized_sigmoid"],
)
def test_partition_of_unity(activation: str) -> None:
    """Verify routing weights sum to 1.0 and are strictly non-negative."""
    batch_size = 16
    latent_dim = 32
    num_experts = 11

    gate = MoEGatingNetwork(
        latent_dim=latent_dim,
        num_experts=num_experts,
        routing_activation=activation,
    )
    gate.eval()

    z = torch.randn(batch_size, latent_dim)
    p = torch.rand(batch_size, num_experts)

    with torch.no_grad():
        w = gate.compute_gating_weights(z, p)
        p_moe, g = gate(z, p)

    # Weights match
    assert torch.allclose(w, g, atol=1e-6)

    # Non-negativity
    assert (w >= 0.0).all().item()

    # Partition of unity: sum over experts equals 1.0
    weight_sums = torch.sum(w, dim=-1)
    expected_sums = torch.ones_like(weight_sums)
    assert torch.allclose(weight_sums, expected_sums, atol=1e-5)

    # Output prediction in [0, 1]
    assert (p_moe >= 0.0).all().item()
    assert (p_moe <= 1.0).all().item()


def test_sigmoid_activation() -> None:
    """Verify standard sigmoid routing weights stay within (0, 1)."""
    batch_size = 16
    latent_dim = 32
    num_experts = 11

    gate = MoEGatingNetwork(
        latent_dim=latent_dim,
        num_experts=num_experts,
        routing_activation="sigmoid",
    )
    gate.eval()

    z = torch.randn(batch_size, latent_dim)
    p = torch.rand(batch_size, num_experts)

    with torch.no_grad():
        w = gate.compute_gating_weights(z, p)

    assert (w >= 0.0).all().item()
    assert (w <= 1.0).all().item()


def test_invalid_routing_activation() -> None:
    """Verify invalid routing activation raises ValueError."""
    with pytest.raises(ValueError, match="Unknown routing_activation"):
        MoEGatingNetwork(routing_activation="linear")


@pytest.mark.parametrize(
    "activation",
    ["softmax", "normalized_sigmoid", "sigmoid"],
)
def test_gradient_flow_all_activations(activation: str) -> None:
    """Verify backpropagation gradient flow through all routing mechanisms."""
    gate = MoEGatingNetwork(
        latent_dim=32,
        num_experts=11,
        routing_activation=activation,
    )
    gate.train()

    z = torch.randn(8, 32, requires_grad=True)
    p = torch.rand(8, 11)
    p_moe, _ = gate(z, p)

    loss = p_moe.sum()
    loss.backward()

    for name, param in gate.named_parameters():
        assert param.grad is not None, f"Parameter {name} has None gradient"
        assert not torch.isnan(param.grad).any(), f"NaN in gradient of {name}"
