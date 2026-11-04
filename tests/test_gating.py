"""Unit tests for Dynamic Softmax Gating Network and Clamped Convex Fusion.

Tests mathematical invariants defined in ADR-0003:
- Invariant 2: Softmax partition of unity (sum g_i = 1.0, g_i >= 0.0)
- Invariant 3: Convex probability bounds (min(p) <= p_moe <= max(p))
- Invariant 5: Numerical stability under extreme inputs (no NaN / inf)
"""

from __future__ import annotations

import pytest
import torch

from agilab_lib.moe.gating import (
    CLAMP_MAX,
    CLAMP_MIN,
    MoEGatingNetwork,
    compute_moe_loss,
)


@pytest.fixture
def gating_network() -> MoEGatingNetwork:
    """Fixture providing a default MoEGatingNetwork instance."""
    torch.manual_seed(42)
    return MoEGatingNetwork(
        latent_dim=32, num_experts=11, hidden_dim=64, dropout_rate=0.15
    )


def test_initial_uniform_routing(gating_network: MoEGatingNetwork) -> None:
    """Test that a fresh network routes approximately uniformly across experts."""
    batch_size = 32
    z = torch.randn(batch_size, 32)
    p = torch.rand(batch_size, 11)

    gating_network.eval()
    with torch.no_grad():
        _, g = gating_network(z, p)

    expected_uniform = 1.0 / 11.0
    # Assert initial routing weights are all approximately 1/11 ~= 0.0909 +- 0.02
    assert torch.all(torch.abs(g - expected_uniform) <= 0.02), (
        f"Gating weights deviated from uniform {expected_uniform:.4f} by > 0.02. "
        f"Min: {g.min().item():.4f}, Max: {g.max().item():.4f}"
    )


def test_invariant_2_softmax_partition_of_unity(
    gating_network: MoEGatingNetwork,
) -> None:
    """Invariant 2: Assert weights sum to 1.0 +- 1e-5 and are strictly non-negative."""
    for batch_size in [1, 7, 32, 128]:
        z = torch.randn(batch_size, 32)
        p = torch.rand(batch_size, 11)

        g = gating_network.compute_gating_weights(z, p)

        # Non-negativity
        assert (g >= 0.0).all(), "Gating weights contain negative values"

        # Partition of unity
        weight_sums = g.sum(dim=-1)
        expected_sums = torch.ones(batch_size)
        assert torch.allclose(weight_sums, expected_sums, atol=1e-5), (
            f"Gating weights do not sum to 1.0: {weight_sums}"
        )


def test_invariant_3_convex_probability_bounds(
    gating_network: MoEGatingNetwork,
) -> None:
    """Invariant 3: Assert prediction lies strictly within expert probability bounds."""
    batch_size = 64
    z = torch.randn(batch_size, 32)
    p = torch.rand(batch_size, 11)

    p_moe, _ = gating_network(z, p)
    p_clamped = torch.clamp(p, min=CLAMP_MIN, max=CLAMP_MAX)

    min_bounds = p_clamped.min(dim=-1, keepdim=True).values
    max_bounds = p_clamped.max(dim=-1, keepdim=True).values

    min_diff = (min_bounds - p_moe).max().item()
    max_diff = (p_moe - max_bounds).max().item()
    assert (p_moe >= min_bounds - 1e-6).all(), (
        f"p_moe below minimum clamped expert bound. Diff: {min_diff}"
    )
    assert (p_moe <= max_bounds + 1e-6).all(), (
        f"p_moe above maximum clamped expert bound. Diff: {max_diff}"
    )


def test_invariant_5_numerical_stability_extreme_inputs(
    gating_network: MoEGatingNetwork,
) -> None:
    """Invariant 5: Assert numerical stability under extreme / degenerate inputs.

    Injects p_i in {0.0, 1.0} (e.g. GaussianNB saturation) and extreme latent values.
    Verifies that forward pass and backward gradients produce NO NaN and NO inf.
    """
    # Extreme latent embeddings: large positive, negative, zero, and tiny floats
    z_extreme = torch.tensor(
        [
            [-1e6] * 32,
            [1e6] * 32,
            [0.0] * 32,
            [1e-8] * 32,
        ]
        * 4,
        dtype=torch.float32,
    )

    # Degenerate expert probabilities with exact 0.0 and 1.0 saturations
    p_degenerate = torch.tensor(
        [
            [0.0] * 11,
            [1.0] * 11,
            [0.0, 1.0] * 5 + [0.0],
            [1.0, 0.0] * 5 + [1.0],
        ]
        * 4,
        dtype=torch.float32,
    )

    targets = torch.tensor([0.0, 1.0, 1.0, 0.0] * 4, dtype=torch.float32).unsqueeze(-1)

    gating_network.train()
    p_moe, g = gating_network(z_extreme, p_degenerate)

    # Check forward outputs
    assert not torch.isnan(g).any(), "NaN in gating weights under extreme inputs"
    assert not torch.isinf(g).any(), "Inf in gating weights under extreme inputs"
    assert not torch.isnan(p_moe).any(), "NaN in p_moe under extreme inputs"
    assert not torch.isinf(p_moe).any(), "Inf in p_moe under extreme inputs"

    # Check loss computation
    loss = compute_moe_loss(p_moe, targets)
    assert not torch.isnan(loss).any(), "NaN in MoE loss under extreme inputs"
    assert not torch.isinf(loss).any(), "Inf in MoE loss under extreme inputs"

    # Check backward pass gradients
    loss.backward()
    for name, param in gating_network.named_parameters():
        if param.grad is not None:
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"


def test_compute_moe_loss_gradient_flow(gating_network: MoEGatingNetwork) -> None:
    """Test that compute_moe_loss properly backpropagates non-zero gradients."""
    z = torch.randn(8, 32)
    p = torch.rand(8, 11)
    targets = torch.randint(0, 2, (8, 1)).float()

    gating_network.train()
    optimizer = torch.optim.Adam(gating_network.parameters(), lr=1e-3)
    optimizer.zero_grad()

    p_moe, _ = gating_network(z, p)
    loss = compute_moe_loss(p_moe, targets)
    loss.backward()

    # Verify at least one parameter received non-zero gradient
    grad_norms = [
        param.grad.norm().item()
        for param in gating_network.parameters()
        if param.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(gn >= 0.0 for gn in grad_norms)
    assert any(gn > 0.0 for gn in grad_norms)

    # Optimization step
    optimizer.step()


def test_input_dimension_validation(gating_network: MoEGatingNetwork) -> None:
    """Test that invalid input dimensions raise ValueError."""
    # Invalid z dimension (31 instead of 32)
    with pytest.raises(ValueError, match="Expected z dimension 32"):
        gating_network(torch.randn(4, 31), torch.rand(4, 11))

    # Invalid p dimension (10 instead of 11)
    with pytest.raises(ValueError, match="Expected p dimension 11"):
        gating_network(torch.randn(4, 32), torch.rand(4, 10))


def test_backbone_dropout_placement(gating_network: MoEGatingNetwork) -> None:
    """Test that post_residual_dropout is placed between residual block and output."""
    assert hasattr(gating_network, "post_residual_dropout")
    assert isinstance(gating_network.post_residual_dropout, torch.nn.Dropout)
    assert gating_network.post_residual_dropout.p == 0.15
