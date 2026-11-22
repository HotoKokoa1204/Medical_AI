"""Unit tests for NSGA-II Multi-Objective Evolutionary Search Engine.

Validates Chromosome representations, genetic operators (uniform binary crossover,
simulated binary crossover, bitflip mutation, polynomial mutation), fast non-dominated
sorting, crowding distance assignment, crowded comparison, and tournament selection.
"""

from __future__ import annotations

import math
import random

import pytest

from agilab_lib.moe.genetic import (
    Chromosome,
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


def _make_dummy_chromosome(
    pr_auc: float = 0.7,
    brier: float = 0.15,
    rank: int = 0,
    crowding_distance: float = 0.0,
    expert_mask: tuple[bool, ...] = (True,) * 11,
) -> Chromosome:
    """Helper to construct a Chromosome with specified fitness and metrics."""
    return Chromosome(
        expert_mask=expert_mask,
        latent_dim=4,
        hidden_dim=8,
        dropout_rate=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
        fitness=(pr_auc, brier),
        rank=rank,
        crowding_distance=crowding_distance,
    )


class TestChromosome:
    """Tests for the Chromosome dataclass and associated methods."""

    def test_initialization_and_properties(self) -> None:
        """Test default values, types, and active_experts_count."""
        mask = (
            True,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        )
        c = Chromosome(
            expert_mask=mask,
            latent_dim=4,
            hidden_dim=8,
            dropout_rate=0.1,
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        assert c.expert_mask == mask
        assert c.latent_dim == 4
        assert c.hidden_dim == 8
        assert math.isclose(c.dropout_rate, 0.1)
        assert math.isclose(c.learning_rate, 1e-3)
        assert math.isclose(c.weight_decay, 1e-4)
        assert c.fitness is None
        assert c.rank == 0
        assert math.isclose(c.crowding_distance, 0.0)

        # active_experts_count can be used as property or called as method
        assert c.active_experts_count == 2
        assert c.active_experts_count() == 2

    def test_mask_converted_to_tuple(self) -> None:
        """Verify list passed as expert_mask is cast to an immutable tuple."""
        c = Chromosome(
            expert_mask=[True, True, False],  # type: ignore[arg-type]
            latent_dim=4,
            hidden_dim=8,
            dropout_rate=0.1,
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        assert isinstance(c.expert_mask, tuple)
        assert c.expert_mask == (True, True, False)

    def test_random_generation(self) -> None:
        """Verify random generation yields valid chromosomes within bounds."""
        rng = random.Random(42)
        for _ in range(50):
            c = Chromosome.random(num_experts=11, rng=rng)
            assert len(c.expert_mask) == 11
            assert 2 <= c.latent_dim <= 32
            assert 2 <= c.hidden_dim <= 32
            assert 0.0 <= c.dropout_rate <= 0.3
            assert 1e-4 <= c.learning_rate <= 1e-2
            assert 1e-5 <= c.weight_decay <= 1e-2
            assert c.fitness is None
            assert c.rank == 0
            assert c.crowding_distance == 0.0

    def test_to_dict_and_from_dict_roundtrip(self) -> None:
        """Verify serialization and deserialization preserves all fields."""
        c1 = Chromosome(
            expert_mask=(
                True,
                False,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
            ),
            latent_dim=16,
            hidden_dim=24,
            dropout_rate=0.25,
            learning_rate=2.5e-3,
            weight_decay=5e-4,
            fitness=(0.785, 0.115),
            rank=2,
            crowding_distance=1.45,
        )
        d = c1.to_dict()
        c2 = Chromosome.from_dict(d)

        assert c1.expert_mask == c2.expert_mask
        assert c1.latent_dim == c2.latent_dim
        assert c1.hidden_dim == c2.hidden_dim
        assert math.isclose(c1.dropout_rate, c2.dropout_rate)
        assert math.isclose(c1.learning_rate, c2.learning_rate)
        assert math.isclose(c1.weight_decay, c2.weight_decay)
        assert c2.fitness is not None and c1.fitness is not None
        assert math.isclose(c1.fitness[0], c2.fitness[0])
        assert math.isclose(c1.fitness[1], c2.fitness[1])
        assert c1.rank == c2.rank
        assert math.isclose(c1.crowding_distance, c2.crowding_distance)


class TestGeneticOperators:
    """Tests for crossover and mutation operators."""

    def test_crossover_uniform_binary(self) -> None:
        """Verify binary uniform crossover behavior under edge cases."""
        p1 = (True, True, True, True)
        p2 = (False, False, False, False)

        # p = 0.0: child1 is p1, child2 is p2
        c1, c2 = crossover_uniform_binary(p1, p2, p=0.0)
        assert c1 == p1
        assert c2 == p2

        # p = 1.0: child1 is p2, child2 is p1
        c1, c2 = crossover_uniform_binary(p1, p2, p=1.0)
        assert c1 == p2
        assert c2 == p1

        # Mismatched lengths should raise ValueError
        with pytest.raises(ValueError, match="same length"):
            crossover_uniform_binary((True,), (False, True))

        # Uniform probabilistic behavior with seed
        rng = random.Random(123)
        c1, c2 = crossover_uniform_binary(p1, p2, p=0.5, rng=rng)
        assert len(c1) == 4
        assert len(c2) == 4
        # At least one swap occurred
        assert c1 != p1 or c2 != p2

    def test_crossover_sbx_bounds_and_clipping(self) -> None:
        """Verify SBX crossover maintains strict bounds across various settings."""
        rng = random.Random(99)
        bounds = (2.0, 32.0)

        for _ in range(100):
            x1 = rng.uniform(bounds[0], bounds[1])
            x2 = rng.uniform(bounds[0], bounds[1])
            c1, c2 = crossover_sbx(x1, x2, eta=15.0, bounds=bounds, rng=rng)
            assert bounds[0] <= c1 <= bounds[1]
            assert bounds[0] <= c2 <= bounds[1]

        # Identical inputs return clamped identical values
        c1, c2 = crossover_sbx(10.0, 10.0, eta=15.0, bounds=bounds)
        assert math.isclose(c1, 10.0)
        assert math.isclose(c2, 10.0)

    def test_crossover_chromosomes(self) -> None:
        """Verify crossover_chromosomes produces valid, unranked offspring."""
        c1 = Chromosome(
            expert_mask=(True,) * 11,
            latent_dim=2,
            hidden_dim=2,
            dropout_rate=0.0,
            learning_rate=1e-4,
            weight_decay=1e-5,
            fitness=(0.8, 0.1),
            rank=1,
            crowding_distance=0.5,
        )
        c2 = Chromosome(
            expert_mask=(False,) * 11,
            latent_dim=32,
            hidden_dim=32,
            dropout_rate=0.3,
            learning_rate=1e-2,
            weight_decay=1e-2,
            fitness=(0.7, 0.2),
            rank=2,
            crowding_distance=0.8,
        )
        rng = random.Random(7)
        offspring1, offspring2 = crossover_chromosomes(c1, c2, rng=rng)

        for off in (offspring1, offspring2):
            assert len(off.expert_mask) == 11
            assert 2 <= off.latent_dim <= 32
            assert 2 <= off.hidden_dim <= 32
            assert 0.0 <= off.dropout_rate <= 0.3
            assert 1e-4 <= off.learning_rate <= 1e-2
            assert 1e-5 <= off.weight_decay <= 1e-2
            # Offspring fitness and rank must be reset
            assert off.fitness is None
            assert off.rank == 0
            assert off.crowding_distance == 0.0

    def test_mutate_bitflip(self) -> None:
        """Verify mutate_bitflip flips bits with specified probability."""
        mask = (True, False, True, False)

        # p_mut = 0.0 -> no changes
        assert mutate_bitflip(mask, p_mut=0.0) == mask

        # p_mut = 1.0 -> all inverted
        assert mutate_bitflip(mask, p_mut=1.0) == (False, True, False, True)

        # Probabilistic mutation
        rng = random.Random(42)
        mutated = mutate_bitflip(mask, p_mut=0.5, rng=rng)
        assert len(mutated) == len(mask)

    def test_mutate_polynomial(self) -> None:
        """Verify mutate_polynomial respects bounds and mutation probability."""
        bounds = (2.0, 32.0)

        # p_mut = 0.0 -> unchanged
        assert math.isclose(mutate_polynomial(10.0, bounds=bounds, p_mut=0.0), 10.0)

        # Edge values mutating with p_mut = 1.0 stay bounded
        rng = random.Random(101)
        for _ in range(100):
            val = rng.uniform(bounds[0], bounds[1])
            res = mutate_polynomial(val, eta=20.0, bounds=bounds, p_mut=1.0, rng=rng)
            assert bounds[0] <= res <= bounds[1]

        # Lower bound boundary condition
        res_lower = mutate_polynomial(bounds[0], bounds=bounds, p_mut=1.0, rng=rng)
        assert bounds[0] <= res_lower <= bounds[1]

        # Upper bound boundary condition
        res_upper = mutate_polynomial(bounds[1], bounds=bounds, p_mut=1.0, rng=rng)
        assert bounds[0] <= res_upper <= bounds[1]

    def test_mutate_chromosome(self) -> None:
        """Verify mutate_chromosome preserves bounds and resets fitness/rank."""
        c = Chromosome(
            expert_mask=(True, False) * 5 + (True,),
            latent_dim=10,
            hidden_dim=16,
            dropout_rate=0.15,
            learning_rate=1e-3,
            weight_decay=1e-4,
            fitness=(0.75, 0.12),
            rank=3,
            crowding_distance=2.5,
        )
        rng = random.Random(17)
        mutated = mutate_chromosome(c, p_mut=1.0, rng=rng)

        assert len(mutated.expert_mask) == 11
        assert 2 <= mutated.latent_dim <= 32
        assert 2 <= mutated.hidden_dim <= 32
        assert 0.0 <= mutated.dropout_rate <= 0.3
        assert 1e-4 <= mutated.learning_rate <= 1e-2
        assert 1e-5 <= mutated.weight_decay <= 1e-2
        assert mutated.fitness is None
        assert mutated.rank == 0
        assert mutated.crowding_distance == 0.0


class TestNSGAIIEngine:
    """Tests for Pareto dominance, non-dominated sort, and selection."""

    def test_dominates_logic(self) -> None:
        """Verify Pareto dominance logic: Maximize PR-AUC, Minimize Brier score."""
        # A strictly beats B in both objectives
        c_a = _make_dummy_chromosome(pr_auc=0.8, brier=0.1)
        c_b = _make_dummy_chromosome(pr_auc=0.7, brier=0.2)
        assert dominates(c_a, c_b) is True
        assert dominates(c_b, c_a) is False

        # A beats B in one objective and ties in the other
        c_c = _make_dummy_chromosome(pr_auc=0.8, brier=0.15)
        c_d = _make_dummy_chromosome(pr_auc=0.8, brier=0.20)
        assert dominates(c_c, c_d) is True
        assert dominates(c_d, c_c) is False

        # Trade-off: c_e has higher PR-AUC, but c_f has lower Brier
        c_e = _make_dummy_chromosome(pr_auc=0.85, brier=0.15)
        c_f = _make_dummy_chromosome(pr_auc=0.80, brier=0.10)
        assert dominates(c_e, c_f) is False
        assert dominates(c_f, c_e) is False

        # Identical fitness: neither dominates the other
        c_g = _make_dummy_chromosome(pr_auc=0.8, brier=0.1)
        assert dominates(c_a, c_g) is False
        assert dominates(c_g, c_a) is False

        # Unevaluated chromosome raises ValueError
        c_uneval = _make_dummy_chromosome()
        c_uneval.fitness = None
        with pytest.raises(ValueError, match="uncomputed fitness"):
            dominates(c_a, c_uneval)

    def test_fast_non_dominated_sort_synthetic(self) -> None:
        """Verify non-dominated sorting assigns correct Pareto fronts and ranks."""
        # Front 0: (0.9, 0.1), (0.8, 0.05), (0.7, 0.02) - mutually non-dominating
        c1 = _make_dummy_chromosome(pr_auc=0.9, brier=0.10)
        c2 = _make_dummy_chromosome(pr_auc=0.8, brier=0.05)
        c3 = _make_dummy_chromosome(pr_auc=0.7, brier=0.02)

        # Front 1: dominated by Front 0 members
        # c4 dominated by c1 (0.85 < 0.90 and 0.15 > 0.10)
        c4 = _make_dummy_chromosome(pr_auc=0.85, brier=0.15)
        # c5 dominated by c2 (0.75 < 0.80 and 0.08 > 0.05)
        c5 = _make_dummy_chromosome(pr_auc=0.75, brier=0.08)

        # Front 2: dominated by Front 1 and Front 0
        c6 = _make_dummy_chromosome(pr_auc=0.60, brier=0.30)

        population = [c6, c4, c2, c5, c1, c3]
        fronts = fast_non_dominated_sort(population)

        assert len(fronts) == 3
        # Front 0
        assert set(fronts[0]) == {c1, c2, c3}
        for c in fronts[0]:
            assert c.rank == 0

        # Front 1
        assert set(fronts[1]) == {c4, c5}
        for c in fronts[1]:
            assert c.rank == 1

        # Front 2
        assert fronts[2] == [c6]
        assert c6.rank == 2

    def test_fast_non_dominated_sort_empty_and_error(self) -> None:
        """Verify edge cases for non-dominated sort."""
        assert fast_non_dominated_sort([]) == []

        c = _make_dummy_chromosome()
        c.fitness = None
        with pytest.raises(ValueError, match="fitness is None"):
            fast_non_dominated_sort([c])

    def test_calculate_crowding_distance(self) -> None:
        """Verify boundary points get infinity and interior points get distance."""
        # Case 1: single individual
        c1 = _make_dummy_chromosome(pr_auc=0.8, brier=0.1)
        calculate_crowding_distance([c1])
        assert math.isinf(c1.crowding_distance)

        # Case 2: two individuals
        c2 = _make_dummy_chromosome(pr_auc=0.7, brier=0.05)
        calculate_crowding_distance([c1, c2])
        assert math.isinf(c1.crowding_distance)
        assert math.isinf(c2.crowding_distance)

        # Case 3: four individuals on a front
        ind1 = _make_dummy_chromosome(
            pr_auc=0.90, brier=0.20
        )  # boundary max PR-AUC, max Brier
        ind2 = _make_dummy_chromosome(pr_auc=0.80, brier=0.15)  # interior
        ind3 = _make_dummy_chromosome(pr_auc=0.70, brier=0.10)  # interior
        ind4 = _make_dummy_chromosome(
            pr_auc=0.60, brier=0.05
        )  # boundary min PR-AUC, min Brier

        front = [ind2, ind4, ind1, ind3]
        calculate_crowding_distance(front)

        # Boundary points for both objectives must be inf
        assert math.isinf(ind1.crowding_distance)
        assert math.isinf(ind4.crowding_distance)

        # Interior points must have finite positive distance
        assert not math.isinf(ind2.crowding_distance)
        assert not math.isinf(ind3.crowding_distance)
        assert ind2.crowding_distance > 0.0
        assert ind3.crowding_distance > 0.0

    def test_calculate_crowding_distance_zero_range(self) -> None:
        """Verify crowding distance handles zero diversity across objectives."""
        c1 = _make_dummy_chromosome(pr_auc=0.8, brier=0.1)
        c2 = _make_dummy_chromosome(pr_auc=0.8, brier=0.1)
        c3 = _make_dummy_chromosome(pr_auc=0.8, brier=0.1)
        calculate_crowding_distance([c1, c2, c3])
        # Boundaries get inf, no division by zero error occurs
        assert math.isinf(c1.crowding_distance) or math.isinf(c3.crowding_distance)

    def test_crowded_comparison(self) -> None:
        """Verify crowded_comparison returns -1, 1, or 0 correctly."""
        c_rank0_cd1 = _make_dummy_chromosome(rank=0, crowding_distance=1.0)
        c_rank1_cd1 = _make_dummy_chromosome(rank=1, crowding_distance=1.0)
        c_rank0_cd2 = _make_dummy_chromosome(rank=0, crowding_distance=2.0)
        c_rank0_cd1_dup = _make_dummy_chromosome(rank=0, crowding_distance=1.0)

        # Lower rank wins
        assert crowded_comparison(c_rank0_cd1, c_rank1_cd1) == -1
        assert crowded_comparison(c_rank1_cd1, c_rank0_cd1) == 1

        # Same rank, higher crowding distance wins
        assert crowded_comparison(c_rank0_cd2, c_rank0_cd1) == -1
        assert crowded_comparison(c_rank0_cd1, c_rank0_cd2) == 1

        # Same rank, same crowding distance ties
        assert crowded_comparison(c_rank0_cd1, c_rank0_cd1_dup) == 0

    def test_tournament_selection(self) -> None:
        """Verify tournament selection chooses the best candidate."""
        c_best = _make_dummy_chromosome(rank=0, crowding_distance=float("inf"))
        c_mid = _make_dummy_chromosome(rank=0, crowding_distance=0.5)
        c_worst = _make_dummy_chromosome(rank=1, crowding_distance=10.0)

        population = [c_worst, c_mid, c_best]

        # With k=3, tournament must inspect all and return c_best
        winner = tournament_selection(population, k=3)
        assert winner is c_best

        # Error checks
        with pytest.raises(ValueError, match="empty population"):
            tournament_selection([], k=2)

        with pytest.raises(ValueError, match="k must be >= 1"):
            tournament_selection(population, k=0)
