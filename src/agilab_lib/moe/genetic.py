"""Module: genetic
Stage: Library
Author: KafuuChino
Date: 2026-11-22
Description: NSGA-II Multi-Objective Evolutionary Search Engine for dynamic Mixture
of Experts (MoE) architecture search. Implements Chromosome representation, genetic
operators (uniform binary crossover, simulated binary crossover, bitflip mutation,
polynomial mutation), fast non-dominated sorting, crowding distance calculation,
and crowded tournament selection.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

# Canonical search bounds per ADR-0005
LATENT_DIM_BOUNDS: tuple[int, int] = (2, 32)
HIDDEN_DIM_BOUNDS: tuple[int, int] = (2, 32)
DROPOUT_RATE_BOUNDS: tuple[float, float] = (0.0, 0.3)
LEARNING_RATE_BOUNDS: tuple[float, float] = (1e-4, 1e-2)
WEIGHT_DECAY_BOUNDS: tuple[float, float] = (1e-5, 1e-2)


class IntCallable(int):
    """Integer subclass that can be invoked as a zero-argument callable."""

    def __call__(self) -> int:
        """Return integer value when called."""
        return int(self)


@dataclass
class Chromosome:
    """Representation of an individual in the NSGA-II architecture search space.

    Encodes candidate base expert subset selection alongside continuous and integer
    hyperparameters for the dynamic MoE gating network.

    Attributes:
        expert_mask: Tuple of 11 booleans indicating whether each expert is active.
        latent_dim: Latent representation dimensionality d_z in [2, 32].
        hidden_dim: Gating network hidden layer dimensionality d_h in [2, 32].
        dropout_rate: Gating network dropout rate in [0.0, 0.3].
        learning_rate: Gating network learning rate in [1e-4, 1e-2].
        weight_decay: Gating network weight decay (L2) in [1e-5, 1e-2].
        fitness: Objective tuple (pr_auc, brier_score) or None if unevaluated.
        rank: Non-dominated front rank (0 is Pareto optimal).
        crowding_distance: Crowding distance assigned during NSGA-II niching.
    """

    expert_mask: tuple[bool, ...]
    latent_dim: int
    hidden_dim: int
    dropout_rate: float
    learning_rate: float
    weight_decay: float
    fitness: tuple[float, float] | None = None
    rank: int = 0
    crowding_distance: float = 0.0

    def __post_init__(self) -> None:
        """Validate and cast attributes to appropriate types."""
        self.expert_mask = tuple(bool(x) for x in self.expert_mask)
        self.latent_dim = int(self.latent_dim)
        self.hidden_dim = int(self.hidden_dim)
        self.dropout_rate = float(self.dropout_rate)
        self.learning_rate = float(self.learning_rate)
        self.weight_decay = float(self.weight_decay)
        if self.fitness is not None:
            self.fitness = (float(self.fitness[0]), float(self.fitness[1]))
        self.rank = int(self.rank)
        self.crowding_distance = float(self.crowding_distance)

    @property
    def active_experts_count(self) -> IntCallable:
        """Return the number of active experts.

        Can be accessed as a property (`c.active_experts_count`) or called
        as a method (`c.active_experts_count()`).

        Returns:
            IntCallable representing the total count of active experts.
        """
        return IntCallable(sum(self.expert_mask))

    @property
    def mask_string(self) -> str:
        """Return binary string representation of expert mask (e.g. '10100000000')."""
        return "".join("1" if b else "0" for b in self.expert_mask)

    def __hash__(self) -> int:
        """Hash based on chromosome genome and objective fitness.

        Excludes rank and crowding_distance to maintain hash stability during
        evolutionary sorting and niching operations.
        """
        return hash(
            (
                self.expert_mask,
                self.latent_dim,
                self.hidden_dim,
                self.dropout_rate,
                self.learning_rate,
                self.weight_decay,
                self.fitness,
            )
        )

    @classmethod
    def random(
        cls,
        num_experts: int = 11,
        rng: random.Random | None = None,
    ) -> Chromosome:
        """Generate a random chromosome within defined search bounds.

        Args:
            num_experts: Number of candidate experts (default: 11).
            rng: Optional random generator instance.

        Returns:
            A newly initialized Chromosome.
        """
        r = rng if rng is not None else random
        mask = tuple(bool(r.getrandbits(1)) for _ in range(num_experts))
        latent_dim = r.randint(LATENT_DIM_BOUNDS[0], LATENT_DIM_BOUNDS[1])
        hidden_dim = r.randint(HIDDEN_DIM_BOUNDS[0], HIDDEN_DIM_BOUNDS[1])
        dropout_rate = r.uniform(DROPOUT_RATE_BOUNDS[0], DROPOUT_RATE_BOUNDS[1])
        log_lr = r.uniform(
            math.log10(LEARNING_RATE_BOUNDS[0]), math.log10(LEARNING_RATE_BOUNDS[1])
        )
        log_wd = r.uniform(
            math.log10(WEIGHT_DECAY_BOUNDS[0]), math.log10(WEIGHT_DECAY_BOUNDS[1])
        )
        learning_rate = 10**log_lr
        weight_decay = 10**log_wd

        return cls(
            expert_mask=mask,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize chromosome attributes to a dictionary.

        Returns:
            Dictionary containing all chromosome fields.
        """
        return {
            "expert_mask": list(self.expert_mask),
            "latent_dim": int(self.latent_dim),
            "hidden_dim": int(self.hidden_dim),
            "dropout_rate": float(self.dropout_rate),
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "fitness": list(self.fitness) if self.fitness is not None else None,
            "rank": int(self.rank),
            "crowding_distance": float(self.crowding_distance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chromosome:
        """Deserialize a chromosome from a dictionary.

        Args:
            data: Dictionary representation produced by `to_dict`.

        Returns:
            Deserialized Chromosome instance.
        """
        raw_fitness = data.get("fitness")
        fitness = (
            (float(raw_fitness[0]), float(raw_fitness[1]))
            if raw_fitness is not None
            else None
        )
        return cls(
            expert_mask=tuple(bool(x) for x in data["expert_mask"]),
            latent_dim=int(data["latent_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            dropout_rate=float(data["dropout_rate"]),
            learning_rate=float(data["learning_rate"]),
            weight_decay=float(data["weight_decay"]),
            fitness=fitness,
            rank=int(data.get("rank", 0)),
            crowding_distance=float(data.get("crowding_distance", 0.0)),
        )


def create_elite_seed_chromosomes() -> list[Chromosome]:
    """Generate curated elite clinical seeds to warm-start the genetic population.

    Returns:
        List of elite Chromosomes covering top-performing clinical baselines:
            1. Gradient Boosting + CatBoost + SVM (Double Tree + Kernel Trio)
            2. CatBoost + Random Forest + SVM (Canonical Benchmark Top-3)
            3. Gradient Boosting + SVM (Pareto Dual)
            4. Logistic Regression + GB + CatBoost + SVM (Clinical Quad)
            5. CatBoost + SVM (Parsimonious Pair)
            6. GA Gen-7 Champion (7-Expert Baseline, d_z=5, d_h=9)
    """
    seeds = [
        # Seed 1: Gradient Boosting (7) + CatBoost (9) + SVM (10)
        Chromosome(
            expert_mask=(
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
                True,
                True,
            ),
            latent_dim=4,
            hidden_dim=4,
            dropout_rate=0.05,
            learning_rate=1e-3,
            weight_decay=1e-4,
        ),
        # Seed 2: Random Forest (4) + CatBoost (9) + SVM (10)
        Chromosome(
            expert_mask=(
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                True,
                True,
            ),
            latent_dim=4,
            hidden_dim=4,
            dropout_rate=0.05,
            learning_rate=1e-3,
            weight_decay=1e-4,
        ),
        # Seed 3: Gradient Boosting (7) + SVM (10)
        Chromosome(
            expert_mask=(
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                True,
            ),
            latent_dim=5,
            hidden_dim=4,
            dropout_rate=0.05,
            learning_rate=1e-3,
            weight_decay=1e-4,
        ),
        # Seed 4: Logistic Regression (0) + GB (7) + CatBoost (9) + SVM (10)
        Chromosome(
            expert_mask=(
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
                True,
                True,
            ),
            latent_dim=5,
            hidden_dim=8,
            dropout_rate=0.05,
            learning_rate=1e-3,
            weight_decay=1e-4,
        ),
        # Seed 5: CatBoost (9) + SVM (10)
        Chromosome(
            expert_mask=(
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                True,
            ),
            latent_dim=4,
            hidden_dim=4,
            dropout_rate=0.05,
            learning_rate=1e-3,
            weight_decay=1e-4,
        ),
        # Seed 6: Prior GA Champion:
        # LR (0), KNN (1), GaussNB (2), DT (3), Ada (6), GB (7), SVM (10)
        Chromosome(
            expert_mask=(
                True,
                True,
                True,
                True,
                False,
                False,
                True,
                True,
                False,
                False,
                True,
            ),
            latent_dim=5,
            hidden_dim=9,
            dropout_rate=0.0517,
            learning_rate=0.001186,
            weight_decay=0.000027,
        ),
    ]
    return seeds


def crossover_uniform_binary(
    p1: tuple[bool, ...],
    p2: tuple[bool, ...],
    p: float = 0.5,
    rng: random.Random | None = None,
) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    """Perform uniform binary crossover on two boolean masks.

    Args:
        p1: Parent mask 1.
        p2: Parent mask 2.
        p: Probability of swapping alleles between parents (default: 0.5).
        rng: Optional random generator instance.

    Returns:
        Tuple of two offspring boolean masks.

    Raises:
        ValueError: If parent masks have different lengths.
    """
    if len(p1) != len(p2):
        raise ValueError(
            f"Parent masks must have the same length, got {len(p1)} and {len(p2)}."
        )
    r = rng if rng is not None else random
    c1: list[bool] = []
    c2: list[bool] = []
    for b1, b2 in zip(p1, p2):
        if r.random() < p:
            c1.append(bool(b2))
            c2.append(bool(b1))
        else:
            c1.append(bool(b1))
            c2.append(bool(b2))
    return tuple(c1), tuple(c2)


def crossover_sbx(
    x1: float,
    x2: float,
    eta: float = 15.0,
    bounds: tuple[float, float] = (0.0, 1.0),
    rng: random.Random | None = None,
) -> tuple[float, float]:
    """Perform Simulated Binary Crossover (SBX) on two real-valued variables.

    Args:
        x1: Parent value 1.
        x2: Parent value 2.
        eta: Distribution index controlling offspring spread (default: 15.0).
        bounds: Tuple of (lower_bound, upper_bound) to clip offspring.
        rng: Optional random generator instance.

    Returns:
        Tuple of two offspring values clamped within bounds.
    """
    lower, upper = bounds
    if abs(x1 - x2) < 1e-14:
        return (
            float(max(lower, min(upper, x1))),
            float(max(lower, min(upper, x2))),
        )

    r = rng if rng is not None else random
    y1 = min(x1, x2)
    y2 = max(x1, x2)

    u = r.random()
    if u <= 0.5:
        beta = (2.0 * u) ** (1.0 / (eta + 1.0))
    else:
        beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))

    c1 = 0.5 * ((y1 + y2) - beta * (y2 - y1))
    c2 = 0.5 * ((y1 + y2) + beta * (y2 - y1))

    # Random swap to avoid positional bias
    if r.random() < 0.5:
        c1, c2 = c2, c1

    c1 = max(lower, min(upper, c1))
    c2 = max(lower, min(upper, c2))
    return float(c1), float(c2)


def crossover_chromosomes(
    c1: Chromosome,
    c2: Chromosome,
    eta: float = 15.0,
    p_binary: float = 0.5,
    rng: random.Random | None = None,
) -> tuple[Chromosome, Chromosome]:
    """Perform crossover between two Chromosomes.

    Combines uniform binary crossover for expert_mask with SBX for continuous
    and integer hyperparameters. Offspring have their fitness and ranks reset.

    Args:
        c1: First parent Chromosome.
        c2: Second parent Chromosome.
        eta: SBX distribution index (default: 15.0).
        p_binary: Probability of swapping expert mask alleles (default: 0.5).
        rng: Optional random generator instance.

    Returns:
        Tuple of two newly generated offspring Chromosomes.
    """
    mask1, mask2 = crossover_uniform_binary(
        c1.expert_mask, c2.expert_mask, p=p_binary, rng=rng
    )

    lat1, lat2 = crossover_sbx(
        float(c1.latent_dim),
        float(c2.latent_dim),
        eta=eta,
        bounds=(float(LATENT_DIM_BOUNDS[0]), float(LATENT_DIM_BOUNDS[1])),
        rng=rng,
    )
    hid1, hid2 = crossover_sbx(
        float(c1.hidden_dim),
        float(c2.hidden_dim),
        eta=eta,
        bounds=(float(HIDDEN_DIM_BOUNDS[0]), float(HIDDEN_DIM_BOUNDS[1])),
        rng=rng,
    )
    drop1, drop2 = crossover_sbx(
        c1.dropout_rate,
        c2.dropout_rate,
        eta=eta,
        bounds=DROPOUT_RATE_BOUNDS,
        rng=rng,
    )
    lr1, lr2 = crossover_sbx(
        c1.learning_rate,
        c2.learning_rate,
        eta=eta,
        bounds=LEARNING_RATE_BOUNDS,
        rng=rng,
    )
    wd1, wd2 = crossover_sbx(
        c1.weight_decay,
        c2.weight_decay,
        eta=eta,
        bounds=WEIGHT_DECAY_BOUNDS,
        rng=rng,
    )

    child1 = Chromosome(
        expert_mask=mask1,
        latent_dim=int(
            round(max(LATENT_DIM_BOUNDS[0], min(LATENT_DIM_BOUNDS[1], lat1)))
        ),
        hidden_dim=int(
            round(max(HIDDEN_DIM_BOUNDS[0], min(HIDDEN_DIM_BOUNDS[1], hid1)))
        ),
        dropout_rate=float(
            max(DROPOUT_RATE_BOUNDS[0], min(DROPOUT_RATE_BOUNDS[1], drop1))
        ),
        learning_rate=float(
            max(LEARNING_RATE_BOUNDS[0], min(LEARNING_RATE_BOUNDS[1], lr1))
        ),
        weight_decay=float(
            max(WEIGHT_DECAY_BOUNDS[0], min(WEIGHT_DECAY_BOUNDS[1], wd1))
        ),
        fitness=None,
        rank=0,
        crowding_distance=0.0,
    )
    child2 = Chromosome(
        expert_mask=mask2,
        latent_dim=int(
            round(max(LATENT_DIM_BOUNDS[0], min(LATENT_DIM_BOUNDS[1], lat2)))
        ),
        hidden_dim=int(
            round(max(HIDDEN_DIM_BOUNDS[0], min(HIDDEN_DIM_BOUNDS[1], hid2)))
        ),
        dropout_rate=float(
            max(DROPOUT_RATE_BOUNDS[0], min(DROPOUT_RATE_BOUNDS[1], drop2))
        ),
        learning_rate=float(
            max(LEARNING_RATE_BOUNDS[0], min(LEARNING_RATE_BOUNDS[1], lr2))
        ),
        weight_decay=float(
            max(WEIGHT_DECAY_BOUNDS[0], min(WEIGHT_DECAY_BOUNDS[1], wd2))
        ),
        fitness=None,
        rank=0,
        crowding_distance=0.0,
    )
    return child1, child2


def mutate_bitflip(
    mask: tuple[bool, ...],
    p_mut: float = 0.1,
    rng: random.Random | None = None,
) -> tuple[bool, ...]:
    """Perform bitflip mutation on a boolean mask.

    Args:
        mask: Boolean mask to mutate.
        p_mut: Per-gene mutation probability (default: 0.1).
        rng: Optional random generator instance.

    Returns:
        Mutated boolean mask tuple.
    """
    r = rng if rng is not None else random
    return tuple((not bit) if r.random() < p_mut else bool(bit) for bit in mask)


def mutate_polynomial(
    val: float,
    eta: float = 20.0,
    bounds: tuple[float, float] = (0.0, 1.0),
    p_mut: float = 0.1,
    rng: random.Random | None = None,
) -> float:
    """Perform polynomial mutation on a real-valued variable.

    Args:
        val: Input variable value.
        eta: Distribution index controlling perturbation magnitude (default: 20.0).
        bounds: Tuple of (lower_bound, upper_bound).
        p_mut: Probability of mutating the variable (default: 0.1).
        rng: Optional random generator instance.

    Returns:
        Mutated real-valued variable within bounds.
    """
    lower, upper = bounds
    if upper <= lower:
        return float(lower)

    r = rng if rng is not None else random
    if r.random() >= p_mut:
        return float(max(lower, min(upper, val)))

    x = max(lower, min(upper, float(val)))
    delta_1 = (x - lower) / (upper - lower)
    delta_2 = (upper - x) / (upper - lower)

    u = r.random()
    mut_pow = 1.0 / (eta + 1.0)

    if u <= 0.5:
        xy = 1.0 - delta_1
        val_inner = max(0.0, 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta + 1.0)))
        delta_q = (val_inner**mut_pow) - 1.0
    else:
        xy = 1.0 - delta_2
        val_inner = max(0.0, 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta + 1.0)))
        delta_q = 1.0 - (val_inner**mut_pow)

    mutated = x + delta_q * (upper - lower)
    return float(max(lower, min(upper, mutated)))


def mutate_chromosome(
    c: Chromosome,
    eta: float = 20.0,
    p_mut: float = 0.1,
    rng: random.Random | None = None,
) -> Chromosome:
    """Mutate a Chromosome's discrete mask and continuous hyperparameters.

    Args:
        c: Input Chromosome to mutate.
        eta: Polynomial mutation distribution index (default: 20.0).
        p_mut: Mutation probability per gene (default: 0.1).
        rng: Optional random generator instance.

    Returns:
        New mutated Chromosome with unassigned fitness and rank.
    """
    mask = mutate_bitflip(c.expert_mask, p_mut=p_mut, rng=rng)
    lat = mutate_polynomial(
        float(c.latent_dim),
        eta=eta,
        bounds=(float(LATENT_DIM_BOUNDS[0]), float(LATENT_DIM_BOUNDS[1])),
        p_mut=p_mut,
        rng=rng,
    )
    hid = mutate_polynomial(
        float(c.hidden_dim),
        eta=eta,
        bounds=(float(HIDDEN_DIM_BOUNDS[0]), float(HIDDEN_DIM_BOUNDS[1])),
        p_mut=p_mut,
        rng=rng,
    )
    drop = mutate_polynomial(
        c.dropout_rate,
        eta=eta,
        bounds=DROPOUT_RATE_BOUNDS,
        p_mut=p_mut,
        rng=rng,
    )
    lr = mutate_polynomial(
        c.learning_rate,
        eta=eta,
        bounds=LEARNING_RATE_BOUNDS,
        p_mut=p_mut,
        rng=rng,
    )
    wd = mutate_polynomial(
        c.weight_decay,
        eta=eta,
        bounds=WEIGHT_DECAY_BOUNDS,
        p_mut=p_mut,
        rng=rng,
    )

    return Chromosome(
        expert_mask=mask,
        latent_dim=int(
            round(max(LATENT_DIM_BOUNDS[0], min(LATENT_DIM_BOUNDS[1], lat)))
        ),
        hidden_dim=int(
            round(max(HIDDEN_DIM_BOUNDS[0], min(HIDDEN_DIM_BOUNDS[1], hid)))
        ),
        dropout_rate=float(
            max(DROPOUT_RATE_BOUNDS[0], min(DROPOUT_RATE_BOUNDS[1], drop))
        ),
        learning_rate=float(
            max(LEARNING_RATE_BOUNDS[0], min(LEARNING_RATE_BOUNDS[1], lr))
        ),
        weight_decay=float(
            max(WEIGHT_DECAY_BOUNDS[0], min(WEIGHT_DECAY_BOUNDS[1], wd))
        ),
        fitness=None,
        rank=0,
        crowding_distance=0.0,
    )


def dominates(c1: Chromosome, c2: Chromosome) -> bool:
    """Determine whether c1 Pareto-dominates c2.

    Optimization objectives:
        Objective 1 (PR-AUC): Maximize.
        Objective 2 (Brier score): Minimize.

    c1 dominates c2 iff:
        (f1(c1) >= f1(c2) and f2(c1) <= f2(c2)) and
        (f1(c1) > f1(c2) or f2(c1) < f2(c2)).

    Args:
        c1: First Chromosome.
        c2: Second Chromosome.

    Returns:
        True if c1 dominates c2, False otherwise.

    Raises:
        ValueError: If either Chromosome has uncomputed fitness (fitness is None).
    """
    if c1.fitness is None or c2.fitness is None:
        raise ValueError(
            "Cannot evaluate dominance for chromosomes with uncomputed fitness."
        )

    f1_1, f2_1 = c1.fitness
    f1_2, f2_2 = c2.fitness

    not_worse = (f1_1 >= f1_2) and (f2_1 <= f2_2)
    strictly_better = (f1_1 > f1_2) or (f2_1 < f2_2)
    return not_worse and strictly_better


def fast_non_dominated_sort(population: list[Chromosome]) -> list[list[Chromosome]]:
    """Partition a population into Pareto fronts using NSGA-II non-dominated sort.

    Assigns `rank` to each individual (0 for front 0, 1 for front 1, etc.).

    Args:
        population: List of evaluated Chromosomes.

    Returns:
        List of Pareto fronts [F_0, F_1, ...], where each front is a list of
        Chromosomes.

    Raises:
        ValueError: If any Chromosome has uncomputed fitness.
    """
    if not population:
        return []

    for ind in population:
        if ind.fitness is None:
            raise ValueError(
                "Cannot perform non-dominated sort with unevaluated "
                "chromosomes (fitness is None)."
            )

    domination_sets: dict[int, list[Chromosome]] = {id(p): [] for p in population}
    domination_counts: dict[int, int] = {id(p): 0 for p in population}

    first_front: list[Chromosome] = []

    for p in population:
        p_id = id(p)
        for q in population:
            if p is q:
                continue
            if dominates(p, q):
                domination_sets[p_id].append(q)
            elif dominates(q, p):
                domination_counts[p_id] += 1

        if domination_counts[p_id] == 0:
            p.rank = 0
            first_front.append(p)

    fronts: list[list[Chromosome]] = []
    if first_front:
        fronts.append(first_front)

    current_rank = 0
    while current_rank < len(fronts):
        next_front: list[Chromosome] = []
        for p in fronts[current_rank]:
            for q in domination_sets[id(p)]:
                q_id = id(q)
                domination_counts[q_id] -= 1
                if domination_counts[q_id] == 0:
                    q.rank = current_rank + 1
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        current_rank += 1

    return fronts


def calculate_crowding_distance(front: list[Chromosome]) -> None:
    """Calculate and assign crowding distance to each individual within a Pareto front.

    Boundary individuals in each objective space are assigned float('inf').
    Operates in-place on the Chromosomes in the given front.

    Args:
        front: List of Chromosomes belonging to a single Pareto front.
    """
    if not front:
        return

    for ind in front:
        ind.crowding_distance = 0.0

    if len(front) <= 2:
        for ind in front:
            ind.crowding_distance = float("inf")
        return

    num_individuals = len(front)
    for m in (0, 1):
        front.sort(key=lambda c: c.fitness[m] if c.fitness is not None else 0.0)

        front[0].crowding_distance = float("inf")
        front[-1].crowding_distance = float("inf")

        f_min = front[0].fitness[m] if front[0].fitness is not None else 0.0
        f_max = front[-1].fitness[m] if front[-1].fitness is not None else 0.0
        f_diff = f_max - f_min

        if f_diff > 1e-14:
            for i in range(1, num_individuals - 1):
                if front[i].crowding_distance != float("inf"):
                    prev_fit = (
                        front[i - 1].fitness[m]
                        if front[i - 1].fitness is not None
                        else 0.0
                    )
                    next_fit = (
                        front[i + 1].fitness[m]
                        if front[i + 1].fitness is not None
                        else 0.0
                    )
                    front[i].crowding_distance += (next_fit - prev_fit) / f_diff


def crowded_comparison(c1: Chromosome, c2: Chromosome) -> int:
    """Compare two individuals using NSGA-II crowded comparison operator.

    An individual is preferred if it has a lower rank (better Pareto front)
    or, in case of a tie in rank, has a larger crowding distance (less crowded niche).

    Args:
        c1: First Chromosome.
        c2: Second Chromosome.

    Returns:
        -1 if c1 is better than c2.
         1 if c2 is better than c1.
         0 if c1 and c2 are equivalent.
    """
    if c1.rank < c2.rank:
        return -1
    if c1.rank > c2.rank:
        return 1

    if c1.crowding_distance > c2.crowding_distance:
        return -1
    if c1.crowding_distance < c2.crowding_distance:
        return 1
    return 0


def tournament_selection(
    population: list[Chromosome],
    k: int = 3,
    rng: random.Random | None = None,
) -> Chromosome:
    """Select the best individual from a candidate pool via crowded selection.

    Args:
        population: Candidate pool of Chromosomes.
        k: Tournament size (default: 3).
        rng: Optional random generator instance.

    Returns:
        Winning Chromosome according to crowded comparison.

    Raises:
        ValueError: If population is empty or k < 1.
    """
    if not population:
        raise ValueError("Cannot select from an empty population.")
    if k < 1:
        raise ValueError(f"Tournament size k must be >= 1, got {k}.")

    r = rng if rng is not None else random
    tournament_size = min(k, len(population))
    candidates = r.sample(population, tournament_size)

    best = candidates[0]
    for candidate in candidates[1:]:
        if crowded_comparison(candidate, best) < 0:
            best = candidate
    return best


__all__ = [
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
