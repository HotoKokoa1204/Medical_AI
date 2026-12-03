"""Module: test_search_orchestrator
Stage: Test
Author: KafuuChino
Date: 2026-11-22
Description: Unit tests for GeneticArchitectureSearchOrchestrator and end-to-end
evaluation protocol according to ADR-0005 and Ticket #21.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from agilab_lib.moe.evaluator import (  # noqa: E402
    BASE_EXPERT_MODELS,
    DEFAULT_EXPERT_COLUMNS,
    DEFAULT_TEST_EXPERT_COLUMNS,
)
from agilab_lib.moe.genetic import Chromosome  # noqa: E402
from agilab_lib.moe.search_orchestrator import (  # noqa: E402
    GeneticArchitectureSearchOrchestrator,
    evaluate_champion_on_test,
    generate_champion_markdown_report,
    select_champion,
)
from agilab_lib.moe.vae_cache import DynamicVAELatentCache  # noqa: E402


def _make_chromosome(
    pr_auc: float,
    brier: float,
    expert_mask: tuple[bool, ...] = (True,) * 11,
    latent_dim: int = 4,
    hidden_dim: int = 8,
    dropout_rate: float = 0.1,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    rank: int = 0,
    crowding_distance: float = 0.0,
) -> Chromosome:
    """Helper to construct a Chromosome with specified fitness and attributes."""
    return Chromosome(
        expert_mask=expert_mask,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        fitness=(pr_auc, brier),
        rank=rank,
        crowding_distance=crowding_distance,
    )


class FastMockEvaluator:
    """Mock evaluator simulating fitness evaluations without training neural nets."""

    def __init__(self, constant_fitness: tuple[float, float] | None = None) -> None:
        self.call_count = 0
        self.constant_fitness = constant_fitness

    def evaluate(self, chromosome: Chromosome) -> tuple[float, float]:
        """Evaluate mock fitness for a candidate chromosome.

        Args:
            chromosome: Candidate chromosome to evaluate.

        Returns:
            Tuple of (pr_auc, brier_score) fitness values.
        """
        self.call_count += 1
        if self.constant_fitness is not None:
            fit = self.constant_fitness
        else:
            # Generate deterministic pseudo-fitness based on chromosome attributes
            active = sum(chromosome.expert_mask)
            if active == 0:
                fit = (0.0, 1.0)
            else:
                pr = 0.70 + 0.005 * active + 0.001 * chromosome.latent_dim
                brier = 0.12 - 0.002 * active + 0.0005 * chromosome.hidden_dim
                fit = (float(round(pr, 4)), float(round(brier, 4)))
        chromosome.fitness = fit
        return fit


@pytest.fixture
def synthetic_experiment_data() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Generate small synthetic datasets for testing evaluate_champion_on_test.

    Returns:
        Tuple of (df_train, df_folds, df_test, df_oof, df_test_preds)
    """
    rng = np.random.RandomState(42)
    n_train = 40
    n_test = 20
    n_features = 143
    n_splits = 5

    # Training features
    feat_cols = [f"feat_{i}" for i in range(n_features)]
    train_feats = rng.randn(n_train, n_features).astype(np.float32)
    df_train = pd.DataFrame(train_feats, columns=feat_cols)
    patients = np.repeat(np.arange(n_train // 2), 2)
    folds = np.repeat(np.arange(n_splits), n_train // n_splits)
    train_labels = rng.choice([0, 1], size=n_train, p=[0.75, 0.25])
    df_train["PatientID"] = patients
    df_train["fold"] = folds
    df_train["is_death_3yr"] = train_labels

    df_folds = pd.DataFrame(
        {
            "PatientID": patients,
            "fold": folds,
            "is_death_3yr": train_labels,
        }
    )

    oof_dict: dict[str, np.ndarray] = {
        "is_death_3yr": train_labels,
        "fold": folds,
    }
    for col in DEFAULT_EXPERT_COLUMNS:
        oof_dict[col] = rng.uniform(0.05, 0.95, size=n_train).astype(np.float32)
    df_oof = pd.DataFrame(oof_dict)

    # Test cohort (N=20)
    test_feats = rng.randn(n_test, n_features).astype(np.float32)
    df_test = pd.DataFrame(test_feats, columns=feat_cols)
    test_labels = rng.choice([0, 1], size=n_test, p=[0.8, 0.2])
    df_test["PatientID"] = np.arange(1000, 1000 + n_test)
    df_test["is_death_3yr"] = test_labels

    test_preds_dict: dict[str, np.ndarray] = {
        "is_death_3yr": test_labels,
    }
    for col in DEFAULT_TEST_EXPERT_COLUMNS:
        test_preds_dict[col] = rng.uniform(0.05, 0.95, size=n_test).astype(np.float32)
    df_test_preds = pd.DataFrame(test_preds_dict)

    return df_train, df_folds, df_test, df_oof, df_test_preds


# ==============================================================================
# 1. Champion Selection Rule Tests
# ==============================================================================


def test_select_champion_pure_pr_auc_dominance() -> None:
    """Assert candidate with highest PR-AUC is selected when delta > 1e-4."""
    c1 = _make_chromosome(pr_auc=0.7650, brier=0.1000)
    c2 = _make_chromosome(pr_auc=0.7620, brier=0.0500)  # delta = 0.0030 > 1e-4

    pareto_front = [c1, c2]
    champion = select_champion(pareto_front)
    assert champion is c1
    assert champion.fitness == (0.7650, 0.1000)


def test_select_champion_brier_tie_breaker_within_delta() -> None:
    """Assert lowest Brier score breaks ties when delta PR-AUC <= tolerance."""
    c1 = _make_chromosome(pr_auc=0.76500, brier=0.0900)
    c2 = _make_chromosome(pr_auc=0.76495, brier=0.0750)  # delta = 5e-5 <= 1e-4
    c3 = _make_chromosome(pr_auc=0.76400, brier=0.0600)  # delta = 1e-3 > 1e-4

    pareto_front = [c1, c2, c3]
    champion = select_champion(pareto_front)
    assert champion is c2
    assert champion.fitness == (0.76495, 0.0750)

    # Explicit wider tolerance window includes c3
    champion_wide = select_champion(pareto_front, pr_auc_tolerance=0.002)
    assert champion_wide is c3


def test_select_champion_exact_boundary_conditions() -> None:
    """Assert exact boundary condition at default delta PR-AUC == 1e-4."""
    # Exactly delta = 1e-4
    c1 = _make_chromosome(pr_auc=0.7650, brier=0.0900)
    c2 = _make_chromosome(pr_auc=0.7649, brier=0.0800)
    champion = select_champion([c1, c2])
    assert champion is c2

    # Just over boundary: delta = 2e-4
    c3 = _make_chromosome(pr_auc=0.7648, brier=0.0700)
    champion_over = select_champion([c1, c3])
    assert champion_over is c1


def test_select_champion_single_candidate() -> None:
    """Assert single candidate in front is always chosen."""
    c = _make_chromosome(pr_auc=0.7500, brier=0.0850)
    champion = select_champion([c])
    assert champion is c


def test_select_champion_empty_front_raises() -> None:
    """Assert ValueError when Pareto front is empty."""
    with pytest.raises(ValueError, match="Pareto front cannot be empty"):
        select_champion([])


def test_select_champion_unevaluated_raises() -> None:
    """Assert ValueError when candidate in Pareto front has no fitness."""
    c1 = _make_chromosome(pr_auc=0.75, brier=0.08)
    c2 = _make_chromosome(pr_auc=0.75, brier=0.08)
    c2.fitness = None
    with pytest.raises(ValueError, match="uncomputed fitness"):
        select_champion([c1, c2])


# ==============================================================================
# 2. Orchestrator Initialization & Validation Tests
# ==============================================================================


def test_orchestrator_initialization_defaults() -> None:
    """Verify default GA 2.0 hyperparameter configuration of the orchestrator."""
    orch = GeneticArchitectureSearchOrchestrator()
    assert orch.population_size == 50
    assert orch.generations == 40
    assert orch.tournament_k == 3
    assert orch.p_crossover == 0.85
    assert orch.p_mutation == 0.20
    assert orch.patience == 10
    assert orch.pr_auc_tolerance == 1e-4
    assert orch.seed == 42


def test_orchestrator_invalid_arguments_raise() -> None:
    """Assert ValueError on invalid initialization arguments."""
    with pytest.raises(ValueError, match="population_size"):
        GeneticArchitectureSearchOrchestrator(population_size=0)
    with pytest.raises(ValueError, match="generations"):
        GeneticArchitectureSearchOrchestrator(generations=-1)
    with pytest.raises(ValueError, match="p_crossover"):
        GeneticArchitectureSearchOrchestrator(p_crossover=1.5)
    with pytest.raises(ValueError, match="p_mutation"):
        GeneticArchitectureSearchOrchestrator(p_mutation=-0.1)
    with pytest.raises(ValueError, match="patience"):
        GeneticArchitectureSearchOrchestrator(patience=0)


# ==============================================================================
# 3. Evolutionary Search Execution Tests
# ==============================================================================


def test_run_search_mock_evaluator_fast() -> None:
    """Test full execution loop with mock evaluator (small population & generations)."""
    orch = GeneticArchitectureSearchOrchestrator(
        population_size=4,
        generations=2,
        seed=123,
    )
    evaluator = FastMockEvaluator()

    champion, pareto_front, history_df = orch.run_search(evaluator)

    # 1. Champion validity
    assert isinstance(champion, Chromosome)
    assert champion.fitness is not None
    assert champion in pareto_front

    # 2. Pareto front validity
    assert len(pareto_front) >= 1
    for ind in pareto_front:
        assert ind.fitness is not None
        assert ind.rank == 0

    # 3. History DataFrame checks
    expected_cols = [
        "generation",
        "individual_id",
        "expert_mask",
        "active_experts",
        "latent_dim",
        "hidden_dim",
        "dropout_rate",
        "learning_rate",
        "weight_decay",
        "pr_auc",
        "brier_score",
        "rank",
        "crowding_distance",
    ]
    for col in expected_cols:
        assert col in history_df.columns

    # Check generations recorded: 0, 1, 2
    assert set(history_df["generation"].unique()) == {0, 1, 2}
    # Each generation should record population_size=4 individuals
    assert len(history_df) == 4 * 3


def test_run_search_early_stopping() -> None:
    """Assert early stopping triggers when max PR-AUC does not improve by >= 1e-4."""
    orch = GeneticArchitectureSearchOrchestrator(
        population_size=4,
        generations=10,
        patience=2,
        seed=42,
    )
    # Evaluator returns exact same fitness every time
    evaluator = FastMockEvaluator(constant_fitness=(0.7500, 0.0800))

    champion, pareto_front, history_df = orch.run_search(evaluator)

    # With patience=2, after gen 0 (baseline), gen 1 has diff 0 (+1 stall),
    # gen 2 has diff 0 (+2 stall) -> triggers early stopping at generation 2.
    max_gen = history_df["generation"].max()
    assert max_gen < 10
    assert max_gen <= 3


def test_history_dataframe_persistence(tmp_path: Path) -> None:
    """Assert history DataFrame can be saved to CSV and loaded losslessly."""
    orch = GeneticArchitectureSearchOrchestrator(
        population_size=4,
        generations=1,
        seed=99,
    )
    evaluator = FastMockEvaluator()
    _, _, history_df = orch.run_search(evaluator)

    csv_path = tmp_path / "genetic_history.csv"
    history_df.to_csv(csv_path, index=False)

    loaded_df = pd.read_csv(csv_path)
    assert len(loaded_df) == len(history_df)
    assert list(loaded_df.columns) == list(history_df.columns)
    assert np.allclose(loaded_df["pr_auc"], history_df["pr_auc"])
    assert np.allclose(loaded_df["brier_score"], history_df["brier_score"])


# ==============================================================================
# 4. Test Cohort Benchmark Evaluation Tests
# ==============================================================================


def test_evaluate_champion_on_test_end_to_end(
    synthetic_experiment_data: tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
    ],
) -> None:
    """Verify champion test generalization evaluation and 7 clinical metrics."""
    df_train, df_folds, df_test, df_oof, df_test_preds = synthetic_experiment_data

    # Setup mock VAE cache
    n_train = len(df_train)
    n_test = len(df_test)
    mock_cache = MagicMock(spec=DynamicVAELatentCache)
    mock_cache.get_latents.side_effect = lambda d_z: (
        torch.randn(n_train, d_z, dtype=torch.float32),
        torch.randn(n_test, d_z, dtype=torch.float32),
    )

    # Active subset: 3 experts (logistic_regression, knn, random_forest)
    mask = [False] * 11
    mask[0] = True  # logistic_regression
    mask[1] = True  # knn
    mask[4] = True  # random_forest
    champion = _make_chromosome(
        pr_auc=0.76,
        brier=0.08,
        expert_mask=tuple(mask),
        latent_dim=4,
        hidden_dim=4,
    )

    result = evaluate_champion_on_test(
        champion=champion,
        df_train=df_train,
        df_folds=df_folds,
        df_test=df_test,
        df_oof=df_oof,
        df_test_preds=df_test_preds,
        vae_cache=mock_cache,
        epochs=2,
        batch_size=16,
        device="cpu",
        seed=42,
    )

    # 1. Structure assertions
    assert "test_metrics_default" in result
    assert "test_metrics_optimal" in result
    assert "optimal_threshold" in result
    assert "oof_f1" in result
    assert "expert_weights" in result
    assert "test_predictions" in result
    assert "test_weights" in result

    # 2. Optimal threshold bounds [0.05, 0.95]
    assert 0.05 <= result["optimal_threshold"] <= 0.95

    # 3. 7 Clinical metrics presence in test results
    req_metrics = [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1_score",
        "cohen_kappa",
    ]
    for m in req_metrics:
        assert m in result["test_metrics_default"]
        assert m in result["test_metrics_optimal"]
        assert 0.0 <= result["test_metrics_default"][m] <= 1.0 or m == "cohen_kappa"
        assert 0.0 <= result["test_metrics_optimal"][m] <= 1.0 or m == "cohen_kappa"

    # 4. Weight partition of unity (Invariant 2)
    weights = result["test_weights"]
    assert weights.shape == (n_test, 3)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)

    # 5. Expert weights dictionary includes all 11 models
    expert_weights = result["expert_weights"]
    for model_name in BASE_EXPERT_MODELS:
        assert model_name in expert_weights
    # Inactive models must be 0.0
    assert expert_weights["catboost"] == 0.0
    assert expert_weights["gaussiannb"] == 0.0
    # Active models must sum to 1.0
    active_sum = (
        expert_weights["logistic_regression"]
        + expert_weights["knn"]
        + expert_weights["random_forest"]
    )
    assert np.isclose(active_sum, 1.0, atol=1e-5)


def test_evaluate_champion_invariant_6_label_mismatch_raises(
    synthetic_experiment_data: tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
    ],
) -> None:
    """Assert Invariant 6 violation raises RuntimeError when test labels mismatch."""
    df_train, df_folds, df_test, df_oof, df_test_preds = synthetic_experiment_data

    mock_cache = MagicMock(spec=DynamicVAELatentCache)
    champion = _make_chromosome(pr_auc=0.75, brier=0.08)

    # Corrupt test labels in predictions
    corrupted_preds = df_test_preds.copy()
    corrupted_preds["is_death_3yr"] = 1 - corrupted_preds["is_death_3yr"]

    with pytest.raises(RuntimeError, match="Invariant 6"):
        evaluate_champion_on_test(
            champion=champion,
            df_train=df_train,
            df_folds=df_folds,
            df_test=df_test,
            df_oof=df_oof,
            df_test_preds=corrupted_preds,
            vae_cache=mock_cache,
            epochs=1,
            device="cpu",
        )


def test_evaluate_champion_zero_active_experts_raises(
    synthetic_experiment_data: tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
    ],
) -> None:
    """Assert ValueError when evaluating champion with zero active experts."""
    df_train, df_folds, df_test, df_oof, df_test_preds = synthetic_experiment_data

    mock_cache = MagicMock(spec=DynamicVAELatentCache)
    champion = _make_chromosome(pr_auc=0.75, brier=0.08, expert_mask=(False,) * 11)

    with pytest.raises(ValueError, match="0 active experts"):
        evaluate_champion_on_test(
            champion=champion,
            df_train=df_train,
            df_folds=df_folds,
            df_test=df_test,
            df_oof=df_oof,
            df_test_preds=df_test_preds,
            vae_cache=mock_cache,
            epochs=1,
            device="cpu",
        )


def test_generate_champion_markdown_report() -> None:
    """Verify markdown report generation structure and sections."""
    champion = _make_chromosome(
        pr_auc=0.7650,
        brier=0.0820,
        expert_mask=(
            True,
            True,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ),
    )
    result = {
        "champion": champion,
        "optimal_threshold": 0.35,
        "oof_f1": 0.6850,
        "test_metrics_default": {
            "roc_auc": 0.9250,
            "pr_auc": 0.7650,
            "brier_score": 0.0820,
            "accuracy": 0.8800,
            "sensitivity": 0.6500,
            "specificity": 0.9400,
            "f1_score": 0.6700,
            "cohen_kappa": 0.6000,
        },
        "test_metrics_optimal": {
            "roc_auc": 0.9250,
            "pr_auc": 0.7650,
            "brier_score": 0.0820,
            "accuracy": 0.8750,
            "sensitivity": 0.7200,
            "specificity": 0.9100,
            "f1_score": 0.6900,
            "cohen_kappa": 0.6200,
        },
        "expert_weights": {
            model: 0.3333 if idx in (0, 1, 4) else 0.0
            for idx, model in enumerate(BASE_EXPERT_MODELS)
        },
        "active_experts": ["logistic_regression", "knn", "random_forest"],
    }

    report = generate_champion_markdown_report(result)
    assert "# AGILAB MedicalAI: Genetic Architecture Search Champion Summary" in report
    assert "Optimal Decision Threshold**: $T^* = 0.35$" in report
    assert "Active Experts Count**: 3 / 11" in report
    assert "ROC-AUC" in report
    assert "PR-AUC" in report
    assert "Brier Score" in report
    assert "Dynamic Expert Routing Weight Allocation" in report
    assert "Quality Gate & Anti-Leakage Audit" in report


def test_cli_argument_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CLI argument parser defaults and overrides in genetic search CLI."""
    from scripts.run_genetic_architecture_search import parse_args

    monkeypatch.setattr("sys.argv", ["run_genetic_architecture_search.py"])
    defaults = parse_args()
    assert defaults.pop_size == 50
    assert defaults.generations == 40
    assert defaults.p_crossover == 0.85
    assert defaults.p_mutation == 0.20
    assert defaults.patience == 10
    assert defaults.pr_auc_tolerance == 1e-4

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_genetic_architecture_search.py",
            "--pop-size",
            "10",
            "--generations",
            "5",
            "--quick-test",
            "--seed",
            "123",
        ],
    )
    args = parse_args()
    assert args.pop_size == 10
    assert args.generations == 5
    assert args.quick_test is True
    assert args.seed == 123
