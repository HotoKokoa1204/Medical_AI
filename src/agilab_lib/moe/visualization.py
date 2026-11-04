"""Module: visualization
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Publication-grade clinical visualizations for Mixture-of-Experts (MoE)
including ROC/PR comparative curves and multi-panel clinical subgroup gating weight
distribution analysis according to ADR-0003 and Ticket #16.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from agilab_lib.moe.evaluator import MODEL_DISPLAY_NAMES
from agilab_lib.moe.trainer import resolve_path

logger = logging.getLogger(__name__)

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "SimHei",
    "DejaVu Sans",
    "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False

# Default top models for clinical benchmark comparison
DEFAULT_TOP_MODELS: tuple[str, ...] = (
    "MoE",
    "CatBoost",
    "Random Forest",
    "SVM",
    "Logistic Regression",
)

# Canonical 11 expert color palette for publication figures
EXPERT_COLOR_PALETTE: dict[str, str] = {
    "svm": "#1d4ed8",  # Royal Blue (Primary Gating Anchor)
    "gradient_boosting": "#0284c7",  # Sky Blue (Secondary Gating Anchor)
    "knn": "#0d9488",  # Teal
    "gaussiannb": "#d97706",  # Amber
    "catboost": "#059669",  # Emerald Green
    "logistic_regression": "#7c3aed",  # Deep Violet
    "decision_tree": "#ea580c",  # Rust Orange
    "adaboost": "#db2777",  # Magenta
    "xgboost": "#4f46e5",  # Indigo
    "extra_trees": "#65a30d",  # Olive
    "random_forest": "#475569",  # Slate
}


def _parse_comparison_probabilities(
    probabilities: dict[str, Sequence[float] | np.ndarray] | pd.DataFrame,
    top_models: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Parse and extract model predicted probabilities for ROC/PR comparison.

    Args:
        probabilities: Dictionary or DataFrame containing predicted probabilities.
        top_models: Sequence of model names to select. If None, defaults to
            DEFAULT_TOP_MODELS. If none match, all models are retained.

    Returns:
        Dictionary mapping standardized model names to float probability numpy arrays.
    """
    raw_dict: dict[str, np.ndarray] = {}

    if isinstance(probabilities, pd.DataFrame):
        for col in probabilities.columns:
            if col in ("is_death_3yr", "is_death") or "_pred" in col:
                continue

            # Standardize names
            if col in ("moe_prob", "MoE"):
                name = "MoE"
            elif col.endswith("_prob"):
                base = col[:-5]
                name = MODEL_DISPLAY_NAMES.get(base, base.replace("_", " ").title())
            else:
                name = MODEL_DISPLAY_NAMES.get(col, col.replace("_", " ").title())

            raw_dict[name] = np.asarray(probabilities[col], dtype=float)
    else:
        for name, probs in probabilities.items():
            disp_name = MODEL_DISPLAY_NAMES.get(name, name)
            raw_dict[disp_name] = np.asarray(probs, dtype=float)

    target_models = list(top_models if top_models is not None else DEFAULT_TOP_MODELS)

    # Case-insensitive matching against target_models
    filtered_dict: dict[str, np.ndarray] = {}
    for target in target_models:
        target_norm = target.strip().lower().replace("_", "").replace(" ", "")
        for k, v in raw_dict.items():
            k_norm = k.strip().lower().replace("_", "").replace(" ", "")
            if k_norm == target_norm:
                filtered_dict[k] = v
                break

    # If no specified models matched (e.g. custom test dataset), return all raw models
    if not filtered_dict:
        return raw_dict

    return filtered_dict


def plot_moe_roc_pr_comparison(
    y_true: Sequence[int] | np.ndarray,
    probabilities: dict[str, Sequence[float] | np.ndarray] | pd.DataFrame,
    save_path: Path | str | None = None,
    dpi: int = 300,
    top_models: Sequence[str] | None = None,
) -> plt.Figure:
    """Plot publication-ready ROC and Precision-Recall comparative curves.

    Compares MoE performance against top baseline clinical classifiers (CatBoost,
    Random Forest, SVM, Logistic Regression) with chance diagonal and no-skill
    prevalence lines.

    Args:
        y_true: True binary target array (0 = Alive, 1 = Deceased).
        probabilities: Dictionary or DataFrame mapping model names to predicted
            probabilities.
        save_path: Optional file path to save the output figure image.
        dpi: Output image resolution (default 300).
        top_models: Optional subset of model names to compare.

    Returns:
        matplotlib.pyplot.Figure object with 2 subplots (ROC and PR).
    """
    y_t = np.asarray(y_true, dtype=int)
    prob_dict = _parse_comparison_probabilities(probabilities, top_models=top_models)

    # Style mapping: MoE gets distinct prominent styling
    style_specs: dict[str, dict[str, Any]] = {
        "moe": {"color": "#dc2626", "linewidth": 2.6, "linestyle": "-", "zorder": 10},
        "catboost": {"color": "#059669", "linewidth": 1.9, "linestyle": "-"},
        "randomforest": {"color": "#16a34a", "linewidth": 1.9, "linestyle": "--"},
        "svm": {"color": "#2563eb", "linewidth": 1.9, "linestyle": "-."},
        "logisticregression": {
            "color": "#9333ea",
            "linewidth": 1.9,
            "linestyle": ":",
        },
    }

    # Compute ROC curves & AUCs
    roc_curves: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for name, probs in prob_dict.items():
        fpr, tpr, _ = roc_curve(y_t, probs)
        roc_auc = float(auc(fpr, tpr))
        roc_curves.append((name, fpr, tpr, roc_auc))

    # Sort descending by ROC-AUC
    roc_curves.sort(key=lambda x: x[3], reverse=True)

    # Compute PR curves & PR-AUCs
    pr_curves: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for name, probs in prob_dict.items():
        precision, recall, _ = precision_recall_curve(y_t, probs)
        pr_auc = float(average_precision_score(y_t, probs))
        pr_curves.append((name, precision, recall, pr_auc))

    # Sort descending by PR-AUC
    pr_curves.sort(key=lambda x: x[3], reverse=True)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=dpi)

    default_cmap = plt.cm.tab10(np.linspace(0, 1, 10))

    # 1. Subplot: ROC Curves
    for idx, (name, fpr, tpr, roc_auc) in enumerate(roc_curves):
        name_clean = name.strip().lower().replace("_", "").replace(" ", "")
        spec = style_specs.get(
            name_clean,
            {
                "color": default_cmap[idx % len(default_cmap)],
                "linewidth": 1.8,
                "linestyle": "-",
            },
        )
        label = f"{name} (AUC = {roc_auc:.4f})"
        ax_roc.plot(
            fpr,
            tpr,
            label=label,
            color=spec.get("color"),
            linewidth=spec.get("linewidth", 1.8),
            linestyle=spec.get("linestyle", "-"),
            zorder=spec.get("zorder", 3),
            alpha=0.95,
        )

    # Chance diagonal line
    ax_roc.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#64748b",
        linewidth=1.4,
        label="Random Chance (AUC = 0.500)",
        zorder=2,
    )

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel(
        "False Positive Rate (1 - Specificity)",
        fontsize=11,
        fontweight="bold",
    )
    ax_roc.set_ylabel(
        "True Positive Rate (Sensitivity / Recall)",
        fontsize=11,
        fontweight="bold",
    )
    ax_roc.set_title(
        "(A) Receiver Operating Characteristic (ROC)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_roc.legend(loc="lower right", framealpha=0.92, fontsize=9.0)
    ax_roc.grid(True, linestyle="--", alpha=0.35)

    # 2. Subplot: Precision-Recall Curves
    for idx, (name, precision, recall, pr_auc) in enumerate(pr_curves):
        name_clean = name.strip().lower().replace("_", "").replace(" ", "")
        spec = style_specs.get(
            name_clean,
            {
                "color": default_cmap[idx % len(default_cmap)],
                "linewidth": 1.8,
                "linestyle": "-",
            },
        )
        label = f"{name} (PR-AUC = {pr_auc:.4f})"
        ax_pr.plot(
            recall,
            precision,
            label=label,
            color=spec.get("color"),
            linewidth=spec.get("linewidth", 1.8),
            linestyle=spec.get("linestyle", "-"),
            zorder=spec.get("zorder", 3),
            alpha=0.95,
        )

    # Baseline prevalence horizontal line
    prevalence = float(np.mean(y_t)) if len(y_t) > 0 else 0.0
    ax_pr.axhline(
        prevalence,
        linestyle="--",
        color="#64748b",
        linewidth=1.4,
        label=f"No-Skill Prevalence ({prevalence:.4f})",
        zorder=2,
    )

    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.set_xlabel(
        "Recall (Sensitivity)",
        fontsize=11,
        fontweight="bold",
    )
    ax_pr.set_ylabel(
        "Precision (Positive Predictive Value)",
        fontsize=11,
        fontweight="bold",
    )
    ax_pr.set_title(
        "(B) Precision-Recall (PR) Curve",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_pr.legend(loc="upper right", framealpha=0.92, fontsize=9.0)
    ax_pr.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Clinical Benchmark: MoE vs. Top Models (Test Cohort, N={len(y_t):,})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout()

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        logger.info("Saved ROC/PR comparison figure to %s", p)

    return fig


def plot_moe_gating_weights_distribution(
    moe_predictions: pd.DataFrame | Path | str,
    feature_data: pd.DataFrame | Path | str | None = None,
    save_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot multi-panel clinical subgroup gating routing weight distributions.

    Generates a 3-panel publication figure illustrating:
    1. Overall mean allocation across all 11 candidate expert models.
    2. Dynamic routing stratification across patient Age quartiles.
    3. Routing allocation shifts across Comorbidity Burden strata.

    Args:
        moe_predictions: DataFrame or file path with MoE gating predictions.
        feature_data: Optional DataFrame or file path with patient features (Age,
            comorbidity flags). If None, features are resolved from default test cohort.
        save_path: Optional file path to save the output figure image.
        dpi: Output image resolution (default 300).

    Returns:
        matplotlib.pyplot.Figure object with 3 clinical routing subpanels.
    """
    # 1. Load predictions
    if isinstance(moe_predictions, (str, Path)):
        resolved_moe_path = resolve_path(moe_predictions)
        df_moe = pd.read_parquet(resolved_moe_path)
    else:
        df_moe = moe_predictions.copy()

    # 2. Load patient features
    if feature_data is not None:
        if isinstance(feature_data, (str, Path)):
            resolved_feat_path = resolve_path(feature_data)
            df_feat = pd.read_parquet(resolved_feat_path)
        else:
            df_feat = feature_data.copy()
    else:
        # Check if features are already joined in df_moe
        has_age = any("age" in c.lower() for c in df_moe.columns)
        has_comorb = any(c.endswith("_1") for c in df_moe.columns)
        if has_age and has_comorb:
            df_feat = df_moe
        else:
            default_test_feat = resolve_path(
                "data/processed/test_uncurated_rolling_3yr.parquet"
            )
            if default_test_feat.exists():
                df_feat = pd.read_parquet(default_test_feat)
            else:
                df_feat = df_moe

    # 3. Align indices
    df_moe = df_moe.reset_index(drop=True)
    df_feat = df_feat.reset_index(drop=True)

    # 4. Identify 11 gating weight columns
    weight_cols = [c for c in df_moe.columns if c.startswith("moe_weight_")]
    if not weight_cols:
        weight_cols = [c for c in df_moe.columns if c.startswith("weight_")]

    if not weight_cols:
        raise ValueError(
            "No gating weight columns ('moe_weight_*') found in predictions DataFrame."
        )

    # Map column names to base models
    model_keys: list[str] = []
    display_names: list[str] = []
    for col in weight_cols:
        key = col.replace("moe_weight_", "").replace("weight_", "")
        model_keys.append(key)
        display_names.append(
            MODEL_DISPLAY_NAMES.get(key, key.replace("_", " ").title())
        )

    # Calculate overall summary statistics
    weights_matrix = df_moe[weight_cols].to_numpy(dtype=float)
    mean_weights = weights_matrix.mean(axis=0)
    std_weights = weights_matrix.std(axis=0)

    # Sort descending by overall mean weight
    sort_order = np.argsort(mean_weights)  # ascending for horizontal bar (top at top)
    sorted_keys = [model_keys[i] for i in sort_order]
    sorted_names = [display_names[i] for i in sort_order]
    sorted_means = mean_weights[sort_order]
    sorted_stds = std_weights[sort_order]

    # 5. Extract Age stratification
    age_col = next((c for c in df_feat.columns if c.lower() == "age"), None)
    if age_col is not None:
        age_values = df_feat[age_col].to_numpy()
        try:
            age_strata = pd.qcut(
                age_values,
                q=4,
                labels=[
                    "Q1 (Youngest)",
                    "Q2 (Mid-Low)",
                    "Q3 (Mid-High)",
                    "Q4 (Oldest)",
                ],
                duplicates="drop",
            )
        except Exception:  # noqa: BLE001
            age_strata = pd.cut(age_values, bins=4, labels=["Q1", "Q2", "Q3", "Q4"])
    else:
        age_strata = pd.Series(["All Patients"] * len(df_moe), name="age_strata")

    # 6. Extract Comorbidity burden stratification
    comorb_cols = [
        c
        for c in df_feat.columns
        if c.endswith("_1")
        and any(
            k in c
            for k in [
                "CHF",
                "MI",
                "Stroke",
                "Cancer",
                "Hypertension",
                "CAD",
                "Uremic",
                "Hemiplegia",
                "Hyperlipidemia",
                "anemia",
                "Other",
                "comorbid",
            ]
        )
    ]
    if comorb_cols:
        comorbid_counts = df_feat[comorb_cols].sum(axis=1).to_numpy()
        comorb_strata = pd.cut(
            comorbid_counts,
            bins=[-1, 1, 2, 100],
            labels=["Low (0-1)", "Moderate (2)", "High (3+)"],
        )
    else:
        comorb_strata = pd.Series(["Standard"] * len(df_moe), name="comorb_strata")

    # Initialize 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.5), dpi=dpi)

    # --- Panel 1: Overall Mean Allocation ---
    bar_colors = [EXPERT_COLOR_PALETTE.get(k, "#64748b") for k in sorted_keys]
    y_pos = np.arange(len(sorted_names))

    bars = axes[0].barh(
        y_pos,
        sorted_means,
        xerr=sorted_stds,
        capsize=3.5,
        color=bar_colors,
        edgecolor="#1e293b",
        linewidth=0.8,
        alpha=0.90,
    )

    # Annotate percentage on bars
    for bar, m_val in zip(bars, sorted_means):
        width = bar.get_width()
        axes[0].text(
            width + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{m_val * 100.0:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sorted_names, fontsize=9.5, fontweight="bold")
    max_x = max(sorted_means + sorted_stds) * 1.15 if len(sorted_means) > 0 else 1.0
    axes[0].set_xlim(0, max_x)
    axes[0].set_xlabel("Mean Softmax Gating Weight", fontsize=10.5, fontweight="bold")
    axes[0].set_title(
        "(A) Overall Gating Allocation (N=1,112)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.35)

    # Prepare subgroup mean matrices for Stacked Bars (Panel 2 & 3)
    # Order models descending from highest overall mean to lowest for cleaner stacking
    stack_order = np.argsort(-mean_weights)
    stack_keys = [model_keys[i] for i in stack_order]
    stack_names = [display_names[i] for i in stack_order]
    stack_cols = [weight_cols[i] for i in stack_order]

    # --- Panel 2: Age Stratification Stacked Bars ---
    df_merged = pd.concat(
        [
            df_moe[weight_cols],
            pd.Series(age_strata, name="age_group"),
            pd.Series(comorb_strata, name="comorb_group"),
        ],
        axis=1,
    )

    age_groups = list(df_merged["age_group"].dropna().unique())
    # Sort quartiles in natural order
    age_groups.sort(key=str)
    age_means = (
        df_merged.groupby("age_group", observed=False)[stack_cols]
        .mean()
        .reindex(age_groups)
    )

    bottom_age = np.zeros(len(age_groups))
    for key, name, col in zip(stack_keys, stack_names, stack_cols):
        values = age_means[col].to_numpy(dtype=float)
        color = EXPERT_COLOR_PALETTE.get(key, "#94a3b8")
        axes[1].bar(
            age_groups,
            values,
            bottom=bottom_age,
            label=name,
            color=color,
            edgecolor="#ffffff",
            linewidth=0.5,
            alpha=0.92,
            width=0.55,
        )
        bottom_age += values

    axes[1].set_ylim(0, 1.02)
    axes[1].set_ylabel("Routing Allocation Ratio", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Patient Age Stratum", fontsize=10.5, fontweight="bold")
    axes[1].set_title(
        "(B) Routing by Age Quartile",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1].tick_params(axis="x", rotation=12)

    # --- Panel 3: Comorbidity Stratification Stacked Bars ---
    comorb_groups = list(df_merged["comorb_group"].dropna().unique())
    comorb_groups.sort(key=str)
    comorb_means = (
        df_merged.groupby("comorb_group", observed=False)[stack_cols]
        .mean()
        .reindex(comorb_groups)
    )

    bottom_comorb = np.zeros(len(comorb_groups))
    for key, name, col in zip(stack_keys, stack_names, stack_cols):
        values = comorb_means[col].to_numpy(dtype=float)
        color = EXPERT_COLOR_PALETTE.get(key, "#94a3b8")
        axes[2].bar(
            comorb_groups,
            values,
            bottom=bottom_comorb,
            color=color,
            edgecolor="#ffffff",
            linewidth=0.5,
            alpha=0.92,
            width=0.50,
        )
        bottom_comorb += values

    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("Routing Allocation Ratio", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Comorbidity Burden Stratum", fontsize=10.5, fontweight="bold")
    axes[2].set_title(
        "(C) Routing by Comorbidity Burden",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[2].tick_params(axis="x", rotation=12)

    # Shared unified legend at bottom
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=True,
        framealpha=0.95,
        fontsize=9.0,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(
        "MoE Dynamic Softmax Gating Routing Allocation Across Clinical Phenotypes",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        logger.info("Saved gating weights distribution figure to %s", p)

    return fig
