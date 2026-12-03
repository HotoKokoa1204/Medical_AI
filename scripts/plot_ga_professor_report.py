"""Generate publication-quality figures for the GA Architecture Search Report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

EXPERT_NAMES = [
    "Logistic Reg",
    "KNN",
    "GaussianNB",
    "Decision Tree",
    "Random Forest",
    "Extra Trees",
    "AdaBoost",
    "Gradient Boost",
    "XGBoost",
    "CatBoost",
    "SVM (RBF)",
]


def main() -> None:
    """Generate publication-quality GA report figures under reports/figures/."""
    repo_root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(repo_root / "reports" / "genetic_search_history.csv")
    df["mask_str"] = df["expert_mask"].astype(str).str.zfill(11)

    fig_dir = repo_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: Evolutionary Convergence & Diversity Preservation (Gen 0-35)
    # ------------------------------------------------------------------
    gen_stats = (
        df.groupby("generation")
        .agg(
            max_pr=("pr_auc", "max"),
            mean_pr=("pr_auc", "mean"),
            min_brier=("brier_score", "min"),
            mean_brier=("brier_score", "mean"),
            unique_masks=("mask_str", "nunique"),
            unique_structs=(
                "mask_str",
                lambda s: len(
                    df.loc[
                        s.index, ["mask_str", "latent_dim", "hidden_dim"]
                    ].drop_duplicates()
                ),
            ),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Subplot 1: PR-AUC
    ax = axes[0]
    ax.plot(
        gen_stats["generation"],
        gen_stats["max_pr"],
        color="#1f77b4",
        lw=2.2,
        marker="o",
        ms=3.5,
        label="Best Front PR-AUC",
    )
    ax.plot(
        gen_stats["generation"],
        gen_stats["mean_pr"],
        color="#ff7f0e",
        lw=2.0,
        ls="--",
        label="Population Mean PR-AUC",
    )
    ax.axhline(
        0.6975,
        color="#7f7f7f",
        ls=":",
        lw=1.3,
        label="GA 1.0 Premature Stop (0.6975)",
    )
    ax.scatter(
        [25],
        [0.706795],
        color="gold",
        edgecolor="black",
        s=110,
        zorder=5,
        label="Champion Found (Gen 25: 0.7068)",
    )
    ax.set_title("OOF PR-AUC Convergence (Maximize)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("5-Fold OOF PR-AUC")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Subplot 2: Brier Score
    ax = axes[1]
    ax.plot(
        gen_stats["generation"],
        gen_stats["min_brier"],
        color="#2ca02c",
        lw=2.2,
        marker="s",
        ms=3.5,
        label="Best Front Min Brier",
    )
    ax.plot(
        gen_stats["generation"],
        gen_stats["mean_brier"],
        color="#d62728",
        lw=2.0,
        ls="--",
        label="Population Mean Brier",
    )
    ax.set_title(
        "OOF Brier Score Calibration (Minimize)", fontsize=11, fontweight="bold"
    )
    ax.set_xlabel("Generation")
    ax.set_ylabel("5-Fold OOF Brier Score")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Subplot 3: Structural Diversity
    ax = axes[2]
    ax.plot(
        gen_stats["generation"],
        gen_stats["unique_structs"],
        color="#9467bd",
        lw=2.4,
        marker="^",
        ms=4,
        label="Unique (Mask, dz, dh) / 50",
    )
    ax.plot(
        gen_stats["generation"],
        gen_stats["unique_masks"],
        color="#17becf",
        lw=2.0,
        marker="o",
        ms=3.5,
        label="Unique Expert Masks / 50",
    )
    ax.axhline(
        1,
        color="#d62728",
        ls=":",
        lw=1.4,
        label="GA 1.0 Gen 7 Collapse (1 unique / 20)",
    )
    ax.set_title("Anti-Cloning Structural Diversity", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Unique Candidates in Population")
    ax.set_ylim(0, 55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="center right")

    fig.suptitle(
        "NSGA-II Overnight Evolutionary Trajectory "
        "(Pop=50, Gen 0-35, 1,800 Evaluations)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p1 = fig_dir / "ga_evolution_convergence.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Multi-Objective Pareto Frontier Landscape (272 Unique Archs)
    # ------------------------------------------------------------------
    unique_archs = (
        df.sort_values("pr_auc", ascending=False)
        .drop_duplicates(subset=["mask_str", "latent_dim", "hidden_dim"])
        .copy()
    )
    final_gen = df["generation"].max()
    f0 = df[(df["generation"] == final_gen) & (df["rank"] == 0)].sort_values(
        "brier_score"
    )
    champ = f0[f0["mask_str"] == "11101001011"].iloc[0]

    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    other = unique_archs[unique_archs["latent_dim"] != 4]
    dz4 = unique_archs[unique_archs["latent_dim"] == 4]

    ax.scatter(
        other["brier_score"],
        other["pr_auc"],
        c="#9ecae1",
        alpha=0.65,
        s=38,
        edgecolor="#3182bd",
        lw=0.4,
        label=f"Explored Archs (d_z != 4, n={len(other)})",
    )
    ax.scatter(
        dz4["brier_score"],
        dz4["pr_auc"],
        c="#fd8d3c",
        alpha=0.80,
        s=50,
        edgecolor="#a63603",
        lw=0.6,
        label=f"Explored Archs (d_z = 4, n={len(dz4)})",
    )

    ax.plot(
        f0["brier_score"],
        f0["pr_auc"],
        color="#d62728",
        lw=2.2,
        ls="-",
        marker="D",
        ms=7,
        zorder=4,
        label="Gen 35 Pareto Front F_0 (Rank 0, n=4)",
    )
    ax.scatter(
        [champ["brier_score"]],
        [champ["pr_auc"]],
        color="gold",
        edgecolor="black",
        marker="*",
        s=320,
        lw=1.2,
        zorder=6,
        label="Selected Champion: 11101001011 (PR=0.7068, Brier=0.0953)",
    )

    # Annotate Pareto front points cleanly with spread offsets
    offset_map = {
        "11101001011": (0.00055, 0.0012),
        "11101001101": (0.00080, -0.0001),
        "11110001001": (0.00095, -0.0011),
        "11101001001": (0.00095, -0.0024),
    }
    for _, row in f0.iterrows():
        m_key = row["mask_str"]
        dx, dy = offset_map.get(m_key, (0.0004, 0.0))
        dz_val = int(row["latent_dim"])
        dh_val = int(row["hidden_dim"])
        tag = f"{m_key} (dz={dz_val}, dh={dh_val}) | PR={row['pr_auc']:.4f}"
        if m_key == "11101001011":
            tag = "CHAMPION " + tag
        ax.annotate(
            tag,
            xy=(row["brier_score"], row["pr_auc"]),
            xytext=(row["brier_score"] + dx, row["pr_auc"] + dy),
            fontsize=8.0,
            fontweight="bold" if m_key == "11101001011" else "normal",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                edgecolor="#bbbbbb",
                alpha=0.88,
            ),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"),
            zorder=7,
        )

    ax.set_title(
        "Multi-Objective Trade-off Space (272 Unique Structures Explored)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("5-Fold OOF Brier Score (Lower is Better Calibration)")
    ax.set_ylabel("5-Fold OOF PR-AUC (Higher is Better Discrimination)")
    ax.set_xlim(0.0948, 0.1045)
    ax.set_ylim(0.672, 0.710)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    p2 = fig_dir / "ga_pareto_front_landscape.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Expert Consensus, Latent Bottleneck & Weight Allocation
    # ------------------------------------------------------------------
    top50 = unique_archs.head(50)
    freqs = [
        sum(m[i] == "1" for m in top50["mask_str"]) / len(top50) * 100.0
        for i in range(11)
    ]
    order = np.argsort(freqs)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Subplot 1: Top-50 Expert Inclusion Frequency
    ax = axes[0]
    colors = [
        "#2ca02c" if freqs[i] >= 90 else ("#1f77b4" if freqs[i] >= 40 else "#aaaaaa")
        for i in order
    ]
    bars = ax.barh(
        [EXPERT_NAMES[i] for i in order],
        [freqs[i] for i in order],
        color=colors,
        edgecolor="#333333",
        lw=0.6,
    )
    for b in bars:
        w = b.get_width()
        ax.text(
            w + 1.5,
            b.get_y() + b.get_height() / 2,
            f"{w:.0f}%",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, 115)
    ax.set_title(
        "Expert Inclusion in Top-50 Candidates", fontsize=11, fontweight="bold"
    )
    ax.set_xlabel("Inclusion Rate (%)")
    ax.grid(axis="x", alpha=0.25)

    # Subplot 2: Top-50 d_z and d_h convergence
    ax = axes[1]
    dh_counts = top50["hidden_dim"].value_counts().sort_index()
    x_pos = np.arange(len(dh_counts))
    ax.bar(
        x_pos,
        dh_counts.values,
        color="#6baed6",
        edgecolor="#08519c",
        lw=0.7,
        label="Gating Hidden Dim d_h",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(x) for x in dh_counts.index], fontsize=8.5)
    ax.set_title("Top-50 Architecture Dimensionality", fontsize=11, fontweight="bold")
    ax.set_xlabel("Gating Hidden Dim d_h (Right Inset: d_z=4 is 86%)")
    ax.set_ylabel("Count among Top-50 Candidates")
    ax.grid(axis="y", alpha=0.25)
    inset_txt = (
        "Latent Dim d_z in Top-50:\n"
        "  d_z = 4: 43 / 50 (86.0%)\n"
        "  d_z = 5:  7 / 50 (14.0%)\n"
        "  All others: 0 / 50"
    )
    ax.text(
        0.95,
        0.92,
        inset_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff5eb", edgecolor="#fd8d3c"),
    )

    # Subplot 3: Champion Routing Weight Allocation (Test Cohort)
    ax = axes[2]
    champ_w = {
        "Gradient Boost": 37.07,
        "SVM (RBF)": 32.71,
        "CatBoost": 12.56,
        "KNN": 8.15,
        "Logistic Reg": 6.99,
        "GaussianNB": 2.27,
        "Random Forest": 0.25,
    }
    names_w = list(champ_w.keys())[::-1]
    vals_w = list(champ_w.values())[::-1]
    c_w = ["#6baed6" if v < 10.0 else "#1f77b4" for v in vals_w]
    bars = ax.barh(names_w, vals_w, color=c_w, edgecolor="#333333", lw=0.6)
    for b in bars:
        w = b.get_width()
        ax.text(
            w + 0.8,
            b.get_y() + b.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, 45)
    ax.set_title("Champion Routing Weights (Active=7)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Average Routing Weight Allocation (%)")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Evolutionary Consensus & Champion Weight Allocation Diagnostics",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p3 = fig_dir / "ga_hyperparameter_and_expert_selection.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Untouched Test Cohort (N=1,112) Benchmark Comparison
    # ------------------------------------------------------------------
    models = [
        "Legacy MoE\n(32d, All 11)",
        "4d Bottleneck\nMoE (All 11)",
        "11-Model\nSimple Avg",
        "7-Expert\nSimple Avg",
        "CatBoost\n(Best Single)",
        "GA 1.0 Early\n(Gen 7)",
        "GA 2.0 Champ\n(11101001011)",
        "Top-3 Simple Avg\n(RF+CB+SVM)",
    ]
    roc_vals = [0.9104, 0.9283, 0.9297, 0.9296, 0.9285, 0.9280, 0.9300, 0.9356]
    pr_vals = [0.7063, 0.7616, 0.7613, 0.7588, 0.7668, 0.7667, 0.7716, 0.7748]
    brier_vals = [0.0878, 0.0771, 0.0994, 0.0964, 0.0816, 0.0763, 0.0760, 0.0782]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3))
    bar_colors = [
        "#bdbdbd",
        "#9ecae1",
        "#a1d99b",
        "#74c476",
        "#6baed6",
        "#fdae6b",
        "#1f77b4",
        "#d94801",
    ]

    for ax, vals, title, ylim, fmt in [
        (axes[0], roc_vals, "Test ROC-AUC (Higher Better)", (0.900, 0.941), "{:.4f}"),
        (axes[1], pr_vals, "Test PR-AUC (Higher Better)", (0.695, 0.788), "{:.4f}"),
        (
            axes[2],
            brier_vals,
            "Test Brier Score (Lower Better)",
            (0.070, 0.105),
            "{:.4f}",
        ),
    ]:
        x = np.arange(len(models))
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="#333333", lw=0.7)
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + (ylim[1] - ylim[0]) * 0.015,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=7.3, rotation=22, ha="right")
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Untouched Test Cohort (N=1,112) Benchmark: "
        "GA 2.0 Champion vs. Baselines & Top-3 Simple Avg",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p4 = fig_dir / "ga_test_benchmark_comparison.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    print("Generated all 4 professor report figures successfully.")


if __name__ == "__main__":
    main()
