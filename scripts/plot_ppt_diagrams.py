"""Generate 2 clean, math-free intuitive visual diagrams for PowerPoint slides."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#e8f1fa",
    edgecolor: str = "#2b6cb0",
    title_size: float = 10.5,
    sub_size: float = 8.5,
) -> None:
    """Draw a rounded labeled box on a matplotlib Axes."""
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#1a202c",
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#2d3748",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#1a202c",
        )


def draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#4a5568",
    lw: float = 1.6,
) -> None:
    """Draw a directed arrow between two normalized figure coordinates."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color=color,
            lw=lw,
        ),
    )


def make_system_diagram(out_path: Path) -> None:
    """Render the overall MoE + NSGA-II pipeline diagram."""
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "MoE + 基因演算法（NSGA-II）整體運作流程圖",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#1a365d",
    )
    ax.text(
        0.5,
        0.90,
        "嚴格病患隔離（5-Fold OOF 搜尋架構），獨立測試集（N=1,112）僅在最終盲測一次",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#4a5568",
    )

    draw_box(
        ax,
        0.03,
        0.44,
        0.16,
        0.22,
        "臨床追蹤資料\n(N=4,029 訓練集)",
        "每位病患 143 維指標\n(51 生化 + 92 共病/治療)\n依病患ID切分 5 折防外洩",
        facecolor="#ebf8ff",
        edgecolor="#3182ce",
        title_size=10.5,
        sub_size=8.2,
    )

    draw_box(
        ax,
        0.25,
        0.62,
        0.23,
        0.20,
        "11 位基礎專家模型",
        "直接看完整 143 維原始特徵\n各自預測死亡風險分數\n(樹模型 + 核機器 + 線性模型)",
        facecolor="#f0fff4",
        edgecolor="#38a169",
        title_size=10.5,
        sub_size=8.2,
    )

    draw_box(
        ax,
        0.25,
        0.28,
        0.23,
        0.20,
        "Tabular VAE 特徵壓縮器",
        "將 143 維壓縮成 d_z 維體質摘要\n"
        "只靠訓練集學壓縮 (不看死亡標籤)\n"
        "建構快取池：相同維度不重複訓練",
        facecolor="#fffaf0",
        edgecolor="#dd6b20",
        title_size=10.5,
        sub_size=8.2,
    )

    draw_box(
        ax,
        0.54,
        0.62,
        0.16,
        0.20,
        "GA 專家開關過濾",
        "依據 11 位元二進位遮罩\n只保留開啟 (1) 的專家\n淘汰表現差或重複的模型",
        facecolor="#faf5ff",
        edgecolor="#805ad5",
        title_size=10,
        sub_size=8.2,
    )

    draw_box(
        ax,
        0.54,
        0.28,
        0.16,
        0.20,
        "MoE 動態門控網路",
        "根據病人體質摘要與機率\n動態分配每位專家發言權重\n(權重皆大於 0 且總和 = 1)",
        facecolor="#ebf8ff",
        edgecolor="#2b6cb0",
        title_size=10,
        sub_size=8.2,
    )

    draw_box(
        ax,
        0.76,
        0.44,
        0.20,
        0.22,
        "加權統合風險預測 & 評分",
        "算出 5 折交叉驗證總預測\n"
        "同時計算兩項分數回報給 GA：\n"
        "1. PR-AUC (越高越準)\n"
        "2. Brier (越低校準越穩)",
        facecolor="#fff5f5",
        edgecolor="#e53e3e",
        title_size=10.5,
        sub_size=8.2,
    )

    draw_box(
        ax,
        0.25,
        0.04,
        0.71,
        0.16,
        "NSGA-II 基因演算法演化迴圈（族群 50 組架構 x 35 世代 = 1,800 次探索）",
        "染色體編碼 = [11個專家開關] + [壓縮維度 d_z] + "
        "[門控神經元數 d_h] + [正則與學習率參數]\n"
        "每代自動執行「去重防複製 (Anti-Cloning)」-> "
        "選出不互相壓倒的 Pareto 前緣 -> 交配 & 突變產生下一代",
        facecolor="#edf2f7",
        edgecolor="#4a5568",
        title_size=10.5,
        sub_size=8.5,
    )

    draw_arrow(ax, 0.19, 0.59, 0.25, 0.72)
    draw_arrow(ax, 0.19, 0.51, 0.25, 0.38)
    draw_arrow(ax, 0.48, 0.72, 0.54, 0.72)
    draw_arrow(ax, 0.48, 0.38, 0.54, 0.38)
    draw_arrow(ax, 0.62, 0.62, 0.62, 0.48, color="#805ad5")
    draw_arrow(ax, 0.70, 0.72, 0.76, 0.59)
    draw_arrow(ax, 0.70, 0.38, 0.76, 0.51)

    draw_arrow(ax, 0.86, 0.44, 0.86, 0.20, color="#e53e3e")
    draw_arrow(ax, 0.62, 0.20, 0.62, 0.28, color="#805ad5")
    draw_arrow(ax, 0.36, 0.20, 0.36, 0.28, color="#dd6b20")
    ax.plot([0.51, 0.51], [0.215, 0.68], color="#805ad5", lw=1.4, ls="--")
    draw_arrow(ax, 0.51, 0.68, 0.528, 0.68, color="#805ad5", lw=1.4)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_chromosome_diagram(out_path: Path) -> None:
    """Render the GA chromosome encoding diagram."""
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "原理圖解 (1)：一條「染色體」如何代表一套 MoE 架構？",
        fontsize=12.5,
        fontweight="bold",
        color="#1a365d",
    )

    ax.text(
        0.04,
        0.88,
        "A. 11 位元專家開關基因（不強迫數量限制，由表現自動淘汰）：",
        fontsize=9.8,
        fontweight="bold",
        color="#2d3748",
    )
    bits = ["1", "1", "1", "0", "1", "0", "0", "1", "0", "1", "1"]
    short_names = [
        "LR",
        "KNN",
        "GNB",
        "DT",
        "RF",
        "ET",
        "Ada",
        "GB",
        "XGB",
        "CB",
        "SVM",
    ]
    bw = 0.075
    for idx, (b, nm) in enumerate(zip(bits, short_names)):
        bx = 0.04 + idx * (bw + 0.008)
        fc = "#c6f6d5" if b == "1" else "#fed7d7"
        ec = "#2f855a" if b == "1" else "#c53030"
        rect = mpatches.FancyBboxPatch(
            (bx, 0.72),
            bw,
            0.11,
            boxstyle="round,pad=0.005",
            facecolor=fc,
            edgecolor=ec,
            lw=1.2,
        )
        ax.add_patch(rect)
        ax.text(
            bx + bw / 2,
            0.79,
            b,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#1a202c",
        )
        ax.text(
            bx + bw / 2,
            0.74,
            nm,
            ha="center",
            va="center",
            fontsize=7.5,
            color="#2d3748",
        )

    ax.text(
        0.04,
        0.62,
        "B. 5 組網路結構與訓練旋鈕基因：",
        fontsize=9.8,
        fontweight="bold",
        color="#2d3748",
    )
    knobs = [
        ("VAE 維度\nd_z in [2,32]", "冠軍: 4", "#fefcbf", "#b7791f"),
        ("門控寬度\nd_h in [2,32]", "冠軍: 8", "#fefcbf", "#b7791f"),
        ("Dropout 率\n[0.0, 0.3]", "0.0650", "#e9d8fd", "#6b46c1"),
        ("學習率\n[1e-4, 1e-2]", "0.0011", "#e9d8fd", "#6b46c1"),
        ("L2 衰減\n[1e-5, 1e-2]", "1e-5", "#e9d8fd", "#6b46c1"),
    ]
    kw = 0.145
    for idx, (t1, t2, fc, ec) in enumerate(knobs):
        kx = 0.04 + idx * (kw + 0.043)
        draw_box(
            ax,
            kx,
            0.43,
            kw,
            0.14,
            t1,
            t2,
            facecolor=fc,
            edgecolor=ec,
            title_size=8.0,
            sub_size=8.2,
        )

    draw_box(
        ax,
        0.04,
        0.05,
        0.92,
        0.32,
        "演化機制白話說明（交配 / 突變 / 防複製去重）",
        "1. 均勻交配：11 個專家沒有順序關係，"
        "所以每位專家獨立擲硬幣決定繼承爸爸或媽媽的開關。\n"
        "2. 連續參數融合 (SBX)：像在爸爸和媽媽的數值之間取"
        "『折衷點 + 微小擴張』，避免數值暴走。\n"
        "3. 微幅突變：開關以小機率翻轉 (0<->1)；"
        "連續參數則依照離上下界的距離做平滑微調。\n"
        "4. GA 2.0 防複製機制：禁止完全相同的架構重複佔滿族群，"
        "強迫每代都保留 50 種相異架構！",
        facecolor="#f7fafc",
        edgecolor="#4a5568",
        title_size=9.8,
        sub_size=8.2,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate pure-GA PPT diagrams under reports/figures/."""
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = fig_dir / "ppt_fig_system_pipeline.png"
    p3 = fig_dir / "ppt_fig_chromosome_left.png"
    make_system_diagram(p1)
    make_chromosome_diagram(p3)

    print("Generated pure-GA PPT diagrams successfully.")


if __name__ == "__main__":
    main()
