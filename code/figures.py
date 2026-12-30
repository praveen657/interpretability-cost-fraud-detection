"""Draw Figures 1 and 2 from the saved results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

from common import FIGURES_DIR, RESULTS_DIR

INK, MUTED, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"
MODELS = [("scorecard_score", "A: Scorecard", "#2a78d6", "-"),
          ("gradient_boosting_score", "B: Gradient boosting", "#eb6834", "--"),
          ("isolation_forest_score", "C: Isolation Forest", "#1baf7a", ":")]
NAMES = [("ulb", "ULB (real card transactions)"), ("paysim", "PaySim (simulated mobile money)")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#b5b4ae", "axes.spines.top": False, "axes.spines.right": False})


def pr_curves():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=True)
    for ax, (key, title) in zip(axes, NAMES):
        d = pd.read_csv(RESULTS_DIR / key / "test_set_scores.csv")
        for col, label, color, ls in MODELS:
            p, r, _ = precision_recall_curve(d["Class"], d[col])
            ax.plot(r, p, color=color, ls=ls, lw=2, label=label, drawstyle="steps-post")
        ax.set(title=title, xlabel="Recall", xlim=(0, 1.01), ylim=(0, 1.03))
        ax.title.set_fontsize(9.5)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Precision")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES_DIR / "figure1_pr_curves.png", dpi=300)


def recall_gap():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    for ax, (key, title) in zip(axes, NAMES):
        d = pd.read_csv(RESULTS_DIR / key / "paired_significance_tests.csv")
        d = d[(d.model_a == "A_scorecard") & (d.model_b == "B_gradient_boosting")].set_index("metric")
        for y, k in enumerate([1, 5, 10]):
            r = d.loc[f"recall_at_top{k}pct"]
            m, lo, hi = (100 * r[c] for c in ["point_diff_a_minus_b", "ci_low_2.5pct", "ci_high_97.5pct"])
            ax.plot([lo, hi], [y, y], color="#2a78d6", lw=2, solid_capstyle="round")
            ax.plot(m, y, "o", color="#2a78d6", ms=8, mec="white", mew=1.5)
            ax.annotate(f"{m:.1f}".replace("-", "−"), (m, y), xytext=(0, 9) if key == "ulb" else (-9, 7),
                        textcoords="offset points", ha="center" if key == "ulb" else "right", fontsize=8.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(title=title, xlim=(-14, 1.5), ylim=(2.5, -0.65), xlabel="Recall difference, A minus B (points)")
        ax.title.set_fontsize(9.5)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_yticks([0, 1, 2], ["Top 1%", "Top 5%", "Top 10%"])
    axes[0].set_ylabel("Share reviewed")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure2_recall_gap.png", dpi=300)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(exist_ok=True)
    pr_curves()
    recall_gap()
