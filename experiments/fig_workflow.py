# experiments/fig_workflow.py
"""Figure 1 of the revised manuscript: the leakage-safe Exon-CNN-PSO workflow."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import RESULTS  # noqa: E402

fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.axis("off")

COL = {"data": "#dbeafe", "split": "#fde68a", "dev": "#dcfce7", "test": "#fecaca", "out": "#e5e7eb"}


def box(x, y, w, h, text, color, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec="#374151", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                 lw=0.9, color="#374151", linestyle=ls))


box(1, 44, 19, 9, "291 human genes\n(GenBank, CDS\nannotation)", COL["data"], True)
box(1, 30, 19, 10, "Gene similarity grouping\n(shared 20-mers;\nno pairs above threshold)", COL["data"])
box(1, 14, 19, 12, "Gene-level split\n252 development\ngenes / 39 test\ngenes", COL["split"], True)
arrow(10.5, 44, 10.5, 40.8)
arrow(10.5, 30, 10.5, 26.8)

# Development branch
box(25, 40, 33, 13, "", COL["dev"])
ax.text(41.5, 50.6, "Architecture search (development genes only)", ha="center", fontsize=7.6, fontweight="bold")
box(27, 41.5, 13.5, 7.5, "Inner train genes\n200-bp windows,\none-hot, SMOTE", "white")
box(43, 41.5, 13.5, 7.5, "Inner validation\ngenes (no SMOTE)\nscore = AUPRC", "white")
arrow(40.5, 45.2, 43, 45.2)
box(62, 41, 17, 11, "PSO, 8 particles ×\n8 iterations\n(random search with\nthe same budget)", COL["dev"])
arrow(58.5, 46.5, 62, 46.5)
arrow(70.5, 41, 70.5, 36.5)

box(25, 22, 33, 13, "", COL["dev"])
ax.text(41.5, 32.6, "Model assessment (development genes only)", ha="center", fontsize=7.6, fontweight="bold")
box(26.5, 23.5, 30, 7.8, "Gene-grouped 5-fold CV; SMOTE on\ntraining folds only; early stopping on\nheld-out genes; train-vs-validation gap", "white")
box(62, 24, 17, 12, "Final models\n(5 seeds) on all\ndevelopment genes;\nearly stopping on a\ngene-held-out 1/8", COL["dev"])
arrow(58.5, 28.5, 62, 28.5)

box(84, 24, 15, 12, "Single evaluation\non 39 test genes\n(threshold 0.5)", COL["test"], True)
arrow(79.5, 30, 84, 30)
box(84, 6, 15, 12, "Reported results:\nmean ± SD over\nseeds; ROC/PR,\nper-exon-length\nrecall", COL["out"])
arrow(91.5, 24, 91.5, 18.5)

arrow(20.5, 22, 25, 28.5)
arrow(20.5, 22, 25, 46.5)
ax.plot([20.5, 81.5, 81.5], [16, 16, 26], ls="--", lw=0.9, color="#b91c1c")
ax.annotate("", xy=(84, 26), xytext=(81.5, 26), arrowprops=dict(arrowstyle="-|>", ls="--", lw=0.9, color="#b91c1c"))
ax.text(50, 13.4, "test genes are not used by the search, CV, SMOTE or early stopping",
        ha="center", fontsize=7.8, color="#b91c1c", style="italic")

os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
fig.savefig(os.path.join(RESULTS, "figures", "fig1_workflow.png"), dpi=200, bbox_inches="tight")
print("saved")
