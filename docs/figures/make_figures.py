"""Redraw the README result charts from committed aggregate results.

Run from the repository root:
    uv run python docs/figures/make_figures.py

Reads CSV files under results/. It loads no model, no tweet and no test label.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results", ROOT / "docs" / "figures"
RUN = RES / "session_2" / "6f08118018d0"

SURFACE, INK, MUTED, GRID = "#F7FAFD", "#172F47", "#52667F", "#DDE5EE"
LR, TUNED, REF = "#2F66D8", "#0A8F7F", "#C2570C"

# final_test_eval.py prints these bounds. They are not stored in final_test.csv.
INTERVALS = {"overall": (2.3, 6.9), "egypt": (3.1, 12.2)}
# Counts recorded in notebooks/01_eda.ipynb and 02_finetune_colab.ipynb.
CM_LR = np.array([[295, 75, 32], [95, 432, 73], [32, 47, 114]])
CM_REF = np.array([[330, 50, 22], [150, 337, 113], [12, 24, 157]])
CLASSES = ["Negative", "Neutral", "Positive"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
})


def heading(fig, title, subtitle):
    w, h = fig.get_size_inches()
    fig.text(0.35 / w, 1 - 0.42 / h, title, fontsize=16, fontweight="bold", va="center")
    fig.text(0.35 / w, 1 - 0.78 / h, subtitle, fontsize=11, color=MUTED, va="center")


def save(fig, name):
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def test_results():
    df = pd.read_csv(RES / "final_test.csv").set_index(["group", "model"])["macro_f1"] * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), width_ratios=[1.15, 1])
    fig.subplots_adjust(left=0.07, right=0.97, top=0.70, bottom=0.17, wspace=0.42)
    heading(fig, "Held-out test: fine-tuned CAMeLBERT vs the classical baseline",
            "Macro-F1 on 2,110 test tweets. The 479 Egyptian tweets are part of that set.")
    names = [("overall", "All tweets\nn = 2,110"), ("egypt", "Egyptian subset\nn = 479")]
    for i, (g, _) in enumerate(names):
        for dx, model, c in [(-.19, "TF-IDF + LR", LR), (.19, "Fine-tuned CAMeLBERT", TUNED)]:
            v = df[g, model]
            a.bar(i + dx, v, .35, color=c, label=model if i == 0 else None)
            a.text(i + dx, v + 1.5, f"{v:.2f}%", ha="center", fontweight="bold")
    a.set(xticks=[0, 1], ylim=(0, 100), yticks=range(0, 101, 20), ylabel="Macro-F1 (%)")
    a.set_xticklabels([n for _, n in names], color=INK)
    a.grid(axis="y", color=GRID)
    a.tick_params(length=0)
    a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0),
             handlelength=1, columnspacing=1.4)
    for y, (g, _) in zip([1, 0], names):
        gain = df[g, "Fine-tuned CAMeLBERT"] - df[g, "TF-IDF + LR"]
        lo, hi = INTERVALS[g]
        b.plot([lo, hi], [y, y], color=TUNED, lw=3, solid_capstyle="round")
        b.plot(gain, y, "o", ms=11, color=TUNED, mec=SURFACE, mew=2)
        b.text(gain, y + .17, f"+{gain:.2f} pp", ha="center", fontweight="bold")
        b.text((lo + hi) / 2, y - .25, f"95% interval +{lo} to +{hi}", ha="center",
               color=MUTED, fontsize=10)
    b.axvline(0, color=MUTED, lw=1.2)
    b.text(0.15, 1.5, "no difference", color=MUTED, fontsize=9.5, va="center")
    b.set(xlim=(-1, 14), ylim=(-.5, 1.65), yticks=[1, 0],
          xlabel="Macro-F1 gain over TF-IDF + LR (points)")
    b.set_yticklabels(["All tweets", "Egyptian"], color=INK)
    b.grid(axis="x", color=GRID)
    b.spines["left"].set_visible(False)
    b.tick_params(length=0)
    b.set_title("Paired bootstrap, 1,000 resamples", loc="left", fontsize=11, color=INK, pad=10)
    save(fig, "test-results.png")


def generalization():
    val = pd.read_csv(RUN / "three_model_comparison.csv").set_index(["Group", "Model"])["Macro-F1"] * 100
    test = pd.read_csv(RES / "final_test.csv").set_index(["group", "model"])["macro_f1"] * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.68, bottom=0.10, wspace=0.12)
    heading(fig, "Scores fall from validation to test for both models",
            "Macro-F1. The off-the-shelf reference model has no test score. Axis starts at 55%.")
    for ax, g, title in zip(axes, ["overall", "egypt"], ["All tweets", "Egyptian subset"]):
        for model, c in [("Fine-tuned CAMeLBERT", TUNED), ("TF-IDF + LR", LR)]:
            y = [val[g, model], test[g, model]]
            ax.plot([0, 1], y, "-o", color=c, lw=2.2, ms=9, mec=SURFACE, mew=2, label=model)
            ax.text(-.05, y[0], f"{y[0]:.2f}%", ha="right", va="center", fontweight="bold")
            ax.text(1.05, y[1], f"{y[1]:.2f}%", ha="left", va="center", fontweight="bold")
            ax.text(.56, sum(y) / 2 + 1.0, f"−{y[0] - y[1]:.2f} pp",
                    ha="left", color=MUTED, fontsize=10.5)
        ax.set(xlim=(-.45, 1.45), ylim=(55, 80), xticks=[0, 1])
        ax.set_xticklabels(["Validation", "Test"], color=INK)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Macro-F1 (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(.02, .825))
    save(fig, "validation-vs-test.png")


def training():
    h = pd.read_csv(RUN / "history.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=0.08, right=0.94, top=0.70, bottom=0.14, wspace=0.28)
    heading(fig, "Training loss kept falling while validation loss rose",
            "Two completed epochs. Early stopping kept Epoch 1. The macro-F1 axis starts at 60%.")
    for col, c, name, dy in [("train_loss", LR, "Training loss", .035), ("val_loss", REF, "Validation loss", .035)]:
        a.plot(h.epoch, h[col], "-o", color=c, lw=2.2, ms=9, mec=SURFACE, mew=2, label=name)
        for x, y in zip(h.epoch, h[col]):
            a.text(x, y + dy, f"{y:.4f}", ha="center", fontweight="bold")
    a.set(ylim=(0, .9), xlim=(.7, 2.3), xticks=[1, 2], ylabel="Cross-entropy loss")
    a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.02, 1.0), handlelength=1.4)
    for col, c, name in [("macro_f1", TUNED, "All tweets"), ("egypt_macro_f1", LR, "Egyptian subset")]:
        b.plot(h.epoch, h[col] * 100, "-o", color=c, lw=2.2, ms=9, mec=SURFACE, mew=2, label=name)
        for x, y in zip(h.epoch, h[col] * 100):
            b.text(x, y + .7, f"{y:.2f}%", ha="center", fontweight="bold")
    b.set(ylim=(60, 80), yticks=range(60, 81, 5), xlim=(.7, 2.3), xticks=[1, 2],
          ylabel="Validation macro-F1 (%)")
    b.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.02, 1.0), handlelength=1.4)
    for ax in (a, b):
        ax.set_xticklabels(["Epoch 1 (selected)", "Epoch 2"], color=INK)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
    save(fig, "training-history.png")


def tradeoffs(cm_tuned):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.66, bottom=0.12, wspace=0.08)
    heading(fig, "No model wins every class",
            "Validation set, 1,195 tweets. Precision and recall by gold class.")
    for ax, axis, title in [(axes[0], 1, "Recall"), (axes[1], 0, "Precision")]:
        for name, cm, c, m in [("TF-IDF + balanced LR", CM_LR, LR, "s"),
                               ("Reference CAMeLBERT", CM_REF, REF, "D"),
                               ("Fine-tuned CAMeLBERT", cm_tuned, TUNED, "o")]:
            v = np.diag(cm) / cm.sum(axis=axis) * 100
            ax.scatter(v, [2, 1, 0], s=110, color=c, marker=m, edgecolor=SURFACE, lw=1.5,
                       label=name, zorder=3)
            for x, y in zip(v, [2, 1, 0]):
                if m == "D":  # beside the marker, on the side with room
                    lr = CM_LR[2 - y, 2 - y] / CM_LR.sum(axis=axis)[2 - y] * 100
                    side = -1 if 0 < lr - x < 5 else 1
                    ax.text(x + side * 1.1, y, f"{x:.1f}", ha="left" if side > 0 else "right",
                            va="center", fontsize=10, zorder=4,
                            bbox={"fc": SURFACE, "ec": "none", "pad": 1})
                else:
                    ax.text(x, y + (.22 if m == "o" else -.26), f"{x:.1f}", ha="center",
                            va="center", fontsize=10)
        for y in range(3):
            ax.axhline(y, color=GRID, lw=1)
        ax.set(xlim=(45, 90), ylim=(-.5, 2.5), yticks=[2, 1, 0], xlabel=f"{title} (%), axis from 45%")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticklabels([f"{c}\nn = {n}" for c, n in zip(CLASSES, cm_tuned.sum(1))], color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(.02, .81))
    save(fig, "class-tradeoffs.png")


def matrices(cm_tuned):
    cmap = LinearSegmentedColormap.from_list("teal", ["#EEF6F6", "#0A6F63"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.76, bottom=0.12, wspace=0.28)
    heading(fig, "Versus the reference: more neutral tweets right, fewer positive",
            "Validation counts. Percentages and shading show the share of each gold class.")
    for ax, cm, t in [(axes[0], CM_REF, "Reference CAMeLBERT, 824 correct"),
                      (axes[1], cm_tuned, "Fine-tuned CAMeLBERT, 918 correct")]:
        p = cm / cm.sum(1, keepdims=True)
        ax.imshow(p, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(3):
            for j in range(3):
                c = "white" if p[i, j] > .7 else INK
                ax.text(j, i - .08, cm[i, j], ha="center", va="center", color=c, fontsize=16, fontweight="bold")
                ax.text(j, i + .22, f"{p[i, j]:.1%}", ha="center", va="center", color=c, fontsize=10)
        ax.set_xticks(range(3), CLASSES, color=INK)
        ax.set_yticks(range(3), CLASSES, color=INK)
        ax.set_xticks([.5, 1.5], minor=True)
        ax.set_yticks([.5, 1.5], minor=True)
        ax.grid(which="minor", color=SURFACE, lw=3)
        ax.tick_params(which="both", length=0)
        ax.set(xlabel="Predicted label", ylabel="Gold label")
        ax.set_title(t, loc="left", fontsize=12, fontweight="bold", pad=8)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "transformer-matrices.png")


if __name__ == "__main__":
    tuned = pd.read_csv(RUN / "confusion_matrix.csv", index_col=0).to_numpy()
    test_results()
    generalization()
    training()
    tradeoffs(tuned)
    matrices(tuned)
    print("Saved five charts to", OUT)
