"""Turn the saved numbers into the README figures and table.

    python -m learning_rules.plot
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {
    "bp": "Backprop",
    "fa": "Feedback alignment",
    "dfa": "Direct feedback alignment",
    "frozen": "Hidden layers frozen",
}
COLORS = {"bp": "#257de0", "fa": "#f47230", "dfa": "#00b894", "frozen": "#8a8a8a"}


def _style(ax, xlabel, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _curves(ax, df, column):
    for rule in [r for r in NAMES if r in set(df["rule"])]:
        g = df[df["rule"] == rule].groupby("epoch")[column]
        mean, low, high = g.mean(), g.min(), g.max()
        ax.plot(mean.index, mean, color=COLORS[rule], linewidth=2, label=NAMES[rule])
        ax.fill_between(mean.index, low, high, color=COLORS[rule], alpha=0.15, linewidth=0)


def make_all(results="results"):
    results = Path(results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results / "history.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    _curves(ax, df.assign(pct=df["val_accuracy"] * 100), "pct")
    _style(ax, "Epoch", "Validation accuracy (%)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Accuracy during training (line: mean, band: lowest to highest seed)", loc="left", fontsize=11)
    fig.savefig(figures / "accuracy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    learned = df[df["rule"].isin(["fa", "dfa"])]
    angle_cols = [c for c in df.columns if c.startswith("angle_")]
    if len(learned):
        fig, axes = plt.subplots(1, len(angle_cols), figsize=(4.8 * len(angle_cols), 4), sharey=True, squeeze=False)
        for i, (ax, col) in enumerate(zip(axes[0], angle_cols)):
            _curves(ax, learned, col)
            ax.axhline(90, color="#8a8a8a", linewidth=1)
            _style(ax, "Epoch", "Angle to the true gradient (degrees)" if i == 0 else "")
            ax.set_title(f"Hidden layer {i + 1}", loc="left", fontsize=11)
        axes[0][0].legend(frameon=False)
        fig.savefig(figures / "alignment.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    runs = pd.DataFrame(json.loads((results / "final.json").read_text())["runs"])
    lines = ["| Learning rule | Test accuracy (mean) | Lowest seed | Highest seed |", "|---|---|---|---|"]
    for rule in [r for r in NAMES if r in set(runs["rule"])]:
        a = runs[runs["rule"] == rule]["test_accuracy"] * 100
        lines.append(f"| {NAMES[rule]} | {a.mean():.2f}% | {a.min():.2f}% | {a.max():.2f}% |")
    (results / "table.md").write_text("\n".join(lines) + "\n")
    return figures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    print(f"saved figures in {make_all(p.parse_args().results)}")
