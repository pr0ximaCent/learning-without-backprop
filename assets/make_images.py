"""Draw the README images: the cover and the method diagram.

    python assets/make_images.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        x = i * 1.0
        ax.add_patch(FancyBboxPatch((x, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4))
        ax.text(x + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            ax.annotate("", (x + 0.985, 0.5), (x + 0.815, 0.5), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4})
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def network(ax, title, subtitle, color, kind):
    """Four layers bottom to top: grey arrows go forward, coloured arrows carry the error."""
    names = ["input", "hidden 1", "hidden 2", "output"]
    for level, name in enumerate(names):
        for k in range(5):
            ax.add_patch(plt.Circle((k * 0.32 - 0.64, level), 0.1, fc="white", ec=INK, lw=1.3, zorder=3))
        ax.text(-1.0, level, name, ha="right", va="center", fontsize=9.5, color=MUTED)
        if level < 3:
            ax.annotate("", (-0.3, level + 0.82), (-0.3, level + 0.18), arrowprops={"arrowstyle": "-|>", "color": "#9a9a9a", "lw": 2})
    back = {"arrowstyle": "-|>", "color": color, "lw": 2.6}
    if kind == "direct":
        for level, reach in ((2, 1.15), (1, 1.5)):
            ax.plot([0.8, reach, reach], [3, 3, level], color=color, lw=2.6, solid_joinstyle="round")
            ax.annotate("", (0.8, level), (reach + 0.01, level), arrowprops=back)
    else:
        for level in (3, 2):
            ax.annotate("", (0.3, level - 0.82), (0.3, level - 0.18), arrowprops=back)
            ax.text(0.42, level - 0.5, "exact weights" if kind == "exact" else "random weights", fontsize=9, va="center", color=INK)
    if kind == "direct":
        ax.text(1.6, 2.2, "random\nweights", fontsize=9, va="center", color=INK)
    ax.text(0.1, 3.72, title, ha="center", fontsize=13, weight="bold", color=INK)
    ax.text(0.1, 3.42, subtitle, ha="center", fontsize=10, color=MUTED)
    ax.set_xlim(-1.75, 2.25)
    ax.set_ylim(-0.25, 4.0)
    ax.set_aspect("equal")
    ax.axis("off")


def cover():
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), layout="constrained")
    network(axes[0], "Backprop", "the error retraces the exact path", BLUE, "exact")
    network(axes[1], "Feedback alignment", "the error returns through fixed random paths", ORANGE, "random")
    network(axes[2], "Direct feedback alignment", "the error jumps straight to each layer", AQUA, "direct")
    fig.supxlabel("Grey: signal going forward.  Colour: error coming back.", fontsize=10.5, color=MUTED)
    fig.savefig(HERE / "cover.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover()
    flow(
        HERE / "method.png",
        [
            ("MNIST", "55,000 training\n5,000 validation\n10,000 test"),
            ("Same network", "784 - 256 - 256 - 10,\nsame start weights\nfor every rule"),
            ("Four rules", "backprop, feedback\nalignment, its direct\nversion, and frozen"),
            ("Measure", "accuracy, and angle\nto the true gradient"),
            ("Compare", "3 seeds per rule,\ntest set used once"),
        ],
        "Only the learning signal changes between runs. Everything else is held fixed.",
    )
