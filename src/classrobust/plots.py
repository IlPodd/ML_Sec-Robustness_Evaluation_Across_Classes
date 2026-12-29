"""Static figures. Every value comes from the summary table, never typed by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import CLASSES, UsageError
from .metrics import weakest_overall

# Colour-blind-checked order; a model keeps its colour across figures.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#c4c4c4"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _panels(n: int, width: float, height: float):
    cols = 2 if n == 4 else min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    # With shared axes, only the lowest visible panel of each column has tick labels.
    for ax in axes.flat[max(0, n - cols):n]:
        ax.tick_params(labelbottom=True)
    return fig, axes.flat[:n]


def overall_curves(summary: pd.DataFrame, path: Path) -> None:
    """Overall accuracy against epsilon, one line per model with its 95% band."""
    data = summary[summary["class"] == "overall"]
    models = list(data["model"].unique())
    if len(models) > len(SERIES):
        raise UsageError(f"at most {len(SERIES)} models fit in one figure, got {len(models)}")
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for colour, model in zip(SERIES, models):
        d = data[data["model"] == model]
        ax.fill_between(d["eps"], 100 * d["ci_low"], 100 * d["ci_high"],
                        color=colour, alpha=0.12, linewidth=0)
        ax.plot(d["eps"], 100 * d["accuracy"], color=colour, linewidth=2,
                marker="o", markersize=5, label=model)
    ax.set(title="Overall accuracy under attack (band: 95% interval)",
           xlabel="Perturbation size ε (×1/255)", ylabel="Accuracy (%)")
    ax.legend(loc="lower left")
    _save(fig, path)


def class_curves(summary: pd.DataFrame, path: Path) -> None:
    """Per-class accuracy against epsilon, one panel per model.

    The highlighted class is the weakest over the whole curve.
    """
    models = list(summary["model"].unique())
    fig, axes = _panels(len(models), 4.2, 3.4)
    for ax, model in zip(axes, models):
        d = summary[summary["model"] == model]
        weakest = weakest_overall(d)
        for name, g in d.groupby("class", sort=False):
            style = {"color": CONTEXT, "linewidth": 1, "zorder": 1}
            if name == "overall":
                style = {"color": INK, "linewidth": 2, "zorder": 2, "label": "overall"}
            elif name == weakest:
                style = {"color": SERIES[0], "linewidth": 2, "zorder": 3, "label": f"{name} (weakest)"}
            ax.plot(g["eps"], 100 * g["accuracy"], **style)
        ax.set(title=model, ylim=(0, 102))
        # Curves start high, so a model that collapses leaves the upper right free.
        end = d[(d["class"] == "overall") & (d["eps"] == d["eps"].max())]["accuracy"].item()
        ax.legend(loc="lower left" if end > 0.4 else "upper right", frameon=True,
                  facecolor="white", edgecolor="none", framealpha=0.9)
    fig.supxlabel("Perturbation size ε (×1/255)", color=MUTED, fontsize=10)
    fig.supylabel("Accuracy (%)", color=MUTED, fontsize=10)
    _save(fig, path)


def class_intervals(summary: pd.DataFrame, eps: float, path: Path) -> None:
    """Per-class accuracy at one epsilon with 95% intervals, one panel per model."""
    d = summary[summary["eps"] == eps]
    classes = d[d["class"] != "overall"]
    # Same class order in every panel, weakest on average at the top.
    order = classes.groupby("class")["accuracy"].mean().reindex(
        [c for c in CLASSES if c in set(classes["class"])]).sort_values(kind="stable").index
    pos = {c: i for i, c in enumerate(order)}
    models = list(d["model"].unique())
    fig, axes = _panels(len(models), 4.2, 3.4)
    for ax, model in zip(axes, models):
        g = classes[classes["model"] == model]
        ys = g["class"].map(pos)
        overall = d[(d["model"] == model) & (d["class"] == "overall")]["accuracy"].item()
        ax.axvline(100 * overall, color=MUTED, linewidth=1)
        ax.hlines(ys, 100 * g["ci_low"], 100 * g["ci_high"], color=SERIES[0], linewidth=2, alpha=0.45)
        ax.plot(100 * g["accuracy"], ys, "o", color=SERIES[0], markersize=7)
        ax.set(title=f"{model}\noverall {100 * overall:.1f}%", xlim=(0, 100))
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
    fig.supxlabel(f"Accuracy at ε = {eps:g}/255 (%), 95% intervals; vertical line: overall",
                  color=MUTED, fontsize=10)
    _save(fig, path)


def frontier_curves(curves: dict, titles: dict, reference: dict, path: Path) -> None:
    """Mean per-class accuracy against epsilon in each norm, with the three weakest named."""
    named = {"cat": SERIES[0], "dog": SERIES[1], "deer": SERIES[2]}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharey=True, layout="constrained")
    for ax, (norm, (grid, values)) in zip(axes.flat, curves.items()):
        ax.axvline(reference[norm], color=MUTED, linewidth=1)
        for c, name in enumerate(CLASSES):
            if name not in named:
                ax.plot(grid, 100 * values[:, c], color=CONTEXT, linewidth=1, zorder=1)
        for name, colour in named.items():
            ax.plot(grid, 100 * values[:, CLASSES.index(name)], color=colour, linewidth=2,
                    zorder=3, label=name)
        ax.plot([], [], color=CONTEXT, linewidth=1, label="other classes")
        ax.set(title=titles[norm], ylim=(0, 100), xlim=(0, grid[-1]),
               xlabel="ε (×1/255)" if norm == "Linf" else "ε")
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    fig.supylabel("Accuracy, average over models (%)", color=MUTED, fontsize=10)
    fig.supxlabel("Vertical line: reference ε", color=MUTED, fontsize=10)
    _save(fig, path)


def strongest_and_weakest(grid, values, reference: float, path: Path) -> None:
    """The gap between two classes, for readers who will look at one figure only."""
    at = abs(grid - reference).argmin()
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.axvline(reference, color=MUTED, linewidth=1, zorder=2)
    ax.annotate("usual ε in benchmarks", (reference, 100), xytext=(6, -10), textcoords="offset points",
                color=MUTED, fontsize=9)
    ax.plot(grid, 100 * values, color=CONTEXT, linewidth=1, zorder=1)
    for c, colour, side, dy in ((values[at].argmax(), SERIES[0], "left", 9),
                                (values[at].argmin(), SERIES[1], "right", -17)):
        ax.plot(grid, 100 * values[:, c], color=colour, linewidth=2.5, zorder=3)
        ax.plot(reference, 100 * values[at, c], "o", color=colour, markersize=8, zorder=4,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{CLASSES[c]} {values[at, c]:.0%}", (reference, 100 * values[at, c]),
                    xytext=(8 if side == "left" else -8, dy), textcoords="offset points", ha=side,
                    fontweight="bold", zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85})
    ax.set(xlim=(0, grid[-1]), ylim=(0, 100), xlabel="Attack strength ε (×1/255)",
           ylabel="Images still classified correctly (%)")
    _save(fig, path)


def frontier_models(accuracy: dict, titles: dict, path: Path) -> None:
    """Accuracy per class at the reference epsilon: one dot per model and their mean."""
    first = next(iter(accuracy.values()))
    order = first.mean(0).argsort(kind="stable")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True, sharey=True, layout="constrained")
    for ax, (norm, values) in zip(axes.flat, accuracy.items()):
        for row, c in enumerate(order):
            ax.plot(100 * values[:, c], [row] * len(values), "o", color=SERIES[0], alpha=0.25,
                    markersize=6, markeredgewidth=0, label="one model" if row == 0 else None)
        ax.plot(100 * values.mean(0)[order], range(len(order)), "|", color=INK, markersize=14,
                markeredgewidth=2, label="average")
        ax.set(title=titles[norm], xlim=(0, 100))
        ax.set_yticks(range(len(order)), [CLASSES[c] for c in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
    axes.flat[0].legend(loc="upper right")
    fig.supxlabel("Accuracy (%)", color=MUTED, fontsize=10)
    _save(fig, path)


def shared_failures(observed, expected, path: Path) -> None:
    """How many of the best models break each image, against the chance expectation."""
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    x = range(len(observed))
    ax.bar([i - 0.2 for i in x], 100 * observed, width=0.36, color=SERIES[0], label="observed")
    ax.bar([i + 0.2 for i in x], 100 * expected, width=0.36, color=CONTEXT,
           label="if models failed on unrelated images")
    for i in (0, len(observed) - 1):
        ax.annotate(f"{100 * observed[i]:.0f}%", (i - 0.2, 100 * observed[i]), xytext=(0, 3),
                    textcoords="offset points", ha="center")
    ax.set_xticks(x)
    ax.grid(axis="x", visible=False)
    ax.set(title=f"In how many of the {len(observed) - 1} best models is an image broken? (L∞, 8/255)",
           xlabel="Number of models in which the image is broken", ylabel="Share of images (%)")
    ax.legend(loc="upper center")
    _save(fig, path)
