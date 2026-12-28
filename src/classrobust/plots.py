"""Static figures. Every value comes from the summary table, never typed by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import CLASSES, UsageError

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
    cols = min(n, 3)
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
    """Per-class accuracy against epsilon, one panel per model, weakest class highlighted."""
    models = list(summary["model"].unique())
    fig, axes = _panels(len(models), 4.2, 3.4)
    for ax, model in zip(axes, models):
        d = summary[summary["model"] == model]
        last = d[(d["eps"] == d["eps"].max()) & (d["class"] != "overall")]
        weakest = last.loc[last["accuracy"].idxmin(), "class"]
        for name, g in d.groupby("class", sort=False):
            style = {"color": CONTEXT, "linewidth": 1, "zorder": 1}
            if name == "overall":
                style = {"color": INK, "linewidth": 2, "zorder": 2, "label": "overall"}
            elif name == weakest:
                style = {"color": SERIES[0], "linewidth": 2, "zorder": 3, "label": f"{name} (weakest)"}
            ax.plot(g["eps"], 100 * g["accuracy"], **style)
        ax.set(title=model, ylim=(0, 102))
        ax.legend(loc="lower left")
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
