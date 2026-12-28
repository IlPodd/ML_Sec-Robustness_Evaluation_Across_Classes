"""Build the tables and figures from the stored runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import UsageError, metrics, plots
from .store import find_runs


def build(results: Path, out: Path, attacks: str) -> str:
    """Write summary.csv, report.md and the figures to ``out``; return the report text."""
    runs = [r for r in find_runs(results) if r.manifest["config"]["attacks"] == attacks]
    if not runs:
        raise UsageError(f"no '{attacks}' runs found in {results}")

    # Models are only comparable on the same images and epsilons.
    first = runs[0].manifest["config"]
    for run in runs[1:]:
        c = run.manifest["config"]
        for key in ("eps", "per_class", "first_n"):
            if c[key] != first[key]:
                raise UsageError(
                    f"{first['model']} and {c['model']} were run with different '{key}' "
                    f"({first[key]} and {c[key]}); keep them in separate --out directories"
                )
    top = max(first["eps"])

    tables, notes = [], []
    for run in runs:
        cfg, images = run.manifest["config"], run.images()
        table = metrics.summarize(images, cfg["eps"])
        table.insert(0, "model", cfg["model"])
        tables.append(table)
        if len(images) < cfg["n_images"]:
            notes.append(f"**{cfg['model']} is incomplete**: {len(images)} of "
                         f"{cfg['n_images']} images. Its numbers will change.")
        gain = metrics.square_gain(images, top)
        if gain > 0.002:  # the threshold AutoAttack itself uses
            notes.append(f"**{cfg['model']}**: Square alone broke {gain:.1%} of the images. "
                         "Gradients may be masked, so its robustness may be overestimated.")
    summary = pd.concat(tables, ignore_index=True)

    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    plots.overall_curves(summary, out / "overall.png")
    plots.class_curves(summary, out / "class_curves.png")
    plots.class_intervals(summary, top, out / "class_intervals.png")
    text = _markdown(summary, top, attacks, notes)
    (out / "report.md").write_text(text)
    return text


def _markdown(summary: pd.DataFrame, eps: float, attacks: str, notes: list[str]) -> str:
    at = summary[summary["eps"] == eps]
    lines = [f"# Robustness per class at ε = {eps:g}/255", "", f"Attack preset: `{attacks}`.", ""]
    lines += [f"- {n}" for n in notes] + ([""] if notes else [])

    lines += ["| Model | Images | Clean | Robust (95% interval) | Weakest class | Strongest class |",
              "|---|---|---|---|---|---|"]
    for model, d in at.groupby("model", sort=False):
        o = d[d["class"] == "overall"].iloc[0]
        c = d[d["class"] != "overall"]
        lo, hi = c.loc[c["accuracy"].idxmin()], c.loc[c["accuracy"].idxmax()]
        clean = summary.query("model == @model and eps == 0 and `class` == 'overall'")["accuracy"].item()
        lines.append(f"| {model} | {o['n']} | {clean:.1%} | {_ci(o)} | "
                     f"{lo['class']} {lo['accuracy']:.1%} | {hi['class']} {hi['accuracy']:.1%} |")

    models = list(at["model"].unique())
    lines += ["", "## Accuracy per class (95% interval)", "",
              "| Class | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for name in at["class"].unique():
        cells = [at[(at["class"] == name) & (at["model"] == m)] for m in models]
        lines.append(f"| {name} | " + " | ".join(_ci(c.iloc[0]) if len(c) else "–" for c in cells) + " |")

    lines += ["", "![Overall accuracy](overall.png)", "",
              "![Accuracy per class](class_intervals.png)", "",
              "![Accuracy per class against epsilon](class_curves.png)", ""]
    return "\n".join(lines)


def _ci(row) -> str:
    return f"{row['accuracy']:.1%} ({100 * row['ci_low']:.0f}–{100 * row['ci_high']:.0f})"
