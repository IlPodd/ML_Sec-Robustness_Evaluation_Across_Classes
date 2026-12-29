"""From per-image outcomes to per-class accuracies with confidence intervals."""

from __future__ import annotations

import math

import pandas as pd

from . import CLASSES


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def robust_at(images: pd.DataFrame, eps: float) -> pd.Series:
    """Whether each image is still classified correctly at ``eps`` (0 means no attack)."""
    return images["broken_at"].isna() | (images["broken_at"] > eps)


def summarize(images: pd.DataFrame, eps_values: list[float]) -> pd.DataFrame:
    """Accuracy per epsilon, for every class and for "overall".

    ``accuracy`` is over all images of the class. ``survival`` is over those that were
    classified correctly to begin with, so it isolates the effect of the attack from
    mistakes the model makes anyway.
    """
    groups = [("overall", images)]
    groups += [(CLASSES[c], g) for c, g in images.groupby("label")]
    rows = []
    for name, g in groups:
        n, clean = len(g), int(robust_at(g, 0).sum())
        for eps in [0.0, *sorted(eps_values)]:
            k = int(robust_at(g, eps).sum())
            low, high = wilson(k, n)
            rows.append({
                "class": name, "eps": eps, "n": n, "correct": k,
                "accuracy": k / n, "ci_low": low, "ci_high": high,
                "survival": k / clean if clean else float("nan"),
            })
    return pd.DataFrame(rows)


def weakest_overall(table: pd.DataFrame) -> str:
    """The class with the smallest area under its accuracy curve, over all the epsilons run.

    Unlike the weakest class at one epsilon, this still means something for a model that
    keeps nothing at the largest one. ``table`` is ``summarize`` for one model.
    """
    area = {}
    for name, g in table[table["class"] != "overall"].groupby("class", sort=False):
        e, a = g["eps"].to_numpy(), g["accuracy"].to_numpy()
        area[name] = float(((a[1:] + a[:-1]) / 2 * (e[1:] - e[:-1])).sum())
    return min(area, key=area.get)


def mistaken_for(images: pd.DataFrame, eps: float) -> pd.DataFrame:
    """For each class, the wrong class its images most often end up in at ``eps`` or below."""
    wrong = images[~robust_at(images, eps)]
    rows = []
    for c, g in wrong.groupby("label"):
        counts = g["adv_pred"].value_counts()
        top = counts[counts == counts.max()].index.min()
        rows.append({"class": CLASSES[c], "broken": len(g), "taken_for": CLASSES[top],
                     "share": counts[top] / len(g)})
    return pd.DataFrame(rows, columns=["class", "broken", "taken_for", "share"])


def square_gain(images: pd.DataFrame, eps: float) -> float:
    """Accuracy lost only to Square at ``eps`` or below.

    Square uses no gradients. If it breaks images that the gradient attacks could not, the
    model may be masking its gradients and its robustness may be overestimated.
    """
    hit = (images["broken_by"] == "square") & (images["broken_at"] <= eps)
    return float(hit.mean())
