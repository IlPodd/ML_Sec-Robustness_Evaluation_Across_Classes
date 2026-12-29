"""Per-class analysis of the minimum perturbations published with Adversarial Frontiers.

Scionis et al., "Adversarial Frontiers: Minimum-Norm Attack Ensembles for Robustness
Evaluation" (arXiv:2607.19855, 2026) released, for 20 CIFAR-10 models and 1,000 test images,
the smallest perturbation that their attack ensembles found, in four norms. They compare
whole models; this module asks which classes break first. It needs no GPU.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import CLASSES, UsageError, plots

COMMIT = "c8f484d5817c9de95f1bb596891685ff2c17fda9"
URL = f"https://raw.githubusercontent.com/pralab/adversarial-frontiers/{COMMIT}/data/"
FILES = {
    "cifar10_eval_1000.npz": "8c89c9153e36b249e2fe4b331751941cb12f60a5ffbfadec4242e2e068e59798",
    "reference_cifar10.npz": "e984f6e41157d4f9a8e2649ebdf846d84a4981f1f2d778716d7130d67938da28",
}
SCALE = {"Linf": 255, "L2": 1, "L1": 1, "L0": 1}  # L-inf is shown in units of 1/255
REFERENCE = {"Linf": 8.0, "L2": 0.5, "L1": 12.0, "L0": 12.0}  # the paper's reference budgets
SYMBOL = {"Linf": "L∞", "L2": "L2", "L1": "L1", "L0": "L0"}
UNIT = {"Linf": "/255", "L2": "", "L1": "", "L0": ""}
MIN_ROBUST = 0.10
N_BEST = 10


@dataclass
class Norm:
    """Minimum perturbations in one norm: one row per model, one column per image."""

    name: str
    models: list[str]
    distance: np.ndarray
    cap: float  # the paper's upper end of the curve

    def standing(self, eps: float) -> np.ndarray:
        """Whether each model still classifies each image correctly at budget ``eps``."""
        return self.distance > eps


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(URL + name, timeout=60) as reply:
                content = reply.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise UsageError(f"{URL + name} is not the expected file")
            path.write_bytes(content)


def load(folder: Path) -> tuple[np.ndarray, list[Norm], list[str]]:
    """Return the image labels, the norms, and the models left out of all of them.

    A model is left out of a norm when fewer than 10% of the images survive the reference
    budget: with nothing left standing, "the weakest class" has no meaning.
    """
    labels = np.load(folder / "cifar10_eval_1000.npz")["y"]
    data = np.load(folder / "reference_cifar10.npz")
    norms, kept = [], set()
    for name, reference in REFERENCE.items():
        distance = data[f"{name}/frontier"].astype(float) * SCALE[name]
        ok = (distance > reference).mean(1) >= MIN_ROBUST
        models = [str(m) for m in data[f"{name}/models"]]
        kept |= {m for m, k in zip(models, ok) if k}
        norms.append(Norm(name, [m for m, k in zip(models, ok) if k], distance[ok],
                          float(data[f"{name}/eps_max"]) * SCALE[name]))
    return labels, norms, [m for m in models if m not in kept]


def by_class(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean of ``values`` (models x images) over the images of each class: models x classes."""
    return np.stack([values[:, labels == c].mean(1) for c in range(len(CLASSES))], axis=1)


def count_weakest(per_class: np.ndarray) -> str:
    """For example "cat 16, deer 1": how many models have each class as their weakest."""
    counts = np.bincount(per_class.argmin(1), minlength=len(CLASSES))
    return ", ".join(f"{CLASSES[c]} {counts[c]}" for c in np.argsort(-counts, kind="stable") if counts[c])


def average_weakest(standing: np.ndarray, labels: np.ndarray, seed: int = 0, n: int = 2000) -> dict:
    """The class with the lowest accuracy averaged over models, and how sure that is.

    Images are resampled within each class, because all models saw the same ones.
    ``confidence`` is the share of resamples in which the same class comes out weakest.
    """
    rng = np.random.default_rng(seed)
    per_image = standing.mean(0)
    samples = []
    for c in range(len(CLASSES)):
        v = per_image[labels == c]
        samples.append(v[rng.integers(len(v), size=(n, len(v)))].mean(1))
    samples = np.stack(samples, axis=1)
    mean = by_class(standing, labels).mean(0)
    weakest = int(mean.argmin())
    low, high = np.quantile(samples[:, weakest], [0.025, 0.975])
    return {"class": CLASSES[weakest], "accuracy": mean[weakest], "low": low, "high": high,
            "confidence": float((samples.argmin(1) == weakest).mean())}


def ranking_swaps(norm: Norm, budgets) -> tuple[int, int, int]:
    """Pairs of models whose order flips between two budgets: (any flip, clear flip, pairs).

    A flip is clear when each model is significantly better than the other at some budget
    (McNemar test on the same images, 5% level corrected for the number of budgets).
    """
    # Two-sided normal quantile for 0.05 / 16; scipy is not worth a dependency for this.
    if len(budgets) != 16:
        raise ValueError("the critical value is for 16 budgets")
    critical = 2.955
    standing = np.stack([norm.standing(e) for e in budgets]).astype(int)
    any_flip = clear = pairs = 0
    for a, b in combinations(range(len(norm.models)), 2):
        diff = standing[:, a] - standing[:, b]
        z = diff.sum(1) / np.sqrt(np.maximum((diff != 0).sum(1), 1))
        any_flip += z.max() > 0 > z.min()
        clear += z.max() > critical and z.min() < -critical
        pairs += 1
    return any_flip, clear, pairs


def shared_failures(broken: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of images broken in 0, 1, ... all models: observed, and expected by chance.

    The expected share keeps each model's failure rate on each class, but assumes that
    models fail on unrelated images within a class.
    """
    m = len(broken)
    observed = np.bincount(broken.sum(0), minlength=m + 1) / broken.shape[1]
    expected = np.zeros(m + 1)
    rates = by_class(broken.astype(float), labels)
    for c in range(len(CLASSES)):
        dist = np.array([1.0])
        for p in rates[:, c]:
            dist = np.convolve(dist, [1 - p, p])
        expected += dist * (labels == c).mean()
    return observed, expected


def build(folder: Path, out: Path) -> str:
    """Download the data if needed, then write report.md, the tables and the figures."""
    download(folder)
    labels, norms, excluded = load(folder)
    out.mkdir(parents=True, exist_ok=True)
    linf = norms[0]

    rows = [{"norm": n.name, "model": m, "eps": REFERENCE[n.name], "class": CLASSES[c],
             "images": int((labels == c).sum()), "clean": clean[i, c], "robust": robust[i, c]}
            for n in norms
            for clean, robust in [(by_class(n.standing(0), labels),
                                   by_class(n.standing(REFERENCE[n.name]), labels))]
            for i, m in enumerate(n.models) for c in range(len(CLASSES))]
    pd.DataFrame(rows).to_csv(out / "class_accuracy.csv", index=False, float_format="%.4f")

    curves = {}
    for n in norms:
        # L0 counts whole pixels.
        grid = np.linspace(0, 2 * REFERENCE[n.name], 25 if n.name == "L0" else 65)
        curves[n.name] = (grid, np.stack([by_class(n.standing(e), labels).mean(0) for e in grid]))
    pd.concat([pd.DataFrame(v, columns=CLASSES).assign(norm=k, eps=g)
               for k, (g, v) in curves.items()]).set_index(["norm", "eps"]).to_csv(
        out / "class_curves.csv", float_format="%.4f")
    titles = {n.name: f"{SYMBOL[n.name]}  ({len(n.models)} models)" for n in norms}
    plots.frontier_curves(curves, titles, REFERENCE, out / "class_curves.png")
    plots.strongest_and_weakest(*curves["Linf"], REFERENCE["Linf"], out / "strongest_and_weakest.png")
    plots.frontier_models(
        {n.name: by_class(n.standing(REFERENCE[n.name]), labels) for n in norms},
        {n.name: f"{SYMBOL[n.name]}, ε = {REFERENCE[n.name]:g}{UNIT[n.name]}  "
                 f"({len(n.models)} models)" for n in norms}, out / "class_by_model.png")

    best = np.argsort(-linf.standing(8).mean(1), kind="stable")[:N_BEST]
    broken = ~linf.standing(8)[best]
    observed, expected = shared_failures(broken, labels)
    plots.shared_failures(observed, expected, out / "shared_failures.png")
    pd.DataFrame({"models": range(len(observed)), "observed": observed, "expected": expected}).to_csv(
        out / "shared_failures.csv", index=False, float_format="%.4f")
    never_right = (~linf.standing(0)[best]).all(0).mean()

    text = _markdown(labels, norms, excluded, linf, best, observed, expected, never_right)
    (out / "report.md").write_text(text)
    return text


def _markdown(labels, norms, excluded, linf, best, observed, expected, never_right) -> str:
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    lines = [
        "# Which classes break first?", "",
        "A per-class analysis of the minimum adversarial perturbations published with "
        "[Adversarial Frontiers](https://github.com/pralab/adversarial-frontiers) "
        "(Scionis et al., 2026): 1,000 CIFAR-10 test images, about 100 per class. "
        "The attacks are theirs; the per-class analysis is ours. "
        "Generated by `classrobust frontiers`.", "",
        "Models that keep under 10% of the images at the reference ε of a norm are left out of "
        f"that norm. Left out of all four: {', '.join(excluded)}." if excluded else "", "",
        "## The weakest class at each ε", "",
        "L∞, accuracy averaged over the models. *Confidence* is how often the same class comes "
        "out weakest when the images are resampled. Where it is low, 1,000 images are too few to "
        "name one class.", "",
        "| ε | Weakest class on average | Its accuracy (95% interval) | Confidence | Weakest class, by number of models |",
        "|---|---|---|---|---|",
    ]
    for eps in (0, 1, 2, 4, 6, 8, 10, 12, 16):
        standing = linf.standing(eps)
        w = average_weakest(standing, labels)
        lines.append(f"| {f'{eps}/255' if eps else 'no attack'} | {w['class']} | {pct(w['accuracy'])} "
                     f"({100 * w['low']:.0f}–{100 * w['high']:.0f}) | {w['confidence']:.0%} | "
                     f"{count_weakest(by_class(standing, labels))} |")
    lines += ["", "![Accuracy per class against epsilon](class_curves.png)", "",
              "## The four norms", "",
              "*Whole curve* ranks classes by the area under their robustness curve, up to the "
              "paper's maximum ε, so it does not depend on a chosen ε.", "",
              "| Norm | Reference ε | Models | Weakest class at the reference ε | Weakest class, whole curve |",
              "|---|---|---|---|---|"]
    for n in norms:
        ref = REFERENCE[n.name]
        lines.append(f"| {SYMBOL[n.name]} | {ref:g}{UNIT[n.name]} | {len(n.models)} | "
                     f"{count_weakest(by_class(n.standing(ref), labels))} | "
                     f"{count_weakest(by_class(np.minimum(n.distance, n.cap), labels))} |")
    lines += ["", "![Accuracy per class for every model](class_by_model.png)", "",
              "## Models fail on the same images", "",
              f"Among the {len(best)} models with the best L∞ accuracy at 8/255, "
              f"**{pct(observed[-1])}** of the images are broken in every one. If models failed on "
              f"unrelated images within each class, it would be {pct(expected[-1])}. "
              f"Only {pct(never_right)} of the images are misclassified by all of them without any "
              f"attack. At the other end, {pct(observed[0])} are never broken.", "",
              "This points to the images themselves, but does not prove it: these models are "
              "trained in similar ways, so they may also share weaknesses for that reason.", "",
              "![Images broken by number of models](shared_failures.png)", "",
              "## Model rankings depend on ε", ""]
    any_flip, clear, pairs = ranking_swaps(linf, range(1, 17))
    lines += [f"Between ε = 1/255 and 16/255, {any_flip} of {pairs} pairs of models swap order at "
              f"least once. In {clear} of them the swap is statistically clear.", "",
              "| Model | Clean | 4/255 | 8/255 | 12/255 | Weakest at 8/255 | Strongest at 8/255 |",
              "|---|---|---|---|---|---|---|"]
    at8 = by_class(linf.standing(8), labels)
    for i in np.argsort(-linf.standing(8).mean(1), kind="stable"):
        acc = [pct(linf.standing(e)[i].mean()) for e in (0, 4, 8, 12)]
        lo, hi = at8[i].argmin(), at8[i].argmax()
        lines.append(f"| {linf.models[i]} | {' | '.join(acc)} | {CLASSES[lo]} {at8[i, lo]:.0%} | "
                     f"{CLASSES[hi]} {at8[i, hi]:.0%} |")
    lines += ["", "## Limits", "",
              "- With about 100 images per class, one model's accuracy on a class is uncertain by "
              "up to 10 points either way. Averaging over models does not help much, because they "
              "were all tested on the same images.",
              "- Minimum perturbations are the smallest that the attacks found. A stronger attack "
              "could find smaller ones.",
              "- The models are a sample of published defenses, and several share training methods "
              "or data. Counts of models are not counts of independent experiments.", ""]
    return "\n".join(lines)
