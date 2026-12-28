"""Attack a batch of images over a range of epsilons, keeping per-image outcomes."""

from __future__ import annotations

import time

import pandas as pd
import torch
from autoattack import AutoAttack

# Attack order matters only for speed: each attack sees the images the previous ones left standing.
PRESETS = {
    # The RobustBench protocol. FAB-T and Square dominate the running time.
    "standard": ("apgd-ce", "apgd-t", "fab-t", "square"),
    # The two strongest white-box attacks of the standard suite, for epsilon sweeps.
    "fast": ("apgd-ce", "apgd-t"),
    # What the 2024 notebook ran for eps < 8/255. Weaker: it has no targeted attack.
    "original": ("apgd-ce", "apgd-dlr"),
}

COLUMNS = ["index", "label", "clean_pred", "broken_at", "broken_by", "adv_pred"]


@torch.no_grad()
def predict(model, x: torch.Tensor, batch_size: int, device: str) -> torch.Tensor:
    preds = [model(b.to(device)).argmax(1).cpu() for b in x.split(batch_size)]
    return torch.cat(preds)


def _check_adversarial(x_adv: torch.Tensor, x: torch.Tensor, eps: float) -> None:
    """Refuse to count an image as broken by something outside the threat model."""
    if not torch.isfinite(x_adv).all():
        raise RuntimeError("the attack returned non-finite pixels")
    if (x_adv - x).abs().max() > eps + 1e-5 or x_adv.min() < 0 or x_adv.max() > 1:
        raise RuntimeError("the attack left the L-inf ball or the [0, 1] pixel range")


def attack_images(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    indices,
    eps_values: list[float],
    attacks: tuple[str, ...],
    batch_size: int,
    device: str,
    seed: int = 0,
    progress: bool = False,
) -> pd.DataFrame:
    """Find the smallest epsilon (in units of 1/255) at which each image is misclassified.

    Epsilons are visited in increasing order and an image leaves the pool once it is broken:
    an adversarial example for a small L-inf ball also lies inside every larger one. This
    saves most of the work of a sweep, and makes accuracy non-increasing in epsilon.

    Returns one row per image. ``broken_at`` is 0 for images misclassified without any
    attack and NaN for images that survive the largest epsilon. ``adv_pred`` is the class
    predicted on the first adversarial example found.
    """
    clean = predict(model, x, batch_size, device)
    correct = clean == y
    broken_at = torch.full((len(y),), float("nan"), dtype=torch.float64)
    broken_at[~correct] = 0.0
    broken_by = ["" if ok else "clean" for ok in correct.tolist()]
    adv_pred = clean.clone()
    alive = correct.nonzero().flatten()

    for eps in sorted(eps_values):
        if len(alive) == 0:
            break
        adversary = AutoAttack(
            model, norm="Linf", eps=eps / 255, seed=seed,
            version="standard", device=device, verbose=False,
        )
        for name in attacks:
            if len(alive) == 0:
                break
            if progress:  # announced first, since a single attack can take many minutes
                print(f"    eps {eps:g}/255, {name} on {len(alive)} images...", end=" ", flush=True)
            start = time.time()
            # One attack per call, so that we know which one broke each image.
            adversary.attacks_to_run = [name]
            x_adv, pred = adversary.run_standard_evaluation(
                x[alive], y[alive], bs=batch_size, return_labels=True
            )
            _check_adversarial(x_adv, x[alive], eps / 255)
            broken = pred != y[alive]
            hit = alive[broken]
            broken_at[hit] = eps
            adv_pred[hit] = pred[broken]
            for i in hit.tolist():
                broken_by[i] = name
            alive = alive[~broken]
            if progress:
                print(f"{len(hit)} broken ({time.time() - start:.0f} s)", flush=True)

    return pd.DataFrame({
        "index": list(indices),
        "label": y.tolist(),
        "clean_pred": clean.tolist(),
        "broken_at": broken_at.tolist(),
        "broken_by": broken_by,
        "adv_pred": adv_pred.tolist(),
    }, columns=COLUMNS)
