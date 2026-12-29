"""Attack a batch of images over a range of epsilons, keeping per-image outcomes."""

from __future__ import annotations

import time

import pandas as pd
import torch
from autoattack import AutoAttack

from .minimum import fmn_linf

# Attack order matters only for speed: each attack sees the images the previous ones left standing.
PRESETS = {
    # The RobustBench protocol. FAB-T and Square dominate the running time.
    "standard": ("apgd-ce", "apgd-t", "fab-t", "square"),
    # The two strongest white-box attacks of the standard suite, for epsilon sweeps.
    "fast": ("apgd-ce", "apgd-t"),
    # What the 2024 notebook ran for eps < 8/255. Weaker: it has no targeted attack.
    "original": ("apgd-ce", "apgd-dlr"),
    # One attack per image instead of one per epsilon: finds the smallest epsilon directly.
    "minimum": ("fmn",),
}


def attacks_for(preset: str, n_classes: int) -> tuple[str, ...]:
    """The attacks of a preset that work with this number of classes.

    The loss of APGD-DLR needs three classes and that of APGD-T four. FAB-T has no such
    limit and takes their place.
    """
    needs = {"apgd-dlr": 3, "apgd-t": 4}
    names = ["fab-t" if n_classes < needs.get(a, 0) else a for a in PRESETS[preset]]
    return tuple(dict.fromkeys(names))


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
    on_broken=None,
) -> pd.DataFrame:
    """Find the smallest epsilon (in units of 1/255) at which each image is misclassified.

    Epsilons are visited in increasing order and an image leaves the pool once it is broken:
    an adversarial example for a small L-inf ball also lies inside every larger one. This
    saves most of the work of a sweep, and makes accuracy non-increasing in epsilon.

    Returns one row per image. ``broken_at`` is 0 for images misclassified without any
    attack and NaN for images that survive the largest epsilon. The ``minimum`` preset does not
    use ``eps_values``: ``broken_at`` is then the size of the smallest adversarial perturbation
    found, whatever it is. ``adv_pred`` is the class
    predicted on the first adversarial example found. ``on_broken(positions, x_adv, eps)`` is
    called after each attack that breaks something.
    """
    x = x.contiguous()  # AutoAttack fails on images stored in another order
    clean = predict(model, x, batch_size, device)
    with torch.no_grad():
        n_classes = model(x[:1].to(device)).shape[1]
    correct = clean == y
    broken_at = torch.full((len(y),), float("nan"), dtype=torch.float64)
    broken_at[~correct] = 0.0
    broken_by = ["" if ok else "clean" for ok in correct.tolist()]
    adv_pred = clean.clone()
    alive = correct.nonzero().flatten()

    if attacks == PRESETS["minimum"]:
        start = time.time()
        for part in alive.split(batch_size):
            size, x_adv = fmn_linf(model, x[part].to(device), y[part].to(device))
            x_adv, size = x_adv.cpu(), size.cpu().double() * 255
            pred = predict(model, x_adv, batch_size, device)
            found = size.isfinite() & (pred != y[part])
            hit = part[found]
            for i, eps, adv in zip(hit.tolist(), size[found].tolist(), x_adv[found]):
                _check_adversarial(adv, x[i], eps / 255)
                broken_by[i] = "fmn"
                if on_broken is not None:
                    on_broken([i], adv[None], eps)
            broken_at[hit], adv_pred[hit] = size[found], pred[found]
            if progress:
                print(f"    smallest perturbation: {int((alive <= part[-1]).sum())} of "
                      f"{len(alive)} images ({time.time() - start:.0f} s)", flush=True)
        alive = alive[:0]

    for eps in sorted(eps_values):
        if len(alive) == 0:
            break
        adversary = AutoAttack(
            model, norm="Linf", eps=eps / 255, seed=seed,
            version="standard", device=device, verbose=False,
        )
        # Targeted attacks try the 9 most likely wrong classes, or all of them if there are fewer.
        n_wrong = n_classes - 1
        adversary.apgd_targeted.n_target_classes = min(9, n_wrong)
        adversary.fab.n_target_classes = min(9, n_wrong)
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
            if on_broken is not None and len(hit):
                on_broken(hit.tolist(), x_adv[broken], eps)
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
