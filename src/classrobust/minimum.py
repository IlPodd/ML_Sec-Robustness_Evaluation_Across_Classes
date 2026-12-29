"""Smallest L-inf perturbation that fools a model, found with one attack per image.

This is the Fast Minimum-Norm attack (FMN; Pintor, Roli, Brendel and Biggio, NeurIPS 2021):
the allowed size shrinks while the image is misclassified and grows while it is not, so the
search settles on the decision boundary. One run gives the accuracy at every epsilon.

Three changes from the paper: the search is repeated towards the likeliest wrong classes; steps follow the sign of the gradient, the usual choice for L-inf,
and a bisection between the image and the best example found removes the last bit of slack.
"""

from __future__ import annotations

import math

import torch

# With these, results matched the full AutoAttack on a small adversarially trained CIFAR-10 network.
STEPS, TARGETS = 30, 5
GRADIENTS = STEPS * (1 + TARGETS)


def _margin(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Logit of the right class minus the largest other one: negative means misclassified."""
    right = logits.gather(1, y[:, None])[:, 0]
    return right - logits.scatter(1, y[:, None], -math.inf).amax(1)


def _fooled(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Misclassified by more than rounding, which varies with batch size and hardware."""
    return _margin(logits, y) < -1e-4 * logits.abs().amax(1)


def _cosine(start: float, end: float, k: int, steps: int) -> float:
    return end + (start - end) * (1 + math.cos(math.pi * k / steps)) / 2


def fmn_linf(
    model, x: torch.Tensor, y: torch.Tensor, steps: int = STEPS, targets: int = TARGETS
) -> tuple[torch.Tensor, torch.Tensor]:
    """For correctly classified images in [0, 1], return (size, adversarial image).

    The size is infinite where nothing was found. Any other size is an upper bound on the true
    minimum, and the returned image proves it.
    """
    best = torch.full((len(x),), math.inf, device=x.device)
    best_adv = x.clone()
    with torch.no_grad():
        likely = model(x).scatter(1, y[:, None], -math.inf).argsort(1, descending=True)
    # First towards whichever wrong class is closest, then towards each of the likeliest ones.
    for target in [None, *likely[:, : min(targets, likely.shape[1] - 1)].T]:
        best, best_adv = _descend(model, x, y, target, steps, best, best_adv)
    return _tighten(model, x, y, best, best_adv)


def _descend(model, x, y, target, steps, best, best_adv):
    view = (len(x),) + (1,) * (x.dim() - 1)
    delta = torch.zeros_like(x)
    eps = best.clone()
    for k in range(steps):
        gamma, rate = _cosine(0.05, 0.001, k, steps), _cosine(1.0, 0.01, k, steps)
        adv = (x + delta).requires_grad_()
        logits = model(adv)
        if target is None:
            margin = _margin(logits, y)
        else:
            margin = (logits.gather(1, y[:, None]) - logits.gather(1, target[:, None]))[:, 0]
        (grad,) = torch.autograd.grad(margin.sum(), adv)
        with torch.no_grad():
            size = delta.flatten(1).abs().amax(1)
            fooled = _fooled(logits, y)
            better = fooled & (size < best)
            best = torch.where(better, size, best)
            best_adv = torch.where(better.view(view), adv, best_adv)

            # Before the first success, jump to where a linear model would change its mind.
            reach = size + margin.abs() / grad.flatten(1).abs().sum(1).clamp_min(1e-12)
            grown = torch.where(best.isinf(), reach, eps) * (1 + gamma)  # a bit past the boundary
            eps = torch.where(fooled, torch.minimum(eps * (1 - gamma), best), grown).clamp_max(1.0)

            step = rate * eps.view(view) * grad.sign()
            delta = (delta - step).clamp(-eps.view(view), eps.view(view))
            delta = (x + delta).clamp(0, 1) - x
    return best, best_adv


@torch.no_grad()
def _tighten(model, x, y, best, adv, rounds: int = 8):
    """Move each example back towards its image for as long as it still fools the model."""
    view = (len(x),) + (1,) * (x.dim() - 1)
    direction = adv - x
    low, high = torch.zeros_like(best), torch.ones_like(best)
    for _ in range(rounds):
        mid = (low + high) / 2
        fooled = _fooled(model((x + mid.view(view) * direction).clamp(0, 1)), y)
        high, low = torch.where(fooled, mid, high), torch.where(fooled, low, mid)
    moved = (x + high.view(view) * direction).clamp(0, 1)
    # Only trust what the model says about the final image.
    ok = _fooled(model(moved), y)
    adv = torch.where(ok.view(view), moved, adv)
    size = (adv - x).flatten(1).abs().amax(1)
    return torch.where(best.isinf(), best, size), adv
