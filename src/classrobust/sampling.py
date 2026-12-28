"""Choice of the test images to evaluate."""

from __future__ import annotations

import numpy as np

from . import UsageError


def select_indices(
    labels, per_class: int | None = None, first_n: int | None = None
) -> np.ndarray:
    """Return the sorted test-set positions to evaluate.

    With no argument the whole set is used. ``per_class`` takes the first N images of every
    class, so that all classes get equally tight intervals. ``first_n`` takes the first N
    images whatever their class, which is what RobustBench (and the 2024 notebook) does.
    """
    labels = np.asarray(labels)
    if per_class is not None and first_n is not None:
        raise UsageError("per_class and first_n are mutually exclusive")
    if per_class is not None:
        groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        smallest = min(len(g) for g in groups)
        if not 1 <= per_class <= smallest:
            raise UsageError(f"per_class must be between 1 and {smallest}, got {per_class}")
        return np.sort(np.concatenate([g[:per_class] for g in groups]))
    if first_n is not None:
        if not 1 <= first_n <= len(labels):
            raise UsageError(f"first_n must be between 1 and {len(labels)}, got {first_n}")
        return np.arange(first_n)
    return np.arange(len(labels))
