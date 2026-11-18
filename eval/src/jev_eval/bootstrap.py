"""Paired bootstrap for the difference in a per-item score between two predictors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from jev_eval.metrics import EPS
from jev_eval.schema import Item


@dataclass(frozen=True)
class PairedCI:
    """Mean of a − b over items, and its percentile confidence interval."""

    n: int
    mean: float
    lo: float
    hi: float
    level: float
    resamples: int

    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def paired_bootstrap(a: ArrayLike, b: ArrayLike, resamples: int = 1000, seed: int = 0, level: float = 0.95) -> PairedCI:
    """Resample items with replacement, keeping each item's pair together."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.ndim != 1 or diff.size == 0:
        raise ValueError("need two equal-length, non-empty 1-D score arrays")
    if resamples < 1 or not 0 < level < 1:
        raise ValueError("resamples must be positive and level in (0, 1)")
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(resamples)])
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return PairedCI(int(diff.size), float(diff.mean()), float(lo), float(hi), level, resamples)


def item_nll(items: Sequence[Item], preds: Mapping[str, Sequence[float]]) -> np.ndarray:
    """Per-item cross-entropy of `preds` (keyed by item id) against each item's target."""
    return np.array(
        [-(np.asarray(i.target) * np.log(np.clip(np.asarray(preds[i.id]), EPS, 1.0))).sum() for i in items]
    )
