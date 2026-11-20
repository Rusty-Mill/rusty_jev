"""Calibration and accuracy metrics. Pure functions over (prediction, target) pairs.

Each prediction and target is a 1-D probability vector of the item's arity; arities
may differ between items, so inputs are sequences rather than one matrix.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]
EPS = 1e-12

# Largest allowed deviation of a distribution's sum from 1; `jev_core::SUM_TOL` matches.
SUM_TOL = 1e-6


def check_distribution(p: Vec, k: int) -> None:
    """Raise unless `p` is `k` finite probabilities in [0, 1] summing to 1 within SUM_TOL."""
    if p.shape != (k,):
        raise ValueError(f"{p.shape[0] if p.ndim == 1 else p.shape} probabilities for {k} options")
    bad = np.flatnonzero(~((p >= 0.0) & (p <= 1.0)))  # NaN fails both comparisons
    if bad.size:
        raise ValueError(f"probability {int(bad[0])} is {p[bad[0]]}, not in [0, 1]")
    if abs(float(p.sum()) - 1.0) > SUM_TOL:
        raise ValueError(f"probabilities sum to {float(p.sum())}, not 1 within {SUM_TOL:g}")


def _check(preds: Sequence[Vec], targets: Sequence[Vec]) -> None:
    if len(preds) != len(targets) or not preds:
        raise ValueError(f"need equal, non-empty inputs; got {len(preds)} and {len(targets)}")
    for i, (p, y) in enumerate(zip(preds, targets, strict=True)):
        if p.shape != y.shape:
            raise ValueError(f"item {i}: prediction {p.shape} vs target {y.shape}")


def confidence_and_correct(preds: Sequence[Vec], targets: Sequence[Vec]) -> tuple[Vec, Vec]:
    """Top-label confidence and whether the top label matches the target's top label."""
    _check(preds, targets)
    conf = np.array([p.max() for p in preds])
    correct = np.array([float(p.argmax() == y.argmax()) for p, y in zip(preds, targets, strict=True)])
    return conf, correct


def accuracy(preds: Sequence[Vec], targets: Sequence[Vec]) -> float:
    """Fraction of items whose top prediction is the target's top option."""
    return float(confidence_and_correct(preds, targets)[1].mean())


def nll(preds: Sequence[Vec], targets: Sequence[Vec]) -> float:
    """Mean cross-entropy -sum(y log p); equals log loss for one-hot targets."""
    _check(preds, targets)
    return float(np.mean([-(y * np.log(np.clip(p, EPS, 1.0))).sum() for p, y in zip(preds, targets, strict=True)]))


def brier(preds: Sequence[Vec], targets: Sequence[Vec]) -> float:
    """Mean multi-class Brier score sum((p - y)^2), in [0, 2]."""
    _check(preds, targets)
    return float(np.mean([((p - y) ** 2).sum() for p, y in zip(preds, targets, strict=True)]))


def rps(preds: Sequence[Vec], targets: Sequence[Vec]) -> float:
    """Mean ranked probability score for ordinal items, normalised to [0, 1] per item."""
    _check(preds, targets)
    scores = [
        float(((np.cumsum(p)[:-1] - np.cumsum(y)[:-1]) ** 2).sum() / (len(p) - 1))
        for p, y in zip(preds, targets, strict=True)
    ]
    return float(np.mean(scores))


def ece(preds: Sequence[Vec], targets: Sequence[Vec], n_bins: int = 10) -> float:
    """Adaptive (equal-mass) top-label expected calibration error."""
    conf, correct = confidence_and_correct(preds, targets)
    # Quantile edges, so equal confidences always share a bin (ties never split).
    edges = np.unique(np.quantile(conf, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bin_of = np.searchsorted(edges, conf, side="right")
    n = len(conf)
    total = 0.0
    for b in np.unique(bin_of):
        mask = bin_of == b
        total += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def aurc(preds: Sequence[Vec], targets: Sequence[Vec]) -> tuple[float, float]:
    """Area under the risk-coverage curve, and its excess over a perfect ranking (E-AURC)."""
    conf, correct = confidence_and_correct(preds, targets)
    risk = 1.0 - correct[np.argsort(-conf, kind="stable")]
    coverage = np.arange(1, len(risk) + 1)
    area = float((np.cumsum(risk) / coverage).mean())
    ideal = float((np.cumsum(np.sort(risk)) / coverage).mean())
    return area, area - ideal


def polarity_asymmetry(pairs: Sequence[tuple[Vec, Vec]]) -> float:
    """Mean |p_a[0] + p_b[0] - 1| over Noul pairs whose questions negate each other.

    Convention: option 0 is the affirmative answer in both questions of a pair.
    """
    if not pairs:
        raise ValueError("no polarity pairs")
    return float(np.mean([abs(a[0] + b[0] - 1.0) for a, b in pairs]))
