"""Post-hoc temperature scaling: p_i ∝ p_i^(1/T), with T fit by NLL on held-out items.

T > 1 softens an overconfident model; T < 1 sharpens an underconfident one. It never
changes the ranking of options, so accuracy is unchanged and only calibration moves.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from jev_eval.metrics import EPS, Vec, nll
from jev_eval.predictors import Predictor
from jev_eval.progress import Progress, track
from jev_eval.schema import Item


# Supported temperatures; the Rust server (`jev_core::Temperature`) accepts the same range.
# Fits search [0.05, 20]; the bound keeps log(p) / t finite for every clipped p.
T_MIN, T_MAX = 0.01, 100.0


def apply_temperature(p: Vec, t: float) -> Vec:
    """Rescale one distribution by temperature `t` in [T_MIN, T_MAX]."""
    if not T_MIN <= t <= T_MAX:
        raise ValueError(f"temperature must be in [{T_MIN}, {T_MAX}], got {t}")
    logits = np.log(np.clip(p, EPS, 1.0)) / t
    w = np.exp(logits - logits.max())
    return w / np.sort(w).sum()  # sorted sum: bit-identical under option permutation


def fit_temperature(preds: Sequence[Vec], targets: Sequence[Vec], lo: float = 0.05, hi: float = 20.0) -> float:
    """Temperature minimising NLL: coarse log-grid, then golden-section refinement."""
    def loss(log_t: float) -> float:
        t = float(np.exp(log_t))
        return nll([apply_temperature(p, t) for p in preds], targets)

    grid = np.linspace(np.log(lo), np.log(hi), 41)
    best = int(np.argmin([loss(g) for g in grid]))
    a, b = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    ratio = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        if loss(c) < loss(d):
            b = d
        else:
            a = c
    return float(np.exp((a + b) / 2))


class Calibrated:
    """Wraps a predictor with a temperature fitted on held-out items."""

    def __init__(self, base: Predictor, held_out: Sequence[Item], progress: Progress | None = None) -> None:
        if not held_out:
            raise ValueError("calibration needs held-out items")
        preds = [base.predict(i) for i in track(held_out, len(held_out), "calibrate", progress)]
        targets = [np.asarray(i.target, dtype=np.float64) for i in held_out]
        self.temperature = fit_temperature(preds, targets)
        self._base = base
        self.name = f"{base.name}+T={self.temperature:.2f}"

    def predict(self, item: Item) -> Vec:
        return apply_temperature(self._base.predict(item), self.temperature)
