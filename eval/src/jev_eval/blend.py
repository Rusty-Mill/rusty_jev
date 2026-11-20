"""Log-linear blend of predictors: p ∝ exp(Σ_m w_m · log p_m), weights fitted by NLL.

With two components the weights are a per-model scale, so the fit covers both the mix and
the temperature (w = (a, b) is the same as mix a/(a+b) at temperature 1/(a+b)). The NLL is
convex in w (a multinomial logit with shared weights over per-option features log p_m),
so Newton's method finds the optimum.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from jev_eval.metrics import EPS, Vec, check_distribution
from jev_eval.predictors import Predictor
from jev_eval.progress import Progress, track
from jev_eval.schema import Item


def _features(components: Sequence[Vec]) -> NDArray[np.float64]:
    """(k, M) matrix of log probabilities, one column per component."""
    return np.stack([np.log(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)) for p in components], axis=1)


def _softmax(z: Vec) -> Vec:
    e = np.exp(z - z.max())
    return e / np.sort(e).sum()  # sorted sum: bit-identical under option permutation


def log_linear(components: Sequence[Vec], weights: Sequence[float]) -> Vec:
    """Blend one item's component distributions with the given weights."""
    return _softmax(_features(components) @ np.asarray(weights, dtype=np.float64))


def fit_log_linear(
    components: Sequence[Sequence[Vec]], targets: Sequence[Vec], max_iter: int = 100, tol: float = 1e-10
) -> NDArray[np.float64]:
    """Weights minimising mean NLL. `components[i]` holds item i's distribution from each model."""
    if len(components) != len(targets) or not targets:
        raise ValueError(f"need equal, non-empty inputs; got {len(components)} and {len(targets)}")
    xs = [_features(c) for c in components]
    ys = [np.asarray(y, dtype=np.float64) for y in targets]
    m = xs[0].shape[1]

    def loss(w: Vec) -> float:
        return float(np.mean([-(y * np.log(np.clip(_softmax(x @ w), EPS, 1.0))).sum() for x, y in zip(xs, ys, strict=True)]))

    w = np.full(m, 1.0 / m)
    current = loss(w)
    for _ in range(max_iter):
        grad = np.zeros(m)
        hess = np.zeros((m, m))
        for x, y in zip(xs, ys, strict=True):
            p = _softmax(x @ w)
            grad += x.T @ (p * y.sum() - y)
            hess += y.sum() * (x.T @ (np.diag(p) - np.outer(p, p)) @ x)
        n = len(xs)
        step = np.linalg.solve(hess / n + 1e-9 * np.eye(m), grad / n)
        t = 1.0
        while t > 1e-8 and loss(w - t * step) > current:
            t /= 2
        new = w - t * step
        new_loss = loss(new)
        done = current - new_loss < tol
        if new_loss <= current:
            w, current = new, new_loss
        if done:
            break
    return w


class LogLinearBlend:
    """Predictor that blends component predictors with fixed weights."""

    def __init__(self, components: Sequence[Predictor], weights: Sequence[float]) -> None:
        if len(components) != len(weights) or not components:
            raise ValueError("need one weight per component")
        if not all(np.isfinite(w) for w in weights):
            raise ValueError(f"blend weights must be finite, got {list(weights)}")
        self._components = list(components)
        self.weights = [float(w) for w in weights]
        parts = "*".join(f"{c.name}^{w:.3f}" for c, w in zip(self._components, self.weights, strict=True))
        self.name = f"blend:{parts}"

    @classmethod
    def fit(cls, components: Sequence[Predictor], held_out: Sequence[Item], progress: Progress | None = None) -> LogLinearBlend:
        """Fit the weights on held-out items (never on a component's training data)."""
        if not held_out:
            raise ValueError("fitting a blend needs held-out items")
        preds = [[c.predict(i) for c in components] for i in track(held_out, len(held_out), "blend-fit", progress)]
        targets = [np.asarray(i.target, dtype=np.float64) for i in held_out]
        return cls(components, list(fit_log_linear(preds, targets)))

    def predict(self, item: Item) -> Vec:
        parts = [c.predict(item) for c in self._components]
        for component, p in zip(self._components, parts, strict=True):
            try:
                check_distribution(np.asarray(p, dtype=np.float64), len(item.options))
            except ValueError as e:
                raise ValueError(f"{item.id}: component {component.name} broke the probability contract: {e}") from e
        return log_linear(parts, self.weights)
