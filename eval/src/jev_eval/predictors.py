"""Predictor port and model-free reference predictors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from jev_eval.metrics import Vec
from jev_eval.schema import Item


class Predictor(Protocol):
    """Anything that maps an item to a probability vector over its options, in their order."""

    name: str

    def predict(self, item: Item) -> Vec: ...


class Uniform:
    """1/K on every option: the floor any real model must beat."""

    name = "uniform"

    def predict(self, item: Item) -> Vec:
        k = len(item.options)
        return np.full(k, 1.0 / k)


class Prior:
    """Training-set frequency of each option text, smoothed; ignores the state entirely.

    Beating this shows a model reads the state rather than the label base rate.
    """

    name = "prior"

    def __init__(self, train: Sequence[Item], alpha: float = 1.0) -> None:
        self._counts: Counter[str] = Counter()
        for item in train:
            for text, t in zip(item.options, item.target, strict=True):
                self._counts[text] += t
        self._alpha = alpha

    def predict(self, item: Item) -> Vec:
        w = np.array([self._counts[o] + self._alpha for o in item.options], dtype=np.float64)
        return w / w.sum()
