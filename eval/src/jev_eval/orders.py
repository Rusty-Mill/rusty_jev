"""Option orderings for letter-logprob scorers, and a memo so each prompt is scored once.

A letter scorer sees options in slots A, B, C..., so its answer depends on the order. Two
policies average that away:

- `rotations`: the first `r` cyclic rotations of the item's own order (the M0 behaviour).
- `all`: every ordering of the options, so the average no longer depends on the order the
  item arrived in. Orderings are built over the options sorted by text, which makes the
  set of prompts, the order they are sent in and the order they are summed in the same for
  any shuffle of the item. With `PromptMemo` the result is then bit-identical under any
  permutation of the options. Above `cap` orderings, a seeded sample is used that always
  contains the cyclic rotations.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from jev_eval.metrics import Vec
from jev_eval.schema import Item

OneOrder = Callable[[Item], Vec]
POLICIES = ("rotations", "all")


@dataclass(frozen=True)
class OrderPolicy:
    """How to average a scorer over option orders. `rotations` is used by `rotations` mode only."""

    mode: str = "rotations"
    rotations: int = 2
    cap: int = 24
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in POLICIES:
            raise ValueError(f"order mode must be one of {POLICIES}, got {self.mode!r}")
        if self.rotations < 1 or self.cap < 1:
            raise ValueError("rotations and cap must be positive")

    @property
    def tag(self) -> str:
        return f"rot{self.rotations}" if self.mode == "rotations" else f"perm{self.cap}"


def cyclic(k: int) -> list[tuple[int, ...]]:
    """The k cyclic rotations of 0..k-1, identity first."""
    return [tuple((i + r) % k for i in range(k)) for r in range(k)]


def orderings(k: int, cap: int, seed: int) -> list[tuple[int, ...]]:
    """All k! orderings when k! <= cap; else the k rotations plus a seeded sample, `max(cap, k)` in all."""
    if math.factorial(k) <= cap:
        return list(itertools.permutations(range(k)))
    chosen = cyclic(k)
    seen = set(chosen)
    rng = random.Random(seed)
    while len(chosen) < cap:
        order = list(range(k))
        rng.shuffle(order)
        if (t := tuple(order)) not in seen:
            seen.add(t)
            chosen.append(t)
    return chosen


def rotate_average(item: Item, rotations: int, one_order: OneOrder) -> Vec:
    """Average `one_order` over cyclic rotations of the options, in the item's own order."""
    k = len(item.options)
    total = np.zeros(k)
    for order in cyclic(k)[: min(rotations, k)]:
        total[list(order)] += one_order(item.permuted(order))
    return total / total.sum()


def all_orders_average(item: Item, cap: int, seed: int, one_order: OneOrder) -> Vec:
    """Average `one_order` over all (or `cap` sampled) orderings, independent of the item's order."""
    k = len(item.options)
    canon = text_order(item)  # canon[c]: item index of the c-th option by text
    total = np.zeros(k)  # indexed by canonical position
    for perm in orderings(k, cap, seed):
        total[list(perm)] += one_order(item.permuted(tuple(canon[c] for c in perm)))
    total /= total.sum()
    out = np.empty(k)
    out[list(canon)] = total
    return out


def text_order(item: Item) -> tuple[int, ...]:
    """Item indices of the options sorted by text: a canonical order shared by every shuffle."""
    return tuple(sorted(range(len(item.options)), key=lambda i: item.options[i]))


def in_text_order(item: Item, predict: OneOrder) -> Vec:
    """Run `predict` on the item with options in text order and map the result back.

    Everything `predict` does (batching, normalising) then happens in the same order for any
    shuffle of the item, so its output is bit-identical under option permutation.
    """
    canon = text_order(item)
    p = predict(item.permuted(canon))
    out = np.empty_like(p)
    out[list(canon)] = p
    return out


def average(item: Item, policy: OrderPolicy, one_order: OneOrder) -> Vec:
    """Dispatch on `policy.mode`."""
    if policy.mode == "rotations":
        return rotate_average(item, policy.rotations, one_order)
    return all_orders_average(item, policy.cap, policy.seed, one_order)


class PromptMemo:
    """Wraps a one-order scorer so each (item id, presented option order) is scored once.

    Removes server-side nondeterminism (llama-server logprobs vary with the previous
    request) from anything that re-asks the same prompt, such as the permutation-drift probe.
    """

    def __init__(self, one_order: OneOrder) -> None:
        self._one_order = one_order
        self._cache: dict[tuple[str, tuple[str, ...]], Vec] = {}
        self.hits = 0
        self.misses = 0

    def __call__(self, item: Item) -> Vec:
        key = (item.id, item.options)
        if key in self._cache:
            self.hits += 1
        else:
            self.misses += 1
            self._cache[key] = np.asarray(self._one_order(item), dtype=np.float64)
        return self._cache[key].copy()
