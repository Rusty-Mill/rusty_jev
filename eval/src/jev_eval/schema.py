"""Typed decision questions. Invalid items cannot be constructed."""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

ARITY: dict[str, tuple[int, int]] = {"noul": (2, 2), "choice": (2, 255), "score": (2, 10)}


class Kind(str, enum.Enum):
    """Question primitive. Score options are ordered lowest to highest."""

    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"


@dataclass(frozen=True)
class Item:
    """One question about one state, with a target distribution over its options.

    `target` is one-hot for a hard label or soft for a genuinely ambiguous case.
    `pair_id` links a Noul item to its polarity-flipped twin (same id on both).
    """

    id: str
    kind: Kind
    state: str
    question: str
    options: tuple[str, ...]
    target: tuple[float, ...]
    pair_id: str | None = None

    def __post_init__(self) -> None:
        lo, hi = ARITY[self.kind.value]
        k = len(self.options)
        if not lo <= k <= hi:
            raise ValueError(f"{self.id}: {self.kind.value} needs {lo}..{hi} options, got {k}")
        if len(self.target) != k:
            raise ValueError(f"{self.id}: target has {len(self.target)} entries for {k} options")
        if any(t < 0 for t in self.target) or not math.isclose(sum(self.target), 1.0, abs_tol=1e-6):
            raise ValueError(f"{self.id}: target must be a probability distribution")
        if self.pair_id is not None and self.kind is not Kind.NOUL:
            raise ValueError(f"{self.id}: pair_id only applies to noul items")

    @property
    def label(self) -> int:
        """Index of the most probable target option."""
        return max(range(len(self.target)), key=self.target.__getitem__)

    def permuted(self, order: tuple[int, ...]) -> Item:
        """Same item with options reordered; `order[i]` is the old index placed at i."""
        if sorted(order) != list(range(len(self.options))):
            raise ValueError(f"{self.id}: {order} is not a permutation")
        return Item(
            id=self.id,
            kind=self.kind,
            state=self.state,
            question=self.question,
            options=tuple(self.options[i] for i in order),
            target=tuple(self.target[i] for i in order),
            pair_id=self.pair_id,
        )

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> Item:
        """Build from a JSON object; a bare int `label` becomes a one-hot target."""
        options = tuple(str(o) for o in d["options"])  # type: ignore[union-attr]
        if "target" in d:
            target = tuple(float(t) for t in d["target"])  # type: ignore[union-attr]
        else:
            label = int(d["label"])  # type: ignore[arg-type]
            target = tuple(1.0 if i == label else 0.0 for i in range(len(options)))
        return cls(
            id=str(d["id"]),
            kind=Kind(d["kind"]),
            state=str(d["state"]),
            question=str(d["question"]),
            options=options,
            target=target,
            pair_id=None if d.get("pair_id") is None else str(d["pair_id"]),
        )

    def to_dict(self) -> dict[str, object]:
        """JSON-ready form; round-trips through `from_dict`."""
        return {
            "id": self.id,
            "kind": self.kind.value,
            "state": self.state,
            "question": self.question,
            "options": list(self.options),
            "target": list(self.target),
            "pair_id": self.pair_id,
        }
