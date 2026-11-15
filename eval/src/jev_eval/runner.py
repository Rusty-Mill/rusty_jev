"""Run a predictor over items and summarise the metrics."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from jev_eval import metrics as m
from jev_eval.metrics import Vec
from jev_eval.predictors import Predictor
from jev_eval.progress import Progress, track
from jev_eval.schema import Item, Kind


@dataclass(frozen=True)
class Report:
    """Metrics for one predictor on one item set. `by_kind` repeats the core set per kind."""

    predictor: str
    n: int
    overall: dict[str, float]
    by_kind: dict[str, dict[str, float]]
    perm_drift: float | None
    polarity_asymmetry: float | None
    predictions: dict[str, list[float]] = field(repr=False)

    def to_markdown(self) -> str:
        """Compact table for humans."""
        cols = ["n", "accuracy", "nll", "brier", "ece", "aurc", "e_aurc", "rps"]
        rows = [("all", self.overall), *sorted(self.by_kind.items())]
        out = [f"### {self.predictor}", "", "| set | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for name, vals in rows:
            cells = [_fmt(vals.get(c)) for c in cols]
            out.append(f"| {name} | " + " | ".join(cells) + " |")
        extras = [f"permutation drift (max |Δp|): {_fmt(self.perm_drift)}"]
        extras.append(f"polarity asymmetry: {_fmt(self.polarity_asymmetry)}")
        return "\n".join(out + [""] + extras)


def _fmt(v: float | None) -> str:
    if v is None:
        return "–"
    return str(int(v)) if float(v).is_integer() and v >= 1 else f"{v:.4f}"


def _core(preds: Sequence[Vec], targets: Sequence[Vec], ordinal: bool) -> dict[str, float]:
    area, excess = m.aurc(preds, targets)
    out = {
        "n": float(len(preds)),
        "accuracy": m.accuracy(preds, targets),
        "nll": m.nll(preds, targets),
        "brier": m.brier(preds, targets),
        "ece": m.ece(preds, targets),
        "aurc": area,
        "e_aurc": excess,
    }
    if ordinal:
        out["rps"] = m.rps(preds, targets)
    return out


def _perm_drift(
    items: Sequence[Item], preds: dict[str, Vec], predictor: Predictor, probes: int, seed: int, progress: Progress | None
) -> float:
    """Max change in any option's probability when the options are shuffled."""
    rng = random.Random(seed)
    worst = 0.0
    sample = rng.sample(list(items), min(probes, len(items)))
    for item in track(sample, len(sample), "perm", progress):
        order = list(range(len(item.options)))
        rng.shuffle(order)
        shuffled = predictor.predict(item.permuted(tuple(order)))
        restored = np.empty_like(shuffled)
        restored[order] = shuffled
        worst = max(worst, float(np.abs(restored - preds[item.id]).max()))
    return worst


def _polarity(items: Sequence[Item], preds: dict[str, Vec]) -> float | None:
    groups: dict[str, list[Item]] = {}
    for item in items:
        if item.pair_id is not None:
            groups.setdefault(item.pair_id, []).append(item)
    pairs = [(preds[a.id], preds[b.id]) for a, b in (g for g in groups.values() if len(g) == 2)]
    return m.polarity_asymmetry(pairs) if pairs else None


def evaluate(
    items: Sequence[Item],
    predictor: Predictor,
    perm_probes: int = 0,
    seed: int = 0,
    progress: Progress | None = None,
) -> Report:
    """Predict every item once, then optionally re-run `perm_probes` items with shuffled options."""
    if not items:
        raise ValueError("no items to evaluate")
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("item ids must be unique")
    preds = {item.id: predictor.predict(item) for item in track(items, len(items), "predict", progress)}
    targets = {item.id: np.asarray(item.target, dtype=np.float64) for item in items}

    def core(subset: Sequence[Item], ordinal: bool) -> dict[str, float]:
        return _core([preds[i.id] for i in subset], [targets[i.id] for i in subset], ordinal)

    by_kind = {
        kind.value: core(subset, kind is Kind.SCORE)
        for kind in Kind
        if (subset := [i for i in items if i.kind is kind])
    }
    return Report(
        predictor=predictor.name,
        n=len(items),
        overall=core(items, ordinal=False),
        by_kind=by_kind,
        perm_drift=_perm_drift(items, preds, predictor, perm_probes, seed, progress) if perm_probes else None,
        polarity_asymmetry=_polarity(items, preds),
        predictions={k: v.tolist() for k, v in preds.items()},
    )
