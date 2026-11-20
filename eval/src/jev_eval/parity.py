"""Parity check: do the Rust server's readout predictions match the Python readout's?

Run `jev predict --model DIR --items FILE > rust.jsonl` (serve/), then
`jev-parity --model DIR --items FILE --rust rust.jsonl`. Exits 1 when any probability
differs by more than `--tol` or any top choice differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jev_eval.io import load_items
from jev_eval.metrics import Vec, nll
from jev_eval.schema import Item


@dataclass(frozen=True)
class Report:
    """How far two predictors' outputs are apart on the same items."""

    n: int
    max_abs_diff: float
    worst_id: str
    choice_mismatches: tuple[str, ...]
    nll_python: float
    nll_rust: float

    def ok(self, tol: float) -> bool:
        return self.max_abs_diff <= tol and not self.choice_mismatches

    def lines(self) -> list[str]:
        return [
            f"items {self.n}",
            f"max |p_python - p_rust| {self.max_abs_diff:.3e} (item {self.worst_id})",
            f"top choice mismatches {len(self.choice_mismatches)} {list(self.choice_mismatches)[:10]}",
            f"nll python {self.nll_python:.6f} rust {self.nll_rust:.6f}",
        ]


def load_rust(path: Path) -> dict[str, Vec]:
    """`{"id", "probs"}` lines from `jev predict`, keyed by id."""
    out: dict[str, Vec] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in out:
            raise ValueError(f"{path}:{n}: duplicate id {row['id']}")
        out[str(row["id"])] = np.asarray(row["probs"], dtype=np.float64)
    return out


def compare(items: Sequence[Item], python: Callable[[Item], Vec], rust: dict[str, Vec]) -> Report:
    """Score every item with `python` and compare against the Rust predictions."""
    if not items:
        raise ValueError("no items to compare")
    missing = [i.id for i in items if i.id not in rust]
    if missing:
        raise ValueError(f"rust predictions lack {len(missing)} items, e.g. {missing[:5]}")
    py = [python(i) for i in items]
    rs = [rust[i.id] for i in items]
    for item, p, r in zip(items, py, rs, strict=True):
        if p.shape != r.shape:
            raise ValueError(f"item {item.id}: python has {p.shape[0]} probabilities, rust {r.shape[0]}")
    diffs = [float(np.max(np.abs(p - r))) for p, r in zip(py, rs, strict=True)]
    worst = int(np.argmax(diffs))
    targets = [np.asarray(i.target, dtype=np.float64) for i in items]
    return Report(
        n=len(items),
        max_abs_diff=diffs[worst],
        worst_id=items[worst].id,
        choice_mismatches=tuple(i.id for i, p, r in zip(items, py, rs, strict=True) if p.argmax() != r.argmax()),
        nll_python=nll(py, targets),
        nll_rust=nll(rs, targets),
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="readout directory (as jev-train-readout writes it)")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--rust", type=Path, required=True, help="output of `jev predict`")
    ap.add_argument("--tol", type=float, default=1e-4, help="largest allowed per-probability difference")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    from jev_eval.readout import load_predictor  # needs the llm extra

    predictor = load_predictor(args.model, threads=args.threads)
    report = compare(load_items(args.items), predictor.predict, load_rust(args.rust))
    print("\n".join(report.lines()))
    ok = report.ok(args.tol)
    print("PASS" if ok else f"FAIL (tol {args.tol:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
