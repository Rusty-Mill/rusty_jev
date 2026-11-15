"""Adapter: remind-me JSONL export -> one Choice item per memory ("which memory type?").

Labels are the stored `memory_type`, mostly written by models, so scores measure
agreement with past labelling rather than ground truth. Sensitive, deleted,
superseded, raw-dialog and untyped memories are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from jev_eval.io import save_items
from jev_eval.schema import Item, Kind

QUESTION = "Which memory type best describes this memory?"

TYPES: dict[str, str] = {
    "decision": "decision: a choice someone made, usually with its reason",
    "action_item": "action_item: a task someone still has to do",
    "preference": "preference: how a person likes things done",
    "fact": "fact: a statement of how things are",
    "reference": "reference: a pointer to a URL, file, repo or resource",
    "insight": "insight: a conclusion or lesson drawn from evidence",
    "learning": "learning: something new a person or agent found out",
    "blocker": "blocker: something preventing progress",
    "work_log": "work_log: a record of work that was done",
}
SKIP_CATEGORIES = frozenset({"dialog"})


def to_item(rec: dict[str, object], max_chars: int) -> Item | None:
    """One export record as an item, or None when it should not be in the eval set."""
    mtype = rec.get("memory_type")
    content = rec.get("content")
    if mtype not in TYPES or not isinstance(content, str) or not content.strip():
        return None
    if rec.get("sensitive") or rec.get("deleted_at") or rec.get("superseded_by"):
        return None
    if rec.get("record_type", "memory") != "memory" or rec.get("status", "active") != "active":
        return None
    if rec.get("category") in SKIP_CATEGORIES:
        return None
    keys = list(TYPES)
    state = content if len(content) <= max_chars else content[:max_chars] + " …"
    return Item(
        id=str(rec["id"]),
        kind=Kind.CHOICE,
        state=state,
        question=QUESTION,
        options=tuple(TYPES[k] for k in keys),
        target=tuple(1.0 if k == mtype else 0.0 for k in keys),
    )


def read_records(path: Path) -> Iterator[dict[str, object]]:
    """Yield JSON objects from a JSONL file, naming the line on a parse error."""
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: {e}") from e


@dataclass(frozen=True)
class Split:
    """Disjoint train / validation / test item lists."""

    train: list[Item]
    val: list[Item]
    test: list[Item]


def stratified_split(
    items: Iterable[Item],
    per_type: int,
    test_frac: float,
    seed: int,
    max_train_per_type: int | None = None,
    val_frac: float = 0.0,
) -> Split:
    """Per label: shuffle, take `round(min(n, per_type) * test_frac)` for test, rest for train.

    The test set depends only on (items, per_type, test_frac, seed), so it stays fixed
    when `max_train_per_type` grows the train split beyond `per_type`. By default train
    is capped at `per_type` minus the test share. `val_frac` of each label's train part
    becomes validation.
    """
    by_label: dict[int, list[Item]] = defaultdict(list)
    for item in items:
        by_label[item.label].append(item)
    rng = random.Random(seed)
    train: list[Item] = []
    val: list[Item] = []
    test: list[Item] = []
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        cut = round(min(len(group), per_type) * test_frac)
        cap = per_type if max_train_per_type is None else cut + max_train_per_type
        rest = group[cut:cap]
        n_val = round(len(rest) * val_frac)
        test += group[:cut]
        val += rest[:n_val]
        train += rest[n_val:]
    return Split(train=train, val=val, test=test)


def main(argv: list[str] | None = None) -> int:
    """Build train/val/test JSONL from an export; print label counts."""
    ap = argparse.ArgumentParser(prog="jev-build-remind-me")
    ap.add_argument("export", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--per-type", type=int, default=400)
    ap.add_argument("--test-frac", type=float, default=0.5)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train-per-type", type=int, help="grow train past --per-type; test is unchanged")
    ap.add_argument("--val-frac", type=float, default=0.0, help="share of each label's train part kept for validation")
    args = ap.parse_args(argv)

    items = (i for r in read_records(args.export) if (i := to_item(r, args.max_chars)) is not None)
    split = stratified_split(
        items, args.per_type, args.test_frac, args.seed, args.max_train_per_type, args.val_frac
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(TYPES)
    for name, part in (("train", split.train), ("val", split.val), ("test", split.test)):
        if name == "val" and not part:
            continue
        save_items(args.out_dir / f"{name}.jsonl", part)
        counts: dict[str, int] = defaultdict(int)
        for item in part:
            counts[keys[item.label]] += 1
        print(f"{name}: {len(part)} {dict(sorted(counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
