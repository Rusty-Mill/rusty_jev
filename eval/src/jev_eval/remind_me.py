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


def stratified_split(
    items: Iterable[Item], per_type: int, test_frac: float, seed: int
) -> tuple[list[Item], list[Item]]:
    """At most `per_type` items per label, then a per-label train/test split."""
    by_label: dict[int, list[Item]] = defaultdict(list)
    for item in items:
        by_label[item.label].append(item)
    rng = random.Random(seed)
    train: list[Item] = []
    test: list[Item] = []
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        group = group[:per_type]
        cut = round(len(group) * test_frac)
        test += group[:cut]
        train += group[cut:]
    return train, test


def main(argv: list[str] | None = None) -> int:
    """Build train.jsonl and test.jsonl from an export; print label counts."""
    ap = argparse.ArgumentParser(prog="jev-build-remind-me")
    ap.add_argument("export", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--per-type", type=int, default=400)
    ap.add_argument("--test-frac", type=float, default=0.5)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    items = (i for r in read_records(args.export) if (i := to_item(r, args.max_chars)) is not None)
    train, test = stratified_split(items, args.per_type, args.test_frac, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_items(args.out_dir / "train.jsonl", train)
    save_items(args.out_dir / "test.jsonl", test)
    keys = list(TYPES)
    for name, split in (("train", train), ("test", test)):
        counts = defaultdict(int)
        for item in split:
            counts[keys[item.label]] += 1
        print(f"{name}: {len(split)} {dict(sorted(counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
