"""Command line: jev-build-decisions EXPORT.jsonl OUT_DIR — the M2 decision eval set.

Reads a remind-me export, asks a local LLM to turn decision and preference memories into
questions (cached, so reruns are cheap), drops leaky items, splits by project and time and
writes train/val/test JSONL plus aggregate stats. Nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from jev_eval import decisions as d
from jev_eval.extract import Cache, ChatConfig, Complete, chat_json
from jev_eval.io import save_items
from jev_eval.progress import Progress, stderr_progress, track
from jev_eval.remind_me import read_records

PROMPT_VERSION = "v2"


def build_all(
    records: list[dict[str, object]],
    complete: Complete,
    cache: Cache,
    max_leak: float,
    outcome_fields: tuple[str, ...] = ("outcome",),
    progress: Progress | None = None,
    max_length_ratio: float = float("inf"),
    sample: int | None = None,
    seed: int = 0,
) -> tuple[list[d.Built], Counter[str]]:
    """Every buildable record's items, plus a tally of what was kept and why the rest was not.

    `sample` keeps a seeded random subset of the candidates (for dry runs).
    """
    found = [c for r in records for c in d.candidates(r, outcome_fields)]
    if sample is not None and sample < len(found):
        found = sorted(random.Random(seed).sample(found, sample), key=lambda c: c.record_id)
    tally: Counter[str] = Counter()
    built: list[d.Built] = []
    for c in track(found, len(found), "extract", progress):
        result = _one(c, complete, cache, max_leak, max_length_ratio)
        if isinstance(result, str):
            tally[f"{c.source.value}: dropped, {result}"] += 1
            continue
        tally[f"{c.source.value}: kept"] += 1
        built.append(result)
    return built, tally


def _one(
    c: d.Candidate, complete: Complete, cache: Cache, max_leak: float, max_length_ratio: float
) -> d.Built | str:
    """A built record, or a short reason it was dropped."""
    extraction = None
    if c.source is not d.Source.OUTCOME:
        try:
            extraction = d.parse_extraction(c.source, cache.get_or_call(c, complete))
        except ValueError as e:
            return _reason(str(e))
    try:
        built = d.build(c, extraction, max_leak, max_length_ratio)
    except ValueError as e:
        return _reason(str(e))
    return built if built is not None else "surface cue gives the answer away"


def _reason(message: str) -> str:
    """Bucket an error message so the tally stays aggregate (no memory text)."""
    if message.startswith("extractor skipped"):
        return "extractor skipped"
    return message.split(":")[0]


def main(argv: list[str] | None = None) -> int:
    """Build the M2 eval set; print counts per split and source."""
    ap = argparse.ArgumentParser(prog="jev-build-decisions")
    ap.add_argument("export", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--base-url", default=ChatConfig.base_url)
    ap.add_argument("--model", default=ChatConfig.model)
    ap.add_argument("--test-frac", type=float, default=0.15, help="newest share of each project's records")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-leak", type=float, default=0.34, help="drop Choice items above this leak margin")
    ap.add_argument("--max-length-ratio", type=float, default=1.5, help="drop a Choice whose answer is this much longer than every alternative")
    ap.add_argument("--limit", type=int, help="only the first N records")
    ap.add_argument("--sample", type=int, help="a seeded random N of the eligible candidates (a dry run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--progress-every", type=float, default=10.0)
    args = ap.parse_args(argv)

    records = list(read_records(args.export))[: args.limit]
    cache = Cache(args.out_dir / f"extract-cache-{PROMPT_VERSION}.jsonl", PROMPT_VERSION)
    complete = chat_json(ChatConfig(base_url=args.base_url, model=args.model))
    progress = stderr_progress(args.progress_every) if args.progress else None
    built, tally = build_all(
        records, complete, cache, args.max_leak, progress=progress,
        max_length_ratio=args.max_length_ratio, sample=args.sample, seed=args.seed,
    )
    split = d.time_split(built, args.test_frac, args.val_frac)

    stats: dict[str, object] = {"records": len(records), "tally": dict(sorted(tally.items()))}
    for name, part in (("train", split.train), ("val", split.val), ("test", split.test)):
        save_items(args.out_dir / f"{name}.jsonl", part)
        stats[name] = dict(sorted(Counter(i.id.split(":")[0] for i in part).items()))
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
