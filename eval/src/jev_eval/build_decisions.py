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
from collections.abc import Callable, Sequence
from pathlib import Path

from jev_eval import decisions as d
from jev_eval.extract import Cache, ChatConfig, Complete, chat_json
from jev_eval.grade import GradeCache, GraderConfig, server_complete
from jev_eval.io import save_items
from jev_eval.predictors import Predictor
from jev_eval.progress import Progress, stderr_progress, track
from jev_eval.schema import Item, Kind
from jev_eval.server import ServerConfig, ServerLetterLogprob
from jev_eval.remind_me import read_records

PROMPT_VERSION = "v5"

Grader = Callable[[Sequence[tuple[str, Item]], Progress | None], list[float]]
"""(memory, item) pairs -> one usability score per pair (see `grade`)."""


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
    judge: Predictor | None = None,
    max_judge: float = 1.0,
    grader: Grader | None = None,
    keep_frac: float = 0.5,
) -> tuple[list[d.Built], Counter[str]]:
    """Every buildable record's items, plus a tally of what was kept and why the rest was not.

    `sample` keeps a seeded random subset of the candidates (for dry runs). `judge`, when given,
    answers each decision and preference item cold (situation, question and options only); a
    record whose item it gets right with probability above `max_judge` is dropped, since the
    text alone gives the answer away. `grader`, when given, scores each decision and preference
    record for usability against its memory; only the best `keep_frac` of them are kept.
    """
    found = [c for r in records for c in d.candidates(r, outcome_fields)]
    if sample is not None and sample < len(found):
        found = sorted(random.Random(seed).sample(found, sample), key=lambda c: c.record_id)
    tally: Counter[str] = Counter()
    extracted: list[d.Built] = []
    for c in track(found, len(found), "extract", progress):
        result = _one(c, complete, cache, max_leak, max_length_ratio)
        if isinstance(result, str):
            tally[f"{c.source.value}: dropped, {result}"] += 1
        else:
            extracted.append(result)
    extracted, duplicates = d.dedupe(extracted)
    for b in duplicates:
        tally[f"{b.candidate.source.value}: dropped, duplicate of a newer record"] += 1
    if grader is not None:
        extracted = _grade(extracted, grader, keep_frac, tally, progress)
    # Judging runs as its own pass: a server that swaps models (llama-swap) would otherwise
    # reload extractor and judge on every item.
    built: list[d.Built] = []
    for b in track(extracted, len(extracted), "judge", progress if judge is not None else None):
        if judge is not None and _judged_obvious(b, judge, max_judge):
            tally[f"{b.candidate.source.value}: dropped, judge answers it cold"] += 1
            continue
        tally[f"{b.candidate.source.value}: kept"] += 1
        built.append(b)
    return built, tally


def _grade(
    built: list[d.Built], grader: Grader, keep_frac: float, tally: Counter[str], progress: Progress | None
) -> list[d.Built]:
    """Records the grader ranks in the best `keep_frac`, plus every outcome record, in input order.

    Outcome records never reach the grader: they have no extraction to check.
    """
    to_grade = [b for b in built if b.candidate.source is not d.Source.OUTCOME]
    if not to_grade:
        return built
    scores = grader([(b.candidate.text, b.items[0]) for b in to_grade], progress)
    _, low = d.select_top(to_grade, scores, keep_frac)
    for b in low:
        tally[f"{b.candidate.source.value}: dropped, grader ranks it low"] += 1
    dropped = {id(b) for b in low}
    return [b for b in built if id(b) not in dropped]


def _judged_obvious(built: d.Built, judge: Predictor, max_judge: float) -> bool:
    """True when the judge, seeing only the item, puts more than `max_judge` on the answer.

    Covers decision Choice items and both questions of a preference pair. Outcome items are
    exempt: answering them cold is the forecast they exist to measure.
    """
    if built.candidate.source is d.Source.OUTCOME:
        return False
    return any(float(judge.predict(item)[item.label]) > max_judge for item in built.items)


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


def _server_judge(base_url: str, model: str | None) -> Predictor | None:
    """A cold letter-logprob judge on the same server (2 option rotations), or None."""
    if model is None:
        return None
    return ServerLetterLogprob(ServerConfig(base_url=base_url, model=model, rotations=2))


def _server_grader(base_url: str, model: str | None, out_dir: Path) -> Grader | None:
    """The usability grader on the same server, cached in `out_dir`, or None."""
    if model is None:
        return None
    cfg = GraderConfig(base_url=base_url, model=model)
    cache = GradeCache(out_dir / "grade-cache.jsonl", f"{base_url}|{model}|top{cfg.top_logprobs}")
    complete = server_complete(cfg)
    return lambda pairs, progress: cache.score_all(pairs, complete, cfg.workers, progress)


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
    ap.add_argument("--judge-model", help="answer each Choice and preference question cold with this server model; drop records it finds obvious (outcome items are exempt)")
    ap.add_argument("--max-judge", type=float, default=0.9, help="drop when the judge gives the answer more than this")
    ap.add_argument("--grader-model", help="score each record's usability against its memory with this server model; keep the best --keep-frac (validated with the extractor model)")
    ap.add_argument("--keep-frac", type=float, default=0.5, help="share of graded records kept")
    ap.add_argument("--outcomes", action="store_true", help="also build 'did this decision hold up?' items (off: they are nearly all yes)")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--progress-every", type=float, default=10.0)
    args = ap.parse_args(argv)

    records = list(read_records(args.export))[: args.limit]
    outcome_fields = ("outcome",) if args.outcomes else ()
    cache = Cache(args.out_dir / f"extract-cache-{PROMPT_VERSION}.jsonl", PROMPT_VERSION)
    complete = chat_json(ChatConfig(base_url=args.base_url, model=args.model))
    progress = stderr_progress(args.progress_every) if args.progress else None
    built, tally = build_all(
        records, complete, cache, args.max_leak, outcome_fields=outcome_fields, progress=progress,
        max_length_ratio=args.max_length_ratio, sample=args.sample, seed=args.seed,
        judge=_server_judge(args.base_url, args.judge_model), max_judge=args.max_judge,
        grader=_server_grader(args.base_url, args.grader_model, args.out_dir), keep_frac=args.keep_frac,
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
