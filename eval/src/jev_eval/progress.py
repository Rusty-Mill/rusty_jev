"""Progress reporting for long runs: a callback the runner calls after each prediction."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterable, Iterator
from typing import TextIO, TypeVar

Progress = Callable[[str, int, int], None]
"""Called as (stage, done, total) after each unit of work."""

T = TypeVar("T")


def track(items: Iterable[T], total: int, stage: str, progress: Progress | None) -> Iterator[T]:
    """Yield items unchanged, reporting each one to `progress` when given."""
    for done, item in enumerate(items, start=1):
        yield item
        if progress is not None:
            progress(stage, done, total)


def stderr_progress(min_interval_s: float = 5.0, out: TextIO | None = None) -> Progress:
    """A progress printer: one line per stage at most every `min_interval_s`, plus the last."""
    starts: dict[str, float] = {}
    last_print: dict[str, float] = {}

    def report(stage: str, done: int, total: int) -> None:
        now = time.monotonic()
        start = starts.setdefault(stage, now)
        previous = last_print.get(stage)
        if done < total and previous is not None and now - previous < min_interval_s:
            return
        last_print[stage] = now
        elapsed = now - start
        eta = elapsed / done * (total - done) if done else 0.0
        print(f"[{stage}] {done}/{total} ({done / total:.0%}) elapsed {elapsed:.0f}s eta {eta:.0f}s", file=out or sys.stderr, flush=True)

    return report
