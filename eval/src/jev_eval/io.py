"""JSONL load and save for items."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from jev_eval.schema import Item


def load_items(path: Path) -> list[Item]:
    """Read one item per non-blank line; errors name the line."""
    return parse_items(path.read_text(encoding="utf-8"), str(path))


def parse_items(text: str, source: str) -> list[Item]:
    """Items from JSONL text; `source` names it in errors."""
    items: list[Item] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(Item.from_dict(json.loads(line)))
        except (KeyError, ValueError, TypeError) as e:
            raise ValueError(f"{source}:{n}: {e}") from e
    return items


def save_items(path: Path, items: Iterable[Item]) -> None:
    """Write one item per line."""
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
