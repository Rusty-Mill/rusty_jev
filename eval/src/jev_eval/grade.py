"""Usability grader: a local LLM says whether an extracted item is a usable training item.

Shown the source memory next to the item with its marked answer, the model answers yes or
no; the score is P(yes) renormalised over yes and no, averaged over two phrasings. Validated
against the hand-reviewed M2 items (keep vs drop AUC 0.77 held out, vs 0.58 for the cold
judge). The model leans to "no", so select by rank (`keep_frac`), not by a fixed cutoff.
Standard library only; scores are cached per item, so reruns are free.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jev_eval.llm import LETTERS
from jev_eval.progress import Progress, track
from jev_eval.schema import Item
from jev_eval.server import parse_top_logprobs

GRADER_VERSION = "g2"
MAX_MEMORY_CHARS = 3000

CRITERIA = """A usable item must meet ALL of these:
1. The memory records a real choice: someone picked one workable approach over other workable, mutually exclusive approaches. Not recall of a name/number/version/path, not a status note, log or summary, not a suggestion nobody adopted, not a limit imposed by a platform or tool, not a pick between button labels, card ids or numbered steps.
2. The marked answer is what the memory says was actually chosen (or, for a yes/no item, the answer the memory's preference implies, with the polarity right).
3. The situation uses only facts from the memory (nothing invented, nothing contradicting the memory) and does not state or hint at the answer.
4. The options are real alternatives: not two that are both true, not rewordings of each other, not differing only by a number or id, and not unreadable or garbled.
5. The decision is not superseded or reversed, and is not still open for someone to decide."""

Complete = Callable[[str], dict[str, Any]]
"""prompt -> chat-completions response body with first-token top logprobs."""


def item_block(item: Item) -> str:
    """The item as the grader sees it: options lettered, the marked answer flagged."""
    opts = "\n".join(
        f"  {LETTERS[i]}. {o}{'   <-- marked answer' if i == item.label else ''}" for i, o in enumerate(item.options)
    )
    return f"Situation: {item.state}\nQuestion: {item.question}\nOptions:\n{opts}"


def memory_block(memory: str) -> str:
    return memory if len(memory) <= MAX_MEMORY_CHARS else memory[:MAX_MEMORY_CHARS] + " …"


def prompt_a(memory: str, item: Item) -> str:
    return f"""You check training items built automatically from a recorded decision memory. A reader will see only the situation, question and options and must guess the marked answer.

Memory:
<<<
{memory_block(memory)}
>>>

Item:
{item_block(item)}

{CRITERIA}

Is this a usable training item? Answer yes or no."""


def prompt_b(memory: str, item: Item) -> str:
    return f"""Item generated from a memory:
{item_block(item)}

The memory it was generated from:
<<<
{memory_block(memory)}
>>>

{CRITERIA}

Most automatically generated items fail at least one rule. Is this item usable as is, with no changes? Answer yes or no."""


PROMPTS = (prompt_a, prompt_b)


def p_yes(top: Sequence[dict[str, Any]]) -> float:
    """P(yes) over yes and no in a top-logprobs list; case and whitespace are ignored."""
    yes = no = 1e-9
    for entry in top:
        token = str(entry.get("token", "")).strip().lower()
        if token == "yes":
            yes += math.exp(float(entry["logprob"]))
        elif token == "no":
            no += math.exp(float(entry["logprob"]))
    return yes / (yes + no)


def grade(memory: str, item: Item, complete: Complete) -> float:
    """Mean P(yes) over the grader prompts."""
    scores = [p_yes(parse_top_logprobs(complete(p(memory, item)))) for p in PROMPTS]
    return sum(scores) / len(scores)


@dataclass(frozen=True)
class GraderConfig:
    """Grader endpoint; temperature 0 and thinking off, as for the letter baselines."""

    base_url: str = "http://localhost:8080/v1"
    model: str = "qwen3.6-35b-a3b"
    top_logprobs: int = 20
    timeout_s: float = 300.0
    workers: int = 4


def server_complete(cfg: GraderConfig) -> Complete:
    """A `Complete` that asks for one token with top logprobs."""
    import urllib.error
    import urllib.request

    def complete(prompt: str) -> dict[str, Any]:
        payload = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": cfg.top_logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            cfg.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                return json.loads(resp.read())
        except urllib.error.URLError as e:
            raise RuntimeError(f"grader request failed: {e}") from e

    return complete


def score_key(grader_id: str, memory: str, item: Item) -> str:
    """Cache key: a digest of the grader's identity and every prompt it would send.

    The prompts hold the memory and the full rendered item, so any change to the source text,
    the extracted item, its label, the prompts or the grader model gives a new key.
    """
    h = hashlib.sha256(f"{GRADER_VERSION}\0{grader_id}".encode())
    for prompt in PROMPTS:
        h.update(b"\0" + prompt(memory, item).encode())
    return h.hexdigest()


class GradeCache:
    """Append-only JSONL of scores keyed by `score_key`, so a reused output directory never
    serves a score for a different input or grader (keys from older formats never match)."""

    def __init__(self, path: Path, grader_id: str) -> None:
        self._path = path
        self._grader_id = grader_id
        self._scores: dict[str, float] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._scores[row["key"]] = float(row["score"])

    def _key(self, memory: str, item: Item) -> str:
        return score_key(self._grader_id, memory, item)

    def score_all(
        self,
        pairs: Sequence[tuple[str, Item]],
        complete: Complete,
        workers: int = 1,
        progress: Progress | None = None,
    ) -> list[float]:
        """Scores for (memory, item) pairs, in order; only uncached items reach the model.

        Each fresh score is appended to the cache as it arrives, so a crash loses nothing.
        """
        keys = [self._key(m, i) for m, i in pairs]
        todo = [(k, m, i) for k, (m, i) in zip(keys, pairs) if k not in self._scores]
        if todo:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max(workers, 1)) as pool, self._path.open("a", encoding="utf-8") as f:
                fresh = pool.map(lambda t: grade(t[1], t[2], complete), todo)
                for (key, _, item), score in zip(todo, track(fresh, len(todo), "grade", progress)):
                    f.write(json.dumps({"key": key, "id": item.id, "score": score}) + "\n")
                    f.flush()
                    self._scores[key] = score
        return [self._scores[k] for k in keys]
