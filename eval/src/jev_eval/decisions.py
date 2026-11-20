"""M2 eval set: real decision questions built from remind-me memories.

Three sources, each a Jev question type:
- decision memories -> Choice: the situation before the call, the path taken plus the
  alternatives that were on the table; target = the path taken.
- preference memories -> a Noul polarity pair: one situation, a question the preference
  answers "yes" and its negation answering "no", linked by `pair_id`.
- decisions with a recorded outcome -> Noul: "did this decision hold up?".

This module is pure: an LLM (see `extract.py`) turns decision and preference memories
into `Extraction`s; everything here validates, guards against leakage and splits.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from jev_eval.schema import Item, Kind

YES_NO = ("yes", "no")
OUTCOME_QUESTION = "Did this decision hold up?"
MIN_ALTERNATIVES = 1
MAX_OPTIONS = 5
MIN_EVIDENCE_WORDS = 3
"""Shortest evidence quote accepted: a word or two matches almost any memory."""
NEGATORS = frozenset({"not", "no", "never", "without", "over", "against", "avoid", "skip"})
"""Words that negate the rest of their clause ("instead of" and "rather than" become "not")."""
MAX_SHARED_PREFIX = 4
"""Two options that open with this many identical words differ only in a detail."""
DUPLICATE_OVERLAP = 0.7
"""Word overlap (Jaccard) of question plus answer above which two records ask the same thing."""
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in is it its of on or that the this to "
    "use using was we were will with not no yes do does should would could".split()
)


class Source(str, enum.Enum):
    """Which kind of memory an item came from."""

    DECISION = "decision"
    PREFERENCE = "preference"
    OUTCOME = "outcome"


@dataclass(frozen=True)
class Candidate:
    """An eligible memory, with the metadata the split needs."""

    record_id: str
    source: Source
    project: str
    created_at: str
    text: str
    outcome: bool | None = None


@dataclass(frozen=True)
class Extraction:
    """What the extractor returned for one memory, after validation.

    Decision: `question`, `options` (taken path first) and `situation`.
    Preference: `question` (answered yes), `negated` (answered no) and `situation`.
    Both: `evidence`, the extractor's verbatim quote of what was chosen or preferred.
    """

    situation: str
    question: str
    options: tuple[str, ...] = ()
    negated: str = ""
    evidence: str = ""


@dataclass(frozen=True)
class Built:
    """Items from one candidate; they always land in the same split."""

    candidate: Candidate
    items: tuple[Item, ...]


def eligible(rec: Mapping[str, object]) -> bool:
    """Active, non-sensitive, non-dialog memory with content: the same bar as M0/M1."""
    content = rec.get("content")
    if not isinstance(content, str) or not content.strip():
        return False
    if rec.get("sensitive") or rec.get("deleted_at") or rec.get("superseded_by"):
        return False
    if rec.get("record_type", "memory") != "memory" or rec.get("status", "active") != "active":
        return False
    return rec.get("category") != "dialog"


def outcome_of(rec: Mapping[str, object], fields: Iterable[str]) -> bool | None:
    """True/False when the record says the decision held up or not; None when unknown.

    In the current export only top-level `outcome` carries this: "done" (carried out, never
    superseded) counts as held, "superseded" as not. `fields` are tried in order; a value may be a bool, a string such as "held"/"reverted",
    or a dict whose `held`/`outcome` key carries one of those.
    """
    for field in fields:
        value = rec.get(field)
        if isinstance(value, Mapping):
            value = value.get("held", value.get("outcome"))
        verdict = _verdict(value)
        if verdict is not None:
            return verdict
    return None


_HELD = frozenset({"done", "held", "held_up", "success", "succeeded", "good", "kept", "validated", "confirmed", "true", "yes"})
_FAILED = frozenset({"superseded", "reverted", "failed", "abandoned", "bad", "wrong", "overturned", "invalidated", "false", "no"})


def _verdict(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if not isinstance(value, str):
        return None
    word = value.strip().lower().replace(" ", "_")
    if word in _HELD:
        return True
    if word in _FAILED:
        return False
    return None


def project_of(rec: Mapping[str, object]) -> str:
    """Top-level `project`, else `metadata.project`, else "none" (one shared bucket)."""
    meta = rec.get("metadata")
    nested = meta.get("project") if isinstance(meta, Mapping) else None
    return str(rec.get("project") or nested or "none")


def candidates(rec: Mapping[str, object], outcome_fields: Iterable[str]) -> list[Candidate]:
    """Zero, one or two candidates per record: a decision can also yield an outcome item.

    A decision whose top-level outcome says it no longer holds (superseded, reverted,
    abandoned) is stale, so it yields no Choice item; it can still yield an outcome item.
    remind-me's resolve sets that outcome without `superseded_by`, so `eligible` misses it.
    """
    if not eligible(rec):
        return []
    mtype = rec.get("memory_type")
    base = {
        "record_id": str(rec["id"]),
        "project": project_of(rec),
        "created_at": str(rec.get("created_at") or ""),
        "text": str(rec["content"]).strip(),
    }
    if mtype == "preference":
        return [Candidate(source=Source.PREFERENCE, **base)]
    if mtype != "decision":
        return []
    stale = _verdict(rec.get("outcome")) is False
    found = [] if stale else [Candidate(source=Source.DECISION, **base)]
    held = outcome_of(rec, outcome_fields)
    if held is not None:
        found.append(Candidate(source=Source.OUTCOME, outcome=held, **base))
    return found


def parse_extraction(source: Source, raw: str) -> Extraction:
    """Validate the extractor's JSON for one memory; ValueError says what is wrong."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    if data.get("skip"):
        raise ValueError(f"extractor skipped: {data.get('reason', 'no reason')}")
    situation = _text(data, "situation")
    question = _text(data, "question")
    evidence = _text(data, "evidence")
    if source is Source.PREFERENCE:
        negated = _text(data, "negated")
        if negated.casefold() == question.casefold():
            raise ValueError("negated question is identical to the question")
        return Extraction(situation=situation, question=question, negated=negated, evidence=evidence)
    chosen = _text(data, "chosen")
    alternatives = data.get("alternatives")
    if not isinstance(alternatives, list) or not all(isinstance(a, str) for a in alternatives):
        raise ValueError("alternatives must be a list of strings")
    options = _dedupe([chosen, *(a.strip() for a in alternatives if a.strip())])
    if len(options) < 1 + MIN_ALTERNATIVES:
        raise ValueError("needs at least one distinct alternative")
    return Extraction(situation=situation, question=question, options=tuple(options[:MAX_OPTIONS]), evidence=evidence)


def _text(data: Mapping[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value.strip()


def _dedupe(options: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for option in options:
        key = option.casefold()
        if key not in seen:
            seen.add(key)
            kept.append(option)
    return kept


_CLAUSE = re.compile(r"[,;:!?()]|\.(?:\s|$)|\bbut\b")
_TOKEN = re.compile(r"[a-z0-9_+#.-]+")


def normalize(text: str) -> str:
    """Casefolded text with typographic quotes, dashes, contractions and whitespace unified."""
    text = text.casefold()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")):
        text = text.replace(a, b)
    text = re.sub(r"n't\b", " not", text)
    return " ".join(text.split())


def polar_words(text: str) -> tuple[set[str], set[str]]:
    """(affirmed, negated) content words. A word after a negator in the same clause is negated."""
    text = re.sub(r"\binstead of\b|\brather than\b", " not ", normalize(text))
    affirmed: set[str] = set()
    negated: set[str] = set()
    for clause in _CLAUSE.split(text):
        negating = False
        for token in (t.strip(".-") for t in _TOKEN.findall(clause)):
            if token in NEGATORS:
                negating = True
            elif token not in STOPWORDS and len(token) > 2:
                (negated if negating else affirmed).add(token)
    return affirmed, negated


def words(text: str) -> set[str]:
    """Content words, lowercased, for overlap checks."""
    tokens = (w.strip(".-") for w in re.findall(r"[a-z0-9_+#.-]+", text.lower()))
    return {w for w in tokens if w not in STOPWORDS and len(w) > 2}


def leak(situation: str, options: tuple[str, ...], answer: int) -> float:
    """How much more the situation echoes the answer than the best alternative, in [-1, 1].

    Each option's score is the share of its distinctive words (those in no other option)
    found in the situation. A clear positive margin means the situation gives the answer away.
    """
    vocab = [words(o) for o in options]
    seen = words(situation)

    def share(i: int) -> float:
        own = vocab[i] - set().union(*(v for j, v in enumerate(vocab) if j != i))
        return len(own & seen) / len(own) if own else 0.0

    best_other = max(share(i) for i in range(len(options)) if i != answer)
    return share(answer) - best_other


def is_span(evidence: str, memory: str) -> bool:
    """True when the quote is copied from the memory: each part between "..." elisions appears
    verbatim (up to case, whitespace and typography), in order. Paraphrase fails, so an
    invented quote cannot flip polarity and still pass.
    """
    quote = normalize(evidence).strip(" \"'")
    parts = [p.strip(" .,;:") for p in re.split(r"\.\.\.|\u2026", quote)]
    parts = [p for p in parts if p]
    if sum(len(p.split()) for p in parts) < MIN_EVIDENCE_WORDS:
        return False
    text, at = normalize(memory), 0
    for part in parts:
        found = text.find(part, at)
        if found < 0:
            return False
        at = found + len(part)
    return True


def support(evidence: str, options: tuple[str, ...], answer: int) -> float:
    """How much more the quote affirms the answer than the best alternative, in [-1, 1].

    Like `leak`, but only words the quote affirms count, and an answer whose distinctive
    words the quote only negates ("chose not to use Redis") scores -1.
    """
    affirmed, negated = polar_words(evidence)
    vocab = [words(o) for o in options]

    def own(i: int) -> set[str]:
        return vocab[i] - set().union(*(v for j, v in enumerate(vocab) if j != i))

    def share(i: int) -> float:
        return len(own(i) & affirmed) / len(own(i)) if own(i) else 0.0

    if own(answer) & negated and not own(answer) & affirmed:
        return -1.0
    return share(answer) - max(share(i) for i in range(len(options)) if i != answer)


def flips_polarity(evidence: str, question: str) -> bool:
    """True when the question affirms a word the quote negates, or negates one it affirms."""
    e_aff, e_neg = polar_words(evidence)
    q_aff, q_neg = polar_words(question)
    return bool(q_aff & e_neg or q_neg & e_aff)


def skeleton(option: str) -> str:
    """An option with every number, version and id masked, so detail-only variants collide."""
    return re.sub(r"\S*\d\S*", "#", option.casefold()).strip()


def too_close(options: tuple[str, ...]) -> bool:
    """True when two options differ only in numbers or ids, or open with the same words."""
    if len({skeleton(o) for o in options}) < len(options):
        return True
    split = [o.casefold().split() for o in options]
    for i, a in enumerate(split):
        for b in split[i + 1 :]:
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            if n >= MAX_SHARED_PREFIX:
                return True
    return False


def check_grounded(candidate: Candidate, extraction: Extraction) -> None:
    """Raise when the evidence is not a span of the memory or does not back the answer.

    The quote must be copied from the memory (`is_span`). For a decision it must affirm the
    chosen option at least as much as any alternative (`support`); for a preference the
    yes-question must not reverse the quote's polarity (`flips_polarity`).
    """
    if not is_span(extraction.evidence, candidate.text):
        raise ValueError("evidence not found in the memory")
    if extraction.options and support(extraction.evidence, extraction.options, 0) < 0:
        raise ValueError("evidence backs an alternative, not the answer")
    if candidate.source is Source.PREFERENCE and flips_polarity(extraction.evidence, extraction.question):
        raise ValueError("question reverses the preference")


def length_ratio(options: tuple[str, ...], answer: int) -> float:
    """Answer length in words over the longest alternative's: a cue when well above 1."""
    longest_other = max(len(o.split()) for i, o in enumerate(options) if i != answer)
    return len(options[answer].split()) / max(longest_other, 1)


def build(
    candidate: Candidate,
    extraction: Extraction | None,
    max_leak: float,
    max_length_ratio: float = float("inf"),
) -> Built | None:
    """Items for one candidate, or None when a surface cue gives the answer away.

    Cues: the situation echoes the answer (`leak`), or the answer is much longer than every
    alternative (`length_ratio`). Outcome items need no extraction.
    """
    cid = f"{candidate.source.value}:{candidate.record_id}"
    if candidate.source is Source.OUTCOME:
        target = (1.0, 0.0) if candidate.outcome else (0.0, 1.0)
        item = Item(cid, Kind.NOUL, candidate.text, OUTCOME_QUESTION, YES_NO, target)
        return Built(candidate, (item,))
    if extraction is None:
        raise ValueError(f"{cid}: {candidate.source.value} needs an extraction")
    if extraction.evidence:
        check_grounded(candidate, extraction)
    if candidate.source is Source.PREFERENCE:
        yes = Item(f"{cid}:pos", Kind.NOUL, extraction.situation, extraction.question, YES_NO, (1.0, 0.0), cid)
        no = Item(f"{cid}:neg", Kind.NOUL, extraction.situation, extraction.negated, YES_NO, (0.0, 1.0), cid)
        return Built(candidate, (yes, no))
    if leak(extraction.situation, extraction.options, 0) > max_leak:
        return None
    if length_ratio(extraction.options, 0) > max_length_ratio:
        return None
    if too_close(extraction.options):
        raise ValueError("options differ only in a detail")
    k = len(extraction.options)
    target = tuple(1.0 if i == 0 else 0.0 for i in range(k))
    item = Item(cid, Kind.CHOICE, extraction.situation, extraction.question, extraction.options, target)
    return Built(candidate, (item.permuted(shuffle_order(cid, k)),))


def shuffle_order(key: str, k: int) -> tuple[int, ...]:
    """A fixed pseudo-random option order per item, so the answer is not always first."""
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    order = list(range(k))
    random.Random(seed).shuffle(order)
    return tuple(order)


def _gist(built: Built) -> set[str]:
    """Polarity-marked content words of a record's first item: situation, question and answer.

    Negated words carry a "not:" prefix, so opposite preferences never look alike, and the
    situation is included, so one question asked in different contexts stays distinct.
    """
    item = built.items[0]
    affirmed, negated = polar_words(f"{item.state}. {item.question}. {item.options[item.label]}")
    return affirmed | {f"not:{w}" for w in negated}


def dedupe(built: Iterable[Built]) -> tuple[list[Built], list[Built]]:
    """Drop records that ask what a newer record of the same project and source already asks.

    Two records are the same question when their polarity-marked situation, question and
    answer words (`_gist`) overlap above `DUPLICATE_OVERLAP`. Outcome items are kept: their question is shared by design.
    Returns the kept and the dropped records, each in input order.
    """
    built = list(built)
    ordered = sorted(built, key=lambda b: b.candidate.created_at, reverse=True)
    seen: dict[tuple[str, Source], list[set[str]]] = defaultdict(list)
    dropped: set[int] = set()
    for b in ordered:
        if b.candidate.source is Source.OUTCOME or not b.items:
            continue
        gist = _gist(b)
        group = seen[(b.candidate.project, b.candidate.source)]
        if any(_jaccard(gist, g) > DUPLICATE_OVERLAP for g in group):
            dropped.add(id(b))
            continue
        group.append(gist)
    return [b for b in built if id(b) not in dropped], [b for b in built if id(b) in dropped]


def select_top(built: Sequence[Built], scores: Sequence[float], keep_frac: float) -> tuple[list[Built], list[Built]]:
    """Keep the best-scored `keep_frac` of graded records (rounded up).

    Selection is by rank, not a fixed cutoff, because the grader's scale drifts low.
    Ties break by input order. Returns kept and dropped, each in input order.
    """
    if len(scores) != len(built):
        raise ValueError("one score per record")
    n_keep = math.ceil(keep_frac * len(built))
    best = set(sorted(range(len(built)), key=lambda n: (-scores[n], n))[:n_keep])
    kept = [b for n, b in enumerate(built) if n in best]
    dropped = [b for n, b in enumerate(built) if n not in best]
    return kept, dropped


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


@dataclass(frozen=True)
class Split:
    """Disjoint train / validation / test item lists."""

    train: list[Item]
    val: list[Item]
    test: list[Item]


def time_split(built: Iterable[Built], test_frac: float, val_frac: float) -> Split:
    """Per project, oldest records train and the newest test, so test asks about later choices.

    All items of one record stay together (a decision's Choice and outcome items, a
    preference pair), so nothing about a test record is seen in training. Within each
    project the newest `test_frac` of records go to test and the next `val_frac` to val.
    """
    by_project: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    stamp: dict[str, str] = {}
    for b in built:
        by_project[b.candidate.project][b.candidate.record_id].extend(b.items)
        stamp[b.candidate.record_id] = b.candidate.created_at
    split = Split([], [], [])
    for project in sorted(by_project):
        records = sorted(by_project[project], key=lambda r: (stamp[r], r), reverse=True)
        n_test = round(len(records) * test_frac)
        n_val = round(len(records) * val_frac)
        for n, rid in enumerate(records):
            part = split.test if n < n_test else split.val if n < n_test + n_val else split.train
            part.extend(by_project[project][rid])
    return split
