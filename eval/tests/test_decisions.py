import json

import pytest

from jev_eval import decisions as d
from jev_eval.build_decisions import build_all
from jev_eval.extract import Cache, prompt_for
from jev_eval.schema import Kind


def rec(n: int, mtype: str = "decision", project: str = "p", day: int = 1, **extra: object) -> dict:
    return {"id": f"r{n}", "memory_type": mtype, "content": f"memory {n}: {MEMORY}", "project": project,
            "created_at": f"2026-11-{day:02d}T00:00:00Z", **extra}


MEMORY = "Picked a SQLite table polled by workers over Redis. Prefer the standard library for HTTP."
DECISION = json.dumps({"evidence": "SQLite table polled by workers", "situation": "Need a queue for background jobs on one small box.",
                       "question": "Which job queue?", "chosen": "SQLite table polled by workers",
                       "alternatives": ["Redis with RQ", "RabbitMQ"]})
def unique_decision(prompt: str) -> str:
    """DECISION with a question unique to the prompt's record, so dedupe keeps every record."""
    n = prompt.split("memory ")[1].split(":")[0]
    tag = " ".join(f"topic{n}{c}" for c in "abcdef")
    return json.dumps({**json.loads(DECISION), "question": f"Which job queue for {tag}?"})


PREFERENCE = json.dumps({"evidence": "Prefer the standard library for HTTP", "situation": "A new helper needs an HTTP client.",
                         "question": "Should it use the standard library?", "negated": "Should it add requests?"})


def test_eligibility_matches_m0_bar() -> None:
    assert d.eligible(rec(1))
    for bad in ({"sensitive": True}, {"category": "dialog"}, {"status": "archived"}, {"content": "  "},
                {"superseded_by": "x"}, {"record_type": "capture"}):
        assert not d.eligible({**rec(1), **bad})


def test_candidates_by_type_and_outcome() -> None:
    assert [c.source for c in d.candidates(rec(1), ["outcome"])] == [d.Source.DECISION]
    both = d.candidates(rec(1, outcome="superseded"), ["outcome"])
    assert [c.source for c in both] == [d.Source.DECISION, d.Source.OUTCOME] and both[1].outcome is False
    assert d.candidates(rec(1, outcome="done"), ["outcome"])[1].outcome is True
    assert [c.source for c in d.candidates(rec(2, "preference"), ["outcome"])] == [d.Source.PREFERENCE]
    assert d.candidates(rec(3, "fact"), ["outcome"]) == []


def test_project_falls_back_to_metadata_then_none() -> None:
    assert d.project_of({"metadata": {"project": "m"}}) == "m"
    assert d.project_of({}) == "none"


def test_parse_extraction_validates() -> None:
    e = d.parse_extraction(d.Source.DECISION, DECISION)
    assert e.options[0] == "SQLite table polled by workers" and len(e.options) == 3
    with pytest.raises(ValueError, match="alternative"):
        d.parse_extraction(d.Source.DECISION, json.dumps({**json.loads(DECISION), "alternatives": ["sqlite TABLE polled by workers"]}))
    with pytest.raises(ValueError, match="skipped"):
        d.parse_extraction(d.Source.DECISION, '{"skip": true, "reason": "no choice"}')
    with pytest.raises(ValueError, match="not JSON"):
        d.parse_extraction(d.Source.DECISION, "nope")
    with pytest.raises(ValueError, match="missing negated"):
        d.parse_extraction(d.Source.PREFERENCE, json.dumps({"evidence": "e", "situation": "s", "question": "q"}))


def test_leak_flags_situations_that_name_the_answer() -> None:
    options = ("SQLite table polled by workers", "Redis with RQ", "RabbitMQ")
    assert d.leak("Need a queue for background jobs.", options, 0) <= 0
    assert d.leak("We went with a SQLite table polled by workers.", options, 0) == pytest.approx(1.0)


def test_build_choice_shuffles_and_keeps_answer() -> None:
    c = d.candidates(rec(1), [])[0]
    built = d.build(c, d.parse_extraction(d.Source.DECISION, DECISION), max_leak=0.34)
    (item,) = built.items
    assert item.kind is Kind.CHOICE and item.options[item.label] == "SQLite table polled by workers"
    assert d.shuffle_order("decision:r1", 3) == d.shuffle_order("decision:r1", 3)


def test_build_drops_leaky_choice() -> None:
    leaky = json.dumps({**json.loads(DECISION), "situation": "Chose a SQLite table polled by workers."})
    c = d.candidates(rec(1), [])[0]
    assert d.build(c, d.parse_extraction(d.Source.DECISION, leaky), max_leak=0.34) is None


def test_build_preference_pair_and_outcome() -> None:
    pref = d.candidates(rec(2, "preference"), [])[0]
    yes, no = d.build(pref, d.parse_extraction(d.Source.PREFERENCE, PREFERENCE), 0.34).items
    assert yes.pair_id == no.pair_id and (yes.label, no.label) == (0, 1)
    out = d.candidates(rec(3, outcome="done"), ["outcome"])[1]
    (item,) = d.build(out, None, 0.34).items
    assert item.kind is Kind.NOUL and item.label == 0 and item.question == d.OUTCOME_QUESTION


def test_time_split_puts_newest_per_project_in_test_and_keeps_records_whole() -> None:
    built = []
    for n in range(10):
        c = d.Candidate(f"r{n}", d.Source.OUTCOME, "p", f"2026-11-{n + 1:02d}", "t", outcome=True)
        built.append(d.build(c, None, 0.34))
        built.append(d.Built(c, ()))  # a second candidate from the same record, no items
    split = d.time_split(built, test_frac=0.2, val_frac=0.1)
    assert [i.id for i in split.test] == ["outcome:r9", "outcome:r8"]
    assert [i.id for i in split.val] == ["outcome:r7"]
    assert len(split.train) == 7


def test_build_all_caches_and_tallies(tmp_path) -> None:
    calls: list[str] = []

    def fake(prompt: str) -> str:
        calls.append(prompt)
        return PREFERENCE if "preference" in prompt.split("\n")[0] else DECISION

    records = [rec(1, outcome="done"), rec(2, "preference"), rec(3, "fact"), rec(4, sensitive=True)]
    cache = Cache(tmp_path / "cache.jsonl", "v1")
    built, tally = build_all(records, fake, cache, 0.34)
    assert len(calls) == 2 and len(built) == 3
    assert tally == {"decision: kept": 1, "outcome: kept": 1, "preference: kept": 1}
    build_all(records, fake, Cache(tmp_path / "cache.jsonl", "v1"), 0.34)
    assert len(calls) == 2  # second run is served from the cache


def test_prompts_carry_the_memory_and_refuse_outcomes() -> None:
    c = d.candidates(rec(7), [])[0]
    assert "memory 7" in prompt_for(c) and "Leave out every requirement" in prompt_for(c)
    with pytest.raises(ValueError):
        prompt_for(d.Candidate("r", d.Source.OUTCOME, "p", "", "t", True))


def test_length_cue_drops_an_answer_much_longer_than_every_alternative() -> None:
    long = json.dumps({**json.loads(DECISION), "chosen": "A SQLite table polled by small workers with retries and backoff"})
    c = d.candidates(rec(1), [])[0]
    ex = d.parse_extraction(d.Source.DECISION, long)
    assert d.length_ratio(ex.options, 0) > 1.5
    assert d.build(c, ex, max_leak=0.34, max_length_ratio=1.5) is None
    assert d.build(c, ex, max_leak=0.34) is not None


def test_sample_takes_a_seeded_subset(tmp_path) -> None:
    records = [rec(n) for n in range(20)]
    built, _ = build_all(records, unique_decision, Cache(tmp_path / "c.jsonl", "v"), 0.34, sample=5, seed=1)
    again, _ = build_all(records, unique_decision, Cache(tmp_path / "c2.jsonl", "v"), 0.34, sample=5, seed=1)
    assert len(built) == 5 and [b.candidate.record_id for b in built] == [b.candidate.record_id for b in again]


def test_decision_prompt_forbids_strawmen_and_length_cues() -> None:
    p = prompt_for(d.candidates(rec(1), [])[0])
    assert "do nothing" in p and "length" in p and "fit one option better" in p


def test_preference_pair_needs_two_different_questions() -> None:
    with pytest.raises(ValueError, match="identical"):
        d.parse_extraction(d.Source.PREFERENCE, json.dumps({"evidence": "e", "situation": "s", "question": "Q?", "negated": "q?"}))


class Oracle:
    """A judge that knows every answer, with the given confidence."""

    name = "oracle"

    def __init__(self, p: float) -> None:
        self.p = p

    def predict(self, item):
        import numpy as np

        k = len(item.options)
        v = np.full(k, (1 - self.p) / (k - 1))
        v[item.label] = self.p
        return v


def test_judge_drops_decisions_and_preferences_answerable_cold_but_not_outcomes(tmp_path) -> None:
    def fake(prompt: str) -> str:
        return PREFERENCE if "preference" in prompt.split("\n")[0] else DECISION

    records = [rec(1, outcome="done"), rec(2, "preference")]
    built, tally = build_all(records, fake, Cache(tmp_path / "c.jsonl", "v"), 0.34, judge=Oracle(0.95), max_judge=0.8)
    assert [b.candidate.source for b in built] == [d.Source.OUTCOME]  # outcomes are never judged
    assert tally["decision: dropped, judge answers it cold"] == 1
    assert tally["preference: dropped, judge answers it cold"] == 1
    kept, _ = build_all(records, fake, Cache(tmp_path / "c.jsonl", "v"), 0.34, judge=Oracle(0.5), max_judge=0.8)
    assert len(kept) == 3


def test_all_extraction_happens_before_any_judging(tmp_path) -> None:
    log: list[str] = []

    class Logging(Oracle):
        def predict(self, item):
            log.append("judge")
            return super().predict(item)

    def fake(prompt: str) -> str:
        log.append("extract")
        return unique_decision(prompt)

    build_all([rec(n) for n in range(3)], fake, Cache(tmp_path / "c.jsonl", "v"), 0.34, judge=Logging(0.5))
    assert log == ["extract"] * 3 + ["judge"] * 3


def test_parse_extraction_needs_evidence() -> None:
    no_quote = {k: v for k, v in json.loads(DECISION).items() if k != "evidence"}
    with pytest.raises(ValueError, match="missing evidence"):
        d.parse_extraction(d.Source.DECISION, json.dumps(no_quote))


def test_build_rejects_invented_evidence() -> None:
    c = d.candidates(rec(1), [])[0]
    invented = json.dumps({**json.loads(DECISION), "evidence": "We moved every job onto Kafka streams"})
    with pytest.raises(ValueError, match="evidence not found"):
        d.build(c, d.parse_extraction(d.Source.DECISION, invented), max_leak=0.34)


def test_build_rejects_evidence_that_backs_an_alternative() -> None:
    c = d.candidates(rec(1), [])[0]
    swapped = json.dumps({**json.loads(DECISION), "chosen": "Redis with RQ", "alternatives": ["SQLite table polled by workers", "RabbitMQ"]})
    with pytest.raises(ValueError, match="backs an alternative"):
        d.build(c, d.parse_extraction(d.Source.DECISION, swapped), max_leak=0.34)


def test_grounding_tolerates_small_quote_drift() -> None:
    assert d.grounding("the SQLite table, polled by the workers", MEMORY) == 1.0
    assert d.grounding("Kafka streams everywhere", MEMORY) == 0.0
    assert d.grounding("", MEMORY) == 0.0


@pytest.mark.parametrize("options", [
    ("Batch size 4", "Batch size 8"),
    ("Pin v1.2.3", "Pin v1.3.0"),
    ("Run the nightly job on the ai box", "Run the nightly job on the remindme box"),
])
def test_too_close_flags_detail_only_options(options) -> None:
    assert d.too_close(options)


def test_too_close_passes_distinct_approaches() -> None:
    assert not d.too_close(("SQLite table polled by workers", "Redis with RQ", "RabbitMQ"))
    assert not d.too_close(("Use SQLite for storage", "Use Postgres for storage"))


def test_build_rejects_detail_only_options() -> None:
    c = d.candidates(rec(1), [])[0]
    close = json.dumps({**json.loads(DECISION), "alternatives": ["SQLite table polled by 4 workers"],
                        "chosen": "SQLite table polled by workers"})
    with pytest.raises(ValueError, match="detail"):
        d.build(c, d.parse_extraction(d.Source.DECISION, close), max_leak=0.34)


def test_dedupe_keeps_the_newest_of_same_question_per_project() -> None:
    ex = d.parse_extraction(d.Source.DECISION, DECISION)
    old, new, other = (d.candidates(rec(n, day=day, project=p), [])[0] for n, day, p in ((1, 1, "p"), (2, 5, "p"), (3, 1, "q")))
    built = [d.build(c, ex, 0.34) for c in (old, new, other)]
    kept, dropped = d.dedupe(built)
    assert [b.candidate.record_id for b in kept] == ["r2", "r3"]
    assert [b.candidate.record_id for b in dropped] == ["r1"]


def test_build_all_tallies_duplicates(tmp_path) -> None:
    built, tally = build_all([rec(1, day=1), rec(2, day=2)], lambda p: DECISION, Cache(tmp_path / "c.jsonl", "v"), 0.34)
    assert [b.candidate.record_id for b in built] == ["r2"]
    assert tally["decision: dropped, duplicate of a newer record"] == 1


def test_decision_prompt_names_skip_cases_and_asks_for_a_quote() -> None:
    p = prompt_for(d.candidates(rec(1), [])[0])
    assert "status update" in p and "button labels" in p and "verbatim quote" in p
