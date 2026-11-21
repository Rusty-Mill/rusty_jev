import math

import pytest

from jev_eval.server import parse_top_logprobs

from jev_eval import grade as g
from jev_eval.schema import Item, Kind

ITEM = Item("decision:r1", Kind.CHOICE, "Need a job queue.", "Which queue?", ("Redis", "SQLite table"), (0.0, 1.0))


def body(**tokens: float) -> dict:
    top = [{"token": t, "logprob": math.log(p)} for t, p in tokens.items()]
    return {"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}


def test_item_block_marks_only_the_answer() -> None:
    block = g.item_block(ITEM)
    assert "  A. Redis\n" in block and block.endswith("  B. SQLite table   <-- marked answer")


def test_prompts_carry_memory_item_and_criteria_and_truncate() -> None:
    for prompt in g.PROMPTS:
        text = prompt("memory text", ITEM)
        assert "memory text" in text and "Which queue?" in text and "ALL of these" in text
        assert text.rstrip().endswith("Answer yes or no.")
    assert g.memory_block("x" * 5000).endswith(" …") and len(g.memory_block("x" * 5000)) == g.MAX_MEMORY_CHARS + 2


def test_p_yes_renormalises_over_yes_and_no_ignoring_case_and_space() -> None:
    top = parse_top_logprobs(body(**{" Yes": 0.3, "no": 0.1, "Maybe": 0.5}))
    assert g.p_yes(top) == pytest.approx(0.75)
    assert g.p_yes([]) == pytest.approx(0.5)


def test_grade_averages_the_two_prompts() -> None:
    replies = iter([body(yes=0.8, no=0.2), body(yes=0.2, no=0.8)])
    assert g.grade("m", ITEM, lambda prompt: next(replies)) == pytest.approx(0.5)


def test_cache_scores_once_and_keeps_order(tmp_path) -> None:
    calls: list[str] = []

    def complete(prompt: str) -> dict:
        calls.append(prompt)
        return body(yes=0.9, no=0.1)

    other = Item("decision:r2", Kind.CHOICE, "s", "q?", ("a", "b"), (1.0, 0.0))
    cache = g.GradeCache(tmp_path / "grades.jsonl", "model-a")
    assert cache.score_all([("m", ITEM), ("m", other)], complete, workers=2) == pytest.approx([0.9, 0.9])
    assert len(calls) == 4
    again = g.GradeCache(tmp_path / "grades.jsonl", "model-a").score_all([("m", other), ("m", ITEM)], complete)
    assert again == pytest.approx([0.9, 0.9]) and len(calls) == 4


def test_cache_rescores_when_any_input_or_the_grader_changes(tmp_path) -> None:
    replies = iter([body(yes=p, no=1 - p) for p in (0.9, 0.9, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.3, 0.3)])

    def complete(prompt: str) -> dict:
        return next(replies)

    path = tmp_path / "grades.jsonl"
    relabelled = Item(ITEM.id, ITEM.kind, ITEM.state, ITEM.question, ITEM.options, (1.0, 0.0))
    reworded = Item(ITEM.id, ITEM.kind, "Need a durable job queue.", ITEM.question, ITEM.options, ITEM.target)
    assert g.GradeCache(path, "a").score_all([("m", ITEM)], complete) == pytest.approx([0.9])
    assert g.GradeCache(path, "a").score_all([("m2", ITEM)], complete) == pytest.approx([0.2])  # new memory text
    assert g.GradeCache(path, "a").score_all([("m", relabelled)], complete) == pytest.approx([0.4])  # new label
    assert g.GradeCache(path, "a").score_all([("m", reworded)], complete) == pytest.approx([0.6])  # new item text
    assert g.GradeCache(path, "b").score_all([("m", ITEM)], complete) == pytest.approx([0.3])  # new grader
    assert g.GradeCache(path, "a").score_all([("m", ITEM)], complete) == pytest.approx([0.9])  # identical: cached


def test_legacy_keys_never_match(tmp_path) -> None:
    path = tmp_path / "grades.jsonl"
    path.write_text('{"key": "g1:decision:r1", "score": 0.99}\n', encoding="utf-8")
    score = g.GradeCache(path, "a").score_all([("m", ITEM)], lambda p: body(yes=0.1, no=0.9))
    assert score == pytest.approx([0.1])
