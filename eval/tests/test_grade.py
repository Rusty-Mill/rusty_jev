import math

import pytest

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
    top = body(**{" Yes": 0.3, "no": 0.1, "Maybe": 0.5})["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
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
    cache = g.GradeCache(tmp_path / "grades.jsonl")
    assert cache.score_all([("m", ITEM), ("m", other)], complete, workers=2) == pytest.approx([0.9, 0.9])
    assert len(calls) == 4
    again = g.GradeCache(tmp_path / "grades.jsonl").score_all([("m", other), ("m", ITEM)], complete)
    assert again == pytest.approx([0.9, 0.9]) and len(calls) == 4
