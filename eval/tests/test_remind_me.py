import json
from pathlib import Path

from jev_eval.io import load_items
from jev_eval.remind_me import TYPES, main, stratified_split, to_item


def rec(i: int, mtype: str = "fact", **kw) -> dict[str, object]:
    return {"id": f"m{i}", "content": f"memory {i}", "memory_type": mtype, "status": "active", **kw}


def test_to_item_labels_by_type() -> None:
    item = to_item(rec(1, "decision"), 100)
    assert item is not None
    assert item.options[item.label] == TYPES["decision"]


def test_skips_unusable_records() -> None:
    for bad in (
        rec(1, "unclassified"),
        rec(1, sensitive=True),
        rec(1, superseded_by="x"),
        rec(1, deleted_at="2026-01-01"),
        rec(1, category="dialog"),
        rec(1, status="archived"),
        rec(1, record_type="entity"),
        {**rec(1), "content": "  "},
    ):
        assert to_item(bad, 100) is None


def test_truncates_long_content() -> None:
    item = to_item({**rec(1), "content": "x" * 50}, 10)
    assert item is not None and item.state == "x" * 10 + " …"


def test_split_caps_and_is_disjoint() -> None:
    items = [i for n in range(30) if (i := to_item(rec(n, "fact" if n < 20 else "decision"), 100))]
    train, test = stratified_split(items, per_type=10, test_frac=0.5, seed=0)
    assert len(train) == 10 and len(test) == 10
    assert not {i.id for i in train} & {i.id for i in test}


def test_cli_builds_files(tmp_path: Path, capsys) -> None:
    export = tmp_path / "e.jsonl"
    export.write_text("\n".join(json.dumps(rec(n, t)) for n, t in enumerate(["fact", "decision"] * 4)) + "\n")
    assert main([str(export), str(tmp_path / "out")]) == 0
    assert len(load_items(tmp_path / "out" / "test.jsonl")) == 4
    assert "train: 4" in capsys.readouterr().out
