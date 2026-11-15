import json
from pathlib import Path

import pytest

from jev_eval.io import load_items, save_items
from jev_eval.schema import Item, Kind


def make(kind: Kind = Kind.CHOICE, options: tuple[str, ...] = ("a", "b", "c"), target: tuple[float, ...] = (0, 1, 0), **kw) -> Item:
    return Item(id=kw.pop("id", "x"), kind=kind, state="s", question="q", options=options, target=target, **kw)


def test_label_is_argmax() -> None:
    assert make().label == 1


@pytest.mark.parametrize(
    ("kind", "options", "target"),
    [
        (Kind.NOUL, ("y", "n", "m"), (1, 0, 0)),
        (Kind.CHOICE, ("a",), (1,)),
        (Kind.SCORE, tuple("abcdefghijk"), (1,) + (0,) * 10),
        (Kind.CHOICE, ("a", "b"), (1, 0, 0)),
        (Kind.CHOICE, ("a", "b"), (0.7, 0.7)),
        (Kind.CHOICE, ("a", "b"), (1.5, -0.5)),
    ],
)
def test_invalid_items_rejected(kind: Kind, options: tuple[str, ...], target: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        make(kind, options, target)


def test_pair_id_only_on_noul() -> None:
    with pytest.raises(ValueError):
        make(pair_id="p")
    make(Kind.NOUL, ("yes", "no"), (1, 0), pair_id="p")


def test_permuted_moves_target_with_options() -> None:
    p = make().permuted((2, 0, 1))
    assert p.options == ("c", "a", "b")
    assert p.target == (0, 0, 1)
    with pytest.raises(ValueError):
        make().permuted((0, 0, 1))


def test_jsonl_round_trip(tmp_path: Path) -> None:
    items = [make(id="a"), make(Kind.SCORE, ("lo", "mid", "hi"), (0, 0.5, 0.5), id="b")]
    path = tmp_path / "x.jsonl"
    save_items(path, items)
    assert load_items(path) == items


def test_label_shorthand_and_line_errors(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    good = {"id": "a", "kind": "noul", "state": "s", "question": "q", "options": ["yes", "no"], "label": 1}
    path.write_text(json.dumps(good) + "\n\n" + json.dumps({**good, "label": 5}) + "\n")
    with pytest.raises(ValueError, match=r"x.jsonl:3"):
        load_items(path)
    path.write_text(json.dumps(good) + "\n")
    assert load_items(path)[0].target == (0.0, 1.0)
