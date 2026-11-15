import pytest

from jev_eval.classic import TfidfLogreg
from jev_eval.schema import Item, Kind

OPTS = ("decision: chosen", "fact: is")


def item(i: int, text: str, label: int, options: tuple[str, ...] = OPTS) -> Item:
    return Item(f"i{i}", Kind.CHOICE, text, "type?", options, tuple(1.0 if k == label else 0.0 for k in range(2)))


def train() -> list[Item]:
    return [item(n, f"we decided to use tool {n} because reasons", 0) for n in range(10)] + [
        item(n + 10, f"the server {n} runs on port 80", 1) for n in range(10)
    ]


def test_learns_and_follows_option_order() -> None:
    model = TfidfLogreg(train())
    p = model.predict(item(99, "we decided to switch because reasons", 0))
    assert p[0] > 0.6
    flipped = model.predict(item(99, "we decided to switch because reasons", 1, OPTS[::-1]))
    assert flipped[1] == pytest.approx(p[0])


def test_rejects_mismatched_options() -> None:
    with pytest.raises(ValueError):
        TfidfLogreg(train()).predict(item(1, "x", 0, ("a", "b")))
    with pytest.raises(ValueError):
        TfidfLogreg(train() + [item(50, "x", 0, ("a", "b"))])
