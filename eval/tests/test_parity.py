import json
from pathlib import Path

import numpy as np
import pytest

from jev_eval.parity import compare, load_rust
from jev_eval.schema import Item, Kind


def item(id_: str, label: int = 0) -> Item:
    target = tuple(1.0 if i == label else 0.0 for i in range(3))
    return Item(id=id_, kind=Kind.CHOICE, state="s", question="q", options=("a", "b", "c"), target=target)


def python(_: Item) -> np.ndarray:
    return np.array([0.6, 0.3, 0.1])


def test_identical_predictions_pass() -> None:
    report = compare([item("x"), item("y")], python, {"x": python(item("x")), "y": python(item("y"))})
    assert report.max_abs_diff == 0.0
    assert report.ok(1e-6)
    assert report.nll_python == report.nll_rust


def test_small_drift_is_measured_against_tolerance() -> None:
    report = compare([item("x")], python, {"x": np.array([0.6 + 2e-5, 0.3 - 2e-5, 0.1])})
    assert report.max_abs_diff == pytest.approx(2e-5)
    assert report.ok(1e-4)
    assert not report.ok(1e-5)


def test_choice_flip_fails_even_within_tolerance() -> None:
    report = compare([item("x")], lambda _: np.array([0.5, 0.5 - 1e-9, 0.0]), {"x": np.array([0.5 - 1e-9, 0.5, 0.0])})
    assert report.choice_mismatches == ("x",)
    assert not report.ok(1.0)


def test_missing_and_misshapen_predictions_are_errors() -> None:
    with pytest.raises(ValueError, match="lack 1 items"):
        compare([item("x")], python, {})
    with pytest.raises(ValueError, match="python has 3 probabilities, rust 2"):
        compare([item("x")], python, {"x": np.array([0.5, 0.5])})


def test_load_rust_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "rust.jsonl"
    row = json.dumps({"id": "x", "model": "m", "probs": [1.0, 0.0]})
    path.write_text(f"{row}\n\n", encoding="utf-8")
    assert list(load_rust(path)) == ["x"]
    path.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id x"):
        load_rust(path)
