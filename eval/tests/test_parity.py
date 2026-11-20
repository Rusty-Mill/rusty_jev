import json
from pathlib import Path

import numpy as np
import pytest

from jev_eval.parity import ARTIFACTS, RustRun, artifact_digest, check_binding, compare, load_rust, sha256_hex
from jev_eval.schema import Item, Kind


def item(id_: str, label: int = 0) -> Item:
    target = tuple(1.0 if i == label else 0.0 for i in range(3))
    return Item(id=id_, kind=Kind.CHOICE, state="s", question="q", options=("a", "b", "c"), target=target)


def python(_: Item) -> np.ndarray:
    return np.array([0.6, 0.3, 0.1])


def run(ids: tuple[str, ...], items: int | None = None, model: str = "m", sha: str = "i") -> RustRun:
    receipt = {"model_digest": model, "items_sha256": sha, "items": len(ids) if items is None else items}
    return RustRun(receipt=receipt, ids=ids, probs=tuple(python(item(i)) for i in ids))


def test_identical_predictions_pass() -> None:
    report = compare([item("x"), item("y")], python, [python(item("x")), python(item("y"))])
    assert report.max_abs_diff == 0.0
    assert report.ok(1e-6)
    assert report.nll_python == report.nll_rust


def test_small_drift_is_measured_against_tolerance() -> None:
    report = compare([item("x")], python, [np.array([0.6 + 2e-5, 0.3 - 2e-5, 0.1])])
    assert report.max_abs_diff == pytest.approx(2e-5)
    assert report.ok(1e-4)
    assert not report.ok(1e-5)


def test_choice_flip_fails_even_within_tolerance() -> None:
    report = compare([item("x")], lambda _: np.array([0.5, 0.5 - 1e-9, 0.0]), [np.array([0.5 - 1e-9, 0.5, 0.0])])
    assert report.choice_mismatches == ("x",)
    assert not report.ok(1.0)


def test_length_and_shape_mismatches_are_errors() -> None:
    with pytest.raises(ValueError, match="1 items and 0 rust rows"):
        compare([item("x")], python, [])
    with pytest.raises(ValueError, match="rust breaks the probability contract: 2 probabilities for 3 options"):
        compare([item("x")], python, [np.array([0.5, 0.5])])


@pytest.mark.parametrize(
    ("rust", "match"),
    [
        ([np.nan, 0.5, 0.5], "probability 0 is nan"),
        ([np.inf, 0.0, 0.0], "probability 0 is inf"),
        ([-0.1, 0.6, 0.5], "probability 0 is -0.1"),
        ([0.5, 0.5, 0.5], "sum to 1.5"),
    ],
)
def test_contract_breaking_rust_rows_are_rejected(rust: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        compare([item("x")], python, [np.array(rust)])


def test_contract_applies_to_python_too() -> None:
    with pytest.raises(ValueError, match="python breaks the probability contract"):
        compare([item("x")], lambda _: np.array([0.5, 0.6, 0.0]), [python(item("x"))])


def test_binding_accepts_exact_rows() -> None:
    check_binding(run(("x", "y")), [item("x"), item("y")], "m", "i")


@pytest.mark.parametrize(
    ("rust", "match"),
    [
        (run(("x", "y"), model="other"), "model digest mismatch"),
        (run(("x", "y"), sha="other"), "items file mismatch"),
        (run(("y", "x")), "not the items in file order"),
        (run(("x", "y", "z")), r"extra \['z'\]"),
        (run(("x",)), r"missing \['y'\]"),
        (run(("x", "y"), items=3), "not the items in file order"),
    ],
)
def test_binding_rejects_mismatches(rust: RustRun, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        check_binding(rust, [item("x"), item("y")], "m", "i")


def test_load_rust_requires_a_receipt_first(tmp_path: Path) -> None:
    path = tmp_path / "rust.jsonl"
    row = json.dumps({"id": "x", "probs": [1.0, 0.0]})
    path.write_text(f"{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a jev predict receipt"):
        load_rust(path)
    path.write_text(json.dumps({"receipt": {"items": 1}}) + f"\n\n{row}\n", encoding="utf-8")
    loaded = load_rust(path)
    assert loaded.ids == ("x",)
    assert loaded.receipt == {"items": 1}


def test_artifact_digest_matches_the_rust_manifest(tmp_path: Path) -> None:
    for rel in ARTIFACTS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(rel.encode())
    manifest = "".join(f"{rel}\t{sha256_hex(rel.encode())}\n" for rel in ARTIFACTS)
    assert artifact_digest(tmp_path) == sha256_hex(manifest.encode())
    assert sha256_hex(b"x") == "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"


def test_build_identity_must_be_this_clean_checkout() -> None:
    from jev_eval.parity import check_build

    check_build({"git_commit": "abc"}, "abc")
    for commit, match in [("abc-dirty", "not a clean commit"), ("unknown", "not a clean commit"), ("def", "not this checkout")]:
        with pytest.raises(ValueError, match=match):
            check_build({"git_commit": commit}, "abc")
