import numpy as np
import pytest

from jev_eval.cli import main
from jev_eval.io import save_items
from jev_eval.metrics import Vec
from jev_eval.predictors import Prior, Uniform
from jev_eval.runner import evaluate
from jev_eval.schema import Item, Kind


def items() -> list[Item]:
    return [
        Item("c1", Kind.CHOICE, "s", "q", ("a", "b", "c"), (1, 0, 0)),
        Item("s1", Kind.SCORE, "s", "q", ("lo", "mid", "hi"), (0, 0, 1)),
        Item("n1", Kind.NOUL, "s", "is it safe?", ("yes", "no"), (1, 0), pair_id="p"),
        Item("n2", Kind.NOUL, "s", "is it risky?", ("yes", "no"), (0, 1), pair_id="p"),
    ]


class FirstOptionBias:
    name = "biased"

    def predict(self, item: Item) -> Vec:
        p = np.full(len(item.options), 0.1)
        p[0] = 1.0
        return p / p.sum()


def test_uniform_is_permutation_invariant_and_symmetric() -> None:
    r = evaluate(items(), Uniform(), perm_probes=4)
    assert r.perm_drift == pytest.approx(0.0)
    assert r.polarity_asymmetry == pytest.approx(0.0)
    assert set(r.by_kind) == {"choice", "score", "noul"}
    assert "rps" in r.by_kind["score"] and "rps" not in r.overall


def test_position_bias_is_detected() -> None:
    r = evaluate(items(), FirstOptionBias(), perm_probes=4, seed=1)
    assert r.perm_drift is not None and r.perm_drift > 0.5
    assert r.polarity_asymmetry is not None and r.polarity_asymmetry > 0.5


def test_prior_learns_option_base_rate() -> None:
    p = Prior(items()).predict(items()[2])
    assert p[0] == pytest.approx(p[1])  # yes and no each won once


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate(items() + items()[:1], Uniform())


def test_cli_prints_table(tmp_path, capsys) -> None:
    path = tmp_path / "x.jsonl"
    save_items(path, items())
    assert main([str(path), "--perm-probes", "2", "--json-out", str(tmp_path / "r.json")]) == 0
    out = capsys.readouterr().out
    assert "| all |" in out and (tmp_path / "r.json").exists()
