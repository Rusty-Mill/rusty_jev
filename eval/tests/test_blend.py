import numpy as np
import pytest

from jev_eval.blend import LogLinearBlend, fit_log_linear, log_linear
from jev_eval.metrics import Vec
from jev_eval.schema import Item, Kind


def dirichlet_items(n: int, k: int, seed: int, soft: bool = False) -> tuple[list[list[Vec]], list[Vec]]:
    """Two component models; the truth is p1^0.7 · p2^0.3 / Z. Targets are sampled from it,
    or are the truth itself when `soft` (cross-entropy is then minimised exactly at the truth)."""
    rng = np.random.default_rng(seed)
    comps, targets = [], []
    for _ in range(n):
        p1, p2 = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        truth = log_linear([p1, p2], [0.7, 0.3])
        y = truth.copy() if soft else np.zeros(k)
        if not soft:
            y[rng.choice(k, p=truth)] = 1.0
        comps.append([p1, p2])
        targets.append(y)
    return comps, targets


def test_log_linear_normalises_and_reduces_to_component() -> None:
    a, b = np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.2, 0.6])
    assert log_linear([a, b], [1.0, 0.0]) == pytest.approx(a)
    assert log_linear([a, b], [0.5, 0.5]).sum() == pytest.approx(1.0)


def test_fit_recovers_known_weights_exactly_from_soft_targets() -> None:
    comps, targets = dirichlet_items(300, 4, seed=0, soft=True)
    assert fit_log_linear(comps, targets) == pytest.approx([0.7, 0.3], abs=1e-4)


def test_fit_recovers_known_weights_from_sampled_labels() -> None:
    comps, targets = dirichlet_items(4000, 4, seed=0)
    assert fit_log_linear(comps, targets) == pytest.approx([0.7, 0.3], abs=0.07)


def test_fit_recovers_a_temperature_too() -> None:
    comps, targets = dirichlet_items(300, 3, seed=1, soft=True)
    soft1 = [[np.sqrt(p1) / np.sqrt(p1).sum(), p2] for p1, p2 in comps]  # component 1 at T=2
    assert fit_log_linear(soft1, targets) == pytest.approx([1.4, 0.3], abs=1e-4)


def test_fit_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        fit_log_linear([], [])


class Fixed:
    def __init__(self, name: str, p: list[float]) -> None:
        self.name = name
        self._p = np.array(p)

    def predict(self, item: Item) -> Vec:
        return self._p


def test_blend_predictor_fit_and_name() -> None:
    held = [Item(f"i{n}", Kind.NOUL, "s", "q", ("yes", "no"), (1, 0) if n % 4 else (0, 1)) for n in range(40)]
    blend = LogLinearBlend.fit([Fixed("a", [0.6, 0.4]), Fixed("b", [0.5, 0.5])], held)
    assert blend.name.startswith("blend:a^")
    assert blend.predict(held[0])[0] == pytest.approx(0.75, abs=0.01)  # matches the 3:1 base rate


class _Fixed:
    def __init__(self, name: str, p: list[float]) -> None:
        self.name = name
        self._p = np.array(p)

    def predict(self, item: Item) -> Vec:
        return self._p


def _item() -> Item:
    return Item(id="x", kind=Kind.CHOICE, state="s", question="q", options=("a", "b"), target=(1.0, 0.0))


@pytest.mark.parametrize("bad", [[np.nan, 1.0], [-0.2, 1.2], [0.7, 0.7], [1.0]])
def test_blend_rejects_contract_breaking_components(bad: list[float]) -> None:
    blend = LogLinearBlend([_Fixed("ok", [0.5, 0.5]), _Fixed("bad", bad)], [1.0, 1.0])
    with pytest.raises(ValueError, match="component bad broke the probability contract"):
        blend.predict(_item())


def test_blend_rejects_non_finite_weights() -> None:
    with pytest.raises(ValueError, match="finite"):
        LogLinearBlend([_Fixed("a", [0.5, 0.5])], [float("nan")])
