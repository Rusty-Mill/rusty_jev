import numpy as np
import pytest

from jev_eval.calibrate import Calibrated, apply_temperature, fit_temperature
from jev_eval.metrics import Vec, nll
from jev_eval.schema import Item, Kind


def test_temperature_keeps_ranking_and_softens() -> None:
    p = np.array([0.7, 0.2, 0.1])
    soft = apply_temperature(p, 3.0)
    assert list(np.argsort(soft)) == list(np.argsort(p))
    assert soft.max() < p.max()
    assert apply_temperature(p, 1.0) == pytest.approx(p)
    for bad in (0.0, -1.0, 0.009, 100.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature must be in"):
            apply_temperature(p, bad)


@pytest.mark.parametrize("t", [0.01, 100.0])
def test_extreme_supported_temperatures_stay_finite(t: float) -> None:
    out = apply_temperature(np.array([1.0, 0.0, 1e-300]), t)
    assert np.all(np.isfinite(out)) and out.sum() == pytest.approx(1.0)


def test_fit_softens_overconfident_predictions() -> None:
    preds = [np.array([0.99, 0.01])] * 10
    targets = [np.array([1.0, 0.0])] * 6 + [np.array([0.0, 1.0])] * 4
    t = fit_temperature(preds, targets)
    assert t > 1.0
    fitted = [apply_temperature(p, t) for p in preds]
    assert nll(fitted, targets) < nll(preds, targets)
    assert fitted[0][0] == pytest.approx(0.6, abs=0.01)


class Overconfident:
    name = "over"

    def predict(self, item: Item) -> Vec:
        p = np.full(len(item.options), 0.001)
        p[0] = 1.0
        return p / p.sum()


def test_calibrated_wrapper() -> None:
    held = [Item(f"i{n}", Kind.NOUL, "s", "q", ("yes", "no"), (1, 0) if n % 2 else (0, 1)) for n in range(10)]
    c = Calibrated(Overconfident(), held)
    assert c.temperature > 1.0 and c.name.startswith("over+T=")
    assert 0.5 < c.predict(held[0])[0] < 0.6  # optimum is T -> inf; the search caps T at 20
    with pytest.raises(ValueError):
        Calibrated(Overconfident(), [])
