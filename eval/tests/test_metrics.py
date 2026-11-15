import math

import numpy as np
import pytest

from jev_eval import metrics as m

A = np.array


def test_perfect_predictions() -> None:
    y = [A([1.0, 0.0]), A([0.0, 0.0, 1.0])]
    assert m.accuracy(y, y) == 1.0
    assert m.brier(y, y) == 0.0
    assert m.nll(y, y) == pytest.approx(0.0, abs=1e-9)
    assert m.ece(y, y) == 0.0
    assert m.aurc(y, y) == (0.0, 0.0)


def test_uniform_binary_values() -> None:
    p, y = [A([0.5, 0.5])], [A([1.0, 0.0])]
    assert m.brier(p, y) == pytest.approx(0.5)
    assert m.nll(p, y) == pytest.approx(math.log(2))


def test_soft_target_cross_entropy() -> None:
    p = y = [A([0.5, 0.5])]
    assert m.nll(p, y) == pytest.approx(math.log(2))


def test_rps_rewards_near_misses() -> None:
    y = [A([0.0, 0.0, 0.0, 1.0])]
    near, far = [A([0.0, 0.0, 1.0, 0.0])], [A([1.0, 0.0, 0.0, 0.0])]
    assert m.rps(near, y) < m.rps(far, y)
    assert m.rps(far, y) == pytest.approx(1.0)
    assert m.brier(near, y) == m.brier(far, y)


def test_ece_detects_overconfidence() -> None:
    preds = [A([0.99, 0.01])] * 10
    targets = [A([1.0, 0.0])] * 5 + [A([0.0, 1.0])] * 5
    assert m.ece(preds, targets) == pytest.approx(0.49)


def test_aurc_rewards_good_ranking() -> None:
    targets = [A([1.0, 0.0]), A([1.0, 0.0])]
    good = [A([0.9, 0.1]), A([0.4, 0.6])]  # confident one is right
    bad = [A([0.6, 0.4]), A([0.1, 0.9])]  # confident one is wrong
    assert m.aurc(good, targets)[1] == pytest.approx(0.0)
    assert m.aurc(bad, targets)[1] > 0.0


def test_polarity_asymmetry() -> None:
    assert m.polarity_asymmetry([(A([0.8, 0.2]), A([0.2, 0.8]))]) == pytest.approx(0.0)
    assert m.polarity_asymmetry([(A([0.8, 0.2]), A([0.8, 0.2]))]) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        m.polarity_asymmetry([])


def test_shape_and_empty_checks() -> None:
    with pytest.raises(ValueError):
        m.brier([A([0.5, 0.5])], [A([1.0, 0.0, 0.0])])
    with pytest.raises(ValueError):
        m.accuracy([], [])
