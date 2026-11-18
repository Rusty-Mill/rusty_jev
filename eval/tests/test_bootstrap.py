import numpy as np
import pytest

from jev_eval.bootstrap import item_nll, paired_bootstrap
from jev_eval.schema import Item, Kind


def test_ci_shape_and_determinism() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 0.5, 200), rng.normal(1.2, 0.5, 200)
    ci = paired_bootstrap(a, b, resamples=1000, seed=0)
    assert ci.n == 200 and ci.resamples == 1000 and ci.level == 0.95
    assert ci.lo <= ci.mean <= ci.hi
    assert ci.mean == pytest.approx(float((a - b).mean()))
    assert ci == paired_bootstrap(a, b, resamples=1000, seed=0)
    assert ci.excludes_zero()


def test_constant_difference_has_a_zero_width_ci() -> None:
    a = np.linspace(0, 1, 50)
    ci = paired_bootstrap(a + 0.25, a)
    assert (ci.lo, ci.mean, ci.hi) == pytest.approx((0.25, 0.25, 0.25))


def test_pairing_narrows_the_ci() -> None:
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 2.0, 100)
    paired = paired_bootstrap(shared + 0.1, shared)
    unpaired = paired_bootstrap(shared + 0.1, rng.permutation(shared))
    assert paired.hi - paired.lo < unpaired.hi - unpaired.lo


def test_wider_level_widens_and_bad_input_raises() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 80), rng.normal(0, 1, 80)
    narrow, wide = paired_bootstrap(a, b, level=0.5), paired_bootstrap(a, b, level=0.99)
    assert wide.lo <= narrow.lo and wide.hi >= narrow.hi
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, level=1.0)


def test_item_nll() -> None:
    items = [Item("x", Kind.NOUL, "s", "q", ("yes", "no"), (1, 0))]
    assert item_nll(items, {"x": [0.5, 0.5]}) == pytest.approx([np.log(2)])
