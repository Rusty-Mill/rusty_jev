import math
import random

import numpy as np
import pytest

from jev_eval.metrics import Vec
from jev_eval.orders import OrderPolicy, PromptMemo, all_orders_average, average, cyclic, orderings
from jev_eval.runner import evaluate
from jev_eval.schema import Item, Kind
from jev_eval.server import ServerConfig


def choice(k: int, item_id: str = "c") -> Item:
    target = tuple(1 if i == 0 else 0 for i in range(k))
    return Item(item_id, Kind.CHOICE, "state", "q", tuple(f"opt{i}" for i in range(k)), target)


def biased_scorer(item: Item) -> Vec:
    """Depends on both option content and slot, with a different nudge per call order."""
    content = np.array([1.0 + 0.3 * int(o[3:]) for o in item.options])
    slot = np.array([2.0 ** -i for i in range(len(item.options))])
    p = content * slot
    return p / p.sum()


class Counting:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, item: Item) -> Vec:
        self.calls += 1
        return biased_scorer(item)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_all_orderings_up_to_cap(k: int) -> None:
    orders = orderings(k, cap=24, seed=0)
    assert len(orders) == math.factorial(k) == len(set(orders))


def test_cap_keeps_rotations_and_is_seeded() -> None:
    a = orderings(6, cap=24, seed=3)
    assert len(a) == len(set(a)) == 24
    assert a[:6] == cyclic(6)
    assert a == orderings(6, cap=24, seed=3)
    assert a != orderings(6, cap=24, seed=4)
    assert orderings(6, cap=3, seed=0) == cyclic(6)  # the rotations are never dropped


@pytest.mark.parametrize("k", [3, 4, 6])
def test_all_orders_average_is_permutation_invariant(k: int) -> None:
    item = choice(k)
    base = all_orders_average(item, 24, 0, PromptMemo(biased_scorer))
    rng = random.Random(1)
    for _ in range(5):
        order = list(range(k))
        rng.shuffle(order)
        shuffled = all_orders_average(item.permuted(tuple(order)), 24, 0, biased_scorer)
        restored = np.empty_like(shuffled)
        restored[order] = shuffled
        assert np.array_equal(restored, base)  # bit-identical, not just close


def test_rotations_mode_keeps_m0_behaviour_and_stays_order_dependent() -> None:
    item = choice(4)
    rot = average(item, OrderPolicy("rotations", rotations=2), biased_scorer)
    shuffled = average(item.permuted((3, 1, 0, 2)), OrderPolicy("rotations", rotations=2), biased_scorer)
    assert rot.sum() == pytest.approx(1.0)
    assert not np.allclose(shuffled[[2, 1, 3, 0]], rot)


def test_memo_scores_each_prompt_once() -> None:
    counting = Counting()
    memo = PromptMemo(counting)
    item = choice(4)
    first = all_orders_average(item, 24, 0, memo)
    assert counting.calls == memo.misses == 24 and memo.hits == 0
    again = all_orders_average(item.permuted((2, 0, 3, 1)), 24, 0, memo)
    assert counting.calls == 24 and memo.hits == 24  # a shuffle asks the same 24 prompts
    assert again[[1, 3, 0, 2]] == pytest.approx(first)
    memo(choice(4, item_id="other"))
    assert counting.calls == 25  # keyed by item id too


def test_drift_probe_is_exactly_zero_with_all_orders_and_memo() -> None:
    class Pred:
        name = "fake"

        def __init__(self) -> None:
            self._score = PromptMemo(biased_scorer)

        def predict(self, item: Item) -> Vec:
            return average(item, OrderPolicy("all"), self._score)

    items = [choice(k, f"i{k}{n}") for k in (2, 3, 4, 5) for n in range(3)]
    assert evaluate(items, Pred(), perm_probes=len(items)).perm_drift == 0.0


def test_policy_validation_and_config_tag() -> None:
    with pytest.raises(ValueError):
        OrderPolicy("random")
    assert ServerConfig().policy.tag == "rot2"
    assert ServerConfig(orders="all", order_cap=24).policy.tag == "perm24"


def test_calibrated_blend_of_all_orders_scorer_has_exactly_zero_drift() -> None:
    from jev_eval.blend import LogLinearBlend
    from jev_eval.calibrate import Calibrated

    class AllOrders:
        name = "letters"

        def __init__(self) -> None:
            self._score = PromptMemo(biased_scorer)

        def predict(self, item: Item) -> Vec:
            return average(item, OrderPolicy("all"), self._score)

    class Content:
        """Order-equivariant like the readout: each option scored on its own."""

        name = "content"

        def predict(self, item: Item) -> Vec:
            p = np.array([1.0 + np.sin(int(o[3:])) ** 2 for o in item.options])
            return p / np.sort(p).sum()

    items = [choice(k, f"i{k}{n}") for k in (2, 3, 4, 5, 7) for n in range(4)]
    blend = LogLinearBlend([Content(), AllOrders()], [0.7, 0.33])
    assert evaluate(items, blend, perm_probes=len(items)).perm_drift == 0.0
    calibrated = Calibrated(AllOrders(), items)
    assert evaluate(items, calibrated, perm_probes=len(items)).perm_drift == 0.0
