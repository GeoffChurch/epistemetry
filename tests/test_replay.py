"""Replaying a policy over a finished design (`epistemetry.design.replay`): every unit's outcome under every arm is
known, so a policy can be run over many orders of the units and charged what it would have spent, its calls compared
with the ones it makes on the whole design."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.design.decide import Observed, StandardErrors, StopRule, ThreeWay, ValueOfInformation
from epistemetry.design.replay import (AsksApart, Bootstrap, Design, Exact, MeanSoFar, ValueOfMoreUnits,
                                       random_orders, replay)


class _Fixed:
    """A stub policy: observes `n` units, then calls each arm's sign."""

    def __init__(self, n: int) -> None:
        self.n = n

    def next(self, seen: np.ndarray, seen_costs: np.ndarray, upcoming: np.ndarray, *,
             rng: np.random.Generator) -> int:
        return max(0, min(self.n - len(seen), len(upcoming)))

    def calls(self, seen: np.ndarray, *, population: int, rng: np.random.Generator) -> np.ndarray:
        return np.sign(seen.mean(0))


DESIGN = Design(outcomes=np.array([[-3.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]),
                costs=np.array([1.0, 2.0, 3.0, 4.0]))


def test_a_design_needs_a_positive_cost_per_unit() -> None:
    with pytest.raises(ValueError, match="cost"):
        Design(outcomes=np.zeros((3, 2)), costs=np.array([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="units"):
        Design(outcomes=np.zeros((3, 2)), costs=np.ones(4))


def test_a_policy_that_never_stops_spends_everything_and_makes_the_full_calls() -> None:
    r = replay(DESIGN, _Fixed(10), orders=random_orders(4, count=5, rng=np.random.default_rng(0)),
               rng=np.random.default_rng(1), scoring=Exact())
    assert [o.units for o in r.runs] == [4] * 5
    assert all(o.cost == 10.0 and o.wrong == 0 for o in r.runs)
    assert r.cost_fraction == 1.0 and r.wrong == 0.0 and r.any_wrong == 0.0


def test_a_policy_is_charged_its_units_in_the_order_given_and_judged_against_the_full_design() -> None:
    """Order (0, 1) sees -3 and 1 on the first arm and calls it negative, where the whole design's mean is 0, and
    calls the second arm positive, as the whole design does; order (2, 3) gets both wrong."""
    full = np.sign(DESIGN.outcomes.mean(0))
    r = replay(DESIGN, _Fixed(2), orders=[np.array([0, 1, 2, 3]), np.array([2, 3, 1, 0])],
               rng=np.random.default_rng(2), scoring=Exact())
    np.testing.assert_array_equal(r.full_calls, full)
    assert [(o.units, o.cost) for o in r.runs] == [(2, 3.0), (2, 7.0)]
    assert [o.wrong for o in r.runs] == [int(np.sum(np.sign([-1.0, 1.0]) != full)),
                                         int(np.sum(np.sign([1.0, 0.0]) != full))]
    assert r.cost_fraction == pytest.approx((3.0 + 7.0) / 20.0)


def test_orders_are_permutations_and_reproducible() -> None:
    a = random_orders(6, count=3, rng=np.random.default_rng(3))
    b = random_orders(6, count=3, rng=np.random.default_rng(3))
    assert all(sorted(o.tolist()) == list(range(6)) for o in a)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def _clear_design(n: int, effect: float) -> Design:
    rng = np.random.default_rng(4)
    return Design(outcomes=(effect + 0.3 * rng.standard_normal(n))[:, None], costs=rng.uniform(1.0, 3.0, n))


def _policy(stop: StopRule, floor: int) -> ValueOfMoreUnits:
    return ValueOfMoreUnits(belief=Bootstrap(), functionals=np.eye(1), target=ThreeWay(margin=0.1),
                            horizons=(1, 4, 16), cost=MeanSoFar(), stop=stop, floor=floor, outer=200, inner=50,
                            blocks=10, draws=2000)


def _priced(price: float) -> ValueOfInformation:
    return ValueOfInformation(price=price, margin=StandardErrors(k=1.0))


def test_the_value_policy_stops_early_on_a_clear_effect_and_calls_it_right() -> None:
    d = _clear_design(120, effect=1.0)
    r = replay(d, _policy(_priced(1e-3), floor=8), orders=random_orders(120, count=4, rng=np.random.default_rng(5)),
               rng=np.random.default_rng(6), scoring=Exact())
    assert r.wrong == 0.0
    assert all(o.units < 40 for o in r.runs)
    assert r.cost_fraction < 0.35


def test_the_value_policy_observes_its_floor_first_and_everything_under_a_rule_never_met() -> None:
    d = _clear_design(30, effect=0.05)
    free = replay(d, _policy(Observed(rules=()), floor=5), orders=random_orders(30, count=2, rng=np.random.default_rng(7)),
                  rng=np.random.default_rng(8), scoring=Exact())
    assert [o.units for o in free.runs] == [30, 30] and free.wrong == 0.0
    dear = replay(d, _policy(_priced(1e9), floor=5), orders=random_orders(30, count=2, rng=np.random.default_rng(7)),
                  rng=np.random.default_rng(8), scoring=Exact())
    assert [o.units for o in dear.runs] == [5, 5]


def test_asks_are_counted_apart_from_wrong_calls() -> None:
    """An ask is a question for the owner, not an error: a definite call that differs from the whole design's is
    wrong, an ask is counted as an ask whatever the whole design says, and a definite call where the whole design
    asks is wrong (it answered a question that turns on the rate)."""
    full = np.array([1, -1, 0, 1])
    assert AsksApart(ask=0).score(np.array([1, 0, 0, -1]), full) == (1, 2)
    assert AsksApart(ask=0).score(np.array([1, -1, 1, 1]), full) == (1, 0)
    assert Exact().score(np.array([1, 0, 0, -1]), full) == (2, 0)


def test_a_replay_reports_its_asks() -> None:
    class _Asks(_Fixed):
        def calls(self, seen: np.ndarray, *, population: int, rng: np.random.Generator) -> np.ndarray:
            return np.zeros(seen.shape[1]) if len(seen) < population else np.sign(seen.mean(0))

    r = replay(DESIGN, _Asks(2), orders=random_orders(4, count=3, rng=np.random.default_rng(9)),
               rng=np.random.default_rng(10), scoring=AsksApart(ask=0))
    assert [(o.asks, o.wrong) for o in r.runs] == [(2, 0)] * 3 and r.asks == 2.0 and r.wrong == 0.0
