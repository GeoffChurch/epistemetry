"""Replaying a policy over a finished design (`epistemetry.design.replay`): every unit's outcome under every arm is
known, so a policy can be run over many orders of the units and charged what it would have spent, its calls compared
with the ones it makes on the whole design."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.design.decide import (ASK, AdoptKeepAsk, DrawTarget, Evidence, Observed, Recorded, StandardErrors,
                                       StopRule, ThreeWay, ValueOfInformation, recorded)
from epistemetry.design.replay import (AsksApart, Bootstrap, Design, Exact, MeanSoFar, Scoring, ValueOfMoreUnits,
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


def _policy(stop: StopRule, *, floor: int, step: int) -> ValueOfMoreUnits:
    return ValueOfMoreUnits(belief=Bootstrap(), functionals=np.eye(1), target=ThreeWay(margin=0.1),
                            horizons=(1, 4, 16), step=step, cost=MeanSoFar(), stop=stop, floor=floor, outer=200,
                            inner=50, blocks=10, draws=2000)


def _priced(price: float) -> ValueOfInformation:
    return ValueOfInformation(price=price, margin=StandardErrors(k=1.0))


def test_the_value_policy_stops_early_on_a_clear_effect_and_calls_it_right() -> None:
    d = _clear_design(120, effect=1.0)
    r = replay(d, _policy(_priced(1e-3), floor=8, step=16),
               orders=random_orders(120, count=4, rng=np.random.default_rng(5)), rng=np.random.default_rng(6),
               scoring=Exact())
    assert r.wrong == 0.0
    assert all(o.units < 40 for o in r.runs)
    assert r.cost_fraction < 0.35


def test_the_value_policy_observes_its_floor_first_and_everything_under_a_rule_never_met() -> None:
    d = _clear_design(30, effect=0.05)
    free = replay(d, _policy(Observed(rules=()), floor=5, step=16),
                  orders=random_orders(30, count=2, rng=np.random.default_rng(7)), rng=np.random.default_rng(8),
                  scoring=Exact())
    assert [o.units for o in free.runs] == [30, 30] and free.wrong == 0.0
    dear = replay(d, _policy(_priced(1e9), floor=5, step=16),
                  orders=random_orders(30, count=2, rng=np.random.default_rng(7)), rng=np.random.default_rng(8),
                  scoring=Exact())
    assert [o.units for o in dear.runs] == [5, 5]


# ---- re-deciding after each step --------------------------------------------------------------------------------

#: The replay of `_golden_case` at c1784af, before `step` existed: the policy then ran the whole horizon KG* picked
#: before deciding again. Per case: the calls on the whole design, its cost, each order's run (units, cost, calls,
#: wrong, asks) and the units each decision of each order took (0: stop).
_WHOLE_HORIZON = {
    "one": {"full": [1], "total": 71.41114324445203,
            "runs": [(5, 11.633726301208114, [-1], 1, 0), (40, 71.41114324445205, [1], 0, 0),
                     (40, 71.41114324445203, [1], 0, 0), (40, 71.41114324445203, [1], 0, 0),
                     (15, 29.692143383431038, [0], 1, 0), (40, 71.41114324445205, [1], 0, 0)],
            "takes": [[5, 0], [5, 1, 1, 16, 4, 13], [5, 4, 16, 1, 1, 1, 1, 1, 4, 1, 1, 4], [5, 16, 16, 3],
                      [5, 1, 1, 4, 4, 0], [5, 1, 4, 4, 4, 16, 6]]},
    "pair": {"full": [0], "total": 420.59091306738026,
             "runs": [(24, 257.50667261313424, [0], 0, 1), (9, 107.07118614475775, [0], 0, 1),
                      (34, 361.0699787254382, [0], 0, 1), (21, 212.7196039426541, [0], 0, 1),
                      (21, 228.82288500977376, [0], 0, 1), (13, 140.43348429127636, [0], 0, 1)],
             "takes": [[5, 1, 1, 1, 16, 0], [5, 4, 0], [5, 4, 1, 4, 4, 16, 0], [5, 16, 0], [5, 16, 0],
                       [5, 4, 4, 0]]},
    "two": {"full": [1, 0], "total": 57.7496620840067,
            "runs": [(23, 33.32269076982834, [1, 0], 0, 0), (24, 35.56616268715953, [1, 0], 0, 0),
                     (12, 17.02431267365757, [1, 0], 0, 0), (5, 7.4636333393211896, [1, -1], 1, 0),
                     (17, 25.32450959738719, [0, 0], 1, 0), (19, 26.461619901634315, [1, -1], 1, 0)],
            "takes": [[5, 1, 1, 4, 4, 1, 1, 1, 4, 1, 0], [5, 1, 1, 1, 4, 4, 4, 4, 0], [5, 1, 1, 1, 4, 0], [5, 0],
                      [5, 1, 4, 1, 4, 1, 1, 0], [5, 4, 1, 4, 1, 4, 0]]},
}


def _golden_case(name: str, *, step: int) -> tuple[Design, ValueOfMoreUnits, Scoring]:
    """Three designs of 40 units: one column (`ThreeWay`), a gain and its extra cost (`AdoptKeepAsk`, asks apart),
    and two columns observed together (`ThreeWay` on each)."""
    rng = np.random.default_rng(11)
    u = 40
    one = (np.full(u, 0.15) + 0.4 * rng.standard_normal(u))[:, None]
    c1 = rng.uniform(1.0, 3.0, u)
    gain, extra = 0.5 + 0.8 * rng.standard_normal(u), 10.0 + 2.0 * rng.standard_normal(u)
    c2 = rng.uniform(5.0, 15.0, u)
    two = np.column_stack([0.2 + 0.5 * rng.standard_normal(u), -0.1 + 0.5 * rng.standard_normal(u)])
    c3 = rng.uniform(1.0, 2.0, u)
    outcomes, costs = {"one": (one, c1), "pair": (np.column_stack([gain, extra]), c2), "two": (two, c3)}[name]
    target: DrawTarget = AdoptKeepAsk(low=0.01, high=0.1) if name == "pair" else ThreeWay(margin=0.1)
    price = {"one": 3e-3, "pair": 3e-4, "two": 2e-2}[name]
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=np.eye(outcomes.shape[1]), target=target,
                              horizons=(1, 4, 16), step=step, cost=MeanSoFar(), stop=_priced(price), floor=5,
                              outer=200, inner=50, blocks=10, draws=1000)
    scoring: Scoring = AsksApart(ask=ASK) if name == "pair" else Exact()
    return Design(outcomes=outcomes, costs=costs), policy, scoring


class _Takes:
    """Records the units each decision of each order took."""

    def __init__(self, inner: ValueOfMoreUnits) -> None:
        self.inner = inner
        self.takes: list[list[int]] = []

    def next(self, seen: np.ndarray, seen_costs: np.ndarray, upcoming: np.ndarray, *,
             rng: np.random.Generator) -> int:
        k = self.inner.next(seen, seen_costs, upcoming, rng=rng)
        if len(seen) == 0:
            self.takes.append([])
        self.takes[-1].append(k)
        return k

    def calls(self, seen: np.ndarray, *, population: int, rng: np.random.Generator) -> np.ndarray:
        return self.inner.calls(seen, population=population, rng=rng)


@pytest.mark.parametrize("name", ["one", "pair", "two"])
@pytest.mark.parametrize("step", [16, 100])
def test_a_step_as_long_as_the_longest_horizon_runs_the_whole_horizon_as_before(name: str, step: int) -> None:
    design, policy, scoring = _golden_case(name, step=step)
    spy = _Takes(policy)
    r = replay(design, spy, orders=random_orders(40, count=6, rng=np.random.default_rng(12)),
               rng=np.random.default_rng(13), scoring=scoring)
    old = _WHOLE_HORIZON[name]
    assert r.full_calls.tolist() == old["full"] and r.total_cost == old["total"]
    assert [(o.units, o.cost, o.calls.tolist(), o.wrong, o.asks) for o in r.runs] == old["runs"]
    assert spy.takes == old["takes"]


class _Labels:
    """A stop rule that records which valuations each reading saw, then defers to `inner`."""

    def __init__(self, inner: StopRule) -> None:
        self.inner = inner
        self.seen: list[set[str]] = []
        self.readings: list[dict[str, float]] = []

    def reading(self, e: Evidence) -> dict[str, float]:
        self.seen.append({v.label for v in e.valuations})
        self.readings.append(self.inner.reading(e))
        return self.readings[-1]

    def met_reading(self, r: Recorded) -> bool:
        return self.inner.met_reading(r)

    def record(self) -> dict[str, object]:
        return self.inner.record()


def test_a_step_of_one_decides_again_after_every_unit_and_its_stop_reads_every_horizon() -> None:
    """KG*'s standard policy: value every horizon, measure one unit, decide again. The stop still weighs the value of
    every horizon, so it does not stop merely because one more unit is not worth its cost while more units are."""
    design, _, _ = _golden_case("one", step=1)
    price = 3e-3
    stop = _Labels(_priced(price))
    spy = _Takes(_policy(stop, floor=5, step=1))
    replay(design, spy, orders=random_orders(40, count=3, rng=np.random.default_rng(12)),
           rng=np.random.default_rng(13), scoring=Exact())
    assert all(t[0] == 5 and set(t[1:]) <= {0, 1} for t in spy.takes)
    menus = [{f"+{min(h, left)}" for h in (1, 4, 16)} for left in range(1, 36)]     # each horizon, capped
    assert all(labels in menus for labels in stop.seen)
    assert len(stop.seen) == sum(len(t) - 1 for t in spy.takes) > 3 * 4     # every decision past the floor read it
    one_not_worth_it = [r for r in stop.readings
                        if r["value_per_cost[+1]"] + r["value_per_cost_se[+1]"] < price and
                        not stop.met_reading(recorded(r))]
    assert one_not_worth_it                                    # a longer horizon kept it going


def test_a_step_between_takes_at_most_that_many_units_a_decision() -> None:
    design, policy, scoring = _golden_case("two", step=4)
    spy = _Takes(policy)
    replay(design, spy, orders=random_orders(40, count=6, rng=np.random.default_rng(12)),
           rng=np.random.default_rng(13), scoring=scoring)
    assert all(t[0] == 5 and max(t[1:]) <= 4 for t in spy.takes if len(t) > 1)
    assert any(4 in t[1:] for t in spy.takes)


def test_a_step_must_be_at_least_one_unit() -> None:
    with pytest.raises(ValueError, match="step"):
        _policy(_priced(1e-3), floor=5, step=0)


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
