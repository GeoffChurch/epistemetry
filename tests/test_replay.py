"""Replaying a policy over a finished screen (`epistemetry.design.replay`): every unit's outcome under every arm is
known, so a policy can be run over many orders of the units and charged what it would have spent, each arm on its own
prefix of the order, its calls compared with the ones it makes on the whole design."""
from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

from epistemetry.design.decide import (ASK, KEEP, AdoptKeepAsk, AdoptKeepAskByStake, Evidence, Observed, Priced,
                                       Recorded, StandardErrors, StopRule, ThreeWay, Valuation, ValueOfInformation,
                                       recorded)
from epistemetry.design.replay import AsksApart, Design, Exact, Order, Replay, Scoring, Truth, random_orders, replay
from epistemetry.design.screen import (Bootstrap, CALLS, Decision, DropRule, Judgment, MeanSoFar, NEXT, NoVeto,
                                       Policy, Prefix, ProportionalTo, STOP, SameTarget, Seen, Step, TRUTH,
                                       ValueOfMoreUnits, VetoBelow, stream)
from epistemetry.stats.records import revive
from epistemetry.stats.urn import FinitePopulation


def _identity(c: int) -> tuple[tuple[float, ...], ...]:
    """The functionals that read each of c outcome columns as it is."""
    return tuple(tuple(float(x) for x in row) for row in np.eye(c))


def _one_arm(outcomes: np.ndarray, costs: np.ndarray) -> Design:
    """A screen whose columns are observed together, as every screen was before arms could stop on their own: one
    arm, its outcome every column, its cost each unit's, no base to pay."""
    return Design(outcomes=outcomes[:, None, :], costs=costs[:, None], base_costs=np.zeros(len(costs)), covariates={})


class _Fixed:
    """A stub policy: observes `n` units on every live arm, then calls each column's sign, arm by arm."""

    covariates: frozenset[str] = frozenset()

    def __init__(self, n: int) -> None:
        self.n = n

    def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgment:
        k = min(self.n - len(seen.base), len(seen.upcoming))
        return Judgment.unjudged(Step(units=k, arms=seen.live) if k > 0 else STOP)

    def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
        return np.stack([np.sign(a.outcomes.mean(0)) for a in seen.arms])


def _replay(design: Design, policy: Policy, *,
            orders: Sequence[Order] | Sequence[np.ndarray] | Sequence[tuple[int, ...]],
            seed: tuple[int, ...], scoring: Scoring, drop: DropRule) -> Replay:
    """`replay` on these orders' units, its truth seeded `(*seed, 0)` and order i `(*seed, 1, i)`."""
    units = [o.units if isinstance(o, Order) else tuple(int(x) for x in o) for o in orders]
    t = Truth.of(design, policy, seed=(*seed, 0), drop=drop)
    return replay(design, policy, orders=[Order(units=u, seed=(*seed, 1, i)) for i, u in enumerate(units)],
                  truth=t, scoring=scoring)


DESIGN = _one_arm(np.array([[-3.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]), np.array([1.0, 2.0, 3.0, 4.0]))


def test_a_design_needs_a_positive_cost_per_unit_and_arm_and_a_base_cost_that_may_be_zero() -> None:
    with pytest.raises(ValueError, match="cost on a unit"):
        Design(outcomes=np.zeros((3, 2, 1)), costs=np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]),
               base_costs=np.zeros(3), covariates={})
    with pytest.raises(ValueError, match="unit and arm"):
        Design(outcomes=np.zeros((3, 2, 1)), costs=np.ones(3), base_costs=np.zeros(3), covariates={})
    with pytest.raises(ValueError, match="base cost"):
        Design(outcomes=np.zeros((3, 2, 1)), costs=np.ones((3, 2)), base_costs=np.array([0.0, -1.0, 0.0]),
               covariates={})
    with pytest.raises(ValueError, match="base cost"):
        Design(outcomes=np.zeros((3, 2, 1)), costs=np.ones((3, 2)), base_costs=np.zeros(4), covariates={})
    with pytest.raises(ValueError, match="by columns"):
        Design(outcomes=np.zeros((3, 2)), costs=np.ones((3, 2)), base_costs=np.zeros(3), covariates={})
    Design(outcomes=np.zeros((3, 2, 1)), costs=np.ones((3, 2)), base_costs=np.zeros(3),
           covariates={})                                                       # its base already run


def test_a_step_names_its_arms_or_is_the_stop() -> None:
    with pytest.raises(ValueError, match="at least one unit"):
        Step(units=0, arms=frozenset({0}))
    with pytest.raises(ValueError, match="no units"):
        Step(units=2, arms=frozenset())
    assert STOP == Step(units=0, arms=frozenset())


def test_a_policy_that_never_stops_spends_everything_and_makes_the_full_calls() -> None:
    r = _replay(DESIGN, _Fixed(10), orders=random_orders(4, count=5, seed=(0,)),
               seed=(1,), scoring=Exact(), drop=NoVeto())
    assert [o.units for o in r.runs] == [4] * 5 and all(o.arm_units == (4,) for o in r.runs)
    assert all(o.cost == 10.0 and o.wrong == 0 for o in r.runs)
    assert r.cost_fraction == 1.0 and r.wrong == 0.0 and r.any_wrong == 0.0


def test_a_policy_is_charged_its_units_in_the_order_given_and_judged_against_the_full_design() -> None:
    """Order (0, 1) sees -3 and 1 in the first column and calls it negative, where the whole design's mean is 0, and
    calls the second column positive, as the whole design does; order (2, 3) gets both wrong."""
    full = np.sign(DESIGN.outcomes.mean(0))
    r = _replay(DESIGN, _Fixed(2), orders=[np.array([0, 1, 2, 3]), np.array([2, 3, 1, 0])],
               seed=(2,), scoring=Exact(), drop=NoVeto())
    np.testing.assert_array_equal(r.truth.calls, full)
    assert [(o.units, o.cost) for o in r.runs] == [(2, 3.0), (2, 7.0)]
    assert [o.wrong for o in r.runs] == [int(np.sum(np.sign([[-1.0, 1.0]]) != full)),
                                         int(np.sum(np.sign([[1.0, 0.0]]) != full))]
    assert r.cost_fraction == pytest.approx((3.0 + 7.0) / 20.0)


def test_orders_are_permutations_and_reproducible() -> None:
    a = random_orders(6, count=3, seed=(3,))
    assert a == random_orders(6, count=3, seed=(3,))
    assert a != random_orders(6, count=3, seed=(4,))
    assert all(sorted(o.units) == list(range(6)) for o in a)
    assert [o.seed for o in a] == [(3, 0), (3, 1), (3, 2)]                # each order its own seed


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
        def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
            if len(seen.base) < seen.population:
                return np.zeros((len(seen.arms), 2))
            return super().calls(seen, rng=rng)

    r = _replay(DESIGN, _Asks(2), orders=random_orders(4, count=3, seed=(9,)),
               seed=(10,), scoring=AsksApart(ask=0), drop=NoVeto())
    assert [(o.asks, o.wrong) for o in r.runs] == [(2, 0)] * 3 and r.asks == 2.0 and r.wrong == 0.0


# ---- arms on prefixes of the one order ----------------------------------------------------------------------------

#: An outcome no policy may be shown: the replay puts it where an arm was dropped before it.
SENTINEL = 999.0


class _Script:
    """A stub policy that takes `steps` in turn and then stops, recording what it is shown in each run; its calls are
    each arm's mean outcome's sign."""

    covariates: frozenset[str] = frozenset()

    def __init__(self, steps: list[Step]) -> None:
        self.steps = steps
        self.shown: list[Seen] = []
        self.full: Seen | None = None

    def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgment:
        self.shown.append(seen)
        return Judgment.unjudged(self.steps.pop(0) if self.steps else STOP)

    def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
        if self.full is None:
            self.full = seen
        else:
            self.shown.append(seen)
        return np.stack([np.sign(a.outcomes.mean(0)) for a in seen.arms])


def _two_arms(*, dropped_from: int) -> Design:
    """Six units, two arms of one column against a base: arm 0 costs 1 a unit, arm 1 costs 10 and shows `SENTINEL`
    from unit `dropped_from` on, and the base costs 100."""
    arm1 = np.where(np.arange(6) < dropped_from, -2.0, SENTINEL)
    return Design(outcomes=np.stack([np.arange(1.0, 7.0), arm1], 1)[:, :, None],
                  costs=np.column_stack([np.ones(6), np.full(6, 10.0)]), base_costs=np.full(6, 100.0), covariates={})


def test_a_dropped_arm_is_never_observed_or_charged_again() -> None:
    """Arm 1 is dropped after two units: its later outcomes are never shown to the policy (in a decision or in its
    calls), it pays for two units, the base for every unit any arm observed, and its call is made from its two."""
    policy = _Script([Step(units=2, arms=frozenset({0, 1})), Step(units=3, arms=frozenset({0}))])
    r = _replay(_two_arms(dropped_from=2), policy, orders=[np.arange(6)], seed=(0,),
               scoring=Exact(), drop=NoVeto())
    run = r.runs[0]
    assert run.units == 5 and run.arm_units == (5, 2) and run.vetoed == frozenset()
    assert run.cost == 5 * 1.0 + 2 * 10.0 + 5 * 100.0
    assert r.total_cost == 6 * 1.0 + 6 * 10.0 + 6 * 100.0
    assert not any(np.any(a.outcomes == SENTINEL) for s in policy.shown for a in s.arms)
    assert [s.live for s in policy.shown[:3]] == [frozenset({0, 1}), frozenset({0, 1}), frozenset({0})]
    last = policy.shown[2]
    assert [len(a.outcomes) for a in last.arms] == [5, 2] and len(last.base) == 5 and len(last.upcoming) == 1
    np.testing.assert_array_equal(last.arms[1].units, [0, 1])
    np.testing.assert_array_equal(run.calls, [[1.0], [-1.0]])
    assert policy.full is not None and len(policy.full.arms[1].outcomes) == 6           # the truth reads it all


def test_a_step_cannot_bring_back_a_dropped_arm() -> None:
    policy = _Script([Step(units=2, arms=frozenset({0, 1})), Step(units=1, arms=frozenset({0})),
                      Step(units=1, arms=frozenset({0, 1}))])
    with pytest.raises(ValueError, match="live"):
        _replay(_two_arms(dropped_from=2), policy, orders=[np.arange(6)], seed=(0,),
               scoring=Exact(), drop=NoVeto())


def test_a_step_cannot_run_past_the_units_left() -> None:
    policy = _Script([Step(units=4, arms=frozenset({0, 1})), Step(units=3, arms=frozenset({0}))])
    with pytest.raises(ValueError, match="units left"):
        _replay(_two_arms(dropped_from=6), policy, orders=[np.arange(6)], seed=(0,),
               scoring=Exact(), drop=NoVeto())


# ---- the drop rule -----------------------------------------------------------------------------------------------

def test_the_veto_reads_its_own_column_strictly_below_its_threshold() -> None:
    veto = VetoBelow(threshold=-0.1, column=0, call=KEEP)
    assert veto.verdict(np.array([-0.2, 5.0])) == KEEP
    assert veto.verdict(np.array([0.0, -5.0])) is None
    assert veto.verdict(np.array([-0.1, 0.0])) is None
    assert VetoBelow(threshold=-0.1, column=1, call=KEEP).verdict(np.array([0.0, -5.0])) == KEEP
    assert VetoBelow(threshold=-0.1, column=1, call=KEEP).verdict(np.array([-5.0, 0.0])) is None
    assert NoVeto().verdict(np.array([-1e9])) is None
    with pytest.raises(ValueError, match="threshold"):
        VetoBelow(threshold=float("nan"), column=0, call=KEEP)


def test_the_veto_drops_an_arm_at_once_inside_a_step_and_calls_it_keep() -> None:
    """seqscreen's veto: arm 1's gain falls below -0.1 on the order's third unit, inside a step of five. It is
    dropped there, never shown or charged a unit after, and called KEEP whatever the policy would have called it;
    arm 0 runs the step out. On the whole design the veto calls it KEEP too."""
    outcomes = np.zeros((6, 2, 2))
    outcomes[:, 0, 0] = 1.0
    outcomes[:, 1, 0] = [2.0, 2.0, -0.5, SENTINEL, SENTINEL, SENTINEL]
    design = Design(outcomes=outcomes, costs=np.column_stack([np.ones(6), np.full(6, 10.0)]),
                    base_costs=np.zeros(6), covariates={})
    policy = _Script([Step(units=5, arms=frozenset({0, 1}))])
    r = _replay(design, policy, orders=[np.arange(6)], seed=(0,), scoring=Exact(),
               drop=VetoBelow(threshold=-0.1, column=0, call=KEEP))
    run = r.runs[0]
    assert run.arm_units == (5, 3) and run.vetoed == frozenset({1}) and run.cost == 5 * 1.0 + 3 * 10.0
    assert policy.shown[1].live == frozenset({0})
    assert not any(np.any(a.outcomes == SENTINEL) for s in policy.shown for a in s.arms)
    np.testing.assert_array_equal(run.calls, [[1, 0], [KEEP, KEEP]])
    np.testing.assert_array_equal(r.truth.calls, [[1, 0], [KEEP, KEEP]])
    assert run.wrong == 0


# ---- the value policy --------------------------------------------------------------------------------------------

def _clear_design(n: int, effect: float) -> Design:
    rng = np.random.default_rng(4)
    return _one_arm((effect + 0.3 * rng.standard_normal(n))[:, None], rng.uniform(1.0, 3.0, n))


def _policy(stop: StopRule, *, price: float, floor: int, step: int) -> ValueOfMoreUnits:
    return ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(1),
                            target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=price)),
                            horizons=(1, 4, 16), step=step, cost=MeanSoFar(), stop=stop, floor=floor,
                            outer=20,
                            inner=50, replicates=10, draws=2000)


#: The value-of-information stop, at whatever price its policy's target states.
VALUE_STOP = ValueOfInformation(margin=StandardErrors(k=1.0))


def test_the_value_policy_stops_early_on_a_clear_effect_and_calls_it_right() -> None:
    d = _clear_design(120, effect=1.0)
    r = _replay(d, _policy(VALUE_STOP, price=1e-3, floor=8, step=16),
               orders=random_orders(120, count=4, seed=(5,)), seed=(6,),
               scoring=Exact(), drop=NoVeto())
    assert r.wrong == 0.0
    assert all(o.units < 40 for o in r.runs)
    assert r.cost_fraction < 0.35


def test_the_value_policy_observes_its_floor_first_and_everything_under_a_rule_never_met() -> None:
    d = _clear_design(30, effect=0.05)
    free = _replay(d, _policy(Observed(rules=()), price=1e-3, floor=5, step=16),
                  orders=random_orders(30, count=2, seed=(7,)), seed=(8,),
                  scoring=Exact(), drop=NoVeto())
    assert [o.units for o in free.runs] == [30, 30] and free.wrong == 0.0
    dear = _replay(d, _policy(VALUE_STOP, price=1e9, floor=5, step=16),
                  orders=random_orders(30, count=2, seed=(7,)), seed=(8,),
                  scoring=Exact(), drop=NoVeto())
    assert [o.units for o in dear.runs] == [5, 5]


# ---- re-deciding after each step --------------------------------------------------------------------------------

class _OldRun(NamedTuple):
    units: int
    cost: float
    calls: list[int]
    wrong: int
    asks: int


@dataclass(frozen=True)
class _Old:
    """A whole-horizon replay: the calls on the whole design, its cost, each order's run and the units each decision of
    each order took (0: stop)."""

    full: list[int]
    total: float
    runs: list[_OldRun]
    takes: list[list[int]]


#: The replay of `_golden_case` with seeded streams (2026-10-18), stepping the longest horizon: every decision runs the
#: whole horizon KG* picked, as the policy did before `step` existed and before arms could stop on their own. Re-pinned
#: from c1784af's threaded-stream values when draws became keyed by seed and place; the change was checked
#: statistically, not by eye: over 1,000 orders a case, every summary rate (cost fraction, units, wrong calls, asks)
#: moved by less than 2 standard errors of the difference (the largest |z| 1.68). Re-pinned again (2026-11-11) when
#: values' standard errors came from independent replicates instead of batch means over one set of outer draws, checked
#: the same way: the largest |z| 1.09 (1.58 paired by order), the units up slightly where a wider standard error stops
#: later.
_WHOLE_HORIZON = {
    "one": _Old(full=[1], total=71.41114324445203,
                runs=[_OldRun(5, 8.278924551609306, [1], 0, 0), _OldRun(40, 71.41114324445203, [1], 0, 0),
                      _OldRun(40, 71.41114324445205, [1], 0, 0), _OldRun(27, 49.079888427365404, [0], 1, 0),
                      _OldRun(5, 6.793506709588247, [1], 0, 0), _OldRun(13, 24.287075972756927, [1], 0, 0)],
                takes=[[5, 0], [5, 4, 1, 4, 1, 4, 16, 1, 1, 1, 2], [5, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 13],
                       [5, 1, 1, 4, 16, 0], [5, 0], [5, 4, 4, 0]]),
    "pair": _Old(full=[0], total=420.59091306738026,
                 runs=[_OldRun(21, 217.2915415095541, [0], 0, 1), _OldRun(32, 342.0825026225169, [0], 0, 1),
                       _OldRun(5, 55.01998857081321, [0], 0, 1), _OldRun(5, 56.3675191247333, [0], 0, 1),
                       _OldRun(21, 225.4758309638829, [0], 0, 1), _OldRun(5, 62.37115022305582, [0], 0, 1)],
                 takes=[[5, 16, 0], [5, 1, 1, 1, 4, 4, 16, 0], [5, 0], [5, 0], [5, 16, 0], [5, 0]]),
    "two": _Old(full=[1, 0], total=57.7496620840067,
                runs=[_OldRun(9, 13.918726016141592, [1, 1], 1, 0), _OldRun(12, 16.059048359083256, [0, 1], 2, 0),
                      _OldRun(19, 28.90131067862907, [1, 0], 0, 0), _OldRun(10, 15.543941321520435, [1, 1], 1, 0),
                      _OldRun(11, 15.810293870755464, [1, 0], 0, 0), _OldRun(8, 10.713526118723482, [1, 0], 0, 0)],
                takes=[[5, 1, 1, 1, 1, 0], [5, 1, 1, 1, 4, 0], [5, 1, 1, 4, 1, 1, 1, 1, 4, 0], [5, 1, 1, 1, 1, 1, 0],
                       [5, 1, 1, 4, 0], [5, 1, 1, 1, 0]]),
}


def _golden_case(name: str, *, step: int) -> tuple[Design, ValueOfMoreUnits, Scoring]:
    """Three one-arm screens of 40 units: one column (`ThreeWay`), a gain and its extra cost (`AdoptKeepAsk`, asks
    apart), and two columns observed together (`ThreeWay` on each)."""
    rng = np.random.default_rng(11)
    u = 40
    one = (np.full(u, 0.15) + 0.4 * rng.standard_normal(u))[:, None]
    c1 = rng.uniform(1.0, 3.0, u)
    gain, extra = 0.5 + 0.8 * rng.standard_normal(u), 10.0 + 2.0 * rng.standard_normal(u)
    c2 = rng.uniform(5.0, 15.0, u)
    two = np.column_stack([0.2 + 0.5 * rng.standard_normal(u), -0.1 + 0.5 * rng.standard_normal(u)])
    c3 = rng.uniform(1.0, 2.0, u)
    outcomes, costs = {"one": (one, c1), "pair": (np.column_stack([gain, extra]), c2), "two": (two, c3)}[name]
    price = {"one": 3e-3, "pair": 3e-4, "two": 2e-2}[name]
    target = Priced(target=AdoptKeepAsk(low=0.01, high=0.1) if name == "pair" else ThreeWay(margin=0.1), price=price)
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(outcomes.shape[1]),
                              target=SameTarget(target=target), horizons=(1, 4, 16), step=step, cost=MeanSoFar(),
                              stop=VALUE_STOP, floor=5,
                              outer=20, inner=50, replicates=10, draws=1000)
    scoring: Scoring = AsksApart(ask=ASK) if name == "pair" else Exact()
    return _one_arm(outcomes, costs), policy, scoring


class _Takes:
    """Records the steps of each order's decisions."""

    def __init__(self, inner: ValueOfMoreUnits) -> None:
        self.inner = inner
        self.steps: list[list[Step]] = []

    @property
    def covariates(self) -> frozenset[str]:
        return self.inner.covariates

    @property
    def takes(self) -> list[list[int]]:
        return [[s.units for s in order] for order in self.steps]

    def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgment:
        j = self.inner.next(seen, rng=rng)
        if len(seen.base) == 0:
            self.steps.append([])
        self.steps[-1].append(j.step)
        return j

    def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
        return self.inner.calls(seen, rng=rng)


@pytest.mark.parametrize("name", ["one", "pair", "two"])
@pytest.mark.parametrize("step", [16, 100])
def test_a_one_arm_screen_stepping_the_longest_horizon_replays_the_whole_horizon_policy(name: str, step: int) -> None:
    """Stepping at least the longest horizon (16, or 100) runs each chosen horizon whole: the same decisions, units,
    costs, calls and summaries on the same orders, pinned (`_WHOLE_HORIZON`)."""
    design, policy, scoring = _golden_case(name, step=step)
    spy = _Takes(policy)
    r = _replay(design, spy, orders=random_orders(40, count=6, seed=(12,)),
               seed=(13,), scoring=scoring, drop=NoVeto())
    old = _WHOLE_HORIZON[name]
    assert r.truth.calls.tolist() == [old.full] and r.total_cost == old.total
    assert [(o.units, o.cost, o.calls.tolist(), o.wrong, o.asks) for o in r.runs] == [
        (x.units, x.cost, [x.calls], x.wrong, x.asks) for x in old.runs]
    assert spy.takes == old.takes
    assert r.cost_fraction == float(np.mean([x.cost for x in old.runs]) / old.total)
    assert r.wrong == float(np.mean([x.wrong for x in old.runs]))
    assert r.asks == float(np.mean([x.asks for x in old.runs]))


class _Readings:
    """A stop rule that records each reading's valuations and reading, then defers to `inner`."""

    def __init__(self, inner: StopRule) -> None:
        self.inner = inner
        self.valuations: list[tuple[Valuation, ...]] = []
        self.readings: list[dict[str, float]] = []

    def reading(self, e: Evidence) -> dict[str, float]:
        self.valuations.append(e.valuations)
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
    stop = _Readings(VALUE_STOP)
    spy = _Takes(_policy(stop, price=price, floor=5, step=1))
    _replay(design, spy, orders=random_orders(40, count=3, seed=(12,)),
           seed=(13,), scoring=Exact(), drop=NoVeto())
    assert all(t[0] == 5 and set(t[1:]) <= {0, 1} for t in spy.takes)
    menus = [{f"+{min(h, left)}" for h in (1, 4, 16)} for left in range(1, 36)]     # each horizon, capped
    assert all({v.label for v in vals} in menus for vals in stop.valuations)
    assert len(stop.readings) == sum(len(t) - 1 for t in spy.takes) > 3 * 4  # every decision past the floor read it
    one_not_worth_it = [r for r in stop.readings
                        if r["value_per_cost[+1]"] + r["value_per_cost_se[+1]"] < price and
                        not stop.met_reading(recorded(r))]
    assert one_not_worth_it                                    # a longer horizon kept it going


def test_a_step_between_takes_at_most_that_many_units_a_decision() -> None:
    design, policy, scoring = _golden_case("two", step=4)
    spy = _Takes(policy)
    _replay(design, spy, orders=random_orders(40, count=6, seed=(12,)),
           seed=(13,), scoring=scoring, drop=NoVeto())
    assert all(t[0] == 5 and max(t[1:]) <= 4 for t in spy.takes if len(t) > 1)
    assert any(4 in t[1:] for t in spy.takes)


def test_a_step_must_be_at_least_one_unit() -> None:
    with pytest.raises(ValueError, match="step"):
        _policy(VALUE_STOP, price=1e-3, floor=5, step=0)


# ---- per-arm continuation ---------------------------------------------------------------------------------------

def _arms(effects: list[float], noise: list[float], *, u: int, seed: int) -> np.ndarray:
    """(u, k, 1) outcomes: arm j's are effects[j] plus noise[j] standard normal noise."""
    rng = np.random.default_rng(seed)
    return (np.array(effects) + np.array(noise) * rng.standard_normal((u, len(effects))))[:, :, None]


def _per_arm(stop: StopRule, *, price: float, step: int, cost: MeanSoFar | _Recording) -> ValueOfMoreUnits:
    return ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(1),
                            target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=price)),
                            horizons=(1, 4, 16), step=step, cost=cost, stop=stop, floor=5, outer=20, inner=50,
                            replicates=10, draws=1000)


def test_a_settled_arm_stops_by_itself_while_an_unsettled_one_goes_on() -> None:
    """Three arms against one base: one clearly better than the margin, one clearly worse, one near it. Each goes on
    while its own value is worth its own cost; the settled two are worth nothing more and stop at the floor's
    first decision, with no confidence threshold anywhere, and the screen costs less than running every arm as far
    as the unsettled one went."""
    u = 60
    design = Design(outcomes=_arms([2.0, -2.0, 0.1], [0.1, 0.1, 0.4], u=u, seed=20),
                    costs=np.full((u, 3), 1.0), base_costs=np.zeros(u), covariates={})
    r = _replay(design, _per_arm(VALUE_STOP, price=2e-3, step=1, cost=MeanSoFar()),
               orders=random_orders(u, count=4, seed=(21,)), seed=(22,),
               scoring=Exact(), drop=NoVeto())
    assert all(o.arm_units[:2] == (5, 5) and o.arm_units[2] > 5 for o in r.runs)
    assert all(o.cost < 3 * o.arm_units[2] for o in r.runs)
    assert all(o.calls[:2, 0].tolist() == [1, -1] for o in r.runs)


def test_the_step_is_the_shortest_of_the_going_arms_best_horizons() -> None:
    """Two unsettled arms that never stop (a rule never met) at a step longer than every horizon: each decision's
    step is the shorter of the two arms' best horizons (the best value per cost, as `kg_star` picks), so neither arm
    runs past what it chose before deciding again."""
    u = 40
    design = Design(outcomes=_arms([0.1, 0.0], [0.4, 0.4], u=u, seed=23), costs=np.full((u, 2), 1.0),
                    base_costs=np.zeros(u), covariates={})
    stop = _Readings(Observed(rules=()))
    spy = _Takes(_per_arm(stop, price=1e-3, step=100, cost=MeanSoFar()))
    _replay(design, spy, orders=random_orders(u, count=2, seed=(24,)),
           seed=(25,), scoring=Exact(), drop=NoVeto())

    def best(vals: tuple[Valuation, ...]) -> int:
        i = max(range(len(vals)), key=lambda i: (vals[i].value / vals[i].cost, -i))
        return int(vals[i].label[1:])

    past_floor = [s for order in spy.steps for s in order[1:]]
    assert len(stop.valuations) == 2 * len(past_floor)                   # both arms valued at every decision
    expected = [min(best(stop.valuations[2 * i]), best(stop.valuations[2 * i + 1])) for i in range(len(past_floor))]
    assert [s.units for s in past_floor] == expected
    assert len(set(expected)) > 1                                       # the arms' choices differ and matter


class _Recording:
    """`MeanSoFar`, recording what each prediction was given: (arm or None for the base, the units seen, their costs,
    upcoming)."""

    covariates: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self.calls: list[tuple[int | None, np.ndarray, np.ndarray, np.ndarray]] = []

    def predict(self, seen: Seen, *, arm: int, upcoming: np.ndarray) -> float:
        mine = seen.arms[arm]
        self.calls.append((arm, mine.units.copy(), mine.costs.copy(), upcoming.copy()))
        return MeanSoFar().predict(seen, arm=arm, upcoming=upcoming)

    def predict_base(self, seen: Seen, *, upcoming: np.ndarray) -> float:
        self.calls.append((None, seen.base.copy(), seen.base_costs.copy(), upcoming.copy()))
        return MeanSoFar().predict_base(seen, upcoming=upcoming)


def test_a_cost_model_sees_each_arm_s_own_units_by_index() -> None:
    """A cost model is told which units an arm observed and what each cost that arm (seqscreen's predicts an arm's
    next blocks from its time against the base's on the blocks it ran), and which units come next."""
    u = 30
    rng = np.random.default_rng(26)
    design = Design(outcomes=_arms([0.1, 0.0], [0.4, 0.4], u=u, seed=27), costs=rng.uniform(1.0, 5.0, (u, 2)),
                    base_costs=rng.uniform(0.0, 1.0, u), covariates={})
    order = random_orders(u, count=1, seed=(28,))[0].units
    cost = _Recording()
    _replay(design, _per_arm(VALUE_STOP, price=1e-3, step=1, cost=cost), orders=[order], seed=(29,),
           scoring=Exact(), drop=NoVeto())
    assert {arm for arm, *_ in cost.calls} >= {0, 1}
    for arm, seen, seen_costs, upcoming in cost.calls:
        n = len(seen)
        np.testing.assert_array_equal(seen, order[:n])
        np.testing.assert_array_equal(upcoming, order[n:n + len(upcoming)])
        np.testing.assert_array_equal(seen_costs, design.base_costs[seen] if arm is None else design.costs[seen, arm])


def _flagged(u: int, *, at: int, seed: int) -> np.ndarray:
    """Two unsettled arms' outcomes in two columns: the outcome, and a flag `VetoBelow` reads that drops arm 0 on unit
    `at`."""
    outcomes = np.concatenate([_arms([0.1, 0.1], [0.4, 0.4], u=u, seed=seed), np.zeros((u, 2, 1))], axis=2)
    outcomes[at, 0, 1] = -1.0
    return outcomes


def test_the_base_is_charged_to_the_last_live_arm_alone() -> None:
    """The base every live arm needs costs no one arm's continuation anything while another arm goes on, and all of
    it once an arm would go on alone. Two unsettled arms, the base free or dear: until the first arm leaves (its rule
    met, or the veto on the order's ninth unit) both screens decide alike, and then with the base dear the other arm
    stops at once, where with it free it goes on."""
    u, at = 40, 8
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=((1.0, 0.0),),
                              target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=1e-4)),
                              horizons=(1, 4, 16), step=1, cost=MeanSoFar(), stop=VALUE_STOP, floor=5, outer=20,
                              inner=50, replicates=10, draws=1000)
    left_by: set[str] = set()
    for seed in range(40, 48):
        runs = {}
        for name, base in (("free", 0.0), ("dear", 1e6)):
            design = Design(outcomes=_flagged(u, at=at, seed=seed), costs=np.ones((u, 2)),
                            base_costs=np.full(u, base), covariates={})
            runs[name] = _replay(design, policy, orders=[np.arange(u)], seed=(seed,),
                                scoring=Exact(), drop=VetoBelow(threshold=-0.5, column=1, call=KEEP)).runs[0]
        first = min(runs["free"].arm_units)
        assert runs["dear"].arm_units == (first, first)
        assert max(runs["free"].arm_units) > first
        left_by.add("veto" if runs["dear"].vetoed else "rule")
    assert left_by == {"veto", "rule"}


def test_the_one_arm_going_on_is_valued_again_with_the_base() -> None:
    """Two arms past the floor, one settled (its rule met) and one not: the other would go on at its own cost, but it
    alone would then pay for the base, so it is valued again with the base; with the base dear it stops with the
    settled one, at the floor."""
    u = 40
    outcomes = _arms([2.0, 0.1], [0.1, 0.4], u=u, seed=32)
    runs = {}
    for name, base in (("free", 0.0), ("dear", 1e6)):
        design = Design(outcomes=outcomes, costs=np.ones((u, 2)), base_costs=np.full(u, base), covariates={})
        runs[name] = _replay(design, _per_arm(VALUE_STOP, price=1e-4, step=1, cost=MeanSoFar()), orders=[np.arange(u)],
                            seed=(33,), scoring=Exact(), drop=NoVeto()).runs[0]
    assert runs["dear"].arm_units == (5, 5)
    assert runs["free"].arm_units[0] == 5 < runs["free"].arm_units[1]


# ---- a second replay (2026-10-16): a rule per arm from what was seen, one shape of calls, keyword-only
# fields, orders carrying their own streams, one truth for every policy, and runs that record their decisions ------



class _OwnStake:
    """GeoffChurch/REU_Slum_Optimization's own-stake pricing as a target Strategy: each arm's target is the 0-1
    `AdoptKeepAsk` over `[rate, high]`, priced at `rate / uses / stake`, its stake |mean gain - rate x mean extra cost|
    over the arm's own prefix, so a wrong call on an arm with more at stake is worth more measuring. It records what it
    was asked: the arm, and how many units that arm had observed."""

    def __init__(self, *, rate: float, high: float, uses: float) -> None:
        self.rate, self.high, self.uses = rate, high, uses
        self.asked: list[tuple[int, int]] = []

    def stake(self, outcomes: np.ndarray) -> float:
        return float(abs(outcomes[:, 0].mean() - self.rate * outcomes[:, 1].mean()))

    def of(self, seen: Seen, *, arm: int) -> Priced:
        mine = seen.arms[arm].outcomes
        self.asked.append((arm, len(mine)))
        return Priced(target=AdoptKeepAsk(low=self.rate, high=self.high),
                      price=self.rate / self.uses / self.stake(mine))


def _own_stake_design(u: int) -> Design:
    """Two arms of (gain, extra cost): arm 0 near its break-even at the low rate, arm 1 far above it."""
    rng = np.random.default_rng(70)
    gain = np.column_stack([0.12 + 0.3 * rng.standard_normal(u), 2.0 + 0.3 * rng.standard_normal(u)])
    extra = np.column_stack([10.0 + rng.standard_normal(u), 10.0 + rng.standard_normal(u)])
    return Design(outcomes=np.stack([gain, extra], axis=2), costs=np.ones((u, 2)), base_costs=np.zeros(u),
                  covariates={})


def _own_stake_policy(targets: _OwnStake, *, step: int) -> ValueOfMoreUnits:
    return ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(2), target=targets, horizons=(1, 4, 16),
                            step=step, cost=MeanSoFar(), stop=VALUE_STOP, floor=5, outer=20, inner=50, replicates=10,
                            draws=1000)


def test_each_arm_s_stop_is_priced_by_that_arm_s_own_target() -> None:
    """A per-arm `OwnStake` shape, with nothing paired by hand: the target Strategy prices each arm at rate / uses /
    stake from the arm's own prefix, at each decision, and the one `ValueOfInformation` reads that arm's price from its
    evidence. Every recorded reading names the price the arm's own prefix implies, the arms' prices differ, and each
    verdict re-derives from the rule's record and the reading alone."""
    u = 40
    design = _own_stake_design(u)
    targets = _OwnStake(rate=0.01, high=0.1, uses=820.0)
    run = _replay(design, _own_stake_policy(targets, step=1), orders=[np.arange(u)], seed=(71,),
                  scoring=AsksApart(ask=ASK), drop=NoVeto()).runs[0]
    order = np.asarray(run.order.units)
    prices: dict[int, set[float]] = {0: set(), 1: set()}
    for d in run.decisions:
        for j, r in d.judgment.readings.items():
            mine = design.outcomes[order[:d.arm_units[j]], j]
            assert r["price"] == targets.rate / targets.uses / targets.stake(mine)
            again = revive(d.judgment.rules[j].record())
            assert isinstance(again, ValueOfInformation) and again.met_reading(r) == d.judgment.rules[j].met_reading(r)
            price = r["price"]
            assert price is not None
            prices[j].add(price)
    assert prices[0] and prices[1] and min(prices[0]) > max(prices[1])      # the near-tie is dearer to get wrong


def test_the_calls_ask_each_arm_s_target_at_the_final_seen_and_nothing_before_the_floor() -> None:
    """The calls are each arm's decision by its own target chosen from what it saw last; the target is never asked
    for before the floor."""
    u = 40
    targets = _OwnStake(rate=0.01, high=0.1, uses=820.0)
    run = _replay(_own_stake_design(u), _own_stake_policy(targets, step=4), orders=[np.arange(u)],
                  seed=(72,), scoring=AsksApart(ask=ASK), drop=NoVeto()).runs[0]
    assert targets.asked[-2:] == [(0, run.arm_units[0]), (1, run.arm_units[1])]
    assert min(n for _, n in targets.asked) >= 5


def test_a_policy_s_stop_compares_against_its_target_s_price_and_no_other() -> None:
    """GeoffChurch/epistemetry#6: a stop paired by hand with a price (a per-use rate beside a target whose risk
    is over 820 uses) let screens run past their stops. `ValueOfInformation` holds no price, so the only price a
    policy's stop can compare against is its target's: every decision's recorded reading names it, and each verdict
    is re-derived from the rule's record and that reading alone."""
    u = 30
    design = Design(outcomes=_arms([0.1, 2.0], [0.4, 0.1], u=u, seed=60), costs=np.ones((u, 2)),
                    base_costs=np.zeros(u), covariates={})
    policy = _per_arm(VALUE_STOP, price=2e-3, step=1, cost=MeanSoFar())
    with pytest.raises(TypeError):
        ValueOfInformation(price=1e-6, margin=StandardErrors(k=1.0))           # type: ignore[call-arg]
    run = _replay(design, policy, orders=[np.arange(u)], seed=(61,), scoring=Exact(),
                  drop=NoVeto()).runs[0]
    judged = [(d.judgment.rules[j], d.judgment.readings[j]) for d in run.decisions for j in d.judgment.rules]
    assert judged and all(r["price"] == 2e-3 for _, r in judged)
    for rule, r in judged:
        again = revive(rule.record())
        assert isinstance(again, ValueOfInformation) and again.met_reading(r) == rule.met_reading(r)
    assert any(rule.met_reading(r) for rule, r in judged)                    # the settled arm stopped on it


def test_calls_are_one_row_per_arm_whatever_the_policy() -> None:
    """A policy calling one value per arm returns them as (k, 1), as `ValueOfMoreUnits` does with `AdoptKeepAsk`;
    a flat (k,) is refused rather than scored, so `Run.calls` has one shape."""
    class _Flat(_Fixed):
        def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
            return np.array([np.sign(a.outcomes.mean()) for a in seen.arms])

    with pytest.raises(ValueError, match="one row per arm"):
        Truth.of(DESIGN, _Flat(2), seed=(0,), drop=NoVeto())
    good = Truth.of(DESIGN, _Fixed(2), seed=(0,), drop=NoVeto())
    with pytest.raises(ValueError, match="one row per arm"):
        replay(DESIGN, _Flat(2), orders=[Order(units=tuple(range(4)), seed=(1,))], truth=good,
               scoring=Exact())


def test_the_value_policy_s_fields_are_keyword_only() -> None:
    """Twelve required fields, several of one type (outer, inner; step, floor): positionally they could be swapped
    silently."""
    with pytest.raises(TypeError):
        ValueOfMoreUnits(Bootstrap(), _identity(1),  # type: ignore[call-arg]
                         SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=1e-3)), (1, 4), 1,
                         MeanSoFar(), VALUE_STOP, 5, 200, 50, 10, 1000)


def test_each_draw_s_stream_is_keyed_by_its_seed_and_its_place() -> None:
    """A run's decision k draws from `stream(order.seed, NEXT, k)`, its calls from `stream(order.seed, CALLS)`, and the
    truth from `stream(seed, TRUTH)`: a pure function of a seed and a place, so no generator is carried between draws
    and a screen resumed elsewhere draws what it would have drawn."""
    states: list[tuple[str, Mapping[str, object]]] = []

    class _Rngs(_Fixed):
        def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgment:
            states.append(("next", rng.bit_generator.state))
            return super().next(seen, rng=rng)

        def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
            states.append(("calls", rng.bit_generator.state))
            return super().calls(seen, rng=rng)

    t = Truth.of(DESIGN, _Rngs(2), seed=(3,), drop=NoVeto())
    assert states == [("calls", stream((3,), TRUTH).bit_generator.state)]
    states.clear()
    orders = [Order(units=tuple(range(4)), seed=(i,)) for i in range(3)]
    replay(DESIGN, _Rngs(2), orders=orders, truth=t, scoring=Exact())
    expected = []
    for o in orders:
        expected += [("next", stream(o.seed, NEXT, 0).bit_generator.state),
                     ("next", stream(o.seed, NEXT, 1).bit_generator.state),
                     ("calls", stream(o.seed, CALLS).bit_generator.state)]
    assert states == expected


def test_decision_k_draws_the_same_numbers_whatever_earlier_decisions_drew() -> None:
    """Two policies differing only in how many draws each decision takes (`outer`) hand decision k the same stream."""
    entry: dict[int, list[Mapping[str, object]]] = {}

    class _Entry:
        def __init__(self, inner: ValueOfMoreUnits, key: int) -> None:
            self.inner, self.key = inner, key
            entry[key] = []

        @property
        def covariates(self) -> frozenset[str]:
            return self.inner.covariates

        def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgment:
            entry[self.key].append(rng.bit_generator.state)
            return self.inner.next(seen, rng=rng)

        def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
            return self.inner.calls(seen, rng=rng)

    design = _clear_design(40, effect=0.05)
    policy = _policy(VALUE_STOP, price=1e-4, floor=5, step=1)
    for key, p in ((0, policy), (1, dataclasses.replace(policy, outer=120))):
        _replay(design, _Entry(p, key), orders=[np.arange(40)], seed=(90,), scoring=Exact(), drop=NoVeto())
    k = min(len(entry[0]), len(entry[1]))
    assert k > 3 and entry[0][:k] == entry[1][:k]


def test_seeds_that_differ_only_by_trailing_zeros_are_different_streams() -> None:
    """`numpy.random.SeedSequence` reads [1] and [1, 0] as one entropy; a seed is written with its length, so they
    are not."""
    assert stream((1,), NEXT, 0).random() != stream((1, 0), NEXT, 0).random()
    assert stream((1,), NEXT).random() != stream((1,), NEXT, 0).random()


def test_one_truth_scores_every_policy_and_is_not_recomputed() -> None:
    """The truth is computed once and passed to every replay compared on it, so two policies are judged against the
    same calls by construction; a replay never asks its policy for the whole design's calls."""
    design = _two_arms(dropped_from=6)
    t = Truth.of(design, _Fixed(6), seed=(0,), drop=NoVeto())
    policy = _Script([Step(units=2, arms=frozenset({0, 1}))])
    r = replay(design, policy, orders=[Order(units=tuple(range(6)), seed=(1,))], truth=t,
               scoring=Exact())
    assert r.truth is t
    assert policy.full is not None and len(policy.full.base) == 2          # its only calls were the run's
    with pytest.raises(ValueError, match="truth"):
        replay(design, _Fixed(2), orders=[Order(units=tuple(range(6)), seed=(1,))],
               truth=Truth(calls=t.calls[:1], drop=NoVeto()), scoring=Exact())


def test_a_run_records_its_decisions() -> None:
    """Each decision: the units seen when it was made, each arm's prefix then, the live arms, the step the policy took
    (the stop included), and, for each arm a rule judged, the rule and its reading; a stub that judges nothing records
    none."""
    policy = _Script([Step(units=2, arms=frozenset({0, 1})), Step(units=1, arms=frozenset({0}))])
    run = replay(_two_arms(dropped_from=2), policy, orders=[Order(units=tuple(range(6)), seed=(0,))],
                 truth=Truth.of(_two_arms(dropped_from=2), _Fixed(6), seed=(1,), drop=NoVeto()),
                 scoring=Exact()).runs[0]
    assert run.decisions == (
        Decision(at=0, arm_units=(0, 0), live=frozenset({0, 1}),
                 judgment=Judgment.unjudged(Step(units=2, arms=frozenset({0, 1})))),
        Decision(at=2, arm_units=(2, 2), live=frozenset({0, 1}),
                 judgment=Judgment.unjudged(Step(units=1, arms=frozenset({0})))),
        Decision(at=3, arm_units=(3, 2), live=frozenset({0}), judgment=Judgment.unjudged(STOP)))


# ---- a third replay (2026-10-16): a truth that carries its drop rule, decisions that record each arm's prefix
# and the reading that decided it, runs that carry their orders, and streams a replay never advances --------------

def test_the_truth_carries_its_drop_rule_and_every_run_applies_it() -> None:
    """The drop rule is the truth's: a run applies the rule its truth was computed under, so no run can be scored
    against a truth made under another rule."""
    design = Design(outcomes=np.stack([np.ones((6, 1)), np.full((6, 1), 1.0)], 1).copy(), costs=np.ones((6, 2)),
                    base_costs=np.zeros(6), covariates={})
    design.outcomes[3, 1, 0] = -1.0                                        # arm 1 collapses on unit 3
    veto = VetoBelow(threshold=-0.1, column=0, call=KEEP)
    t = Truth.of(design, _Fixed(6), seed=(0,), drop=veto)
    assert t.drop is veto
    np.testing.assert_array_equal(t.calls, [[1], [KEEP]])
    run = replay(design, _Fixed(6), orders=[Order(units=tuple(range(6)), seed=(1,))], truth=t,
                 scoring=Exact()).runs[0]
    assert run.vetoed == frozenset({1}) and run.arm_units == (6, 4) and run.wrong == 0
    with pytest.raises(TypeError):
        Truth(t.calls, veto)                                               # type: ignore[call-arg]


def test_each_decision_records_each_arm_s_prefix_and_the_reading_that_decided_it() -> None:
    """Past the floor, every live arm is judged: its rule and the reading that decided its take are recorded, so the
    verdict is re-derived from the record alone (`rule.met_reading(reading)`), with no `Seen` rebuilt. The arm that
    would go on alone is valued again with the base (dear here, so it stops), and the reading recorded is that one,
    the one that decided. Each decision's `arm_units` is every arm's prefix of the run's order then."""
    u = 40
    design = Design(outcomes=_arms([2.0, 0.1], [0.1, 0.4], u=u, seed=32), costs=np.ones((u, 2)),
                    base_costs=np.full(u, 1e6), covariates={})
    run = _replay(design, _per_arm(VALUE_STOP, price=1e-4, step=1, cost=MeanSoFar()), orders=[np.arange(u)],
                  seed=(33,), scoring=Exact(), drop=NoVeto()).runs[0]
    floor, judged = run.decisions[0], run.decisions[1]
    assert floor.at == 0 and floor.judgment == Judgment.unjudged(floor.judgment.step)  # the floor judges no arm
    j1 = judged.judgment
    assert judged.at == 5 and judged.arm_units == (5, 5) and j1.step == STOP
    assert set(j1.rules) == set(j1.readings) == {0, 1}
    assert all(j1.rules[j].met_reading(j1.readings[j]) for j in (0, 1))  # both stopped, arm 1 by the base
    free = Design(outcomes=design.outcomes, costs=design.costs, base_costs=np.zeros(u),
                  covariates={})                                                 # arm 1 goes on
    r = _replay(free, _per_arm(VALUE_STOP, price=1e-4, step=1, cost=MeanSoFar()), orders=[np.arange(u)],
                seed=(33,), scoring=Exact(), drop=NoVeto()).runs[0]
    assert len(r.decisions) > 3
    for d in r.decisions[1:]:
        jd = d.judgment
        assert set(jd.rules) == set(jd.readings) == d.live
        assert all(jd.rules[j].met_reading(jd.readings[j]) == (j not in jd.step.arms) for j in d.live)
        assert all(d.arm_units[j] == d.at for j in d.live)
    assert all(d.arm_units[0] == 5 for d in r.decisions[1:])                   # arm 0's prefix ends where it stopped


def test_a_judgment_names_live_arms_and_the_same_arms_in_its_rules_and_readings() -> None:
    rule = VALUE_STOP
    with pytest.raises(ValueError, match="same arms"):
        Judgment(step=STOP, rules={0: rule}, readings={})

    class _Ghost(_Fixed):
        def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgment:
            return Judgment(step=STOP, rules={7: rule}, readings={7: {}})

    with pytest.raises(ValueError, match="live"):
        replay(DESIGN, _Ghost(2), orders=[Order(units=tuple(range(4)), seed=(0,))],
               truth=Truth.of(DESIGN, _Fixed(2), seed=(1,), drop=NoVeto()), scoring=Exact())


def test_a_run_carries_its_order() -> None:
    orders = random_orders(4, count=3, seed=(5,))
    r = replay(DESIGN, _Fixed(2), orders=orders,
               truth=Truth.of(DESIGN, _Fixed(2), seed=(6,), drop=NoVeto()), scoring=Exact())
    assert all(run.order is o for run, o in zip(r.runs, orders, strict=True))


def test_a_replay_is_a_function_of_its_orders_seeds() -> None:
    """A drawing policy replayed twice on the same orders makes the same runs: every draw is keyed by its order's seed
    and its place, so two policies replayed on one set of orders see the same random numbers."""
    u = 30
    design = Design(outcomes=_arms([0.1, 0.0], [0.4, 0.4], u=u, seed=40), costs=np.ones((u, 2)),
                    base_costs=np.zeros(u), covariates={})
    policy = _per_arm(VALUE_STOP, price=2e-3, step=4, cost=MeanSoFar())
    orders = random_orders(u, count=3, seed=(41,))
    t = Truth.of(design, policy, seed=(42,), drop=NoVeto())
    a = replay(design, policy, orders=orders, truth=t, scoring=Exact())
    b = replay(design, policy, orders=orders, truth=t, scoring=Exact())
    assert a == b


def test_replay_records_compare_by_value() -> None:
    """A truth, a design, an order, a run and a replay are equal when what they hold is, arrays element by element
    and an order by its units and seed, so a guard that several policies share one truth, or that a migration
    reproduced its runs, is `==` (GeoffChurch/REU_Slum_Optimization's fourth replay, its note 4). None but the order
    hashes: a value holding an array is not a key."""
    design = _clear_design(12, 0.5)
    t = Truth.of(design, _Fixed(6), seed=(0,), drop=NoVeto())
    assert t == Truth.of(_clear_design(12, 0.5), _Fixed(6), seed=(0,), drop=NoVeto())
    assert t != Truth(calls=t.calls, drop=VetoBelow(threshold=-9.0, column=0, call=KEEP))
    flipped = t.calls.copy()
    flipped[0, 0] = 7.0
    assert t != Truth(calls=flipped, drop=NoVeto())
    assert t != Truth(calls=t.calls.astype(float), drop=NoVeto())      # the dtype is part of the value

    assert design == _clear_design(12, 0.5)
    assert design != Design(outcomes=design.outcomes, costs=design.costs * 2, base_costs=design.base_costs,
                            covariates={})

    orders = random_orders(12, count=3, seed=(4,))
    assert orders == random_orders(12, count=3, seed=(4,))
    assert orders != random_orders(12, count=3, seed=(5,))
    assert orders[0] != Order(units=orders[0].units, seed=(7,))

    a = replay(design, _Fixed(6), orders=orders, truth=t, scoring=Exact())
    assert a == replay(design, _Fixed(6), orders=orders, truth=t, scoring=Exact())
    assert a != replay(design, _Fixed(5), orders=orders, truth=t, scoring=Exact())
    for value in (t, design, a.runs[0], a):
        with pytest.raises(TypeError, match="unhashable"):
            hash(value)
    assert hash(orders[0]) == hash(random_orders(12, count=3, seed=(4,))[0])      # an order holds no array: a key


# ---- per-unit covariates on the design (GeoffChurch/epistemetry#4) ---------------------------------------------------
# A covariate is known for every unit before a screen starts (the base's seconds on each block, say), so a cost model
# reads it off `Seen` and is configuration, not data.

def _seen_of(design: Design, n: int) -> Seen:
    order = np.arange(design.costs.shape[0])
    k = design.costs.shape[1]
    return Seen(arms=tuple(Prefix(units=order[:n], outcomes=design.outcomes[:n, j], costs=design.costs[:n, j])
                           for j in range(k)),
                base=order[:n], base_costs=design.base_costs[:n], live=frozenset(range(k)), upcoming=order[n:],
                covariates=design.covariates)


def test_proportional_to_a_covariate_predicts_the_observed_ratio_times_the_upcoming_covariate() -> None:
    base_seconds = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    costs = np.column_stack([2.0 * base_seconds, 3.0 * base_seconds])
    design = Design(outcomes=np.zeros((5, 2, 1)), costs=costs, base_costs=np.zeros(5),
                    covariates={"base_seconds": base_seconds})
    cost = ProportionalTo(covariate="base_seconds")
    seen = _seen_of(design, 2)
    assert cost.covariates == frozenset({"base_seconds"})
    assert cost.predict(seen, arm=0, upcoming=np.array([2, 4])) == pytest.approx(2.0 * (30.0 + 50.0))
    assert cost.predict(seen, arm=1, upcoming=np.array([3])) == pytest.approx(3.0 * 40.0)
    assert MeanSoFar().predict(seen, arm=0, upcoming=np.array([2, 4])) == pytest.approx(2 * np.mean(costs[:2, 0]))


def test_a_design_s_covariates_cover_every_unit_and_are_finite() -> None:
    ok = dict(outcomes=np.zeros((3, 2, 1)), costs=np.ones((3, 2)), base_costs=np.zeros(3))
    with pytest.raises(ValueError, match="base_seconds"):
        Design(**ok, covariates={"base_seconds": np.ones(2)})
    with pytest.raises(ValueError, match="base_seconds"):
        Design(**ok, covariates={"base_seconds": np.array([1.0, np.nan, 1.0])})


class _NeverValued:
    """A belief that fails the test if anything is valued on it."""

    def of(self, seen: np.ndarray, *, population: int) -> FinitePopulation:
        raise AssertionError("valued before the design's covariates were checked")


def test_a_replay_whose_policy_reads_a_covariate_the_design_lacks_is_refused_before_anything_is_valued() -> None:
    u = 12
    design = Design(outcomes=_arms([0.1], [0.4], u=u, seed=80), costs=np.ones((u, 1)), base_costs=np.zeros(u),
                    covariates={"other": np.ones(u)})
    policy = ValueOfMoreUnits(belief=_NeverValued(), functionals=_identity(1),
                              target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=1e-3)),
                              horizons=(1, 4), step=1, cost=ProportionalTo(covariate="base_seconds"), stop=VALUE_STOP,
                              floor=2, outer=10, inner=20, replicates=5, draws=100)
    truth = Truth(calls=np.zeros((1, 1), dtype=int), drop=NoVeto())
    with pytest.raises(ValueError, match="base_seconds"):
        replay(design, policy, orders=[Order(units=tuple(range(u)), seed=(81,))], truth=truth,
               scoring=Exact())


# ---- the policy is its configuration (GeoffChurch/epistemetry#2) -----------------------------------------------------
# With the cost model's data on the design and the functionals a recorded matrix, the policy holds no data: it is
# recordable, compared by value, and its record is a run's identity.

def _realized_loss_preset() -> ValueOfMoreUnits:
    """Built as a consumer's realized-loss preset builds its policy."""
    return ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(2),
                            target=SameTarget(target=AdoptKeepAskByStake(rates=(2e-6, 6e-6, 1.9e-5),
                                                                         weights=(0.25, 0.5, 0.25), uses=820.0)),
                            horizons=(1, 4, 16), step=1, cost=ProportionalTo(covariate="base_seconds"),
                            stop=ValueOfInformation(margin=StandardErrors(k=1.0)), floor=5, outer=20, inner=50,
                            replicates=10, draws=1000)


def test_the_value_policy_records_and_revives_as_itself_through_strict_json() -> None:
    policy = _realized_loss_preset()
    assert revive(json.loads(json.dumps(policy.record(), allow_nan=False))) == policy
    assert policy == _realized_loss_preset() and policy != dataclasses.replace(policy, floor=6)


def test_a_policy_holding_a_strategy_that_cannot_record_refuses_to_record_naming_the_field() -> None:
    policy = dataclasses.replace(_realized_loss_preset(), cost=_Recording())
    with pytest.raises(TypeError, match=r"ValueOfMoreUnits\.cost"):
        policy.record()


def test_functionals_are_a_rectangular_finite_matrix() -> None:
    for bad in ((), ((1.0, 0.0), (1.0,)), ((math.nan,),), ((),)):
        with pytest.raises(ValueError, match="functionals"):
            dataclasses.replace(_realized_loss_preset(), functionals=bad)
