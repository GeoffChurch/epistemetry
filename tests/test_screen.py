"""The live screen (`epistemetry.design.screen.advance`): one loop for a screen whose later units have not arrived and
for its replay over a finished design, so the two cannot fork. A live screen fed exactly the units it asks for, a
screen given every prefix of the data, and a screen resumed from any prefix of its ledger all reach the replay's run;
its records round-trip through strict JSON."""
from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np
import pytest

from epistemetry.design.decide import (Evidence, Priced, PricedTarget, ProbabilisticRegret, StandardErrors,
                                       ThreeWay)
from epistemetry.design.replay import Design, Exact, Order, Run, Truth, random_orders, replay
from epistemetry.design.screen import (Arrived, Bootstrap, Decision, DropRule, MeanSoFar, NoVeto, Policy, Prefix,
                                       ProportionalTo, Running, SameTarget, Screen, Seen, Stopped,
                                       ValueOfMoreUnits, VetoBelow, advance)
from epistemetry.stats.records import revive
from tests.test_replay import VALUE_STOP, _arms, _golden_case, _identity, _per_arm

SEED = (5,)


def _cases() -> list[tuple[str, Design, Policy, DropRule]]:
    """The golden one-arm screens, a two-arm screen whose arms stop apart, and one under a veto."""
    out: list[tuple[str, Design, Policy, DropRule]] = []
    for name in ("one", "pair", "two"):
        design, policy, _ = _golden_case(name, step=4)
        out.append((name, design, policy, NoVeto()))
    u = 30
    two_arms = Design(outcomes=_arms([0.1, 2.0], [0.4, 0.1], u=u, seed=60), costs=np.ones((u, 2)),
                      base_costs=np.zeros(u), covariates={})
    out.append(("two arms", two_arms, _per_arm(VALUE_STOP, price=2e-3, step=4, cost=MeanSoFar()), NoVeto()))
    out.append(("veto", two_arms, _per_arm(VALUE_STOP, price=1e-4, step=4, cost=MeanSoFar()),
                VetoBelow(threshold=1.0, column=0, call=-1)))
    return out


CASES = _cases()


def _run(design: Design, policy: Policy, drop: DropRule, order: np.ndarray) -> Run:
    truth = Truth.of(design, policy, seed=(6,), drop=drop)
    return replay(design, policy, orders=[Order(units=tuple(int(x) for x in order), seed=SEED)], truth=truth,
                  scoring=Exact()).runs[0]


def _cut(design: Design, order: np.ndarray, reach: list[int]) -> Arrived:
    """What has arrived when arm j has run the order's first `reach[j]` units."""
    k = design.costs.shape[1]
    return Arrived(order=order, arms=tuple(Prefix(units=order[:m], outcomes=design.outcomes[order[:m], j],
                                                  costs=design.costs[order[:m], j]) for j, m in zip(range(k), reach)),
                   base_costs=design.base_costs[order[:max(reach)]], covariates=design.covariates)


def _same(stopped: Stopped, run: Run) -> bool:
    return (stopped.decisions == run.decisions and stopped.arm_units == run.arm_units
            and np.array_equal(np.array(stopped.calls), run.calls) and frozenset(stopped.vetoed) == run.vetoed)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_a_live_screen_fed_what_it_asks_for_is_its_replay(case: tuple[str, Design, Policy, DropRule]) -> None:
    """A consumer runs exactly the units the screen wants, wave by wave, and resumes from the ledger it stored: the
    screen stops where its replay does, with the same decisions, prefixes and calls."""
    _, design, policy, drop = case
    u, k = design.costs.shape
    screen = Screen(policy=policy, drop=drop, seed=SEED)
    for o in random_orders(u, count=3, seed=(77,)):
        order = np.asarray(o.units)
        reach: list[int] = [0] * k
        ledger: tuple[Decision, ...] = ()
        while True:
            got = advance(screen, ledger=ledger, arrived=_cut(design, order, reach))
            if isinstance(got, Stopped):
                break
            assert got.want
            for j, units in got.want.items():
                assert list(units) == order[reach[j]:reach[j] + len(units)].tolist()
                reach[j] += len(units)
            ledger = got.decisions
        assert _same(got, _run(design, policy, drop, order))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_on_every_prefix_of_the_data_the_screen_is_its_replay_so_far(case: tuple[str, Design, Policy,
                                                                                 DropRule]) -> None:
    """Every arm having run the order's first m units, for every m: a running screen's decisions are the replay's
    first ones, and once the data reach its stop it is the replay's run, whatever arrived past what it asked for."""
    _, design, policy, drop = case
    u, k = design.costs.shape
    order = np.asarray(random_orders(u, count=1, seed=(78,))[0].units)
    run = _run(design, policy, drop, order)
    screen = Screen(policy=policy, drop=drop, seed=SEED)
    for m in range(u + 1):
        got = advance(screen, ledger=(), arrived=_cut(design, order, [m] * k))
        if isinstance(got, Running):
            assert got.decisions == run.decisions[:len(got.decisions)]
        else:
            assert _same(got, run)
    assert isinstance(got, Stopped)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_resuming_from_any_prefix_of_the_ledger_is_starting_afresh(case: tuple[str, Design, Policy,
                                                                               DropRule]) -> None:
    _, design, policy, drop = case
    order = np.asarray(random_orders(design.costs.shape[0], count=1, seed=(79,))[0].units)
    screen = Screen(policy=policy, drop=drop, seed=SEED)
    whole = design.arrived(order)
    fresh = advance(screen, ledger=(), arrived=whole)
    assert isinstance(fresh, Stopped)
    for k in range(len(fresh.decisions) + 1):
        assert advance(screen, ledger=fresh.decisions[:k], arrived=whole) == fresh


def test_a_ledger_whose_decisions_these_data_place_elsewhere_is_refused() -> None:
    """A decision is kept only where it was made: its units, each arm's prefix and the live arms must be the walk's.
    The check reads positions, not contents: confirming a recorded judgment would mean deciding it again."""
    _, design, policy, drop = CASES[3]
    order = np.asarray(random_orders(design.costs.shape[0], count=1, seed=(80,))[0].units)
    screen = Screen(policy=policy, drop=drop, seed=SEED)
    whole = design.arrived(order)
    a = advance(screen, ledger=(), arrived=whole)
    assert isinstance(a, Stopped) and len(a.decisions) > 2
    moved = (a.decisions[0], Decision(at=a.decisions[1].at + 1, arm_units=a.decisions[1].arm_units,
                                      live=a.decisions[1].live, judgment=a.decisions[1].judgment))
    with pytest.raises(ValueError, match="not this screen's"):
        advance(screen, ledger=moved, arrived=whole)
    longer = a.decisions + (a.decisions[-1],)
    with pytest.raises(ValueError, match="not this screen's"):
        advance(screen, ledger=longer, arrived=whole)


def test_a_screen_s_records_round_trip_through_strict_json() -> None:
    """The configuration (a screen's identity) and both outcomes, as a live consumer stores them."""
    u = 30
    base_seconds = np.linspace(1.0, 3.0, u)
    design = Design(outcomes=_arms([0.1, 2.0], [0.4, 0.1], u=u, seed=60), costs=np.outer(base_seconds, [2.0, 3.0]),
                    base_costs=np.zeros(u), covariates={"base_seconds": base_seconds})
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(1),
                              target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=2e-3)),
                              horizons=(1, 4, 16), step=4, cost=ProportionalTo(covariate="base_seconds"),
                              stop=VALUE_STOP, floor=5, outer=20, inner=50, replicates=10, draws=1000)
    screen = Screen(policy=policy, drop=VetoBelow(threshold=-1.0, column=0, call=-1), seed=SEED)
    order = np.arange(u)
    running = advance(screen, ledger=(), arrived=_cut(design, order, [7, 7]))
    stopped = advance(screen, ledger=(), arrived=design.arrived(order))
    assert isinstance(running, Running) and isinstance(stopped, Stopped)
    for x in (screen, running, stopped):
        assert revive(json.loads(json.dumps(x.record(), allow_nan=False))) == x


def test_a_screen_whose_policy_reads_a_covariate_the_data_lack_is_refused() -> None:
    u = 12
    design = Design(outcomes=_arms([0.1], [0.4], u=u, seed=80), costs=np.ones((u, 1)), base_costs=np.zeros(u),
                    covariates={})
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(1),
                              target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=1e-3)),
                              horizons=(1, 4), step=1, cost=ProportionalTo(covariate="base_seconds"),
                              stop=VALUE_STOP, floor=2, outer=10, inner=20, replicates=5, draws=100)
    with pytest.raises(ValueError, match="base_seconds"):
        advance(Screen(policy=policy, drop=NoVeto(), seed=SEED), ledger=(), arrived=design.arrived(np.arange(u)))


def test_arrived_data_are_prefixes_of_the_order() -> None:
    design = Design(outcomes=np.zeros((4, 1, 1)), costs=np.ones((4, 1)), base_costs=np.zeros(4), covariates={})
    order = np.array([2, 0, 3, 1])
    with pytest.raises(ValueError, match="prefix"):
        Arrived(order=order, arms=(Prefix(units=np.array([0, 2]), outcomes=np.zeros((2, 1)), costs=np.ones(2)),),
                base_costs=np.zeros(2), covariates={})
    with pytest.raises(ValueError, match="permutation"):
        Arrived(order=np.array([0, 0, 1, 2]), arms=design.arrived(np.arange(4)).arms, base_costs=np.zeros(4),
                covariates={})


def test_functionals_that_read_other_columns_than_the_screen_s_are_refused() -> None:
    u = 12
    design = Design(outcomes=_arms([0.1], [0.4], u=u, seed=81), costs=np.ones((u, 1)), base_costs=np.zeros(u),
                    covariates={})
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(2),
                              target=SameTarget(target=Priced(target=ThreeWay(margin=0.1), price=1e-3)),
                              horizons=(1, 4), step=1, cost=MeanSoFar(), stop=VALUE_STOP, floor=2, outer=10,
                              inner=20, replicates=5, draws=100)
    with pytest.raises(ValueError, match="outcome columns"):
        advance(Screen(policy=policy, drop=NoVeto(), seed=SEED), ledger=(), arrived=design.arrived(np.arange(u)))


class _ByArm:
    """Arm j's target: three-way calls at margin `margins[j]`, at one price."""

    def __init__(self, margins: tuple[float, ...]) -> None:
        self.margins = margins

    def of(self, seen: Seen, *, arm: int) -> Priced:
        return Priced(target=ThreeWay(margin=self.margins[arm]), price=1e-3)


class _TargetSpy:
    """A regret bound that records the target each reading was taken on."""

    def __init__(self) -> None:
        self.rule = ProbabilisticRegret(epsilon=0.5, delta=0.2, margin=StandardErrors(k=0.0))
        self.targets: list[PricedTarget] = []

    def reading(self, e: Evidence) -> dict[str, float]:
        self.targets.append(e.target)
        return self.rule.reading(e)

    def met_reading(self, r: Mapping[str, float | None]) -> bool:
        return self.rule.met_reading(r)

    def record(self) -> dict[str, object]:
        return self.rule.record()


def test_a_regret_bound_reads_each_arm_s_own_target() -> None:
    """With a target per arm, the regret a rule bounds is the arm's own, from its evidence: no rule pairs a target."""
    u = 30
    design = Design(outcomes=_arms([0.1, 0.0], [0.4, 0.4], u=u, seed=82), costs=np.ones((u, 2)),
                    base_costs=np.zeros(u), covariates={})
    spy = _TargetSpy()
    policy = ValueOfMoreUnits(belief=Bootstrap(), functionals=_identity(1), target=_ByArm((0.1, 0.3)),
                              horizons=(1, 4), step=1, cost=MeanSoFar(), stop=spy, floor=5, outer=10, inner=20,
                              replicates=5, draws=200)
    advance(Screen(policy=policy, drop=NoVeto(), seed=SEED), ledger=(), arrived=design.arrived(np.arange(u)))
    margins = {t.target.margin for t in spy.targets if isinstance(t, Priced) and isinstance(t.target, ThreeWay)}
    assert len(spy.targets) >= 2 and margins == {0.1, 0.3}
