"""The decision layer's targets, values, policy and stopping: risks on joint draws of functionals, an action's value
from a Gaussian revision, KG* over actions divided by cost, and the reading-then-decision stopping rules. Monte Carlo
values are pinned to closed forms."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

import numpy as np
import pytest
from scipy.stats import norm

from epistemetry.stats.belief import GaussianRevision, LinearGaussian
from epistemetry.design.decide import (
    Action,
    AdoptKeepAsk,
    AtLevel,
    BestArm,
    DrawTarget,
    Evidence,
    LevelSet,
    LogScore,
    Observed,
    Priced,
    StandardErrors,
    ThreeWay,
    Valuation,
    ValueOfInformation,
    best_per_cost,
    greedy_batch,
    kg_star,
    recorded,
    replicated,
    value,
)
from epistemetry.stats.records import revive

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()


def _rev(center: list[float], var_now: list[float], var_after: list[float]) -> GaussianRevision:
    c = np.array(center)
    now, after = np.diag(var_now), np.diag(var_after)
    return GaussianRevision(center=c, cov_now=now, cov_after=after, shift_cov=now - after)


def _value(target: DrawTarget, rev: GaussianRevision, seed: int) -> tuple[float, float]:
    v = value(target, replicated(rev, np.random.default_rng(seed), outer=200, inner=400, replicates=20))
    return v.value, v.se


def test_best_arm_value_is_the_knowledge_gradient() -> None:
    """One alternative's mean moves by N(0, s^2): KG = s f(-|mu_x - max others| / s), f(z) = z Phi(z) + phi(z)
    (Frazier, Powell, Dayanik 2008)."""
    mu = [0.3, 0.0, -0.4]
    s2 = 0.5
    rev = _rev(mu, [0.8, 0.6, 0.9], [0.8 - s2, 0.6, 0.9])
    z = -abs(mu[0] - max(mu[1:])) / math.sqrt(s2)
    kg = math.sqrt(s2) * (z * norm.cdf(z) + norm.pdf(z))
    v, se = _value(BestArm(), rev, 0)
    assert abs(v - kg) < 4 * se + 1e-3, (v, kg, se)


def _three_way_risk(d: float, var: float, margin: float) -> float:
    s = math.sqrt(var)
    worse, better = norm.cdf((-margin - d) / s), 1 - norm.cdf((margin - d) / s)
    return 1 - max(worse, better, 1 - worse - better)


def test_three_way_value_matches_its_gauss_hermite_integral() -> None:
    d, v_now, v_after, margin = 0.35, 0.09, 0.02, 0.5
    expected = _three_way_risk(d, v_now, margin) - sum(
        w * _three_way_risk(d + math.sqrt(v_now - v_after) * x, v_after, margin) for x, w in zip(GH_X, GH_W))
    v, se = _value(ThreeWay(margin=margin), _rev([d], [v_now], [v_after]), 1)
    assert abs(v - expected) < 4 * se + 2e-3, (v, expected, se)


def test_level_set_value_matches_its_gauss_hermite_integral() -> None:
    def risk(m: float, var: float) -> float:
        p = 1 - norm.cdf((0.2 - m) / math.sqrt(var))
        return min(p, 1 - p)
    m, v_now, v_after = 0.1, 0.04, 0.01
    expected = risk(m, v_now) - sum(w * risk(m + math.sqrt(v_now - v_after) * x, v_after)
                                    for x, w in zip(GH_X, GH_W))
    v, se = _value(LevelSet(threshold=0.2), _rev([m], [v_now], [v_after]), 2)
    assert abs(v - expected) < 4 * se + 2e-3, (v, expected, se)


def test_an_action_that_adds_nothing_is_worth_nothing() -> None:
    v, se = _value(BestArm(), _rev([0.1, 0.0], [0.5, 0.5], [0.5, 0.5]), 3)
    assert abs(v) < 4 * se + 1e-9


def _now(b: LinearGaussian, d: int) -> np.ndarray:
    """The decision's `d` draws of the three-way functionals, which a stop reads (`greedy_batch`'s `draws`)."""
    return b.draw(np.eye(3), np.random.default_rng(0), draws=d)


def _belief() -> LinearGaussian:
    """Two units, two forecasts each (now, later; the later one's error nested in the earlier one's), the later
    forecasts not yet taken; the later forecast of each unit requires its earlier one."""
    rows = np.vstack([np.eye(2), np.eye(2)])
    A = np.array([[1.0, 0.0, 0.8, 0.0], [0.0, 1.0, 0.0, 0.8], [0.0, 0.0, 0.8, 0.0], [0.0, 0.0, 0.0, 0.8]]) * 0.5
    present = np.array([True, True, False, False])
    b = LinearGaussian(prior_mean=np.zeros(2), prior_cov=np.eye(2), rows=rows,
                       values=np.array([0.2, 0.0, np.nan, np.nan]), noise_cov=A @ A.T, present=present,
                       predecessor=np.array([-1, -1, 0, 1]))
    return b


def test_kg_star_picks_the_best_value_per_cost_and_reports_every_action() -> None:
    b = _belief()
    cheap = Action(label="unit0", take=np.array([False, False, True, False]), cost=1.0)
    dear = Action(label="unit1", take=np.array([False, False, False, True]), cost=50.0)
    pick, vals = kg_star(b, np.eye(2), BestArm(), [cheap, dear], rng=np.random.default_rng(4), outer=100,
                         inner=200, replicates=20)
    assert pick.label == "unit0"
    assert {v.label for v in vals} == {"unit0", "unit1"}
    assert all(math.isfinite(v.value) and v.cost > 0 for v in vals)
    assert pick is [cheap, dear][best_per_cost(vals)]


def test_best_per_cost_picks_the_most_value_per_cost_the_first_among_ties() -> None:
    """`kg_star`'s pick, for a caller pricing the same values again (an action's value does not depend on its cost)."""
    vals = [Valuation(label="a", value=1.0, se=0.0, cost=2.0), Valuation(label="b", value=3.0, se=0.0, cost=4.0),
            Valuation(label="c", value=1.5, se=0.0, cost=2.0)]
    assert best_per_cost(vals) == 1                                      # 0.5, 0.75, 0.75: the first of the tie
    with pytest.raises(ValueError, match="valuation"):
        best_per_cost([])


def test_precedence_refuses_a_measurement_before_its_predecessor() -> None:
    b = _belief()
    b0 = LinearGaussian(prior_mean=b.prior_mean, prior_cov=b.prior_cov, rows=b.rows,
                        values=np.array([0.2, np.nan, np.nan, np.nan]), noise_cov=b.noise_cov,
                        present=np.array([True, False, False, False]), predecessor=b.predecessor)
    jump = Action(label="unit1 later", take=np.array([False, False, False, True]), cost=1.0)
    with pytest.raises(ValueError, match="predecessor"):
        kg_star(b0, np.eye(2), BestArm(), [jump], rng=np.random.default_rng(5), outer=25, inner=20,
                replicates=4)


def test_value_of_information_is_met_only_when_every_value_clears_the_margin() -> None:
    rule = ValueOfInformation(margin=StandardErrors(k=2.0))
    low = [Valuation(label="a", value=0.002, se=0.001, cost=1.0), Valuation(label="b", value=0.0, se=0.0, cost=2.0)]
    near = [Valuation(label="a", value=0.008, se=0.002, cost=1.0)]
    def ev(vals: list[Valuation]) -> Evidence:
        return Evidence(valuations=tuple(vals), target=Priced(target=ThreeWay(margin=0.1), price=0.01),
                        draws=np.zeros((4, 2)))
    assert rule.met_reading(recorded(rule.reading(ev(low))))
    assert not rule.met_reading(recorded(rule.reading(ev(near))))       # 0.008 + 2 * 0.002 is not below 0.01
    assert not rule.met_reading(recorded(rule.reading(ev([]))))         # nothing valued: nothing to conclude
    assert not rule.met_reading(recorded(rule.reading(ev([Valuation(label="a", value=math.nan, se=0.0, cost=1.0)]))))


def test_at_level_reads_the_evidence_s_target_on_its_draws_by_batch_means() -> None:
    """The level is the evidence's target's risk on its draws, its standard error by batch means over `blocks` blocks
    of them, so the rule is met inside a loop that builds evidence (until 2026-10-18 the loops passed NaN, and it never
    was)."""
    target = Priced(target=ThreeWay(margin=0.5), price=0.01)
    draws = np.random.default_rng(18).normal(0.3, 0.5, size=(4000, 2))
    at = AtLevel(level=0.05, margin=StandardErrors(k=2.0), blocks=20)
    r = at.reading(Evidence(valuations=(), target=target, draws=draws))
    batches = target.risk(draws.reshape(20, 200, 2))
    assert r["level"] == pytest.approx(float(target.risk(draws)))
    assert r["level_se"] == pytest.approx(float(batches.std(ddof=1) / math.sqrt(20)))
    with pytest.raises(ValueError, match="blocks"):
        at.reading(Evidence(valuations=(), target=target, draws=draws[:30]))
    with pytest.raises(ValueError, match="blocks"):
        AtLevel(level=0.05, margin=StandardErrors(k=2.0), blocks=1)


def test_greedy_batch_stops_at_a_level_its_target_has_reached() -> None:
    b, acts = _three_units()
    target = Priced(target=ThreeWay(margin=0.1), price=1e-12)
    loose = AtLevel(level=3.0, margin=StandardErrors(k=0.0), blocks=4)      # three calls: a risk of at most 3
    assert greedy_batch(b, np.eye(3), target, acts, loose, draws=_now(b, 32), capacity=3, rng=np.random.default_rng(19), outer=16,
                        inner=32, replicates=4) == []


def test_at_level_and_observed() -> None:
    at = AtLevel(level=0.05, margin=StandardErrors(k=2.0), blocks=4)
    assert at.met_reading(recorded({"level": 0.02, "level_se": 0.01}))
    assert not at.met_reading(recorded({"level": 0.04, "level_se": 0.01}))
    obs = Observed(rules=(at, ValueOfInformation(margin=StandardErrors(k=2.0))))
    assert not obs.met_reading(recorded({"level": 0.0, "level_se": 0.0}))
    assert obs.record()["type"] == "epistemetry.Observed" and len(obs.record()["rules"]) == 2  # type: ignore[arg-type]


def test_recorded_turns_non_finite_numbers_into_none() -> None:
    assert recorded({"a": 1.0, "b": math.inf, "c": math.nan}) == {"a": 1.0, "b": None, "c": None}


def _three_units() -> tuple[LinearGaussian, list[Action[np.ndarray]]]:
    """Three independent units, each measured once now and with a later (nested) forecast to take; one action per
    unit, the first the cheapest."""
    rows = np.vstack([np.eye(3), np.eye(3)])
    A = np.zeros((6, 6))
    for u in range(3):
        A[u, u] = 0.6
        A[u, 3 + u] = 0.6
        A[3 + u, 3 + u] = 0.6
    present = np.array([True] * 3 + [False] * 3)
    b = LinearGaussian(prior_mean=np.zeros(3), prior_cov=np.eye(3), rows=rows,
                       values=np.array([0.3, 0.25, 0.2, np.nan, np.nan, np.nan]), noise_cov=A @ A.T, present=present,
                       predecessor=np.array([-1, -1, -1, 0, 1, 2]))
    acts = [Action(label=f"unit{u}", take=np.arange(6) == 3 + u, cost=c) for u, c in ((0, 1.0), (1, 1.5), (2, 2.0))]
    return b, acts


def test_greedy_batch_of_one_is_kg_star() -> None:
    from epistemetry.design.decide import greedy_batch
    b, acts = _three_units()
    never = ValueOfInformation(margin=StandardErrors(k=0.0))
    cheap = Priced(target=BestArm(), price=1e-12)                    # every action is worth its cost: never met
    single, _ = kg_star(b, np.eye(3), cheap, acts, rng=np.random.default_rng(6), outer=100, inner=200,
                        replicates=20)
    batch = greedy_batch(b, np.eye(3), cheap, acts, never, draws=_now(b, 200), capacity=1, rng=np.random.default_rng(6),
                         outer=100, inner=200, replicates=20)
    assert [p.action.label for p in batch] == [single.label]


def test_greedy_batch_fills_capacity_without_repeating_an_action() -> None:
    from epistemetry.design.decide import greedy_batch
    b, acts = _three_units()
    never = ValueOfInformation(margin=StandardErrors(k=0.0))
    batch = greedy_batch(b, np.eye(3), Priced(target=BestArm(), price=1e-12), acts, never, draws=_now(b, 200), capacity=3,
                         rng=np.random.default_rng(7),
                         outer=100, inner=200, replicates=20)
    labels = [p.action.label for p in batch]
    assert len(labels) == 3 and len(set(labels)) == 3


def test_greedy_batch_stops_filling_when_the_rule_is_met() -> None:
    from epistemetry.design.decide import greedy_batch
    b, acts = _three_units()
    stop = ValueOfInformation(margin=StandardErrors(k=0.0))
    dear = Priced(target=BestArm(), price=10.0)                      # nothing is worth 10 per unit cost
    assert greedy_batch(b, np.eye(3), dear, acts, stop, draws=_now(b, 100), capacity=3, rng=np.random.default_rng(8),
                        outer=50, inner=100, replicates=10) == []


def test_believing_pending_measurements_keeps_the_mean_and_shrinks_the_covariance() -> None:
    b, acts = _three_units()
    nb = b.believe(acts[0].take)
    np.testing.assert_allclose(nb.posterior().mean, b.posterior().mean, atol=1e-12)
    assert nb.posterior().cov[0, 0] < b.posterior().cov[0, 0]
    np.testing.assert_allclose(nb.posterior().cov[1:, 1:], b.posterior().cov[1:, 1:], atol=1e-12)


def test_a_gaussian_belief_s_values_and_draws_are_unchanged_by_the_revision_protocol() -> None:
    """Recorded before revisions became samplers (2026-10-14), and again when values became replicated (2026-11-11):
    `kg_star`, `greedy_batch` and the predictive draws of a Gaussian belief read the same random numbers in the same
    order, and leave the generator where they did."""
    from epistemetry.design.decide import greedy_batch
    b, acts = _three_units()
    rng = np.random.default_rng(11)
    pick, vals = kg_star(b, np.eye(3), BestArm(), acts, rng=rng, outer=16, inner=32, replicates=4)
    assert pick.label == "unit0"
    np.testing.assert_allclose([(v.value, v.se) for v in vals],
                               [(0.09814070169836603, 0.023685083511204453),
                                (0.09865257092614298, 0.014303705447873774),
                                (0.07927541797831633, 0.013561497479004975)], rtol=1e-12)
    assert rng.random() == pytest.approx(0.26107458751027735, rel=1e-15)
    rng = np.random.default_rng(12)
    batch = greedy_batch(b, np.eye(3), Priced(target=ThreeWay(margin=0.1), price=1e-12), acts,
                         ValueOfInformation(margin=StandardErrors(k=0.0)), draws=_now(b, 32), capacity=3, rng=rng,
                         outer=16, inner=32, replicates=4)
    assert [p.action.label for p in batch] == ["unit0", "unit1", "unit2"]
    np.testing.assert_allclose([(p.valuation.value, p.valuation.se) for p in batch],
                               [(0.10009765625, 0.010708843847393217), (0.12109375, 0.03321269776219976),
                                (0.13720703125, 0.02611125549204343)], rtol=1e-12)
    assert rng.random() == pytest.approx(0.03531455786337223, rel=1e-15)
    rng = np.random.default_rng(13)
    assert float(b.draw(np.eye(3), rng, draws=5).sum()) == pytest.approx(5.191991137650855, rel=1e-12)
    assert rng.random() == pytest.approx(0.40873333268977363, rel=1e-15)


def test_kg_star_values_every_action_on_common_random_numbers() -> None:
    """Each action's revision samples from the same random numbers, so two actions with the same revision get the
    same valuation, exactly."""
    b, acts = _three_units()
    twin = Action(label="unit0 again", take=acts[0].take, cost=acts[0].cost)
    _, vals = kg_star(b, np.eye(3), BestArm(), [acts[0], acts[1], twin], rng=np.random.default_rng(14),
                      outer=16, inner=32, replicates=4)
    assert (vals[0].value, vals[0].se) == (vals[2].value, vals[2].se)
    assert vals[1].value != vals[0].value


def test_a_location_scale_revision_is_valued_as_its_draws() -> None:
    from epistemetry.design.decide import location_scale
    rng = np.random.default_rng(15)
    centers, scales, inner = rng.normal(size=(40, 3)), rng.uniform(0.5, 2.0, size=(40, 3)), rng.normal(size=(30, 3))
    after = location_scale(centers, scales, inner)
    assert after.shape == (40, 30, 3)
    np.testing.assert_array_equal(after[7, 4], centers[7] + scales[7] * inner[4])


def test_evidence_compares_by_value() -> None:
    """Arrays element by element and its target by value: the value an `Evidence` holds, not its identity."""
    v = (Valuation(label="+1", value=0.1, se=0.01, cost=1.0),)
    t = Priced(target=ThreeWay(margin=0.1), price=0.01)
    a = Evidence(valuations=v, target=t, draws=np.ones((3, 2)))
    assert a == Evidence(valuations=v, target=t, draws=np.ones((3, 2)))
    assert a != Evidence(valuations=v, target=t, draws=np.zeros((3, 2)))
    assert a != Evidence(valuations=(), target=t, draws=np.ones((3, 2)))
    assert a != Evidence(valuations=v, target=Priced(target=ThreeWay(margin=0.1), price=0.02), draws=np.ones((3, 2)))


# ---- the stop's price is its target's (GeoffChurch/epistemetry#6) ---------------------------------------------------
# What a unit of cost is worth in a target's risk units belongs with the target a stop reads: the evidence carries it
# from that target, and the stop reads it there, so no stop can be paired with another target's price. Only a target
# a stop reads carries one (`PricedTarget`): `Priced` states it beside any target, and `AdoptKeepAskByStake` derives
# its own; a target that only decides or computes a risk has none.

def test_a_priced_target_is_its_target_with_a_price() -> None:
    inner = ThreeWay(margin=0.1)
    priced = Priced(target=inner, price=0.01)
    draws = np.random.default_rng(17).normal(0.05, 0.2, size=(3, 50, 2))
    np.testing.assert_array_equal(priced.risk(draws), inner.risk(draws))
    np.testing.assert_array_equal(priced.regret(draws), inner.regret(draws))
    np.testing.assert_array_equal(priced.decide(draws[0]), inner.decide(draws[0]))
    assert priced.price == 0.01
    assert revive(priced.record()) == priced


def test_a_price_is_positive_and_finite_and_only_a_priced_target_has_one() -> None:
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="price"):
            Priced(target=BestArm(), price=bad)
    for plain in (BestArm(), ThreeWay(margin=0.1), LevelSet(threshold=0.0), AdoptKeepAsk(low=0.01, high=0.1)):
        assert "price" not in {f.name for f in dataclasses.fields(plain)}


def test_value_of_information_holds_no_price_and_reads_the_evidence_s() -> None:
    """The rule records the price it compared against in its reading, so its verdict is re-derived from its record
    and the reading alone."""
    assert "price" not in {f.name for f in dataclasses.fields(ValueOfInformation)}
    with pytest.raises(TypeError):
        ValueOfInformation(price=0.01, margin=StandardErrors(k=2.0))          # type: ignore[call-arg]
    rule = ValueOfInformation(margin=StandardErrors(k=0.0))
    vals = (Valuation(label="a", value=0.005, se=0.0, cost=1.0),)

    def ev(price: float) -> Evidence:
        return Evidence(valuations=vals, target=Priced(target=ThreeWay(margin=0.1), price=price),
                        draws=np.zeros((4, 2)))
    cheap, dear = recorded(rule.reading(ev(0.01))), recorded(rule.reading(ev(0.001)))
    assert cheap["price"] == 0.01 and dear["price"] == 0.001
    assert rule.met_reading(cheap) and not rule.met_reading(dear)      # 0.005 per unit cost is below 0.01, not 0.001
    again = revive(rule.record())
    assert isinstance(again, ValueOfInformation)
    assert again.met_reading(cheap) and not again.met_reading(dear)


class _Spy:
    """A stop rule that keeps every reading it makes, deferring to `inner`."""

    def __init__(self, inner: ValueOfInformation) -> None:
        self.inner = inner
        self.readings: list[dict[str, float]] = []

    def reading(self, e: Evidence) -> dict[str, float]:
        self.readings.append(self.inner.reading(e))
        return self.readings[-1]

    def met_reading(self, r: Mapping[str, float | None]) -> bool:
        return self.inner.met_reading(r)

    def record(self) -> dict[str, object]:
        return self.inner.record()


def test_greedy_batch_prices_its_stop_at_its_target_s_price() -> None:
    b, acts = _three_units()
    spy = _Spy(ValueOfInformation(margin=StandardErrors(k=0.0)))
    greedy_batch(b, np.eye(3), Priced(target=ThreeWay(margin=0.1), price=0.0123), acts, spy, draws=_now(b, 32), capacity=3,
                 rng=np.random.default_rng(16), outer=16, inner=32, replicates=4)
    assert spy.readings and all(r["price"] == 0.0123 for r in spy.readings)


def test_kg_star_and_greedy_batch_value_the_same_on_a_thread_pool_as_serially() -> None:
    """Each action is valued from its own copy of the random state, so where it is valued (`Threads`, `Serial`)
    changes no valuation and no pick, and the caller's state moves on alike."""
    from epistemetry.stats.pools import Serial, Threads
    b, acts = _three_units()
    runs = []
    for pool in (Serial(), Threads(workers=3)):
        rng = np.random.default_rng(16)
        pick, vals = kg_star(b, np.eye(3), BestArm(), acts, rng=rng, outer=16, inner=32, replicates=4, pool=pool)
        picks = greedy_batch(b, np.eye(3), Priced(target=ThreeWay(margin=0.1), price=1e-12), acts,
                             ValueOfInformation(margin=StandardErrors(k=0.0)), draws=_now(b, 32), capacity=2, rng=rng,
                             outer=16, inner=32,
                             replicates=4, pool=pool)
        runs.append((pick.label, vals, [(p.action.label, p.valuation) for p in picks], rng.random()))
    assert runs[0] == runs[1]


def test_a_thread_pool_needs_a_worker() -> None:
    from epistemetry.stats.pools import Threads
    with pytest.raises(ValueError, match="workers"):
        Threads(workers=0)


# ---- LogScore: Lindley information on binary functionals --------------------------------------------------------

def _binary_entropy(q: np.ndarray) -> float:
    q = q[(q > 0) & (q < 1)]
    return float(-(q * np.log2(q) + (1 - q) * np.log2(1 - q)).sum())


def test_the_log_score_risk_is_the_summed_binary_entropy_and_the_mean_regret() -> None:
    rng = np.random.default_rng(0)
    draws = (rng.uniform(size=(500, 4)) < np.array([0.5, 0.1, 0.0, 1.0])).astype(float)
    q = draws.mean(0)
    assert float(LogScore().risk(draws)) == pytest.approx(_binary_entropy(q), rel=1e-12)
    assert float(LogScore().regret(draws).mean()) == pytest.approx(_binary_entropy(q), rel=1e-12)
    np.testing.assert_array_equal(LogScore().decide(draws), q)


def test_an_action_that_informs_nothing_is_worth_exactly_zero_bits() -> None:
    """Common inner draws: an uninformative action's outer draws all hold their replicate's inner draws."""
    rng = np.random.default_rng(1)
    q = rng.uniform(size=19)
    reps = [np.repeat((rng.uniform(size=(200, 19)) < q).astype(float)[None], 40, axis=0) for _ in range(5)]
    v = value(LogScore(), reps)
    assert abs(v.value) < 1e-12 and v.se < 1e-12


def test_an_action_that_reveals_a_fair_coin_is_worth_one_bit() -> None:
    """Each outer draw settles functional 0 (its inner draws all agree); functional 1 is untouched. The risk now is
    read from each replicate's 40 outer draws, so the settled coin reads low by about 1 / (2 * 40 * ln 2)."""
    rng = np.random.default_rng(2)
    o, d = 40, 400

    def one() -> np.ndarray:
        coin = (rng.uniform(size=o) < 0.5).astype(float)
        other = (rng.uniform(size=d) < 0.3).astype(float)
        return np.stack([np.repeat(coin[:, None], d, 1), np.repeat(other[None], o, 0)], axis=-1)

    v = value(LogScore(), (one() for _ in range(10)))
    assert v.value == pytest.approx(1.0 - 1.0 / (2 * 40 * math.log(2)), abs=3 * v.se + 0.005)


def test_the_log_score_reads_only_binary_draws() -> None:
    with pytest.raises(ValueError, match="binary"):
        LogScore().risk(np.array([[0.0, 0.5], [1.0, 1.0]]))


def test_the_standard_error_holds_the_inner_draws_error() -> None:
    """With few inner draws, shared by a replicate's outer draws, most of a value's error is theirs. Batch means over
    the outer draws of one set reported 0.024 here against a spread of 0.039 over seeds; replicates report the
    spread."""
    rev = _rev([0.0, 0.1, 0.2, 0.3], [1.0] * 4, [0.5] * 4)
    vals = [value(BestArm(), replicated(rev, np.random.default_rng(seed), outer=20, inner=50, replicates=20))
            for seed in range(150)]
    spread = float(np.std([v.value for v in vals], ddof=1))
    reported = float(np.sqrt(np.mean([v.se ** 2 for v in vals])))
    assert 0.8 < spread / reported < 1.25


def test_a_value_needs_two_replicates() -> None:
    rev = _rev([0.0], [1.0], [0.5])
    with pytest.raises(ValueError, match="replicates"):
        replicated(rev, np.random.default_rng(0), outer=10, inner=10, replicates=1)
    with pytest.raises(ValueError, match="replicates"):
        value(BestArm(), [rev.draws(np.random.default_rng(0), outer=10, inner=10)])
