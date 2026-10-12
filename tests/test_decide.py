"""The decision layer's targets, values, policy and stopping (docs/superpowers/specs/2026-10-11-decision-layer-design.md
§1-2, step 2): risks on joint draws of functionals, an action's value from a Gaussian revision, KG* over actions
divided by cost, and the reading-then-decision stopping rules. Monte Carlo values are pinned to closed forms."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from epistemetry.design.belief import GaussianRevision, LinearGaussian
from epistemetry.design.decide import (
    Action,
    AtLevel,
    BestArm,
    DrawTarget,
    Evidence,
    LevelSet,
    Observed,
    Precedence,
    StandardErrors,
    ThreeWay,
    Valuation,
    ValueOfInformation,
    gaussian_draws,
    kg_star,
    recorded,
    value,
)

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()


def _rev(centre: list[float], var_now: list[float], var_after: list[float]) -> GaussianRevision:
    c = np.array(centre)
    now, after = np.diag(var_now), np.diag(var_after)
    return GaussianRevision(centre=c, cov_now=now, cov_after=after, shift_cov=now - after)


def _value(target: DrawTarget, rev: GaussianRevision, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    centres, scales, inner = gaussian_draws(rev, rng, outer=4000, inner=400)
    v = value(target, centres, scales, inner, blocks=20)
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


def _belief() -> tuple[LinearGaussian, Precedence]:
    """Two units, two forecasts each (now, later; the later one's error nested in the earlier one's), the later
    forecasts not yet taken; the later forecast of each unit requires its earlier one."""
    rows = np.vstack([np.eye(2), np.eye(2)])
    A = np.array([[1.0, 0.0, 0.8, 0.0], [0.0, 1.0, 0.0, 0.8], [0.0, 0.0, 0.8, 0.0], [0.0, 0.0, 0.0, 0.8]]) * 0.5
    present = np.array([True, True, False, False])
    b = LinearGaussian(prior_mean=np.zeros(2), prior_cov=np.eye(2), rows=rows,
                       values=np.array([0.2, 0.0, np.nan, np.nan]), noise_cov=A @ A.T, present=present)
    return b, Precedence(predecessor=np.array([-1, -1, 0, 1]))


def test_kg_star_picks_the_best_value_per_cost_and_reports_every_action() -> None:
    b, prec = _belief()
    cheap = Action(label="unit0", present_after=np.array([True, True, True, False]), cost=1.0)
    dear = Action(label="unit1", present_after=np.array([True, True, False, True]), cost=50.0)
    pick, vals = kg_star(b, np.eye(2), BestArm(), [cheap, dear], prec, rng=np.random.default_rng(4), outer=2000,
                         inner=200, blocks=20)
    assert pick.label == "unit0"
    assert {v.label for v in vals} == {"unit0", "unit1"}
    assert all(math.isfinite(v.value) and v.cost > 0 for v in vals)


def test_precedence_refuses_a_measurement_before_its_predecessor() -> None:
    b, prec = _belief()
    b0 = LinearGaussian(prior_mean=b.prior_mean, prior_cov=b.prior_cov, rows=b.rows,
                        values=np.array([0.2, np.nan, np.nan, np.nan]), noise_cov=b.noise_cov,
                        present=np.array([True, False, False, False]))
    jump = Action(label="unit1 later", present_after=np.array([True, False, False, True]), cost=1.0)
    with pytest.raises(ValueError, match="predecessor"):
        kg_star(b0, np.eye(2), BestArm(), [jump], prec, rng=np.random.default_rng(5), outer=100, inner=20, blocks=4)


def test_value_of_information_is_met_only_when_every_value_clears_the_margin() -> None:
    rule = ValueOfInformation(price=0.01, margin=StandardErrors(k=2.0))
    low = [Valuation(label="a", value=0.002, se=0.001, cost=1.0), Valuation(label="b", value=0.0, se=0.0, cost=2.0)]
    near = [Valuation(label="a", value=0.008, se=0.002, cost=1.0)]
    def ev(vals: list[Valuation]) -> Evidence:
        return Evidence(valuations=tuple(vals), level=math.nan, level_se=math.nan, draws=np.zeros((4, 2)))
    assert rule.met_reading(recorded(rule.reading(ev(low))))
    assert not rule.met_reading(recorded(rule.reading(ev(near))))       # 0.008 + 2 * 0.002 is not below 0.01
    assert not rule.met_reading(recorded(rule.reading(ev([]))))         # nothing valued: nothing to conclude
    assert not rule.met_reading(recorded(rule.reading(ev([Valuation("a", math.nan, 0.0, 1.0)]))))


def test_at_level_and_observed() -> None:
    at = AtLevel(level=0.05, margin=StandardErrors(k=2.0))
    ev = Evidence(valuations=(), level=0.02, level_se=0.01, draws=np.zeros((4, 2)))
    assert at.reading(ev) == {"level": 0.02, "level_se": 0.01}
    assert at.met_reading(recorded({"level": 0.02, "level_se": 0.01}))
    assert not at.met_reading(recorded({"level": 0.04, "level_se": 0.01}))
    obs = Observed(rules=(at, ValueOfInformation(price=0.01, margin=StandardErrors(k=2.0))))
    assert not obs.met_reading(recorded({"level": 0.0, "level_se": 0.0}))
    assert obs.record()["stop"] == "observed"


def test_recorded_turns_non_finite_numbers_into_none() -> None:
    assert recorded({"a": 1.0, "b": math.inf, "c": math.nan}) == {"a": 1.0, "b": None, "c": None}


def _three_units() -> tuple[LinearGaussian, Precedence, list[Action]]:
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
                       values=np.array([0.3, 0.25, 0.2, np.nan, np.nan, np.nan]), noise_cov=A @ A.T, present=present)
    acts = [Action(label=f"unit{u}", present_after=present | (np.arange(6) == 3 + u), cost=c)
            for u, c in ((0, 1.0), (1, 1.5), (2, 2.0))]
    return b, Precedence(predecessor=np.array([-1, -1, -1, 0, 1, 2])), acts


def test_greedy_batch_of_one_is_kg_star() -> None:
    from epistemetry.design.decide import greedy_batch
    b, prec, acts = _three_units()
    never = ValueOfInformation(price=1e-12, margin=StandardErrors(k=0.0))
    single, _ = kg_star(b, np.eye(3), BestArm(), acts, prec, rng=np.random.default_rng(6), outer=2000, inner=200,
                        blocks=20)
    batch = greedy_batch(b, np.eye(3), BestArm(), acts, prec, never, capacity=1, rng=np.random.default_rng(6),
                         outer=2000, inner=200, blocks=20)
    assert [p.action.label for p in batch] == [single.label]


def test_greedy_batch_fills_capacity_without_repeating_an_action() -> None:
    from epistemetry.design.decide import greedy_batch
    b, prec, acts = _three_units()
    never = ValueOfInformation(price=1e-12, margin=StandardErrors(k=0.0))
    batch = greedy_batch(b, np.eye(3), BestArm(), acts, prec, never, capacity=3, rng=np.random.default_rng(7),
                         outer=2000, inner=200, blocks=20)
    labels = [p.action.label for p in batch]
    assert len(labels) == 3 and len(set(labels)) == 3


def test_greedy_batch_stops_filling_when_the_rule_is_met() -> None:
    from epistemetry.design.decide import greedy_batch
    b, prec, acts = _three_units()
    dear = ValueOfInformation(price=10.0, margin=StandardErrors(k=0.0))       # nothing is worth 10 per unit cost
    assert greedy_batch(b, np.eye(3), BestArm(), acts, prec, dear, capacity=3, rng=np.random.default_rng(8),
                        outer=500, inner=100, blocks=10) == []


def test_believing_pending_measurements_keeps_the_mean_and_shrinks_the_covariance() -> None:
    from epistemetry.design.belief import posterior
    from epistemetry.design.decide import believe_pending
    b, _, acts = _three_units()
    nb = believe_pending(b, acts[0].present_after)
    np.testing.assert_allclose(posterior(nb).mean, posterior(b).mean, atol=1e-12)
    assert posterior(nb).cov[0, 0] < posterior(b).cov[0, 0]
    np.testing.assert_allclose(posterior(nb).cov[1:, 1:], posterior(b).cov[1:, 1:], atol=1e-12)
