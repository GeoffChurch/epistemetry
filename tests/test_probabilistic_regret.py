"""Wilson's stopping rule (NeurIPS 2024, `ProbabilisticRegret`): stop when the posterior probability that the
decision's regret exceeds epsilon is at most delta, by Monte Carlo over the decision's joint draws, which `Evidence`
carries. A target's regret is each draw's loss from the decision the draws imply, and its risk is that regret's mean."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.stats.belief import LinearGaussian
from epistemetry.design.decide import (
    BestArm,
    DrawTarget,
    Evidence,
    LevelSet,
    Priced,
    ProbabilisticRegret,
    StandardErrors,
    ThreeWay,
    recorded,
)

TARGETS = [BestArm(), ThreeWay(margin=0.5), LevelSet(threshold=0.2)]


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: type(t).__name__)
def test_a_targets_risk_is_its_regrets_mean(target: BestArm | ThreeWay | LevelSet) -> None:
    draws = np.random.default_rng(0).normal(0.3, 1.0, size=(7, 400, 3))          # (outer, d, p): vectorized
    np.testing.assert_allclose(target.regret(draws).mean(-1), target.risk(draws), atol=1e-12)
    assert target.regret(draws).shape == (7, 400)
    assert target.regret(draws[0]).shape == (400,)


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: type(t).__name__)
def test_a_targets_risk_is_its_regrets_mean_on_its_boundaries(target: BestArm | ThreeWay | LevelSet) -> None:
    """Draws exactly at +-0.5 (ThreeWay's margin) and 0.2 (LevelSet's threshold), which continuous draws never hit.
    FAULT INJECTION: ThreeWay's regret classing with > rather than >= -> the means differ."""
    grid = np.array([-0.5, 0.0, 0.2, 0.5, 1.0])
    draws = grid[np.random.default_rng(4).integers(0, len(grid), size=(5, 60, 3))]
    np.testing.assert_allclose(target.regret(draws).mean(-1), target.risk(draws), atol=1e-12)


def test_best_arm_regret_is_each_draws_shortfall_from_its_own_best() -> None:
    draws = np.array([[1.0, 3.0], [4.0, 0.0]])          # means 2.5 and 1.5: the decision is arm 0
    np.testing.assert_allclose(BestArm().regret(draws), [2.0, 0.0])


def test_three_way_regret_counts_the_functionals_a_draw_classes_otherwise() -> None:
    draws = np.array([[1.0, 0.0], [1.0, -1.0], [-1.0, 0.0]])     # decided: better, within
    np.testing.assert_array_equal(ThreeWay(margin=0.5).regret(draws), [0, 1, 1])


def _evidence(draws: np.ndarray, target: DrawTarget) -> Evidence:
    """Evidence on `target`, at a price the rule never reads."""
    return Evidence(valuations=(), target=Priced(target=target, price=1.0), draws=draws)


def test_the_reading_is_the_exceedance_fraction_and_the_draw_count() -> None:
    draws = np.array([[1.0, 3.0], [4.0, 0.0], [2.0, 2.5], [3.0, 1.0]])   # regrets of arm 0: 2, 0, 0.5, 0
    rule = ProbabilisticRegret(epsilon=0.4, delta=0.1, margin=StandardErrors(k=0.0))
    assert rule.reading(_evidence(draws, BestArm())) == {"regret_exceedance": 0.5, "regret_draws": 4.0}


def test_a_clear_decision_is_met_and_a_close_one_is_not() -> None:
    rng = np.random.default_rng(1)
    rule = ProbabilisticRegret(epsilon=0.05, delta=0.05, margin=StandardErrors(k=2.0))
    clear = np.column_stack([rng.normal(1.0, 0.1, 4000), rng.normal(0.0, 0.1, 4000)])
    close = np.column_stack([rng.normal(0.05, 0.1, 4000), rng.normal(0.0, 0.1, 4000)])
    assert rule.met_reading(recorded(rule.reading(_evidence(clear, BestArm()))))
    assert not rule.met_reading(recorded(rule.reading(_evidence(close, BestArm()))))


def test_epsilon_forgives_a_small_regret() -> None:
    draws = np.column_stack([np.full(1000, 1.0), np.full(1000, 1.0) + np.linspace(-0.02, 0.02, 1000)])
    strict = ProbabilisticRegret(epsilon=0.0, delta=0.1, margin=StandardErrors(k=2.0))
    lenient = ProbabilisticRegret(epsilon=0.05, delta=0.1, margin=StandardErrors(k=2.0))
    assert not strict.met_reading(recorded(strict.reading(_evidence(draws, BestArm()))))
    assert lenient.met_reading(recorded(lenient.reading(_evidence(draws, BestArm()))))


def test_the_margin_is_the_score_bound_so_no_exceedance_in_few_draws_is_not_enough() -> None:
    """The standard error is taken at delta itself (the Wilson score interval), so zero exceedances among d draws
    bound the probability only to about k^2 / d. FAULT INJECTION: p + k * se at the estimate -> met at d = 20."""
    rule = ProbabilisticRegret(epsilon=0.0, delta=0.05, margin=StandardErrors(k=2.0))
    assert not rule.met_reading({"regret_exceedance": 0.0, "regret_draws": 20.0})       # 4 / 20 is not below 0.05
    assert rule.met_reading({"regret_exceedance": 0.0, "regret_draws": 2000.0})
    assert not rule.met_reading({"regret_exceedance": 0.04, "regret_draws": 100.0})     # 0.04 is not 2 SE below 0.05
    exact = ProbabilisticRegret(epsilon=0.0, delta=0.05, margin=StandardErrors(k=0.0))
    assert exact.met_reading({"regret_exceedance": 0.05, "regret_draws": 100.0})       # k = 0: the estimate itself
    assert not rule.met_reading({"regret_exceedance": None, "regret_draws": 100.0})


def test_the_rule_refuses_impossible_parameters_and_records_itself() -> None:
    with pytest.raises(ValueError, match="epsilon"):
        ProbabilisticRegret(epsilon=-0.1, delta=0.05, margin=StandardErrors(k=2.0))
    for bad in (0.0, 1.0, math.nan):
        with pytest.raises(ValueError, match="delta"):
            ProbabilisticRegret(epsilon=0.0, delta=bad, margin=StandardErrors(k=2.0))
    rule = ProbabilisticRegret(epsilon=0.0, delta=0.05, margin=StandardErrors(k=2.0))
    assert rule.record() == {"type": "epistemetry.ProbabilisticRegret", "epsilon": 0.0, "delta": 0.05,
                             "margin": {"type": "epistemetry.StandardErrors", "k": 2.0}}


def test_the_rule_reads_the_evidence_s_target_and_holds_none_of_its_own() -> None:
    """The decision a regret bound judges is the one the evidence's values are of: a rule holding a target of its own
    could be paired with another (GeoffChurch/epistemetry#6's hand pairing, for the price). The same draws read by two
    targets give each target's regret."""
    import dataclasses
    assert "target" not in {f.name for f in dataclasses.fields(ProbabilisticRegret)}
    draws = np.array([[1.0, 0.0], [1.0, -1.0], [-1.0, 0.0]])       # BestArm: regret 0, 0, 1; ThreeWay: 0, 1, 1
    rule = ProbabilisticRegret(epsilon=0.5, delta=0.5, margin=StandardErrors(k=0.0))
    assert rule.reading(_evidence(draws, BestArm()))["regret_exceedance"] == pytest.approx(1 / 3)
    assert rule.reading(_evidence(draws, ThreeWay(margin=0.5)))["regret_exceedance"] == pytest.approx(2 / 3)


def test_a_belief_s_draws_read_the_posterior_now() -> None:
    b = LinearGaussian(prior_mean=np.zeros(2), prior_cov=np.eye(2), rows=np.eye(2), values=np.array([1.0, np.nan]),
                       noise_cov=np.eye(2), present=np.array([True, False]), predecessor=np.array([-1, -1]))
    F = np.array([[1.0, 0.0], [1.0, 1.0]])
    d = b.draw(F, np.random.default_rng(2), draws=200_000)
    # unit 0's posterior is N(0.5, 0.5) and unit 1's N(0, 1): F reads unit 0 and the sum
    np.testing.assert_allclose(d.mean(0), [0.5, 0.5], atol=0.01)
    np.testing.assert_allclose(np.cov(d.T), [[0.5, 0.5], [0.5, 1.5]], atol=0.02)


def test_greedy_batch_stops_on_probabilistic_regret_once_the_decision_is_clear() -> None:
    from epistemetry.design.decide import Action, greedy_batch
    rows = np.vstack([np.eye(2), np.eye(2)])
    present = np.array([True, True, False, False])
    acts = [Action(label=f"unit{u}", take=np.arange(4) == 2 + u, cost=1.0) for u in (0, 1)]
    rule = ProbabilisticRegret(epsilon=0.0, delta=0.05, margin=StandardErrors(k=2.0))

    def belief(gap: float) -> LinearGaussian:
        return LinearGaussian(prior_mean=np.zeros(2), prior_cov=np.eye(2), rows=rows,
                              values=np.array([gap, 0.0, np.nan, np.nan]), noise_cov=0.01 * np.eye(4),
                              present=present, predecessor=np.array([-1, -1, 0, 1]))
    def _now(b: LinearGaussian) -> np.ndarray:                             # the decision's draws, as many as the
        return b.draw(np.eye(2), np.random.default_rng(4), draws=400)       # margin needs

    target = Priced(target=BestArm(), price=1.0)                           # a regret bound reads no price
    clear = greedy_batch(belief(5.0), np.eye(2), target, acts, rule, draws=_now(belief(5.0)), capacity=2,
                         rng=np.random.default_rng(3), outer=40, inner=400, replicates=10)
    close = greedy_batch(belief(0.01), np.eye(2), target, acts, rule, draws=_now(belief(0.01)), capacity=2,
                         rng=np.random.default_rng(3), outer=40, inner=400, replicates=10)
    assert clear == [] and len(close) == 2
