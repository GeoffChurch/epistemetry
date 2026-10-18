"""The finite-population Bayesian bootstrap (`epistemetry.stats.urn`): the population's arm means given the units
observed so far, every unobserved unit a Polya urn draw from the observed ones (one ball each), exact once every
unit is observed. Pinned against a brute-force sequential urn."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.design.decide import Action, BestArm, LevelSet, ThreeWay, kg_star, value
from epistemetry.stats.urn import FinitePopulation

#: The price the targets here state; no stop here compares a value per cost against it.
UNREAD = 1.0

ROWS = np.array([[1.0, 0.5], [-0.5, 0.2], [2.0, 1.0], [0.0, -0.4], [0.7, 0.1]])     # 5 units seen, two arms


def _urn_means(seen: np.ndarray, population: int, rng: np.random.Generator, sims: int) -> np.ndarray:
    """Brute force: draw each unobserved unit by a sequential Polya urn over the balls so far."""
    out = np.empty((sims, seen.shape[1]))
    for s in range(sims):
        balls = list(seen)
        while len(balls) < population:
            balls.append(balls[int(rng.integers(len(balls)))])
        out[s] = np.mean(balls, axis=0)
    return out


def test_the_moments_are_the_urn_s_exactly() -> None:
    b = FinitePopulation(population=12, observed=ROWS)
    mean, cov = b.moments(np.eye(2))
    sims = _urn_means(ROWS, 12, np.random.default_rng(0), 40_000)
    np.testing.assert_allclose(mean, ROWS.mean(0), atol=1e-12)
    np.testing.assert_allclose(mean, sims.mean(0), atol=0.01)
    np.testing.assert_allclose(cov, np.cov(sims.T), rtol=0.04, atol=1e-4)


def test_draws_match_the_moments_through_any_functionals() -> None:
    b = FinitePopulation(population=12, observed=ROWS)
    F = np.array([[1.0, -1.0], [0.5, 0.5]])
    d = b.draw(F, np.random.default_rng(1), draws=100_000)
    mean, cov = b.moments(F)
    np.testing.assert_allclose(d.mean(0), mean, atol=0.01)
    np.testing.assert_allclose(np.cov(d.T), cov, rtol=0.03, atol=1e-4)


def test_a_fully_observed_population_is_known_exactly() -> None:
    b = FinitePopulation(population=5, observed=ROWS)
    mean, cov = b.moments(np.eye(2))
    np.testing.assert_allclose(cov, 0.0, atol=1e-15)
    d = b.draw(np.eye(2), np.random.default_rng(2), draws=10)
    np.testing.assert_allclose(d, np.broadcast_to(ROWS.mean(0), d.shape), atol=1e-15)
    assert not b.adds(1)


def test_the_joint_urn_keeps_the_arms_correlation_through_their_units() -> None:
    """A unit is a ball holding every arm's value, so arms that move together across units move together in the
    population: here the second arm is twice the first on every unit seen."""
    seen = np.column_stack([ROWS[:, 0], 2 * ROWS[:, 0]])
    d = FinitePopulation(population=30, observed=seen).draw(np.eye(2), np.random.default_rng(3), draws=2000)
    np.testing.assert_allclose(d[:, 1], 2 * d[:, 0], atol=1e-12)


def test_an_action_observes_a_number_of_units_within_what_is_left() -> None:
    b = FinitePopulation(population=8, observed=ROWS)
    assert b.adds(1) and b.adds(3) and not b.adds(0)
    for bad in (0, 4, -1):
        with pytest.raises(ValueError, match="units"):
            b.revise(bad, np.eye(2))
    with pytest.raises(ValueError, match="at least one"):
        FinitePopulation(population=8, observed=np.empty((0, 2)))
    with pytest.raises(ValueError, match="population"):
        FinitePopulation(population=4, observed=ROWS)


def test_a_revision_s_draws_pooled_over_its_outcomes_are_the_belief_now() -> None:
    """The preposterior is a mixture whose pooled draws are the predictive now (what `value`'s risk now reads)."""
    b = FinitePopulation(population=12, observed=ROWS)
    # one revision's outer and inner draws are each one shared set, so its pooled spread carries the Monte Carlo
    # error of a few hundred draws (one at 500 x 8000 read 9% low): pool independent revisions
    afters = [b.revise(3, np.eye(2)).draws(np.random.default_rng(40 + i), outer=400, inner=400) for i in range(12)]
    assert afters[0].shape == (400, 400, 2)
    after = afters[0]
    mean, cov = b.moments(np.eye(2))
    pooled = np.concatenate([a.reshape(-1, 2) for a in afters])
    np.testing.assert_allclose(pooled.mean(0), mean, atol=0.01)
    np.testing.assert_allclose(np.cov(pooled.T), cov, rtol=0.05, atol=1e-4)
    # each outcome leaves each arm less spread than it has now
    assert np.all(after.var(1).mean(0) < np.diag(cov))


def test_observing_every_remaining_unit_leaves_nothing_unknown_so_it_is_worth_the_risk_now() -> None:
    b = FinitePopulation(population=9, observed=ROWS)
    after = b.revise(4, np.eye(2)).draws(np.random.default_rng(5), outer=400, inner=50)
    np.testing.assert_allclose(after.std(1), 0.0, atol=1e-12)
    target = LevelSet(threshold=0.5, price=UNREAD)
    v = value(target, after, blocks=20)
    now = float(target.risk(b.draw(np.eye(2), np.random.default_rng(6), draws=200_000)))
    assert abs(v.value - now) < 4 * v.se + 0.01, (v, now)


def test_believing_pending_units_keeps_the_mean_and_shrinks_the_spread() -> None:
    b = FinitePopulation(population=12, observed=ROWS)
    nb = b.believe(3)
    m0, c0 = b.moments(np.eye(2))
    m1, c1 = nb.moments(np.eye(2))
    np.testing.assert_allclose(m1, m0, atol=1e-12)
    assert np.all(np.diag(c1) < np.diag(c0))
    assert nb.adds(4) and not nb.adds(5)


def test_kg_star_reads_the_urn_and_values_seeing_more_above_seeing_fewer() -> None:
    b = FinitePopulation(population=40, observed=ROWS)
    acts = [Action(label=f"+{h}", take=h, cost=1.0) for h in (1, 5, 35)]
    _, vals = kg_star(b, np.array([[1.0, -1.0]]), ThreeWay(margin=0.2, price=UNREAD), acts,
                      rng=np.random.default_rng(7), outer=400, inner=100, blocks=10)
    assert vals[0].value < vals[1].value < vals[2].value
    assert all(math.isfinite(v.se) for v in vals)


def test_best_arm_on_the_urn() -> None:
    b = FinitePopulation(population=40, observed=ROWS)
    _, vals = kg_star(b, np.eye(2), BestArm(price=UNREAD), [Action(label="+10", take=10, cost=1.0)],
                      rng=np.random.default_rng(8), outer=400, inner=100, blocks=10)
    assert vals[0].value > 0
