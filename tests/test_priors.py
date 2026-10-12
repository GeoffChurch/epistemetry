"""Shrinkage, against its closed forms (epistemetry.stats.priors)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.stats.priors import PC_RATE, beta_shrink, pc_rate, shrink, shrink_chain


@pytest.mark.parametrize("u, alpha", [(1.0, 0.05), (0.5, 0.01), (3.0, 0.5)])
def test_pc_rate_puts_alpha_of_the_mass_above_u(u: float, alpha: float) -> None:
    """An exponential's tail is exp(-rate * u), so P(spread > u) = alpha exactly."""
    assert math.exp(-pc_rate(u, alpha) * u) == pytest.approx(alpha, rel=1e-12)


def test_the_default_rate_is_one_in_twenty_above_one() -> None:
    assert PC_RATE == pc_rate(1.0, 0.05) == pytest.approx(math.log(20.0), rel=1e-15)


@pytest.mark.parametrize("u, alpha", [(0.0, 0.05), (-1.0, 0.05), (1.0, 0.0), (1.0, 1.0)])
def test_pc_rate_rejects_a_statement_that_is_not_a_prior(u: float, alpha: float) -> None:
    with pytest.raises(ValueError):
        pc_rate(u, alpha)


def test_zero_strength_is_the_raw_proportions() -> None:
    counts = np.array([[3, 1, 0], [0, 2, 2]])
    got = shrink(counts, np.array([0.2, 0.3, 0.5]), 0.0)
    np.testing.assert_allclose(got, counts / counts.sum(axis=1, keepdims=True), rtol=0, atol=1e-15)


def test_zero_counts_are_the_parent() -> None:
    parent = np.array([0.2, 0.3, 0.5])
    np.testing.assert_allclose(shrink(np.zeros((2, 3)), parent, 4.0), [parent, parent],
                               rtol=0, atol=1e-15)


def test_shrink_is_the_dirichlet_posterior_mean() -> None:
    """(counts + k * parent) / (n + k): 4 counts and 2 pseudo-counts split 1:1."""
    got = shrink(np.array([3.0, 1.0]), np.array([0.5, 0.5]), 2.0)
    np.testing.assert_allclose(got, [4 / 6, 2 / 6], rtol=1e-15)


def test_shrink_takes_one_parent_and_one_strength_per_row() -> None:
    counts = np.array([[1.0, 1.0], [4.0, 0.0]])
    parents = np.array([[1.0, 0.0], [0.0, 1.0]])
    got = shrink(counts, parents, np.array([2.0, 4.0]))
    np.testing.assert_allclose(got, [[3 / 4, 1 / 4], [4 / 8, 4 / 8]], rtol=1e-15)


def test_a_row_with_no_counts_and_no_strength_has_no_estimate() -> None:
    with pytest.raises(ValueError):
        shrink(np.zeros(3), np.full(3, 1 / 3), 0.0)


def test_a_chain_of_empty_levels_collapses_to_its_top() -> None:
    top = np.array([0.1, 0.6, 0.3])
    chain = shrink_chain([np.zeros(3), np.zeros(3), np.zeros(3)], top, [5.0, 2.0, 1.0])
    assert len(chain) == 3
    for level in chain:
        np.testing.assert_allclose(level, top, rtol=0, atol=1e-15)


def test_a_chain_shrinks_each_level_toward_the_one_above() -> None:
    top = np.array([0.5, 0.5])
    population, own = np.array([8.0, 0.0]), np.array([0.0, 2.0])
    chain = shrink_chain([population, own], top, [2.0, 2.0])
    first = (population + 2.0 * top) / 10.0
    np.testing.assert_allclose(chain[0], first, rtol=1e-15)
    np.testing.assert_allclose(chain[1], (own + 2.0 * first) / 4.0, rtol=1e-15)


def test_a_chain_needs_one_strength_per_level() -> None:
    with pytest.raises(ValueError):
        shrink_chain([np.zeros(2)], np.array([0.5, 0.5]), [1.0, 1.0])


def test_beta_shrink_closed_forms() -> None:
    assert beta_shrink(3, 10, 0.5, 0.0) == pytest.approx(0.3, rel=1e-15)     # raw rate
    assert beta_shrink(0, 0, 0.2, 5.0) == pytest.approx(0.2, rel=1e-15)      # the prior mean
    assert beta_shrink(3, 10, 0.5, 10.0) == pytest.approx(8 / 20, rel=1e-15)
    assert beta_shrink(3, 10, 0.5, 2.0) == shrink(np.array([3.0, 7.0]), np.array([0.5, 0.5]), 2.0)[0]


@pytest.mark.parametrize("args", [(4, 3, 0.5, 1.0), (1, 3, 1.5, 1.0), (1, 3, 0.5, -1.0),
                                  (0, 0, 0.5, 0.0)])
def test_beta_shrink_rejects_what_has_no_estimate(args: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        beta_shrink(*args)
