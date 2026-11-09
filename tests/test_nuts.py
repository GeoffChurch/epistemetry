"""The no-U-turn sampler, on targets whose answers are known."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.stats.nuts import run_chain

SDS = np.array([0.1, 1.0, 10.0, 3.0, 0.5])
# a correlation of 0.6 between the second and third coordinates
COV = np.diag(SDS**2)
COV[1, 2] = COV[2, 1] = 0.6 * SDS[1] * SDS[2]
PREC = np.linalg.inv(COV)


def gaussian(x: np.ndarray) -> tuple[float, np.ndarray]:
    g = PREC @ x
    return float(-0.5 * x @ g), -g


def test_it_recovers_the_moments_of_an_anisotropic_gaussian() -> None:
    r = run_chain(gaussian, np.zeros(5), warmup=500, draws=2000, seed=1, target_accept=0.9, max_depth=10)
    assert r.draws.shape == (2000, 5)
    assert np.all(np.abs(r.draws.mean(axis=0)) < 0.25 * SDS)
    got = np.cov(r.draws.T)
    assert np.max(np.abs(got - COV) / np.outer(SDS, SDS)) < 0.25
    assert r.divergences == 0


def test_the_mass_matrix_learns_the_marginal_variances() -> None:
    r = run_chain(gaussian, np.zeros(5), warmup=500, draws=100, seed=2, target_accept=0.9, max_depth=10)
    ratio = r.inv_mass / np.diag(COV)
    assert np.all(ratio > 1 / 3) and np.all(ratio < 3)
    assert 0.0 < r.step_size < 5.0


def test_trajectories_stop_at_a_u_turn() -> None:
    def normal2(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(-0.5 * x @ x), -x

    r = run_chain(normal2, np.zeros(2), warmup=200, draws=500, seed=3, target_accept=0.9, max_depth=10)
    assert r.mean_depth < 5.0 and r.mean_leapfrogs < 30.0


def test_a_run_is_a_function_of_its_seed() -> None:
    a = run_chain(gaussian, np.zeros(5), warmup=100, draws=50, seed=7, target_accept=0.9, max_depth=10)
    b = run_chain(gaussian, np.zeros(5), warmup=100, draws=50, seed=7, target_accept=0.9, max_depth=10)
    c = run_chain(gaussian, np.zeros(5), warmup=100, draws=50, seed=8, target_accept=0.9, max_depth=10)
    assert np.array_equal(a.draws, b.draws) and not np.array_equal(a.draws, c.draws)


def test_a_divergence_is_counted_and_never_accepted() -> None:
    """A cliff at x = 1: a proposal past it has an energy error far beyond MAX_ENERGY_ERROR."""
    def cliff(x: np.ndarray) -> tuple[float, np.ndarray]:
        return (float(-0.5 * x @ x - (1e6 if x[0] > 1.0 else 0.0)), -x)

    r = run_chain(cliff, np.zeros(3), warmup=200, draws=500, seed=4, target_accept=0.9, max_depth=10)
    assert r.divergences > 0
    assert np.all(r.draws[:, 0] <= 1.0)


def test_a_non_finite_start_is_refused() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        run_chain(lambda x: (float("nan"), x), np.zeros(2), warmup=50, draws=10, seed=0, target_accept=0.9,
                  max_depth=10)


def test_too_little_warmup_is_refused() -> None:
    with pytest.raises(ValueError, match="warmup"):
        run_chain(gaussian, np.zeros(5), warmup=10, draws=10, seed=0, target_accept=0.9, max_depth=10)

