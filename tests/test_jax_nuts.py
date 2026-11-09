"""`models.jax_nuts`, on `stats.nuts`'s targets whose answers are known."""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from epistemetry.models.jax_nuts import _schedule, run_chain
from tests.test_nuts import COV, PREC, SDS


def gaussian(x: jax.Array, prec: jax.Array) -> jax.Array:
    return -0.5 * x @ prec @ x


def normal(x: jax.Array, _: None) -> jax.Array:
    return -0.5 * x @ x


def cliff(x: jax.Array, _: None) -> jax.Array:
    """A cliff at x = 1: a proposal past it has an energy error far beyond MAX_ENERGY_ERROR."""
    return -0.5 * x @ x - jnp.where(x[0] > 1.0, 1e6, 0.0)


def _run(logdensity, data, dim, *, warmup, draws, seed):  # type: ignore[no-untyped-def]
    return run_chain(logdensity, data, np.zeros(dim), warmup=warmup, draws=draws, seed=seed, target_accept=0.9,
                     max_depth=10)


def test_it_recovers_the_moments_of_an_anisotropic_gaussian() -> None:
    r = _run(gaussian, PREC, 5, warmup=500, draws=2000, seed=1)
    assert r.draws.shape == (2000, 5)
    assert np.all(np.abs(r.draws.mean(axis=0)) < 0.25 * SDS)
    assert np.max(np.abs(np.cov(r.draws.T) - COV) / np.outer(SDS, SDS)) < 0.25
    assert r.divergences == 0


def test_the_mass_matrix_learns_the_marginal_variances() -> None:
    r = _run(gaussian, PREC, 5, warmup=500, draws=100, seed=2)
    ratio = r.inv_mass / np.diag(COV)
    assert np.all(ratio > 1 / 3) and np.all(ratio < 3)
    assert 0.0 < r.step_size < 5.0


def test_trajectories_stop_at_a_u_turn() -> None:
    r = _run(normal, None, 2, warmup=200, draws=500, seed=3)
    assert r.mean_depth < 5.0 and r.mean_leapfrogs < 30.0


def test_a_run_is_a_function_of_its_seed() -> None:
    a, b, c = (_run(gaussian, PREC, 5, warmup=100, draws=50, seed=s) for s in (7, 7, 8))
    assert np.array_equal(a.draws, b.draws) and not np.array_equal(a.draws, c.draws)


def test_a_divergence_is_counted_and_never_accepted() -> None:
    r = _run(cliff, None, 3, warmup=200, draws=500, seed=4)
    assert r.divergences > 0
    assert np.all(r.draws[:, 0] <= 1.0)


def test_a_non_finite_start_is_refused() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        _run(lambda x, _: jnp.nan * x.sum(), None, 2, warmup=50, draws=10, seed=0)


def test_too_little_warmup_is_refused() -> None:
    with pytest.raises(ValueError, match="warmup"):
        _run(gaussian, PREC, 5, warmup=10, draws=10, seed=0)


def test_the_windows_are_stan_s() -> None:
    """At 1000 warmup iterations: a 75-iteration initial buffer, windows of 25, 50, 100, 200 and the last stretched
    to the 50-iteration terminal buffer (Stan's defaults)."""
    collect, update = _schedule(1000)
    assert np.flatnonzero(collect)[[0, -1]].tolist() == [75, 949]
    assert np.flatnonzero(update).tolist() == [99, 149, 249, 449, 949]


def test_a_chain_s_statistics_agree_with_the_numpy_sampler_s() -> None:
    """The same algorithm on the same target: its draws are other draws (JAX's random numbers), but the adapted step,
    the depth and the trajectory length are the numpy sampler's, within their spread across seeds."""
    from epistemetry.stats.nuts import run_chain as numpy_chain

    def numpy_gaussian(x: np.ndarray) -> tuple[float, np.ndarray]:
        g = PREC @ x
        return float(-0.5 * x @ g), -g

    ours = [_run(gaussian, PREC, 5, warmup=300, draws=300, seed=s) for s in range(6)]
    theirs = [numpy_chain(numpy_gaussian, np.zeros(5), warmup=300, draws=300, seed=s, target_accept=0.9, max_depth=10,
                          freeze=None) for s in range(6)]
    for stat in ("step_size", "mean_depth", "mean_leapfrogs"):
        a, b = (np.array([getattr(r, stat) for r in rs]) for rs in (ours, theirs))
        assert abs(a.mean() - b.mean()) < 3 * np.sqrt(a.var() / 6 + b.var() / 6) + 0.05 * b.mean(), (stat, a, b)
