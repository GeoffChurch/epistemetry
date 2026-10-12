"""The shares prior's coordinates, density and gradient."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.stats import shares


@pytest.mark.parametrize("k", [0, 1, 3])
def test_the_gradient_equals_finite_differences(k: int) -> None:
    rng = np.random.default_rng(k)
    c = rng.normal(0.0, 0.7, shares.n_coords(k))
    a, b = rng.normal(), rng.normal(size=k)       # a linear function of the log spreads

    def value(x: np.ndarray) -> float:
        res, fac = shares.spreads(0.0, shares.divide(x, k))
        return shares.log_prior(x, k) + a * float(np.log(res)) + float(b @ np.log(fac))

    res, fac = shares.spreads(0.0, shares.divide(c, k))
    got = shares.gradient(c, k, a, b)
    eps = 1e-6
    num = np.array([(value(c + eps * u) - value(c - eps * u)) / (2 * eps)
                    for u in np.eye(len(c))])
    assert np.allclose(got, num, rtol=1e-6, atol=1e-8)


def test_the_spreads_add_up_to_the_total() -> None:
    d = shares.divide(np.array([0.3, -1.0, 0.5]), 3)
    res, fac = shares.spreads(np.log(2.0), d)
    assert abs(float(res) ** 2 + float(np.sum(fac ** 2)) - 4.0) < 1e-12
    assert abs(float(np.sum(d.factors)) - 1.0) < 1e-12


def test_without_factors_the_residual_is_the_total() -> None:
    d = shares.divide(np.empty(0), 0)
    res, fac = shares.spreads(np.log(1.7), d)
    assert float(res) == pytest.approx(1.7) and fac.shape == (0,)
    assert shares.log_prior(np.empty(0), 0) == 0.0


def test_draws_from_the_prior_have_its_means() -> None:
    d = shares.sample(np.random.default_rng(0), 4, 40000)
    assert abs(float(d.residual.mean()) - 2.0 / 3.0) < 0.01          # Beta(2, 1)
    assert np.allclose(d.factors.mean(axis=0), 0.25, atol=0.01)      # Dirichlet(1)


def test_a_coordinate_count_that_does_not_fit_is_refused() -> None:
    with pytest.raises(ValueError, match="coordinates"):
        shares.divide(np.zeros(2), 3)
