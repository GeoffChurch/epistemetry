"""The penalized-complexity prior as a SpreadPrior."""
from __future__ import annotations

import math

import numpy as np

from kernelcore.priors import PC_RATE
from kernelcore.spread_priors import PENALIZED_COMPLEXITY, PenalizedComplexity


def test_its_draws_have_the_tail_it_is_named_for() -> None:
    """P(spread > 1) = 0.05: that is what PC_RATE is."""
    d = PENALIZED_COMPLEXITY.sample(np.random.default_rng(0), 3, 20000)
    assert d.shape == (20000, 4, 3)
    assert 0.04 < float(np.mean(d > 1.0)) < 0.06


def test_spreads_read_a_batch_of_parameter_rows() -> None:
    u = np.random.default_rng(1).normal(-1.0, 0.5, (7, 12))
    got = PENALIZED_COMPLEXITY.spreads(u, 3)
    assert got.shape == (7, 4, 3)
    assert np.array_equal(got[2], PENALIZED_COMPLEXITY.spreads(u[2], 3))
    assert np.allclose(got[2].ravel(), np.exp(u[2]))


def test_the_density_and_its_gradient_are_the_exponential_on_the_log_scale() -> None:
    u = np.array([-2.0, -0.5, 0.3, -1.0])
    lp, g = PENALIZED_COMPLEXITY.logp_grad(u, 1, np.zeros((4, 1)))
    sig = np.exp(u)
    assert abs(lp - float(np.sum(math.log(PC_RATE) - PC_RATE * sig + u))) < 1e-12
    assert np.allclose(g, 1.0 - PC_RATE * sig)
    _, g2 = PENALIZED_COMPLEXITY.logp_grad(u, 1, np.full((4, 1), 0.7))
    assert np.allclose(g2 - g, 0.7)          # the likelihood's part passes straight through


def test_it_records_itself() -> None:
    assert PenalizedComplexity(2.0).record() == {"prior": "penalized_complexity", "rate": 2.0}
