"""The penalized-complexity prior as a SpreadPrior."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import stats

from epistemetry.models.posterior import Sampling
from epistemetry.ratings.posterior import sample
from epistemetry.ratings.spread_priors import PENALIZED_COMPLEXITY, PenalizedComplexity, Pooled
from epistemetry.stats.priors import PC_RATE
from tests.pairwise_sim import data_of, sampled, simulate

S = 3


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


def test_every_hyperparameter_is_stated() -> None:
    """A spread prior's numbers change the answer, so the caller states each one: no field has a default. The
    penalized-complexity prior at `PC_RATE` is named, `PENALIZED_COMPLEXITY`, for a caller to choose by name."""
    with pytest.raises(TypeError):
        PenalizedComplexity()                                                  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Pooled(mean=math.log(0.25), mean_sd=1.5)                               # type: ignore[call-arg]
    assert all(f.default is dataclasses.MISSING for c in (PenalizedComplexity, Pooled) for f in dataclasses.fields(c))
    assert PENALIZED_COMPLEXITY == PenalizedComplexity(rate=PC_RATE)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="rate"):
            PenalizedComplexity(rate=bad)
        with pytest.raises(ValueError, match="scale"):
            Pooled(mean=math.log(0.25), mean_sd=1.5, scale=bad)


def test_it_records_itself() -> None:
    assert PenalizedComplexity(rate=2.0).record() == {"type": "epistemetry.PenalizedComplexity", "rate": 2.0}


#: The weakly informative population consumer measures the pooled prior at (its research/measure_spread_prior.py):
#: offsets' spreads centred at 0.25.
WEAK = Pooled(mean=math.log(0.25), mean_sd=1.5, scale=1.0)


def _u(rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.normal(-1.0, 0.5, 4), rng.normal(-0.5, 0.3, 4),
                           rng.normal(0.0, 0.7, 4 * S)])


def test_the_pooled_gradient_is_exact() -> None:
    rng = np.random.default_rng(0)
    u, g_ls = _u(rng), rng.normal(0.0, 1.0, (4, S))

    def total(x: np.ndarray) -> float:
        return WEAK.logp_grad(x, S, np.zeros((4, S)))[0] + float(
            np.sum(g_ls * np.log(WEAK.spreads(x, S))))

    _, g = WEAK.logp_grad(u, S, g_ls)
    eps = 1e-6
    num = np.array([(total(u + eps * e) - total(u - eps * e)) / (2 * eps) for e in np.eye(u.size)])
    assert np.max(np.abs(num - g)) < 1e-6


def test_the_pooled_density_equals_an_independent_evaluation() -> None:
    p, rng = WEAK, np.random.default_rng(1)

    def direct(u: np.ndarray) -> float:
        m, ls, eps = u[:4], u[4:8], u[8:]
        return float(stats.norm.logpdf(m, p.mean, p.mean_sd).sum()
                     + stats.halfnorm.logpdf(np.exp(ls), scale=p.scale).sum() + ls.sum()
                     + stats.norm.logpdf(eps).sum())

    def density(u: np.ndarray) -> float:
        return p.logp_grad(u, S, np.zeros((4, S)))[0]

    a, b = _u(rng), _u(rng)
    assert abs((density(b) - density(a)) - (direct(b) - direct(a))) < 1e-9


def test_pooled_draws_share_a_population_and_have_its_centre() -> None:
    d = WEAK.sample(np.random.default_rng(2), S, 20000)
    assert d.shape == (20000, 4, S) and bool(np.all(d > 0))
    log = np.log(d[:, 0, :])
    assert abs(float(log.mean()) - math.log(0.25)) < 0.1
    assert float(np.corrcoef(log[:, 0], log[:, 1])[0, 1]) > 0.1        # a shared m
    indep = np.log(PENALIZED_COMPLEXITY.sample(np.random.default_rng(2), S, 20000)[:, 0, :])
    assert abs(float(np.corrcoef(indep[:, 0], indep[:, 1])[0, 1])) < 0.05


def test_pooling_pulls_a_data_poor_instruments_offset_spread_toward_the_population() -> None:
    """Five instruments see 8 items about 250 times each with a true offset spread of 1.2; a sixth
    judged 12 times. Its own data say little about its offsets; the penalized-complexity prior
    says they are small; the pooled prior says they are like its peers'."""
    cs, _ = simulate(np.random.default_rng(3), 8, tuple((0.0, 0.0, 9) for _ in range(6)),
                     1500, su=1.2)
    poor = [c for c in cs if c.instrument == 5][:12]
    data = data_of([c for c in cs if c.instrument != 5] + poor, 8, 6)
    s = Sampling(chains=2, warmup=400, draws=400, target_accept=0.9, max_depth=10)
    pc = sampled(data, s).terms(5).spreads.quality_offset.value
    pooled = sample(data, sampling=s, prior=WEAK, seed=None).terms(5).spreads.quality_offset.value
    assert pooled > 1.3 * pc, (pooled, pc)


def test_pooled_records_itself() -> None:
    assert WEAK.record() == {"type": "epistemetry.Pooled", "mean": math.log(0.25), "mean_sd": 1.5, "scale": 1.0}
