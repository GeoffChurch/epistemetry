"""A heavy tail for the noise of replicated results (`models.seed_tail`): the contaminated normal's responsibilities and
inflation, variational EM's fixed point over a set of results, a belief run to its E-loop's fixed point, the
two-component predictive and its PIT, and the maximum-likelihood estimate of the tail's two parameters from replicated
cells, each cell's mean integrated out."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from scipy import integrate, stats

from epistemetry.stats.belief import LinearGaussian
from epistemetry.models.seed_tail import (
    Component, ContaminatedSeeds, EStep, GaussianSeeds, Predictive, TailCell, TailEstimate, contamination_mle, e_step,
    inflated, mixture_score, restricted_cell, tailed_belief,
)

TAIL = ContaminatedSeeds(wide=0.02, scale=10.0)
GAUSS = GaussianSeeds()
LOOP = EStep(passes=200, tolerance=1e-12)


def _normal(e2: float, var: float) -> float:
    return math.exp(-e2 / (2 * var)) / math.sqrt(2 * math.pi * var)


def test_a_responsibility_is_the_wide_component_s_posterior_share_and_inflation_its_precision_s() -> None:
    e2 = np.array([0.0, 1.0, 100.0, 1e4])
    var = np.array([1.0, 1.0, 1.0, 4.0])
    rho = TAIL.responsibilities(e2, var)
    for r, e, v in zip(rho, e2, var, strict=True):
        w, b = 0.02 * _normal(e, 100.0 * v), 0.98 * _normal(e, v)
        assert r == pytest.approx(w / (w + b), rel=1e-10)
    np.testing.assert_allclose(TAIL.inflation(np.array([0.0, 1.0, 0.5])),
                               [1.0, 10.0, 1.0 / math.sqrt(0.5 + 0.5 / 100.0)], rtol=1e-12)
    assert TAIL.components(0.3) == (Component(weight=0.7, responsibility=0.0),
                                    Component(weight=0.3, responsibility=1.0))


def test_gaussian_seeds_have_no_tail_anywhere() -> None:
    e2 = np.array([0.0, 1e6])
    assert not GAUSS.responsibilities(e2, np.ones(2)).any()
    assert np.array_equal(GAUSS.inflation(np.zeros(2)), np.ones(2))
    assert GAUSS.components(0.0) == (Component(weight=1.0, responsibility=0.0),)
    assert GAUSS.wide == 0.0


def test_a_contaminated_normal_needs_a_share_in_0_1_and_a_scale_above_1() -> None:
    for wide, scale in ((0.0, 5.0), (1.0, 5.0), (0.1, 1.0)):
        with pytest.raises(ValueError, match="contaminated normal"):
            ContaminatedSeeds(wide=wide, scale=scale)
    with pytest.raises(ValueError, match="passes"):
        EStep(passes=0, tolerance=1e-6)


def test_inflation_scales_each_result_s_noise_row_and_column() -> None:
    noise = np.array([[1.0, 0.5], [0.5, 2.0]])
    np.testing.assert_allclose(inflated(noise, np.array([1.0, 3.0])), [[1.0, 1.5], [1.5, 18.0]])
    assert inflated(noise, np.ones(2)) is noise


def _one_cell(values: np.ndarray) -> dict[str, np.ndarray]:
    """k results of one cell (prior sd 2) with unit noise."""
    k = len(values)
    return {"mean": np.zeros(k), "cov": np.full((k, k), 4.0), "noise": np.eye(k), "values": values}


def test_the_e_step_reaches_variational_em_s_fixed_point_and_singles_out_the_outlier() -> None:
    data = _one_cell(np.array([0.1, -0.2, 0.3, 0.0, -0.1, 12.0]))
    k = len(data["values"])
    fit = e_step(TAIL, **data, start=np.zeros(k), held=np.zeros(k, dtype=bool), loop=LOOP)
    assert fit.converged
    assert fit.responsibilities[-1] > 0.99 and fit.responsibilities[:-1].max() < 0.05
    # the fixed point: the responsibilities the Gaussian at their own inflation gives back
    f = TAIL.inflation(fit.responsibilities)
    nw = f[:, None] * data["noise"] * f[None, :]
    s = data["cov"] + nw
    em = nw @ np.linalg.solve(s, data["values"])
    ev = np.diag(nw - nw @ np.linalg.solve(s, nw))
    np.testing.assert_allclose(TAIL.responsibilities(em ** 2 + ev, np.diag(data["noise"])), fit.responsibilities,
                               atol=1e-10)
    # a held result keeps its responsibility
    held = np.zeros(k, dtype=bool)
    held[-1] = True
    pinned = e_step(TAIL, **data, start=np.zeros(k), held=held, loop=LOOP)
    assert pinned.responsibilities[-1] == 0.0
    assert pinned.responsibilities[:-1].max() > fit.responsibilities[:-1].max()


def test_with_gaussian_seeds_the_e_step_is_one_pass_that_changes_nothing() -> None:
    data = _one_cell(np.array([0.1, 12.0]))
    fit = e_step(GAUSS, **data, start=np.zeros(2), held=np.zeros(2, dtype=bool), loop=EStep(passes=50, tolerance=1e-9))
    assert fit.converged and fit.passes == 1 and not fit.responsibilities.any()


def test_an_e_step_out_of_passes_says_so() -> None:
    data = _one_cell(np.array([0.1, -0.2, 0.3, 0.0, -0.1, 12.0]))
    fit = e_step(TAIL, **data, start=np.zeros(6), held=np.zeros(6, dtype=bool), loop=EStep(passes=1, tolerance=1e-12))
    assert not fit.converged and fit.passes == 1


def _cell_belief(values: np.ndarray, *, noise: float) -> LinearGaussian:
    """One unit N(0, 4), each value a present measurement of it with noise `noise`, and one more measurement absent."""
    k = len(values)
    return LinearGaussian(prior_mean=np.zeros(1), prior_cov=np.eye(1) * 4.0, rows=np.ones((k + 1, 1)),
                          values=np.append(values, np.nan), noise_cov=np.eye(k + 1) * noise,
                          present=np.append(np.ones(k, dtype=bool), False), predecessor=np.full(k + 1, -1))


def test_a_tailed_belief_is_the_gaussian_at_its_e_loop_s_fixed_point() -> None:
    values = np.array([0.1, -0.2, 0.3, 0.0, -0.1, 12.0])
    base = _cell_belief(values, noise=1.0)
    units = [f"run{i}" for i in range(len(values) + 1)]

    def belief_of(rho: Mapping[Hashable, float]) -> LinearGaussian:
        f = np.array([float(TAIL.inflation(np.array([rho.get(u, 0.0)]))[0]) for u in units])
        return dataclasses.replace(base, noise_cov=inflated(base.noise_cov, f))

    got = tailed_belief(TAIL, belief_of, units=units, held={}, loop=LOOP)
    assert got.fit.converged and got.responsibilities["run5"] > 0.99
    assert max(v for u, v in got.responsibilities.items() if u != "run5") < 0.05
    assert "run6" not in got.responsibilities                    # absent: nothing of it is read
    # the outlier barely moves the unit: its mean is near the other five's
    assert abs(float(got.belief.posterior().mean[0]) - values[:-1].mean()) < 0.1
    # agrees with the E-step over the present results
    fit = e_step(TAIL, mean=np.zeros(6), cov=np.full((6, 6), 4.0), noise=np.eye(6), values=values, start=np.zeros(6),
                 held=np.zeros(6, dtype=bool), loop=LOOP)
    np.testing.assert_allclose([got.responsibilities[u] for u in units[:-1]], fit.responsibilities, atol=1e-9)
    # a held unit is held
    pinned = tailed_belief(TAIL, belief_of, units=units, held={"run5": 0.0}, loop=LOOP)
    assert pinned.responsibilities["run5"] == 0.0


def test_with_gaussian_seeds_a_tailed_belief_is_the_belief() -> None:
    base = _cell_belief(np.array([0.1, 12.0]), noise=1.0)
    got = tailed_belief(GAUSS, lambda rho: base, units=["a", "b", "c"], held={}, loop=LOOP)
    assert got.belief is base and got.responsibilities == {"a": 0.0, "b": 0.0}


def test_the_tailed_predictive_is_the_two_component_mixture_and_its_z_the_pit_s_quantile() -> None:
    parts = (Predictive(weight=0.9, mean=0.2, sd=0.5), Predictive(weight=0.1, mean=0.3, sd=5.0))
    y = 4.0
    out = mixture_score(parts, value=y)
    dens = 0.9 * stats.norm.pdf(y, 0.2, 0.5) + 0.1 * stats.norm.pdf(y, 0.3, 5.0)
    assert out.log_density == pytest.approx(math.log(dens), rel=1e-10)
    pit = 0.9 * stats.norm.cdf(y, 0.2, 0.5) + 0.1 * stats.norm.cdf(y, 0.3, 5.0)
    assert out.z == pytest.approx(stats.norm.ppf(pit), rel=1e-8)
    assert out.mean == pytest.approx(0.9 * 0.2 + 0.1 * 0.3)
    assert out.sd == pytest.approx(math.sqrt(0.9 * (0.25 + 0.04) + 0.1 * (25.0 + 0.09) - out.mean ** 2))
    # far out in the tail the z stays finite (the upper tail's log, not 1 - a CDF), and so does it far below
    assert math.isfinite(mixture_score(parts, value=400.0).z) and mixture_score(parts, value=400.0).z > 8
    assert mixture_score(parts, value=-400.0).z < -8
    # one component: the Gaussian z and density exactly
    one = mixture_score((Predictive(weight=1.0, mean=0.2, sd=0.5),), value=y)
    z = (y - 0.2) / 0.5
    assert one.z == z and one.log_density == -0.5 * z * z - math.log(0.5 * math.sqrt(2 * math.pi))
    with pytest.raises(ValueError, match="weights"):
        mixture_score((Predictive(weight=0.5, mean=0.0, sd=1.0),), value=0.0)


def test_a_cell_s_restricted_density_integrates_its_mean_out() -> None:
    y = np.array([0.31, 0.29, 0.40])
    d = np.array([0.01, 0.02, 0.5]) ** 2
    num, _ = integrate.quad(lambda mu: float(np.prod(stats.norm.pdf(y, mu, np.sqrt(d)))), -5, 5, points=[0.3],
                            epsabs=0, epsrel=1e-12, limit=400)
    assert restricted_cell(TailCell(values=y, variances=d)) == pytest.approx(math.log(num), rel=1e-9)


def _cells(rng: np.random.Generator, *, wide: float, scale: float) -> list[TailCell]:
    cells = []
    for _ in range(600):
        v = (0.02 * rng.uniform(0.5, 2.0)) ** 2 * np.ones(4)
        out = rng.random(4) < wide
        y = rng.uniform(0.1, 0.6) + rng.normal(size=4) * np.sqrt(v) * np.where(out, scale, 1.0)
        cells.append(TailCell(values=y, variances=v))
    return cells


def test_the_contamination_mle_recovers_a_planted_tail() -> None:
    rng = np.random.default_rng(3)
    cells = _cells(rng, wide=0.05, scale=8.0)
    est = contamination_mle(cells, wide_bounds=(1e-6, 0.5), scale_bounds=(1.0, 100.0), grid_points=25)
    assert 0.03 < est.wide < 0.08 and 6.0 < est.scale < 11.0
    assert est.log_lik - est.gaussian_log_lik > 50 and not est.at_bound
    assert est.tail() == ContaminatedSeeds(wide=est.wide, scale=est.scale)
    # no tail planted: the likelihood barely gains
    calm = _cells(rng, wide=0.0, scale=1.0)
    flat = contamination_mle(calm, wide_bounds=(1e-6, 0.5), scale_bounds=(1.0, 100.0), grid_points=25)
    assert flat.log_lik - flat.gaussian_log_lik < 5


def test_the_contamination_mle_refuses_what_it_cannot_sum() -> None:
    big = TailCell(values=np.zeros(15), variances=np.ones(15))
    with pytest.raises(ValueError, match="at most"):
        contamination_mle([big], wide_bounds=(1e-6, 0.5), scale_bounds=(1.0, 100.0), grid_points=5)
    with pytest.raises(ValueError, match="two"):
        contamination_mle([TailCell(values=np.zeros(1), variances=np.ones(1))], wide_bounds=(1e-6, 0.5),
                          scale_bounds=(1.0, 100.0), grid_points=5)


def test_an_estimate_records_its_bounds() -> None:
    est = TailEstimate(wide=0.01, scale=5.0, log_lik=2.0, gaussian_log_lik=1.0, at_bound=("wide",))
    assert est.tail() == ContaminatedSeeds(wide=0.01, scale=5.0)
