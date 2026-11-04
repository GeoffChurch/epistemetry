"""The posterior by NUTS over the general model (step 3's plan, D5; `epistemetry.models.posterior`): its log density
and gradient are `ratings.posterior.Model`'s at mapped positions on toy Bradley-Terry stores, its gradient is its
derivative, and (slow) it is calibrated on small simulated designs."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import chisquare

from epistemetry.models.laplace import LatentModel
from epistemetry.models.lgm import Design
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.posterior import Sampling, Target, sample
from epistemetry.models.spread_priors import JointDivision, PenalizedComplexity, Treatments
from epistemetry.ratings import pairwise
from epistemetry.ratings import posterior as old_posterior
from epistemetry.ratings import spread_priors as old_priors
from epistemetry.stats import shares
from epistemetry.stats.priors import PC_RATE
from tests.bradley_terry_toy import bradley_terry, column_map, observations, toy


def _treatments(n_inst: int) -> Treatments:
    return Treatments(treatments=(
        JointDivision(total="W", residual="residual", factors=("topic_sd",), total_mode=pairwise.QUALITY_SPREAD_MODE,
                      floor=pairwise.SPREAD_FLOOR, cap=pairwise.SPREAD_CAP, start_total=pairwise.QUALITY_SPREAD_START),
        PenalizedComplexity(spreads=tuple(f"{term}[{s}]" for term in "uvwz" for s in range(n_inst)), rate=PC_RATE,
                            floor=pairwise.SPREAD_FLOOR, cap=pairwise.SPREAD_CAP,
                            start_spread=pairwise.SPREAD_START)))


def _model(data: pairwise.ComparisonData[str, str]) -> LatentModel:
    design = Design.of(bradley_terry(len(data.instruments)), observations(data))
    return LatentModel.of(design=design, likelihood=BernoulliContrast(y=np.array([c.first_won for c in
                                                                                 data.comparisons])),
                          treatments=_treatments(len(data.instruments)))


@pytest.mark.parametrize("seed", [0, 1])
def test_the_log_density_is_the_ratings_model_s_at_mapped_positions(seed: int) -> None:
    """At an old position (the old design's v columns that read no verdict at zero), the new log density differs by
    a constant (the joint division's normalisers) and the gradient is the old one's at the mapped coordinates."""
    data = toy(seed)
    model = _model(data)
    if len(model.spreads) != 1 + 1 + 4 * len(data.instruments):
        pytest.skip("every instrument's terms must be read for the positions to map one to one")
    old_design = pairwise.Design.of(data)
    old = old_posterior.Model(old_design, old_priors.PenalizedComplexity(rate=PC_RATE))
    target = Target(model)
    cmap = column_map(old_design, model.design)
    cols = np.array([cmap[("fixed", j)] for j in range(len(model.design.fixed.labels))]
                    + [cmap[(f.name, j)] for f in model.design.factors for j in range(len(f.levels))])
    head = 1 + shares.n_coords(1) + old.n_u
    unread = np.setdiff1d(np.arange(old_design.n), cols)
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(3):
        phi = 0.5 * rng.standard_normal(old.dim)
        phi[head + unread] = 0.0
        lp_old, g_old = old.logp_grad(phi)
        new = np.concatenate([phi[:head], phi[head + cols]])
        lp_new, g_new = target.logp_grad(new)
        assert np.allclose(g_new, np.concatenate([g_old[:head], g_old[head + cols]]), rtol=1e-11, atol=1e-11)
        gaps.append(lp_new - lp_old)
    assert np.ptp(gaps) < 1e-9
    assert gaps[0] == pytest.approx(-2.0 * math.log(pairwise.QUALITY_SPREAD_MODE) + math.log(2.0), abs=1e-9)


def test_the_gradient_is_the_log_density_s_derivative() -> None:
    target = Target(_model(toy(2)))
    rng = np.random.default_rng(5)
    phi = 0.3 * rng.standard_normal(target.dim)
    _, grad = target.logp_grad(phi)
    h = 1e-6
    fd = np.array([(target.logp_grad(phi + h * e)[0] - target.logp_grad(phi - h * e)[0]) / (2 * h)
                   for e in np.eye(target.dim)])
    assert np.allclose(grad, fd, rtol=1e-6, atol=1e-6)


def test_a_short_run_reads_its_draws() -> None:
    model = _model(toy(0))
    draws = sample(model, sampling=Sampling(chains=2, warmup=40, draws=20, target_accept=0.8, max_depth=6),
                   seed=np.random.SeedSequence(1), parallel=False)
    assert draws.positions.shape == (2, 20, len(model.treatments.coordinates) + model.n)
    assert draws.spreads().shape == (40, len(model.spreads))
    assert draws.effects().shape == (40, model.n)
    assert np.all(draws.spreads() > 0)


@pytest.mark.slow
def test_simulation_based_calibration_on_small_designs() -> None:
    """Draw the spreads and effects from the prior, the verdicts from them, and sample the posterior: each quantity's
    rank among its draws is uniform over replications (Talts et al., 2018). Checked on an item's quality, the
    residual spread and the total, by a chi-square test over 10 bins at the 0.001 level."""
    data = toy(0)
    model = _model(data)
    target = Target(model)
    rng = np.random.default_rng(20261104)
    sampling = Sampling(chains=2, warmup=200, draws=100, target_accept=0.9, max_depth=8)
    reps = 150
    ranks = np.zeros((reps, 3), dtype=np.int64)
    residual = model.spreads.index("residual")
    first_item = model.design.fixed.x.shape[1]                     # epsilon's first level
    for r in range(reps):
        log_spreads = np.log(model.treatments.sample(rng, 1)[0])
        z = rng.standard_normal(model.n)
        eta = model.unit @ (target.scale(log_spreads) * z)
        y = (rng.random(len(eta)) < expit(eta)).astype(float)
        sim = LatentModel.of(design=model.design, likelihood=BernoulliContrast(y=y), treatments=_treatments(
            len(data.instruments)))
        draws = sample(sim, sampling=sampling, seed=np.random.SeedSequence([20261104, r]), parallel=False)
        thin = slice(None, None, 2)                                 # roughly independent draws
        sp_draws, eff = draws.spreads()[thin], draws.effects()[thin]
        true_eff = target.scale(log_spreads) * z
        ranks[r] = [np.sum(eff[:, first_item] < true_eff[first_item]),
                    np.sum(sp_draws[:, residual] < math.exp(log_spreads[residual])),
                    np.sum(np.sqrt(np.sum(sp_draws[:, :2] ** 2, axis=1))
                           < math.sqrt(float(np.sum(np.exp(2 * log_spreads[:2])))))]
    n_draws = len(range(0, sampling.chains * sampling.draws, 2))
    for k in range(3):
        counts = np.bincount((ranks[:, k] * 10) // (n_draws + 1), minlength=10)
        assert chisquare(counts).pvalue > 0.001, (k, counts)
