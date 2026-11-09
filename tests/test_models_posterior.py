"""The posterior by NUTS over the general model (step 3's plan, D5; `epistemetry.models.posterior`): its log density
and gradient are the old `ratings.posterior.Model`'s (recorded, `data/pairwise_reference/`) at mapped positions on toy
Bradley-Terry stores, its gradient is its derivative, and (slow) it is calibrated on small simulated designs."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import chisquare

from epistemetry.models.laplace import LatentModel
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.posterior import NonCentered, Sampling, Target, sample
from tests.bradley_terry_toy import CONSTANTS, model_over, new_to_old, old_layout, recorded, store, toy, treatments


@pytest.mark.parametrize("seed", [0, 1])
def test_the_log_density_is_the_ratings_model_s_at_mapped_positions(seed: int) -> None:
    """At each recorded old position the new log density differs by a constant (the joint division's normalizers, and
    the unit normal on the old design's v columns that read no verdict, which the new design does not hold) and the
    gradient is the old one's at the mapped coordinates."""
    data = store(seed)
    model = model_over(data)
    assert len(model.spreads) == 1 + 1 + 4 * len(data.instruments)     # every instrument's terms are read
    target = Target(model, np.zeros(model.n))
    old = old_layout(seed)
    cols = new_to_old(model.design, old)
    rec = recorded(seed)["posterior"]
    head = rec["head"]
    unread = np.setdiff1d(np.arange(old.n), cols)
    gaps = []
    for position in rec["positions"]:
        phi, g_old = np.array(position["phi"]), np.array(position["gradient"])
        lp_new, g_new = target.logp_grad(np.concatenate([phi[:head], phi[head + cols]]))
        assert np.allclose(g_new, np.concatenate([g_old[:head], g_old[head + cols]]), rtol=1e-11, atol=1e-11)
        assert np.allclose(g_old[head + unread], -phi[head + unread], rtol=0, atol=1e-12)
        gaps.append(lp_new - position["log_density"] - 0.5 * float(phi[head + unread] @ phi[head + unread]))
    assert np.ptp(gaps) < 1e-9
    assert gaps[0] == pytest.approx(-2.0 * math.log(CONSTANTS["QUALITY_SPREAD_MODE"]) + math.log(2.0), abs=1e-9)


def test_the_gradient_is_the_log_density_s_derivative() -> None:
    model = model_over(toy(2))
    target = Target(model, np.zeros(model.n))
    rng = np.random.default_rng(5)
    phi = 0.3 * rng.standard_normal(target.dim)
    _, grad = target.logp_grad(phi)
    h = 1e-6
    fd = np.array([(target.logp_grad(phi + h * e)[0] - target.logp_grad(phi - h * e)[0]) / (2 * h)
                   for e in np.eye(target.dim)])
    assert np.allclose(grad, fd, rtol=1e-6, atol=1e-6)


def test_a_short_run_reads_its_draws() -> None:
    model = model_over(toy(0))
    draws = sample(model, sampling=Sampling(chains=2, warmup=40, draws=20, target_accept=0.8, max_depth=6,
                                            parametrization=NonCentered()),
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
    model = model_over(data)
    target = Target(model, np.zeros(model.n))
    rng = np.random.default_rng(20261104)
    sampling = Sampling(chains=2, warmup=200, draws=100, target_accept=0.9, max_depth=8, parametrization=NonCentered())
    reps = 150
    ranks = np.zeros((reps, 3), dtype=np.int64)
    residual = model.spreads.index("residual")
    first_item = model.design.fixed.x.shape[1]                     # epsilon's first level
    for r in range(reps):
        log_spreads = np.log(model.treatments.sample(rng, 1)[0])
        z = rng.standard_normal(model.n)
        eta = model.unit @ (target.scale(log_spreads) * z)
        y = (rng.random(len(eta)) < expit(eta)).astype(float)
        sim = LatentModel.of(design=model.design, likelihood=BernoulliContrast(y=y), treatments=treatments(len(data.instruments)))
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
