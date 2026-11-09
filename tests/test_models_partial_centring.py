"""Partial centring (docs/superpowers/specs/2026-11-09-partial-centring.md §5, #19): the density in the partially
centred coordinates is the non-centred one plus its Jacobian, its gradient is its derivative, the weight rules centre
what the data pin and leave non-centred what they barely touch, `FromWarmup`'s weights are frozen before the first
kept draw, and (slow) every parametrization samples the same posterior and is calibrated."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import chisquare

from epistemetry.models.laplace import LatentModel
from epistemetry.models.laplace import fit as laplace_fit
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.posterior import (
    FromWarmup, Marginal, NonCentered, Parametrization, PartiallyCentered, Sampling, Target, WeightRule,
    conditional_curvature, information_weights, sample,
)
from epistemetry.ratings import pairwise
from epistemetry.stats.diagnostics import bulk_effective_sample_size
from tests.bradley_terry_toy import PRIORS as TOY_PRIORS
from tests.bradley_terry_toy import model_over, toy, treatments
from tests.pairwise_sim import (
    FITTING, PARAMETRIZATIONS, PRIORS, RULES, ItemTruth, Levels, item_store, data_of, simulate,
)

#: A item store in #19's region: the group's effect pinned (three items a group, each judged about 39 times).
PINNED = ItemTruth(group=1.5, model=0.8, slot=0.5, residual=0.2)


def _random_weights(model: LatentModel, rng: np.random.Generator) -> np.ndarray:
    """Weights anywhere in [0, 1] on the factor columns, the ends included, and 0 on the fixed ones."""
    w = rng.uniform(0.0, 1.0, model.n)
    w[:3] = (0.0, 1.0, 0.5)
    return np.where(model.spread_of >= 0, w, 0.0)


def _position(target: Target, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([target.model.treatments.start() + 0.3 * rng.standard_normal(target.n_coords),
                           0.5 * rng.standard_normal(target.model.n)])


def test_the_log_density_is_the_non_centred_one_plus_the_jacobian() -> None:
    """At phi, with z = phi / s^w the non-centred position holding the same effects, the log density is the
    non-centred one at z less sum_j w_j log s_j, the log Jacobian of z -> phi; and the two hold the same effects."""
    model = model_over(toy(1))
    rng = np.random.default_rng(3)
    pc, nc = Target(model, _random_weights(model, rng)), Target(model, np.zeros(model.n))
    for _ in range(5):
        at = _position(pc, rng)
        x, phi = at[:pc.n_coords], at[pc.n_coords:]
        s = pc.scale(model.treatments.log_spreads(x))
        z = phi / s ** pc.weights
        lp_pc, _ = pc.logp_grad(at)
        lp_nc, _ = nc.logp_grad(np.concatenate([x, z]))
        assert lp_pc == pytest.approx(lp_nc - float(pc.weights @ np.log(s)), rel=0, abs=1e-9)
        assert np.allclose(pc.unscaled(at[None]), nc.unscaled(np.concatenate([x, z])[None]), rtol=1e-12, atol=1e-12)
        assert np.allclose(pc.position(x, pc.unscaled(at[None])[0]), at, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_gradient_is_the_log_density_s_derivative_at_any_weights(seed: int) -> None:
    model = model_over(toy(2))
    rng = np.random.default_rng(seed)
    target = Target(model, _random_weights(model, rng))
    at = _position(target, rng)
    _, grad = target.logp_grad(at)
    h = 1e-6
    fd = np.array([(target.logp_grad(at + h * e)[0] - target.logp_grad(at - h * e)[0]) / (2 * h)
                   for e in np.eye(target.dim)])
    assert np.allclose(grad, fd, rtol=1e-6, atol=1e-6)


def test_weights_off_zero_on_a_fixed_column_or_outside_the_unit_interval_are_refused() -> None:
    model = model_over(toy(0))
    with pytest.raises(ValueError, match="fixed column"):
        Target(model, np.ones(model.n))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Target(model, np.where(model.spread_of >= 0, 1.5, 0.0))


def test_a_column_the_data_do_not_read_is_left_non_centred() -> None:
    """The weight is the data's share of a column's precision, so where the likelihood has no curvature it is exactly
    0: there partial centring is the non-centred sampler (a store with no data at all is refused by the model's own
    constructors, so a column's curvature is what is held at 0 here)."""
    model = model_over(toy(0))
    w = information_weights(model, curvature=np.zeros(model.n), scale=np.full(model.n, 2.0))
    assert np.array_equal(w, np.zeros(model.n))


@pytest.fixture(scope="module")
def items() -> pairwise.BradleyTerry:
    data, _ = item_store(2, truth=PINNED, n=756, groups=13, slots=3, models=4, judges=3, judge_slots=7,
                            instrument_spread=0.2, bias_sd=0.5, within_slot=False)
    return pairwise.BradleyTerry.of(data, PRIORS)


def test_a_column_the_data_pin_is_centred_and_one_they_barely_touch_is_not(items: pairwise.BradleyTerry) -> None:
    """Under `Marginal`, a group's effect (three items of about 39 judgments each) is mostly centred (0.77 to 0.82);
    a pair's order effect under one instrument (about one judgment) stays near non-centred; every fixed column is at 0.
    (`FromWarmup`'s conditional rule centres more: `test_the_conditional_weights_are_above_the_marginal_ones`.)"""
    model = items.latent
    w = RULES["marginal"].settle(model).chain().initial
    group = sorted(items.levels["group"].values())
    pair = sorted(items.z.values())
    assert float(np.min(w[group])) > 0.75, w[group]
    assert float(np.max(w[pair])) < 0.1, float(np.max(w[pair]))
    assert np.all(w[model.spread_of < 0] == 0.0)
    assert np.all((w >= 0.0) & (w <= 1.0))


def test_the_conditional_weights_are_above_the_marginal_ones(items: pairwise.BradleyTerry) -> None:
    """The conditional curvature ignores what the other columns explain, so it is at least the marginal information:
    at the mode, `Marginal`'s weight is never above the conditional one `FromWarmup` reads (the spec's "Decided in the
    build"), and on a item's residual, which the data pin only given its group, it is well below."""
    model = items.latent
    lf = laplace_fit(model, newton=FITTING.newton, optimiser=FITTING.optimiser, elimination=FITTING.elimination,
                     start=model.zeros())
    conditional = information_weights(model, curvature=conditional_curvature(model, lf.mode.eta),
                                      scale=model.scale(lf.sigma))
    marginal = RULES["marginal"].settle(model).chain().initial
    assert np.all(marginal <= conditional + 1e-9)
    eps = np.asarray(items.epsilon)
    assert float(np.mean(conditional[eps] - marginal[eps])) > 0.05


def test_warmup_s_weights_at_draws_all_at_the_mode_are_the_mode_s(items: pairwise.BradleyTerry) -> None:
    """`FromWarmup` averages the curvature and the scale over warmup's draws; at draws that all sit at the mode it
    reads the conditional information there."""
    model = items.latent
    lf = laplace_fit(model, newton=FITTING.newton, optimiser=FITTING.optimiser, elimination=FITTING.elimination,
                     start=model.zeros())
    effects = lf.mode.latent * model.scale(lf.sigma)                 # before the centring map
    at = Target(model, np.zeros(model.n)).position(lf.coordinates, effects)
    chain = FromWarmup(final_window=10).settle(model).chain()
    frozen = chain(np.stack([at, at, at]), at)
    want = information_weights(model, curvature=conditional_curvature(model, lf.mode.eta), scale=model.scale(lf.sigma))
    assert np.allclose(chain.final(), want, rtol=1e-9, atol=1e-12)
    assert np.allclose(Target(model, chain.final()).unscaled(frozen.at[None])[0], effects, rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError, match="frozen once"):
        chain(np.stack([at]), at)


def test_a_chain_s_weights_are_unknown_until_they_freeze(items: pairwise.BradleyTerry) -> None:
    with pytest.raises(ValueError, match="not frozen"):
        FromWarmup(final_window=10).settle(items.latent).chain().final()


def test_each_chain_reports_the_weights_it_learned_and_its_draws_read_them() -> None:
    """Under `FromWarmup` each chain learns its own weights; `Draws` holds one vector per chain, and its effects are
    each chain's positions read at that chain's own weights."""
    model = model_over(toy(0))
    sampling = Sampling(chains=2, warmup=100, draws=10, target_accept=0.8, max_depth=6,
                        parametrization=PartiallyCentered(weights=FromWarmup(final_window=20)))
    draws = sample(model, sampling=sampling, seed=np.random.SeedSequence(4), parallel=False)
    assert draws.weights.shape == (2, model.n)
    assert not np.array_equal(draws.weights[0], draws.weights[1])
    assert np.all(draws.weights[:, model.spread_of < 0] == 0.0)
    want = np.concatenate([Target(model, draws.weights[c]).unscaled(draws.positions[c]) for c in range(2)])
    assert np.array_equal(draws.effects(), model.centring.apply(want))
    assert draws.seconds.weights == 0.0


def test_a_rule_read_at_the_mode_reports_the_mode_s_time() -> None:
    model = model_over(toy(0))
    sampling = Sampling(chains=1, warmup=40, draws=6, target_accept=0.8, max_depth=6,
                        parametrization=PartiallyCentered(weights=Marginal(fitting=FITTING)))
    draws = sample(model, sampling=sampling, seed=np.random.SeedSequence(4), parallel=False)
    assert draws.seconds.weights > 0.0 and draws.seconds.chains > 0.0
    assert np.array_equal(draws.weights[0], Marginal(fitting=FITTING).settle(model).weights)


def test_the_parametrization_is_in_the_digest() -> None:
    from epistemetry.ratings.posterior import input_digest
    data = toy(0)
    digests = {input_digest(data, Sampling(chains=1, warmup=40, draws=6, target_accept=0.8, max_depth=6,
                                           parametrization=p), TOY_PRIORS) for p in PARAMETRIZATIONS.values()}
    assert len(digests) == len(PARAMETRIZATIONS)


# ---- the same posterior (slow) -------------------------------------------------------------------------------------

def _summary(draws: np.ndarray) -> tuple[float, float]:
    """The mean of (chains, draws) and its Monte Carlo standard error."""
    ess = float(bulk_effective_sample_size(draws[..., None])[0])
    return float(draws.mean()), float(draws.std(ddof=1) / math.sqrt(ess))


@pytest.mark.slow
def test_every_parametrization_samples_the_same_posterior() -> None:
    """On one store with a pinned factor (twelve items, about 100 judgments each), each spread's and each item's
    quality's posterior mean under each partially centred rule is within 4 combined Monte Carlo standard errors of the
    non-centred sampler's (32 quantities a rule; one exceeds by chance with probability 6.3e-5)."""
    rng = np.random.default_rng(20261109)
    names: tuple[str, ...] = ("a", "b")
    rows = tuple((t % 4, (t // 4) % 3) for t in range(12))
    design = Levels(names=names, labels=(("a0", "a1", "a2", "a3"), ("b0", "b1", "b2")), level_of=rows)
    cs, _ = simulate(rng, 12, ((0.3, 0.0, 9), (-0.2, 0.0, 9)), 600, sq=0.2, sw=0.2, factors=design,
                     beta=[np.array([-1.5, -0.5, 0.5, 1.5]), np.array([0.8, 0.0, -0.8])])
    data = data_of(cs, 12, 2, factors=design)
    bt = pairwise.BradleyTerry.of(data, PRIORS)
    model = bt.latent
    quality = [bt.quality_columns(t) for t in range(len(data.items))]

    def read(p: Parametrization) -> dict[str, np.ndarray]:
        s = Sampling(chains=4, warmup=1000, draws=1000, target_accept=0.9, max_depth=10, parametrization=p)
        d = sample(model, sampling=s, seed=np.random.SeedSequence(20261109), parallel=True)
        shape = (s.chains, s.draws)
        sp_, eff = d.spreads().reshape(*shape, -1), d.effects().reshape(*shape, -1)
        out = {f"spread[{n}]": sp_[..., k] for k, n in enumerate(model.spreads)}
        out |= {f"quality[{t}]": np.sum([eff[..., c] for c in cols], axis=0) for t, cols in enumerate(quality)}
        return out

    ref = {k: _summary(v) for k, v in read(NonCentered()).items()}
    for name, rule in RULES.items():
        got = {k: _summary(v) for k, v in read(PartiallyCentered(weights=rule)).items()}
        gaps = {k: abs(got[k][0] - ref[k][0]) / math.hypot(got[k][1], ref[k][1]) for k in ref}
        assert max(gaps.values()) <= 4.0, (name, sorted(gaps.items(), key=lambda kv: -kv[1])[:5])


#: Simulation-based calibration's store: the toy's seven items, three topics and three instruments, judged 120 times,
#: so an item's residual and a topic's effect are pinned or not depending on the spreads drawn.
SBC_COMPARISONS, SBC_REPS = 120, 150


def _dense_toy(seed: int) -> pairwise.ComparisonData[str, str]:
    rng = np.random.default_rng(seed)
    topics = ("algebra", "geometry", "logic")
    comparisons = []
    for _ in range(SBC_COMPARISONS):
        a, b = rng.choice(7, size=2, replace=False)
        comparisons.append(pairwise.Comparison(
            instrument=int(rng.integers(3)), first=int(a), second=int(b), first_won=float(rng.integers(2)),
            first_affine=float(rng.integers(2)), second_affine=float(rng.integers(2))))
    return pairwise.ComparisonData.of(
        [f"t{t}" for t in range(7)], [f"k{s}" for s in range(3)], comparisons,
        pairwise.Decomposition.categorical(("topic",), [{"topic": topics[k]} for k in (0, 1, 2, 0, 1, 2, 0)]),
        instrument_decomposition=pairwise.InstrumentDecomposition.independent(3))


def calibration_counts(rule: WeightRule, seed: int) -> np.ndarray:
    """Simulation-based calibration (Talts et al., 2018) under `rule`: the spreads and effects drawn from the prior,
    the verdicts from them, and the posterior sampled; each of three quantities' rank among its draws, binned in ten,
    over `SBC_REPS` replications. Rows: an item's quality, the residual spread, the total."""
    model = model_over(_dense_toy(0))
    target = Target(model, np.zeros(model.n))
    rng = np.random.default_rng(seed)
    sampling = Sampling(chains=2, warmup=200, draws=100, target_accept=0.9, max_depth=8,
                        parametrization=PartiallyCentered(weights=rule))
    ranks = np.zeros((SBC_REPS, 3), dtype=np.int64)
    residual = model.spreads.index("residual")
    first_item = model.design.fixed.x.shape[1]                     # epsilon's first level
    for r in range(SBC_REPS):
        log_spreads = np.log(model.treatments.sample(rng, 1)[0])
        z = rng.standard_normal(model.n)
        eta = model.unit @ (target.scale(log_spreads) * z)
        y = (rng.random(len(eta)) < expit(eta)).astype(float)
        sim = LatentModel.of(design=model.design, likelihood=BernoulliContrast(y=y), treatments=treatments(3))
        draws = sample(sim, sampling=sampling, seed=np.random.SeedSequence([seed, r]), parallel=False)
        thin = slice(None, None, 2)
        sp_draws, eff = draws.spreads()[thin], draws.effects()[thin]
        true_eff = target.scale(log_spreads) * z
        ranks[r] = [np.sum(eff[:, first_item] < true_eff[first_item]),
                    np.sum(sp_draws[:, residual] < math.exp(log_spreads[residual])),
                    np.sum(np.sqrt(np.sum(sp_draws[:, :2] ** 2, axis=1))
                           < math.sqrt(float(np.sum(np.exp(2 * log_spreads[:2])))))]
    n_draws = len(range(0, sampling.chains * sampling.draws, 2))
    return np.stack([np.bincount((ranks[:, k] * 10) // (n_draws + 1), minlength=10) for k in range(3)])


@pytest.mark.slow
@pytest.mark.parametrize("rule", sorted(RULES))
def test_simulation_based_calibration_under_each_rule(rule: str) -> None:
    """Each quantity's ranks are uniform by a chi-square test over ten bins at the 0.001 level."""
    for k, counts in enumerate(calibration_counts(RULES[rule], 20261109)):
        assert chisquare(counts).pvalue > 0.001, (k, counts)
