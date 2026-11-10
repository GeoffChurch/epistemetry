"""The exact Gaussian Strategy over a compiled design (the latent-model spec, §5, §10 step 2): REML with the flat-prior
fixed effects restricted out, the block likelihood of shared draws, conditioning at target units, and the REML fit.

Every number is checked against the dense formulas over the observations, computed here from the design's own
covariance (`Design.covariance`), so the Woodbury algebra (latent cells, block-diagonal noise, the symmetric
B = I + L^T A L) is tested against the plain one. Folding a shared draw into the noise must change nothing, at a
non-zero draw spread (spec §5); at zero spread the likelihood is consumer's collapse of each cell's seeds to their
precision-weighted mean, recomputed here from its formula (`scheduler/factors.py`, `_collapse` and `_reml`)."""
from __future__ import annotations

import dataclasses
import itertools
import math
import pickle
from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from epistemetry.models.declarations import (
    AbsentLevel, Categorical, Covariate, Declarations, Factor, FinitePoolScale, FixedEffect, Flat, GroupedSpread,
    Intercept, Normal, Observation, Ordered, Part, PowerScale, Raw, ScaledSpread, Spread,
)
from epistemetry.models.kernels import Exponential, FinitePoolNesting, Identity, Log2, SquaredExponential
from epistemetry.models.hyperpriors import HyperPrior
from epistemetry.models.lgm import QUIET, CarryAll, Design, ExactGaussian, FoldCheapest, Quiet, fit_reml
from epistemetry.models.likelihoods import KnownVariance, VarianceFunction


def cat(name: str) -> Categorical:
    return Categorical(name=name, absent=AbsentLevel())


SIZE = Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())


def _declarations(*, draw: bool, normal: bool) -> Declarations:
    size_se = Part(attribute="size", kernel=SquaredExponential(length="size_length"))
    factors = [
        Factor(name="arm", parts=(Part(attribute="arm", kernel=Identity()), size_se), spread=Spread(name="arm_sd"), centering=Raw()),
        Factor(name="venue", parts=(Part(attribute="venue", kernel=Identity()),), spread=Spread(name="venue_sd"), centering=Raw()),
        Factor(name="interaction", parts=(Part(attribute="arm", kernel=Identity()),
                                          Part(attribute="venue", kernel=Identity()), size_se),
               spread=Spread(name="interaction_sd"), centering=Raw()),
    ]
    if draw:
        factors.append(Factor(name="draw", parts=(Part(attribute="venue", kernel=Identity()),
                                                  Part(attribute="seed", kernel=Identity()),
                                                  Part(attribute="size", kernel=Exponential(length="draw_length"))),
                              spread=Spread(name="draw_sd"), centering=Raw()))
    fixed = [FixedEffect(name="mean", columns=Intercept(), prior=Flat())]
    if normal:
        fixed.append(FixedEffect(name="slope", columns=Covariate(name="x"), prior=Normal(sd=0.5)))
    return Declarations(attributes=(cat("arm"), cat("venue"), cat("seed"), SIZE), implications=(), nestings=(),
                        factors=tuple(factors), fixed=tuple(fixed), covariates=("x",) if normal else ())


def _units(rows: Sequence[Mapping[str, str]], *, normal: bool) -> list[Observation]:
    rng = np.random.default_rng(7)
    return [Observation(levels=dict(r), covariates={"x": float(rng.normal())} if normal else {}) for r in rows]


OBSERVED_ROWS = [{"arm": a, "venue": v, "size": z, "seed": s}
                 for a in ("a", "b", "c") for v in ("v1", "v2") for z in ("2", "8", "32") for s in ("1", "2")
                 if not (a == "c" and v == "v2" and z == "32")]
TARGET_ROWS = [{"arm": "a", "venue": "v1", "size": "16", "seed": "1"},
               {"arm": "c", "venue": "v2", "size": "32", "seed": "3"},
               {"arm": "d", "venue": "v1", "size": "8", "seed": "1"}]

THETA = {"arm_sd": 0.3, "venue_sd": 0.2, "interaction_sd": 0.07, "size_length": 1.6}
DRAW = {"draw_sd": 0.05, "draw_length": 2.0}


def _model(*, draw: bool, normal: bool, folding: CarryAll | FoldCheapest,
           noise: KnownVariance | VarianceFunction | None = None) -> tuple[ExactGaussian, np.ndarray]:
    rows = OBSERVED_ROWS + TARGET_ROWS
    design = Design.of(_declarations(draw=draw, normal=normal), _units(rows, normal=normal))
    observed = np.arange(len(OBSERVED_ROWS))
    y = np.random.default_rng(3).normal(0.4, 0.2, len(observed))
    if noise is None:
        noise = KnownVariance(values=np.random.default_rng(5).uniform(0.001, 0.004, len(observed)))
    model = ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=folding, hyperpriors=())
    return model, np.arange(len(OBSERVED_ROWS), len(rows))


def _dense(model: ExactGaussian, theta: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                     np.ndarray, np.ndarray]:
    """The latent covariance over every unit (factors and normal-prior columns), the noise, the flat columns over the
    observations, and the normal columns."""
    design = model.design
    dt = {h: theta[h] for h in design.hyperparameters}
    latent = design.covariance(dt)
    flat = [k for k, p in enumerate(design.fixed.priors) if isinstance(p, Flat)]
    normal = [k for k, p in enumerate(design.fixed.priors) if isinstance(p, Normal)]
    sd = np.array([p.sd for p in design.fixed.priors if isinstance(p, Normal)])
    xn = design.fixed.x[:, normal]
    latent = latent + xn @ np.diag(sd ** 2) @ xn.T
    noise = model.noise.variance({h: theta[h] for h in model.noise.hyperparameters})
    return latent, noise, design.fixed.x[:, flat], xn, sd


def _dense_reml(model: ExactGaussian, theta: Mapping[str, float]) -> tuple[float, np.ndarray]:
    latent, noise, xf, _, _ = _dense(model, theta)
    o = model.observed
    s = latent[np.ix_(o, o)] + np.diag(noise)
    x = xf[o]
    si = np.linalg.inv(s)
    xsx = x.T @ si @ x
    beta = np.linalg.solve(xsx, x.T @ si @ model.y)
    r = model.y - x @ beta
    m, p = len(o), x.shape[1]
    reml = -0.5 * ((m - p) * math.log(2 * math.pi) + np.linalg.slogdet(s)[1] + np.linalg.slogdet(xsx)[1]
                   + r @ si @ r)
    return reml, beta


THETAS = {False: THETA, True: {**THETA, **DRAW}}


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
@pytest.mark.parametrize("draw", [False, True])
@pytest.mark.parametrize("normal", [False, True])
def test_reml_and_gls_match_the_dense_formulas(folding: CarryAll | FoldCheapest, draw: bool, normal: bool) -> None:
    model, _ = _model(draw=draw, normal=normal, folding=folding)
    theta = THETAS[draw]
    want, beta = _dense_reml(model, theta)
    assert model.restricted(theta) == pytest.approx(want, rel=1e-12, abs=1e-9)
    assert np.allclose(model.gls(theta), beta, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
def test_the_log_likelihood_matches_the_dense_normal(folding: CarryAll | FoldCheapest) -> None:
    model, _ = _model(draw=True, normal=True, folding=folding)
    theta = THETAS[True]
    latent, noise, xf, _, _ = _dense(model, theta)
    o = model.observed
    s = latent[np.ix_(o, o)] + np.diag(noise)
    beta = np.array([0.37])
    r = model.y - xf[o] @ beta
    want = -0.5 * (len(o) * math.log(2 * math.pi) + np.linalg.slogdet(s)[1] + r @ np.linalg.solve(s, r))
    assert model.log_likelihood(theta, beta=beta) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
@pytest.mark.parametrize("draw", [False, True])
def test_the_posterior_at_targets_matches_dense_conditioning(folding: CarryAll | FoldCheapest, draw: bool) -> None:
    model, targets = _model(draw=draw, normal=True, folding=folding)
    theta = THETAS[draw]
    beta = model.gls(theta)
    latent, noise, xf, _, _ = _dense(model, theta)
    o = model.observed
    s = latent[np.ix_(o, o)] + np.diag(noise)
    cty = latent[np.ix_(targets, o)]
    want_mean = xf[targets] @ beta + cty @ np.linalg.solve(s, model.y - xf[o] @ beta)
    want_cov = latent[np.ix_(targets, targets)] - cty @ np.linalg.solve(s, cty.T)
    mean, cov = model.posterior(theta, beta=beta, targets=targets)
    assert np.allclose(mean, want_mean, rtol=1e-10, atol=1e-12)
    assert np.allclose(cov, want_cov, rtol=1e-9, atol=1e-12)
    assert np.array_equal(cov, cov.T)


def test_folding_changes_nothing_at_a_non_zero_draw_spread() -> None:
    """Whatever the cheapest structure folds into block noise, carried as latent units instead every number is the
    same (spec §5), the shared draw's spread non-zero."""
    folded, targets = _model(draw=True, normal=True, folding=FoldCheapest())
    carried, _ = _model(draw=True, normal=True, folding=CarryAll())
    assert folded.folded and folded.blocks
    assert carried.folded == frozenset()
    theta = THETAS[True]
    assert theta["draw_sd"] > 0
    assert folded.restricted(theta) == pytest.approx(carried.restricted(theta), rel=1e-12)
    beta = folded.gls(theta)
    for a, b in zip(folded.posterior(theta, beta=beta, targets=targets),
                    carried.posterior(theta, beta=beta, targets=targets), strict=True):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-13)


#: A design shaped like consumer's: each arm run at many venues, so an arm's observations are many and folding a
#: population factor would make large noise blocks, while the seed draw splits every cell by seed.
WIDE_ROWS = [{"arm": a, "venue": v, "size": z, "seed": s}
             for a in ("a", "b", "c") for v in ("v1", "v2", "v3", "v4", "v5", "v6") for z in ("2", "8", "32")
             for s in ("1", "2", "3")]


def _wide(*, draw: bool) -> ExactGaussian:
    design = Design.of(_declarations(draw=draw, normal=False), _units(WIDE_ROWS, normal=False))
    n = len(WIDE_ROWS)
    return ExactGaussian.of(design=design, observed=np.arange(n), y=np.random.default_rng(17).normal(0.4, 0.2, n),
                            noise=KnownVariance(values=np.full(n, 0.002)), folding=FoldCheapest(), hyperpriors=())


def test_the_cheapest_folding_folds_the_seed_draw() -> None:
    """Carried, the seed draw splits every cell by seed (162 cells against 54), so the cheapest structure folds it."""
    assert "draw" in _wide(draw=True).folded


@pytest.mark.parametrize("draw", [False, True])
def test_no_single_or_pair_of_further_folds_is_cheaper(draw: bool) -> None:
    """The greedy search's guarantee: its choice costs no more than carrying everything, and folding any further
    factor or pair of factors would not lower its cost."""
    model = _wide(draw=draw)
    rule = FoldCheapest()
    factors, observed = model.design.factors, model.observed
    chosen = rule.cost(factors, observed, model.folded)
    assert chosen <= rule.cost(factors, observed, frozenset())
    rest = [f.name for f in factors if f.name not in model.folded]
    for more in [*({a} for a in rest), *(set(p) for p in itertools.combinations(rest, 2))]:
        assert rule.cost(factors, observed, model.folded | frozenset(more)) >= chosen


@pytest.mark.parametrize("draw", [False, True])
def test_a_folding_s_cost_counts_the_cells_the_model_builds(draw: bool) -> None:
    """The search counts cells on each factor's rank instead of its key columns (once per factor, not per fold), which
    must count the cells `_cells` builds for every fold."""
    from epistemetry.models.lgm import _blocks, _cells, _level_components, _reference_theta
    model = _wide(draw=draw)
    factors, observed = model.design.factors, model.observed
    reference = _reference_theta(factors)
    components = {f.name: _level_components(f, reference) for f in factors}
    names = [f.name for f in factors]
    for k in range(len(names) + 1):
        for fold in map(frozenset, itertools.combinations(names, k)):
            _, representative = _cells([f for f in factors if f.name not in fold], observed)
            blocks = _blocks([f for f in factors if f.name in fold], observed, components)
            assert FoldCheapest().cost(factors, observed, fold) == (len(representative) ** 3
                                                                     + sum(len(b) ** 3 for b in blocks))


class _FoldTheDraw:
    """A `Folding` that folds the draw alone, so its scaled blocks are exercised whatever the cheapest would be."""

    def folded(self, factors: Sequence[object], observed: np.ndarray) -> frozenset[str]:
        return frozenset({"draw"})


def _scaled(scale: FinitePoolScale | PowerScale, kernel: FinitePoolNesting | Exponential,
            folding: CarryAll | _FoldTheDraw) -> tuple[ExactGaussian, np.ndarray]:
    """`_model`'s design with the draw's spread weighted by a scale in size (spec §2.5's two seed kernels)."""
    base = _declarations(draw=False, normal=True)
    draw = Factor(name="draw", parts=(Part(attribute="venue", kernel=Identity()), Part(attribute="seed", kernel=Identity()),
                                      Part(attribute="size", kernel=kernel)),
                  spread=ScaledSpread(spread=Spread(name="draw_sd"), scale=scale), centering=Raw())
    declarations = Declarations(attributes=base.attributes, implications=(), nestings=(),
                                factors=(*base.factors, draw), fixed=base.fixed, covariates=base.covariates)
    rows = OBSERVED_ROWS + TARGET_ROWS
    design = Design.of(declarations, _units(rows, normal=True))
    observed = np.arange(len(OBSERVED_ROWS))
    y = np.random.default_rng(3).normal(0.4, 0.2, len(observed))
    noise = KnownVariance(values=np.random.default_rng(5).uniform(0.001, 0.004, len(observed)))
    return (ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=folding, hyperpriors=()),
            np.arange(len(OBSERVED_ROWS), len(rows)))


SCALES: list[tuple[FinitePoolScale | PowerScale, FinitePoolNesting | Exponential, dict[str, float]]] = [
    (FinitePoolScale(attribute="size", pool=200.0), FinitePoolNesting(pool=200.0), {"draw_sd": 0.12}),
    (PowerScale(attribute="size", exponent="draw_exponent", at=3.0), Exponential(length="draw_length"),
     {"draw_sd": 0.05, "draw_exponent": 0.7, "draw_length": 2.0})]


@pytest.mark.parametrize("scale, kernel, draw", SCALES)
def test_a_scaled_draw_is_exact_and_folding_it_changes_nothing(scale: FinitePoolScale | PowerScale,
                                                                kernel: FinitePoolNesting | Exponential,
                                                                draw: dict[str, float]) -> None:
    """A draw whose spread shrinks with size: the Woodbury algebra matches the dense formulas, folded and carried
    alike, and the posterior at targets is the same either way."""
    theta = {**THETA, **draw}
    folded, targets = _scaled(scale, kernel, _FoldTheDraw())
    carried, _ = _scaled(scale, kernel, CarryAll())
    assert folded.folded == {"draw"} and folded.blocks and not carried.folded
    want, beta = _dense_reml(folded, theta)
    assert folded.restricted(theta) == pytest.approx(want, rel=1e-12)
    assert carried.restricted(theta) == pytest.approx(want, rel=1e-12)
    latent, noise, xf, _, _ = _dense(folded, theta)
    o = folded.observed
    s = latent[np.ix_(o, o)] + np.diag(noise)
    cty = latent[np.ix_(targets, o)]
    want_mean = xf[targets] @ beta + cty @ np.linalg.solve(s, folded.y - xf[o] @ beta)
    want_cov = latent[np.ix_(targets, targets)] - cty @ np.linalg.solve(s, cty.T)
    for model in (folded, carried):
        mean, cov = model.posterior(theta, beta=beta, targets=targets)
        assert np.allclose(mean, want_mean, rtol=1e-10, atol=1e-12)
        assert np.allclose(cov, want_cov, rtol=1e-9, atol=1e-12)


def test_a_carried_draw_at_zero_spread_is_a_singular_prior_and_still_exact() -> None:
    carried, _ = _model(draw=True, normal=False, folding=CarryAll())
    folded, _ = _model(draw=True, normal=False, folding=FoldCheapest())
    theta = {**THETAS[True], "draw_sd": 0.0}
    assert carried.restricted(theta) == pytest.approx(folded.restricted(theta), rel=1e-12)


def _summed_cross(model: ExactGaussian, theta: Mapping[str, float]) -> np.ndarray:
    """The carried factors' covariance between the latent cells as each factor's whole `cross` at the cells'
    representatives, summed in `carried`'s order: what `_factorize` added before the cell pairs."""
    dt, _ = model._split(theta)
    out = np.zeros((len(model.representative),) * 2)
    for f in model.carried:
        out += f.cross(dt, model.representative, model.representative)
    return out


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b) and np.array_equal(np.signbit(a), np.signbit(b)))


def _cells_cases() -> list[tuple[ExactGaussian, dict[str, float]]]:
    """Designs whose carried factors read identity parts, a size kernel, a carried seed draw (Exponential, or under a
    scale in size, FinitePoolNesting and PowerScale), normal-prior columns, and absent levels (the targets'), at
    their thetas and at a draw spread of 0."""
    cases = [(_model(draw=True, normal=True, folding=CarryAll())[0], THETAS[True]),
             (_model(draw=True, normal=False, folding=FoldCheapest())[0], THETAS[True]),
             (_model(draw=False, normal=True, folding=CarryAll())[0], THETAS[False]),
             (_wide(draw=True), THETAS[True])]
    cases += [(_scaled(scale, kernel, CarryAll())[0], {**THETA, **draw}) for scale, kernel, draw in SCALES]
    cases.append(_grouped())
    return [*cases, *((m, {**t, "draw_sd": 0.0}) for m, t in cases if "draw_sd" in t)]


def _grouped() -> tuple[ExactGaussian, dict[str, float]]:
    """`_model`'s factors with grouped spreads, so two cells read one factor at different weights where its kernel is
    neither 0 nor 1 (the arm's curve over size, its spread by size), and the venue's spread by arm."""
    base = _declarations(draw=True, normal=False)
    by_arm = GroupedSpread(by="arm", names=tuple((a, f"venue_sd_{a}") for a in "abcd"))
    by_size = GroupedSpread(by="size", names=tuple((z, f"arm_sd_{z}") for z in ("2", "8", "16", "32")))
    plain = [f for f in base.factors if isinstance(f, Factor)]
    assert len(plain) == len(base.factors)
    factors = tuple(dataclasses.replace(f, spread=by_arm) if f.name == "venue"
                    else dataclasses.replace(f, spread=by_size) if f.name == "arm" else f
                    for f in plain)
    declarations = dataclasses.replace(base, factors=factors)
    rows = OBSERVED_ROWS + TARGET_ROWS
    design = Design.of(declarations, _units(rows, normal=False))
    observed = np.arange(len(OBSERVED_ROWS))
    y = np.random.default_rng(3).normal(0.4, 0.2, len(observed))
    noise = KnownVariance(values=np.random.default_rng(5).uniform(0.001, 0.004, len(observed)))
    theta = {"interaction_sd": 0.07, "size_length": 1.6, **DRAW,
             **{f"venue_sd_{a}": 0.1 + 0.07 * k for k, a in enumerate("abcd")},
             **{f"arm_sd_{z}": 0.3 / (1 + 0.37 * k) for k, z in enumerate(("2", "8", "16", "32"))}}
    return ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=CarryAll(), hyperpriors=()), theta


def test_the_cells_covariance_is_each_carried_factor_s_whole_cross_bit_for_bit() -> None:
    """Each carried factor added at its cell pairs alone (both cells read it, at equal identity parts) is the sum of
    its whole `cross`, bit for bit and with the signs of zeros, at several thetas: the pairs left out add exactly 0,
    and those kept add the same products in the same order. So every number the Woodbury algebra computes from it
    is unchanged."""
    rng = np.random.default_rng(23)
    some_left_out = False
    for model, theta in _cells_cases():
        c = len(model.representative)
        some_left_out |= sum(len(p.entry) for p in model.cell_pairs) < len(model.carried) * c * c
        for scale in (np.ones(len(theta)), rng.uniform(0.3, 3.0, len(theta))):
            at = {h: v * k for (h, v), k in zip(theta.items(), scale, strict=True)}
            dt, _ = model._split(at)
            assert _same_bits(model._cell_covariance(dt), _summed_cross(model, at))
    assert some_left_out


def test_a_model_pickles_to_one_that_computes_the_same_numbers() -> None:
    """How a consumer saves or ships it: the offsets' read-only mapping carried as a dict and restored."""
    model, _ = _model(draw=True, normal=True, folding=FoldCheapest())
    again = pickle.loads(pickle.dumps(model))
    assert type(again.offsets) is type(model.offsets) and type(again.design.offsets) is type(model.design.offsets)
    assert again.restricted(THETAS[True]) == model.restricted(THETAS[True])


def _collapsed_reml(model: ExactGaussian, rows: Sequence[Mapping[str, str]], theta: Mapping[str, float]) -> float:
    """consumer's `_reml` (scheduler/factors.py): each cell's seeds collapsed to their precision-weighted mean and a
    within-cell term, Gaussian algebra over cells, the constant mean restricted out; it omits the (p/2) log 2 pi a
    standard REML carries, so that is added back."""
    latent, noise, _, _, _ = _dense(model, theta)
    o = model.observed
    keys = [tuple(sorted((k, v) for k, v in rows[u].items() if k != "seed")) for u in o]
    cells = sorted(set(keys))
    rep = [keys.index(c) for c in cells]
    ybar, var, within = np.empty(len(cells)), np.empty(len(cells)), 0.0
    for i, c in enumerate(cells):
        idx = [j for j, k in enumerate(keys) if k == c]
        y, w = model.y[idx], 1.0 / noise[idx]
        big_w = w.sum()
        ybar[i], var[i] = (w @ y) / big_w, 1.0 / big_w
        within += (-0.5 * (len(y) - 1) * math.log(2 * math.pi) + 0.5 * np.log(w).sum() - 0.5 * math.log(big_w)
                   - 0.5 * float(w @ (y - ybar[i]) ** 2))
    s = latent[np.ix_(o[rep], o[rep])] + np.diag(var)
    chol = np.linalg.cholesky(s)
    one = np.linalg.solve(chol, np.ones(len(cells)))
    yb = np.linalg.solve(chol, ybar)
    info = float(one @ one)
    mu = float(one @ yb) / info
    r = yb - mu * one
    ll = within - np.log(np.diag(chol)).sum() - 0.5 * float(r @ r) - 0.5 * len(r) * math.log(2 * math.pi)
    return ll - 0.5 * math.log(info) + 0.5 * math.log(2 * math.pi)


def test_with_the_draw_at_zero_spread_the_block_likelihood_is_the_collapsed_one() -> None:
    model = _wide(draw=True)
    assert "draw" in model.folded
    theta = {**THETAS[True], "draw_sd": 0.0}
    assert model.restricted(theta) == pytest.approx(_collapsed_reml(model, WIDE_ROWS, theta), rel=1e-12)


def _bump(level: np.ndarray) -> np.ndarray:
    return np.exp(-(level - 0.4) ** 2 / 0.02)


def _bump_noise() -> VarianceFunction:
    """consumer's seed noise in small: floor^2 + peak^2 bump(level), each observation's level a covariate."""
    level = np.random.default_rng(11).uniform(0.0, 0.8, len(OBSERVED_ROWS))
    return VarianceFunction(hyperparameters=("floor", "peak"), covariates={"level": level},
                            function=lambda t, c: t["floor"] ** 2 + t["peak"] ** 2 * _bump(c["level"]),
                            jacobian=lambda t, c: {"floor": np.full(len(c["level"]), 2 * t["floor"]),
                                                   "peak": 2 * t["peak"] * _bump(c["level"])})


def test_a_variance_function_is_fitted_with_the_spreads() -> None:
    """The noise variance as a function of hyperparameters and covariates (consumer's seed noise): its hyperparameters
    join the model's, and the likelihood reads them."""
    noise = _bump_noise()
    model, _ = _model(draw=False, normal=False, folding=FoldCheapest(), noise=noise)
    assert model.hyperparameters == tuple(sorted([*THETA, "floor", "peak"]))
    theta = {**THETA, "floor": 0.01, "peak": 0.06}
    want, _ = _dense_reml(model, theta)
    assert model.restricted(theta) == pytest.approx(want, rel=1e-12)
    assert model.restricted(theta) != pytest.approx(model.restricted({**theta, "peak": 0.03}), rel=1e-6)


def test_theta_must_name_exactly_the_hyperparameters() -> None:
    model, _ = _model(draw=False, normal=False, folding=FoldCheapest())
    with pytest.raises(ValueError, match="missing"):
        model.restricted({k: v for k, v in THETA.items() if k != "venue_sd"})
    with pytest.raises(ValueError, match="not declared"):
        model.restricted({**THETA, "stray": 1.0})


def test_the_noise_may_not_reuse_a_design_hyperparameter() -> None:
    noise = VarianceFunction(hyperparameters=("venue_sd",), covariates={"z": np.zeros(len(OBSERVED_ROWS))},
                             function=lambda t, c: np.full(len(c["z"]), t["venue_sd"] ** 2),
                             jacobian=lambda t, c: {"venue_sd": np.full(len(c["z"]), 2 * t["venue_sd"])})
    with pytest.raises(ValueError, match="names hyperparameters the design declares"):
        _model(draw=False, normal=False, folding=FoldCheapest(), noise=noise)


def test_observations_are_validated() -> None:
    design = Design.of(_declarations(draw=False, normal=False), _units(OBSERVED_ROWS, normal=False))
    n = len(OBSERVED_ROWS)
    noise = KnownVariance(values=np.full(n, 0.01))
    with pytest.raises(ValueError, match="distinct units"):
        ExactGaussian.of(design=design, observed=np.zeros(n, dtype=np.int64), y=np.zeros(n), noise=noise,
                         folding=FoldCheapest(), hyperpriors=())
    with pytest.raises(ValueError, match="units of the design"):
        ExactGaussian.of(design=design, observed=np.arange(1, n + 1), y=np.zeros(n), noise=noise,
                         folding=FoldCheapest(), hyperpriors=())
    with pytest.raises(ValueError, match="one response per observed unit"):
        ExactGaussian.of(design=design, observed=np.arange(n), y=np.zeros(n - 1), noise=noise,
                         folding=FoldCheapest(), hyperpriors=())
    with pytest.raises(ValueError, match="one noise variance per observed unit"):
        ExactGaussian.of(design=design, observed=np.arange(n), y=np.zeros(n),
                         noise=KnownVariance(values=np.full(n - 1, 0.01)), folding=FoldCheapest(), hyperpriors=())
    with pytest.raises(ValueError, match="finite"):
        ExactGaussian.of(design=design, observed=np.arange(n), y=np.full(n, np.nan), noise=noise,
                         folding=FoldCheapest(), hyperpriors=())


def test_the_posterior_refuses_a_beta_of_the_wrong_length() -> None:
    model, targets = _model(draw=False, normal=False, folding=FoldCheapest())
    with pytest.raises(ValueError, match="one value per flat-prior column"):
        model.posterior(THETA, beta=np.zeros(2), targets=targets)


def _simulated(*, hyperpriors: Sequence[HyperPrior] = ()) -> tuple[ExactGaussian, dict[str, float]]:
    """A larger design drawn from the model at known hyperparameters, for the fit; `hyperpriors` the model's."""
    rows = [{"arm": a, "venue": v, "size": z, "seed": s}
            for a in "abcdefgh" for v in ("v1", "v2", "v3", "v4") for z in ("2", "4", "8", "16", "32") for s in "12"]
    design = Design.of(_declarations(draw=False, normal=False), _units(rows, normal=False))
    truth = {"arm_sd": 0.25, "venue_sd": 0.15, "interaction_sd": 0.05, "size_length": 1.5}
    rng = np.random.default_rng(13)
    latent = design.covariance(truth)
    noise = np.full(len(rows), 0.02 ** 2)
    y = 0.4 + rng.multivariate_normal(np.zeros(len(rows)), latent + np.diag(noise))
    model = ExactGaussian.of(design=design, observed=np.arange(len(rows)), y=y, noise=KnownVariance(values=noise),
                             folding=FoldCheapest(), hyperpriors=hyperpriors)
    return model, truth


def test_the_reml_fit_climbs_past_the_truth_and_stays_in_bounds() -> None:
    model, truth = _simulated()
    start = {"arm_sd": 0.1, "venue_sd": 0.1, "interaction_sd": 0.1, "size_length": 1.0}
    lower = {"arm_sd": 1e-3, "venue_sd": 1e-3, "interaction_sd": 1e-4, "size_length": 0.3}
    upper = {"arm_sd": 2.0, "venue_sd": 2.0, "interaction_sd": 2.0, "size_length": 10.0}
    fit = fit_reml(model, start=start, lower=lower, upper=upper, log_scale=frozenset(start), max_iterations=200)
    assert fit.reml >= model.restricted(truth) - 1e-6
    assert fit.reml >= model.restricted(start)
    assert fit.reml == pytest.approx(model.restricted(fit.theta), rel=1e-14)
    assert all(lower[k] <= fit.theta[k] <= upper[k] for k in start)
    assert np.allclose(fit.beta, model.gls(fit.theta))


@dataclasses.dataclass(kw_only=True)
class _Told:
    """A progress that keeps what it is told."""

    steps: list[tuple[int, float, float]] = dataclasses.field(default_factory=list)

    def step(self, *, iteration: int, objective: float, elapsed: float) -> None:
        self.steps.append((iteration, objective, elapsed))


def test_a_progress_is_told_every_iteration_and_changes_nothing() -> None:
    """Told each iteration, in order, its objective and the time so far: the same fit bit for bit as the quiet one."""
    model, _ = _simulated()
    start = {"arm_sd": 0.1, "venue_sd": 0.1, "interaction_sd": 0.1, "size_length": 1.0}
    lower = {"arm_sd": 1e-3, "venue_sd": 1e-3, "interaction_sd": 1e-4, "size_length": 0.3}
    upper = {"arm_sd": 2.0, "venue_sd": 2.0, "interaction_sd": 2.0, "size_length": 10.0}
    told = _Told()
    quiet, heard = (fit_reml(model, start=start, lower=lower, upper=upper, log_scale=frozenset({"arm_sd", "venue_sd"}),
                             max_iterations=200, **kw) for kw in ({}, {"progress": told}))
    assert dict(quiet.theta) == dict(heard.theta) and quiet.reml == heard.reml and quiet.log_prior == heard.log_prior
    assert np.array_equal(quiet.beta, heard.beta)
    assert (quiet.evaluations, quiet.converged, quiet.message) == (heard.evaluations, heard.converged, heard.message)
    iterations = [i for i, _, _ in told.steps]
    assert iterations == list(range(1, len(told.steps) + 1)) and len(told.steps) > 2
    elapsed = [e for _, _, e in told.steps]
    assert elapsed == sorted(elapsed) and elapsed[0] >= 0.0
    objectives = [o for _, o, _ in told.steps]
    assert all(b >= a for a, b in zip(objectives, objectives[1:], strict=False))     # L-BFGS-B never goes down
    assert objectives[-1] == pytest.approx(heard.reml + heard.log_prior, rel=1e-12)


def test_the_default_progress_is_quiet() -> None:
    assert isinstance(QUIET, Quiet)
    QUIET.step(iteration=1, objective=0.0, elapsed=0.0)


def test_the_reml_fit_needs_every_bound_and_positive_log_scale_bounds() -> None:
    model, truth = _simulated()
    lower = {k: 1e-3 for k in truth}
    upper = {k: 10.0 for k in truth}
    with pytest.raises(ValueError, match="start, lower and upper must each name"):
        fit_reml(model, start=truth, lower={k: v for k, v in lower.items() if k != "arm_sd"}, upper=upper,
                 log_scale=frozenset(), max_iterations=5)
    with pytest.raises(ValueError, match="log scale"):
        fit_reml(model, start=truth, lower={**lower, "arm_sd": 0.0}, upper=upper, log_scale=frozenset({"arm_sd"}),
                 max_iterations=5)
    with pytest.raises(ValueError, match="log scale names"):
        fit_reml(model, start=truth, lower=lower, upper=upper, log_scale=frozenset({"nope"}), max_iterations=5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_unique_rows_are_numpy_s_row_unique_in_its_order(seed: int) -> None:
    """`_unique_rows` (a lexsort) is `np.unique(key, axis=0, return_index=True, return_inverse=True)`'s index and
    inverse exactly: the rows in lexicographic order, each one's first occurrence, every row's place among them."""
    from epistemetry.models.lgm import _unique_rows
    rng = np.random.default_rng(seed)
    key = rng.integers(-1, 3, size=(500, 4)).astype(np.int64)      # -1: a factor's absent level
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    got_first, got_inverse = _unique_rows(key)
    np.testing.assert_array_equal(got_first, first)
    np.testing.assert_array_equal(got_inverse, np.asarray(inverse).reshape(-1))


def test_an_observation_alone_under_a_folded_factor_keeps_the_factors_variance() -> None:
    """One observation at a seed of its own reads the folded draw alone: a block of one, whose noise still holds the
    draw's variance. Left out of the blocks, the restricted log-likelihood read -179.006 where carrying the draw and
    the dense formula both give -178.709 (found on a consumer's fit, 184 of whose 6,175 observations are
    such)."""
    rows = [*OBSERVED_ROWS, {"arm": "a", "venue": "v1", "size": "2", "seed": "9"}]
    design = Design.of(_declarations(draw=True, normal=False), _units(rows, normal=False))
    observed = np.arange(len(rows))
    y = np.random.default_rng(3).normal(0.4, 0.2, len(observed))
    noise = KnownVariance(values=np.full(len(observed), 0.002))
    carried = ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=CarryAll(), hyperpriors=())
    folded = ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=_FoldTheDraw(), hyperpriors=())
    theta = THETAS[True]
    assert sorted(len(b) for b in folded.blocks)[0] == 1
    assert sum(len(b) for b in folded.blocks) == len(observed)
    assert folded.restricted(theta) == pytest.approx(_dense_reml(folded, theta)[0], abs=1e-9)
    assert folded.restricted(theta) == pytest.approx(carried.restricted(theta), abs=1e-9)
    ours, theirs = folded.restricted_gradient(theta).gradient, carried.restricted_gradient(theta).gradient
    assert ours.keys() == theirs.keys()
    for name in ours:
        assert ours[name] == pytest.approx(theirs[name], abs=1e-7)
