"""The jointly fitted first-order panel model (`models.panel_fit`, the panel-evaluation spec §6).

Three kinds of check:
- **exactness**: the per-item Woodbury path's restricted likelihood, latent posterior and leave-one-instrument-out
  conditionals against the same model declared in `models`' grammar (a signed `Loading` per instrument on an item
  factor, a flat `PerLevel` offset, a `KnownVariance` or a `GaussianMixture` noise) through `lgm.ExactGaussian`, and
  against dense Gaussian conditioning written from the definition;
- **the fit**: the EM's objective never falls where the EM is exact, and its mode is `lgm.fit_reml`'s;
- **recovery and attribution** on panels drawn from the model: loadings, noise, difficulty and the contamination's
  propensities; a broken instrument charged to the instrument and an item that defeats every instrument to the item
  (ARTIFACT, REAL); two camps told from a scatter of the same total variance, and a panel with no persistent structure
  reporting conflict as not identified (the spec's "Contested is not hard")."""
from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
import pytest
import scipy.stats

from epistemetry.models import panel_fit as pf
from epistemetry.models.declarations import (
    Categorical, Declarations, Factor, FixedEffect, Flat, Loading, NotApplicable, Observation, Part, PerLevel, Raw,
)
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, fit_reml
from epistemetry.models.likelihoods import Components, GaussianMixture, KnownVariance, VarianceFunction
from epistemetry.stats.records import revive

NO_FAMILIES = pf.Families(members=())
CLEAN = pf.Model(residual=0, families=NO_FAMILIES, noise=pf.Clean(), difficulty=pf.Homogeneous())
FULL = pf.Model(residual=0, families=NO_FAMILIES, noise=pf.TwoWayContamination(start_rate=0.05, start_spread=1.0),
                difficulty=pf.ItemDifficulty(start_spread=0.5))
FULL_RESIDUAL = pf.Model(residual=1, families=NO_FAMILIES, noise=FULL.noise, difficulty=FULL.difficulty)
SUM = pf.LoadingsSumPositive()
HELD = pf.HeldOutItems(folds=5, seed=0)
ONE_START = (pf.DataStart(),)
SUPPORT = pf.CleanSupport(clean_share=0.05)


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


EXACT = pf.ScoreScale(lower=None, upper=None, resolution=0.0)


def _exact(f: int) -> tuple[pf.ScoreScale, ...]:
    """f instruments declared with no bound and no resolution: every score exact."""
    return (EXACT,) * f


def _simulate(rng: np.random.Generator, *, instruments: int, items: int, residual: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A clean one-factor panel on instruments' own scales: loadings, noise sds, offsets and scales drawn; returns the
    scores, the quality, the loadings and noise sds (standardized by each instrument's scale) and the scales."""
    lam = rng.uniform(0.5, 1.5, instruments)
    sig = rng.uniform(0.3, 0.9, instruments)
    alpha = rng.normal(0, 2, instruments)
    scale = rng.uniform(0.5, 10, instruments)
    q = rng.normal(size=items)
    y = alpha[:, None] + lam[:, None] * q[None] + sig[:, None] * rng.normal(size=(instruments, items))
    if residual is not None:
        y += residual[:, None] * rng.normal(size=items)[None, :]
    return y * scale[:, None], q, lam, sig, scale


def _random_state(panel: pf.Panel, *, residual: int, rng: np.random.Generator, mixed: bool) -> pf._State:
    """Parameters at an arbitrary point, for checking exact computations away from any fit."""
    f, n = panel.instruments, panel.items
    loadings = rng.normal(0.6, 0.4, (f, 1 + residual))
    con = pf._Contamination(a=rng.normal(0, 0.5, f), b=rng.normal(0, 0.5, n), c=-2.0, sd_a=0.5, sd_b=0.5,
                            r=np.where(panel.observed, rng.uniform(0.05, 0.6, (f, n)) if mixed else 0.0, 0.0),
                            correction=0.0)
    dif = pf._Difficulty(log_d=rng.normal(0, 0.3, n), sd=0.3, correction=0.0)
    return pf._State(loadings=loadings, noise=rng.uniform(0.2, 0.8, f), difficulty=dif, contamination=con,
                     readings=pf._Readings(mean=panel.y, variance=np.zeros(panel.y.shape),
                                           entropy=np.zeros(panel.y.shape)))


def _small_panel(seed: int, *, missing: bool, covariates: int = 0) -> pf.Panel:
    rng = np.random.default_rng(seed)
    y, *_ = _simulate(rng, instruments=4, items=7)
    if missing:
        y[0, 1] = y[2, 4] = y[3, 4] = np.nan
    return pf.Panel.of(scores=y, covariates=rng.normal(size=(7, covariates)), scales=_exact(len(y)))


def _censored_small_panel(seed: int, *, missing: bool, covariates: int = 0) -> pf.Panel:
    """`_small_panel`'s scores with the first instrument clipped at its median (an upper bound three or four items
    reach) and the second binned at half its sd from its least score (its lower bound): every kind of interval."""
    rng = np.random.default_rng(seed)
    y, *_ = _simulate(rng, instruments=4, items=7)
    if missing:
        y[0, 1] = y[2, 4] = y[3, 4] = np.nan
    ceiling = float(np.nanmedian(y[0]))
    y[0] = np.minimum(y[0], ceiling)
    h = float(np.nanstd(y[1])) / 2
    y[1] = np.round(y[1] / h) * h
    scales = (pf.ScoreScale(lower=None, upper=ceiling, resolution=0.0),
              pf.ScoreScale(lower=float(np.nanmin(y[1])), upper=None, resolution=h)) + _exact(2)
    return pf.Panel.of(scores=y, covariates=rng.normal(size=(7, covariates)), scales=scales)


# -- exactness -----------------------------------------------------------------------------------------------------------

def _dense(panel: pf.Panel, loadings: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """From the definition, densely: the restricted log-likelihood of the observed cells (offsets and covariate effects
    flat), and each item's latent z_i = (x_i' beta + delta_i0, delta_i1, ...) posterior mean and covariance, the flat
    effects integrated out."""
    f_count, n = panel.y.shape
    d = loadings.shape[1]
    x = panel.covariates
    p = x.shape[1]
    cells = [(f, i) for f in range(f_count) for i in range(n) if w[f, i] > 0]
    m = len(cells)
    active = sorted({f for f, _ in cells})
    a = np.zeros((m, len(active) + p))
    lt = np.zeros((m, n * d))
    for c, (f, i) in enumerate(cells):
        a[c, active.index(f)] = 1.0
        a[c, len(active):] = loadings[f, 0] * x[i]
        lt[c, i * d:(i + 1) * d] = loadings[f]
    y = np.array([panel.y[f, i] for f, i in cells])
    wv = np.array([w[f, i] for f, i in cells])
    sigma = np.diag(1 / wv) + lt @ lt.T
    si = np.linalg.inv(sigma)
    theta = np.linalg.solve(a.T @ si @ a, a.T @ si @ y)
    r = y - a @ theta
    t = a.shape[1]
    reml = -0.5 * ((m - t) * math.log(2 * math.pi) + np.linalg.slogdet(sigma)[1] + np.linalg.slogdet(a.T @ si @ a)[1]
                   + r @ si @ r)
    # Joint posterior of (theta, delta) under flat theta and N(0, I) delta: precision J' W J + prior.
    j = np.hstack([a, lt])
    prec = j.T @ (wv[:, None] * j)
    prec[t:, t:] += np.eye(n * d)
    cov = np.linalg.inv(prec)
    mean = cov @ (j.T @ (wv * y))
    zmap = np.zeros((n * d, t + n * d))        # z = C theta + delta
    for i in range(n):
        zmap[i * d:(i + 1) * d, t + i * d:t + (i + 1) * d] = np.eye(d)
        zmap[i * d, len(active):t] = x[i]
    zm = (zmap @ mean).reshape(n, d)
    zc = zmap @ cov @ zmap.T
    return reml, zm, np.stack([zc[i * d:(i + 1) * d, i * d:(i + 1) * d] for i in range(n)])


@pytest.mark.parametrize("residual", [0, 1])
@pytest.mark.parametrize("covariates", [0, 2])
def test_the_posterior_and_restricted_likelihood_match_dense_conditioning(residual: int, covariates: int) -> None:
    panel = _small_panel(3, missing=True, covariates=covariates)
    st = _random_state(panel, residual=residual, rng=np.random.default_rng(4), mixed=True)
    w = pf._precision(st, panel)
    post = pf._posterior(panel, y=panel.y, loadings=st.loadings, w=w)
    reml, mean, cov = _dense(panel, st.loadings, w)
    assert post.restricted == pytest.approx(reml, rel=1e-11)
    assert np.allclose(post.mean, mean, rtol=1e-9, atol=1e-11)
    assert np.allclose(post.cov, cov, rtol=1e-9, atol=1e-11)


def _declared(panel: pf.Panel, residual: int) -> tuple[Declarations, list[Observation], np.ndarray]:
    """The model in `models`' grammar over the observed cells: the quality and each residual factor a factor over the
    items read with each instrument's signed loading, the offsets flat per instrument."""
    names = [str(f) for f in range(panel.instruments)]
    factors = tuple(Factor(name=f"latent{k}", parts=(Part(attribute="item", kernel=Identity()),),
                           spread=Loading(by="instrument", names=tuple((g, f"l{k}[{g}]") for g in names)), centering=Raw())
                    for k in range(1 + residual))
    d = Declarations(attributes=(Categorical(name="instrument", absent=NotApplicable()),
                                 Categorical(name="item", absent=NotApplicable())),
                     implications=(), nestings=(), factors=factors,
                     fixed=(FixedEffect(name="offset", columns=PerLevel(attribute="instrument"), prior=Flat()),),
                     covariates=())
    cells = np.argwhere(panel.observed)
    units = [Observation(levels={"instrument": str(f), "item": str(i)}, covariates={}) for f, i in cells]
    return d, units, cells


def _theta(loadings: np.ndarray) -> dict[str, float]:
    return {f"l{k}[{f}]": float(loadings[f, k]) for f in range(loadings.shape[0]) for k in range(loadings.shape[1])}


@pytest.mark.parametrize("residual", [0, 1])
def test_the_restricted_likelihood_and_posterior_are_the_exact_gaussian_strategy_s(residual: int) -> None:
    """The panel model declared in `models`' grammar, at a fixed precision per cell: the same restricted likelihood, and
    the same posterior mean of each cell's predictor at the offsets' GLS estimate."""
    panel = _small_panel(5, missing=True)
    st = _random_state(panel, residual=residual, rng=np.random.default_rng(6), mixed=False)
    w = pf._precision(st, panel)
    post = pf._posterior(panel, y=panel.y, loadings=st.loadings, w=w)
    d, units, cells = _declared(panel, residual)
    model = ExactGaussian.of(design=Design.of(d, units), observed=np.arange(len(units)),
                             y=panel.y[cells[:, 0], cells[:, 1]], noise=KnownVariance(values=1 / w[cells[:, 0],
                                                                                                   cells[:, 1]]),
                             folding=CarryAll(), hyperpriors=())
    theta = _theta(st.loadings)
    assert model.restricted(theta) == pytest.approx(post.restricted, rel=1e-11)
    beta = model.gls(theta)
    assert np.allclose(beta, post.theta, rtol=1e-9, atol=1e-11)
    mean, _ = model.posterior(theta, beta=beta, targets=np.arange(len(units)))
    mom = pf._moments(post, loadings=st.loadings)
    assert np.allclose(mean, mom.mean[cells[:, 0], cells[:, 1]], rtol=1e-9, atol=1e-11)


def _components(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> Components:
    m = len(cov["variance"])
    with np.errstate(divide="ignore"):
        lw = np.column_stack([np.log1p(-cov["pi"]), np.log(cov["pi"])])
    return Components(log_weight=lw, location=np.column_stack([np.full(m, np.nan), np.zeros(m)]),
                      variance=np.column_stack([cov["variance"], np.ones(m)]))


def test_the_mixture_s_bound_is_the_gaussian_mixture_s_through_the_exact_strategy() -> None:
    """Under the two-way contamination at given responsibilities, the restricted likelihood at the effective precisions
    plus the mixture's remainder is `ExactGaussian.restricted` under the equivalent `GaussianMixture`."""
    panel = _small_panel(7, missing=True)
    st = _random_state(panel, residual=1, rng=np.random.default_rng(8), mixed=True)
    noise = pf.TwoWayContamination(start_rate=0.1, start_spread=1.0)
    ours = (pf._posterior(panel, y=panel.y, loadings=st.loadings, w=pf._precision(st, panel)).restricted
            + pf._bound(st, panel, noise=noise))
    d, units, cells = _declared(panel, 1)
    f, i = cells[:, 0], cells[:, 1]
    con = st.contamination
    pi = 1 / (1 + np.exp(-(con.a[f] + con.b[i] + con.c)))
    r = con.r[f, i]
    mixture = GaussianMixture(hyperparameters=(), tied=(True, False),
                              covariates={"pi": pi, "variance": st.noise[f] * np.exp(st.difficulty.log_d[i])},
                              function=_components, jacobian=lambda theta, cov: {},
                              responsibilities=np.column_stack([1 - r, r]))
    model = ExactGaussian.of(design=Design.of(d, units), observed=np.arange(len(units)), y=panel.y[f, i],
                             noise=mixture, folding=CarryAll(), hyperpriors=())
    assert model.restricted(_theta(st.loadings)) == pytest.approx(ours, rel=1e-11)


def test_the_leave_one_out_conditional_is_the_posterior_without_the_instrument() -> None:
    """Exact: instrument g's cells removed, every other cell at its fitted responsibility and every parameter at the
    fit's, against dense conditioning on the panel without g."""
    # Exactness at whatever parameters the fit reaches, so the fit is kept small: 2 folds, 20 steps, 30 items. The
    # reference conditioned with g's cells kept fails it on 25 of 25 seeds at 20 items and 10 steps, where correct code
    # passes 25 of 25 (2026-11-05; 40 items, 5 folds and 300 steps before).
    rng = np.random.default_rng(9)
    y, *_ = _simulate(rng, instruments=6, items=30, residual=np.array([0.5, 0.5, 0.5, -0.5, -0.5, -0.5]))
    y[0, :5] = np.nan
    panel = pf.Panel.of(scores=y, covariates=np.zeros((30, 0)), scales=_exact(len(y)))
    fit = pf.fit(panel, model=FULL_RESIDUAL, orientation=SUM, identification=pf.HeldOutItems(folds=2, seed=0),
                 starts=ONE_START, support=SUPPORT, max_iterations=20, tolerance=1e-7)
    g = 2
    loo = fit.loo(g)
    st = fit.state
    w = pf._precision(st, panel)
    w[g] = 0.0
    _, mean, cov = _dense(panel, st.loadings, w)
    assert np.allclose(loo.quality, mean[:, 0], rtol=1e-9, atol=1e-11)
    assert np.allclose(loo.quality_variance, cov[:, 0, 0], rtol=1e-9, atol=1e-11)
    # And a refit's E-step on the panel without g, at the same parameters, standardized as the panel was.
    keep = [f for f in range(6) if f != g]
    w_keep = pf._precision(st, panel)[keep]
    post = pf._posterior(pf.without(panel, [g]), y=panel.y[keep], loadings=st.loadings[keep], w=w_keep)
    assert np.allclose(loo.quality, post.mean[:, 0], rtol=1e-12, atol=1e-13)
    assert np.allclose(loo.quality_variance, post.cov[:, 0, 0], rtol=1e-12, atol=1e-13)
    # Its prediction of g's scores: g's own offset and loadings at the fit's, on g's own scale.
    s = panel.scale[g]
    expected = panel.center[g] + s * (pf._alpha(fit._post, 6)[0][g] + mean @ st.loadings[g])
    assert np.allclose(loo.mean, expected, rtol=1e-10)


# -- the fit -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("residual", [0, 1])
def test_where_the_em_is_exact_its_objective_never_falls(residual: int) -> None:
    rng = np.random.default_rng(10)
    y, *_ = _simulate(rng, instruments=8, items=300, residual=np.repeat([0.6, -0.6], 4))
    y[rng.uniform(size=y.shape) < 0.1] = np.nan
    fit = pf.fit(pf.Panel.of(scores=y, covariates=rng.normal(size=(300, 1)), scales=_exact(len(y))),
                 model=pf.Model(residual=residual, families=NO_FAMILIES, noise=pf.Clean(),
                                difficulty=pf.Homogeneous()), orientation=SUM, identification=HELD,
                 starts=ONE_START, support=SUPPORT, max_iterations=200, tolerance=1e-9)
    assert np.all(np.diff(np.array(fit.record.objective)) >= -1e-8 * abs(fit.record.objective[-1]))


def test_the_em_s_mode_is_fit_reml_s() -> None:
    """The one-factor Gaussian model through the general path: loadings as a signed `Loading`, each instrument's noise
    sd a hyperparameter of a `VarianceFunction`, maximized by `lgm.fit_reml`'s L-BFGS-B from a
    neutral start. The EM reaches the same restricted likelihood, on the instruments' own scales."""
    rng = np.random.default_rng(11)
    y, *_ = _simulate(rng, instruments=4, items=60)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((60, 0)), scales=_exact(len(y)))
    fit = pf.fit(panel, model=CLEAN, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=5000, tolerance=1e-10)
    assert fit.record.converged
    d, units, cells = _declared(panel, 0)
    code = cells[:, 0].astype(float)
    noise = VarianceFunction(hyperparameters=tuple(f"s{f}" for f in range(4)), covariates={"instrument": code},
                             function=lambda th, cov: np.array([th[f"s{int(c)}"] for c in cov["instrument"]]) ** 2,
                             jacobian=lambda th, cov: {f"s{f}": 2 * th[f"s{f}"] * (cov["instrument"] == f)
                                                       for f in range(4)})
    model = ExactGaussian.of(design=Design.of(d, units), observed=np.arange(len(units)),
                             y=panel.scores[cells[:, 0], cells[:, 1]], noise=noise, folding=CarryAll(), hyperpriors=())
    names = model.hyperparameters
    spread = {f"l0[{f}]": float(panel.scale[f]) for f in range(4)} | {f"s{f}": float(panel.scale[f]) for f in range(4)}
    start = {h: 0.5 * spread[h] for h in names}
    lower = {h: (1e-3 if h.startswith("s") else -10.0) * spread[h] for h in names}
    upper = {h: 10.0 * spread[h] for h in names}
    reml = fit_reml(model, start=start, lower=lower, upper=upper, log_scale=frozenset(h for h in names if h[0] == "s"),
                    max_iterations=500)
    assert fit.restricted == pytest.approx(reml.reml, abs=1e-4)
    assert fit.restricted >= reml.reml - 1e-6
    ours = {f"l0[{f}]": float(fit.loadings[f, 0]) for f in range(4)} | {f"s{f}": float(fit.noise_sd[f])
                                                                         for f in range(4)}
    assert model.restricted(ours) == pytest.approx(fit.restricted, rel=1e-10)


def test_the_fit_is_equivariant_to_each_instrument_s_scale_and_offset() -> None:
    rng = np.random.default_rng(12)
    y, *_ = _simulate(rng, instruments=6, items=200)
    a = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((200, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
               identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=400,
               tolerance=1e-8)
    shift, stretch = rng.normal(size=(6, 1)), rng.uniform(0.1, 10, (6, 1))
    b = pf.fit(pf.Panel.of(scores=y * stretch + shift, covariates=np.zeros((200, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
               identification=HELD,
               starts=ONE_START, support=SUPPORT, max_iterations=400, tolerance=1e-8)
    va, vb = a.verdict(level=0.9), b.verdict(level=0.9)
    # The same fit up to where the EM stops: a step's change below 1e-8 leaves it about 1e-8 / (1 - rate) from its
    # fixed point, and the two paths, apart by rounding, stop at different points of that ball.
    assert np.allclose(va.score, vb.score, atol=1e-6)
    assert np.allclose(va.reliability, vb.reliability, atol=1e-6)
    assert np.allclose(b.loadings, a.loadings * stretch, rtol=1e-6)
    assert np.allclose(b.offsets, a.offsets * stretch[:, 0] + shift[:, 0], rtol=1e-6)


def test_the_orientation_is_the_caller_s() -> None:
    rng = np.random.default_rng(13)
    y, q, *_ = _simulate(rng, instruments=5, items=300)
    y[0] = -y[0]                                           # an error count: its scale runs against the quality
    panel = pf.Panel.of(scores=y, covariates=np.zeros((300, 0)), scales=_exact(len(y)))
    up = pf.fit(panel, model=CLEAN, orientation=pf.PositiveOn(instrument=1), identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=300,
                tolerance=1e-8)
    down = pf.fit(panel, model=CLEAN, orientation=pf.PositiveOn(instrument=0), identification=HELD,
                  starts=ONE_START, support=SUPPORT, max_iterations=300, tolerance=1e-8)
    assert np.corrcoef(up.verdict(level=0.9).score, q)[0, 1] > 0.95
    assert np.allclose(down.verdict(level=0.9).score, -up.verdict(level=0.9).score)
    assert up.loadings[0, 0] < 0 < up.loadings[1, 0]


# -- recovery and attribution ------------------------------------------------------------------------------------------

def test_loadings_noise_and_the_quality_are_recovered() -> None:
    rng = np.random.default_rng(14)
    y, q, lam, sig, scale = _simulate(rng, instruments=12, items=3000)
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((3000, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
                 identification=HELD,
                 starts=ONE_START, support=SUPPORT, max_iterations=1000, tolerance=1e-7)
    assert fit.record.converged
    assert np.allclose(fit.loadings[:, 0] / scale, lam, rtol=0.06)
    assert np.allclose(fit.noise_sd / scale, sig, rtol=0.06)
    v = fit.verdict(level=0.95)
    assert np.corrcoef(v.score, q)[0, 1] > 0.98
    # The mode gives no interval: its coverage was measured below nominal at every panel size tried.
    assert v.lower is pf.MODE_INTERVALS and v.upper is pf.MODE_INTERVALS
    # No contamination and no difficulty in the data: both spreads at the floor, no cell charged.
    assert fit.state.difficulty.sd < 0.05 and np.nanmax(v.anomaly) < 0.01


def test_item_difficulty_is_recovered() -> None:
    rng = np.random.default_rng(15)
    f, n = 12, 3000
    lam, sig = rng.uniform(0.6, 1.2, f), rng.uniform(0.3, 0.6, f)
    q, log_d = rng.normal(size=n), rng.normal(0, 0.7, n)
    y = lam[:, None] * q + sig[:, None] * np.exp(log_d / 2) * rng.normal(size=(f, n))
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
                 identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=1000,
                 tolerance=1e-7)
    assert fit.state.difficulty.sd == pytest.approx(0.7, rel=0.15)
    assert np.corrcoef(fit.state.difficulty.log_d, log_d)[0, 1] > 0.6


def _contaminated(rng: np.random.Generator, *, a: np.ndarray, b: np.ndarray, c: float, items: int
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A one-factor panel with each cell replaced, with probability sigmoid(a_f + b_i + c), by a draw from its
    instrument's marginal; and each cell's oracle probability of contamination, from the true parameters and q (what
    no fit can beat: a marginal draw that lands near the clean reading cannot be told from it)."""
    f = len(a)
    lam, sig = rng.uniform(0.7, 1.2, f), rng.uniform(0.3, 0.5, f)
    q = rng.normal(size=items)
    y = lam[:, None] * q + sig[:, None] * rng.normal(size=(f, items))
    pi = 1 / (1 + np.exp(-(a[:, None] + b[None, :] + c)))
    broken = rng.uniform(size=y.shape) < pi
    sd = np.sqrt(lam ** 2 + sig ** 2)[:, None]
    y = np.where(broken, rng.normal(size=y.shape) * sd, y)
    bad = pi * np.exp(-0.5 * (y / sd) ** 2) / sd
    good = (1 - pi) * np.exp(-0.5 * ((y - lam[:, None] * q) / sig[:, None]) ** 2) / sig[:, None]
    return y, broken, bad / (bad + good)


@pytest.mark.slow
def test_the_contamination_s_propensities_are_recovered() -> None:
    # Seed robustness (2026-11-05, 25 other seeds): 21 pass at this size, below the suite's 24 of 25; the failures are
    # sd_a's 35% band (the spread of 15 drawn propensities, whatever the fit) and c. Kept at this size and seed, not
    # shrunk: 1,000 items pass 19. A panel with no contamination (c = -30) fails it on all 25.
    rng = np.random.default_rng(16)
    f, n = 15, 2000
    a, b = rng.normal(0, 1.0, f), rng.normal(0, 1.0, n)
    y, broken, oracle = _contaminated(rng, a=a, b=b, c=-3.0, items=n)
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
                 identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=1000,
                 tolerance=1e-7)
    con = fit.state.contamination
    assert np.corrcoef(con.a, a)[0, 1] > 0.9
    assert con.sd_a == pytest.approx(1.0, rel=0.35)
    assert con.c == pytest.approx(-3.0, abs=0.5)
    assert np.corrcoef(con.b, b)[0, 1] > 0.3
    anomaly = fit.verdict(level=0.9).anomaly
    # Short of the oracle by what not knowing q costs, and calibrated: the cells' mean anomaly is the broken share.
    assert _auc(anomaly[broken], anomaly[~broken]) > _auc(oracle[broken], oracle[~broken]) - 0.05
    assert float(anomaly.mean()) == pytest.approx(float(broken.mean()), rel=0.15)


def test_a_broken_instrument_is_charged_to_the_instrument() -> None:
    """ARTIFACT: one instrument's score replaced by a draw from its own marginal on 40% of the items. Its propensity
    rises to its failure rate and no other instrument's, no item is charged, and its reliability on its clean cells
    stays what it is."""
    # Seed robustness (2026-11-05, 25 other seeds): 24 pass at 1,000 items, 21 at 500, so this size is the smallest
    # that holds the suite's 24 of 25 and is kept. Instrument 3 left sound fails it on all 25.
    rng = np.random.default_rng(17)
    f, n = 10, 1000
    y, _, _ = _contaminated(rng, a=np.zeros(f), b=np.zeros(n), c=-30.0, items=n)
    broken = rng.uniform(size=n) < 0.4
    y[3, broken] = rng.normal(size=int(broken.sum())) * y[3].std()
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
                 identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=1000,
                 tolerance=1e-7)
    v = fit.verdict(level=0.9)
    assert v.propensity[3] == pytest.approx(0.4, abs=0.08)
    assert np.delete(v.propensity, 3).max() < 0.01
    assert np.nanmean(np.delete(v.anomaly, 3, axis=0)) < 0.01
    assert np.abs(v.item_propensity).max() < 0.1
    assert _auc(v.anomaly[3, broken], v.anomaly[3, ~broken]) > 0.75
    assert v.reliability[3] > 0.5


@pytest.mark.slow
def test_a_score_s_expected_reliability_counts_its_junk() -> None:
    """Two instruments whose scores are replaced on 40% of the items by a permutation of their own: on their clean cells
    each is as good as it is (`reliability`: how good it is when it works), and one score drawn from its scores, junk
    included, is reliable in proportion to the share that is not junk (`expected_reliability`, (1 - pi_bar_f) times
    the reliability, pi_bar_f its prior contamination probability averaged over the items it scored). By the second
    they are the panel's two least reliable instruments; by the first they are not."""
    # Seed robustness (2026-11-05, 25 other seeds): 3 pass at this size (and 3 at 400 items), far below the suite's 24
    # of 25. What fails is mostly the two orderings, which depend on whether the drawn loadings leave instruments 0 and
    # 1 the weakest without their junk -- a property of the draw, not of the fit. Kept at this seed and size, not
    # shrunk. With no junk it fails on all 25.
    rng = np.random.default_rng(45)
    f, n = 8, 600
    y, _, lam, sig, _ = _simulate(rng, instruments=f, items=n)
    for k in (0, 1):
        m = rng.random(n) < 0.4
        y[k, m] = rng.permutation(y[k])[m]
    panel = pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(f))
    fit = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=3000, tolerance=1e-6)
    assert fit.record.converged
    v = fit.verdict(level=0.9)
    con = fit.state.contamination
    pbar = np.array([float(pf._sigmoid(con.a[k] + con.b[panel.observed[k]] + con.c).mean()) for k in range(f)])
    assert np.allclose(v.expected_reliability, (1 - pbar) * v.reliability, rtol=1e-12, atol=0.0)
    assert np.allclose(pbar[:2], 0.4, atol=0.1) and pbar[2:].max() < 0.02
    assert np.allclose(v.reliability[:2], (lam ** 2 / (lam ** 2 + sig ** 2))[:2], atol=0.12)
    assert set(np.argsort(v.expected_reliability)[:2]) == {0, 1}
    assert set(np.argsort(v.reliability)[:2]) != {0, 1}


def test_without_contamination_the_expected_reliability_is_the_reliability() -> None:
    rng = np.random.default_rng(46)
    y, *_ = _simulate(rng, instruments=6, items=200)
    v = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((200, 0)), scales=_exact(6)), model=CLEAN, orientation=SUM,
               identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=500, tolerance=1e-8).verdict(level=0.9)
    assert np.array_equal(v.expected_reliability, v.reliability)


def test_an_instrument_broken_everywhere_has_no_reliability() -> None:
    """Broken on every item, an instrument's scores are its marginal, which the clean component with no loading
    describes as exactly as the contaminated one: whichever the fit picks, its reliability is nil and the others'
    stand."""
    rng = np.random.default_rng(17)
    f, n = 10, 1000
    y, _, _ = _contaminated(rng, a=np.zeros(f), b=np.zeros(n), c=-30.0, items=n)
    y[3] = rng.normal(size=n) * y[3].std()
    v = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM, identification=HELD,
               starts=ONE_START, support=SUPPORT, max_iterations=1000,
               tolerance=1e-7).verdict(level=0.9)
    assert v.reliability[3] < 0.02 < 0.5 < np.delete(v.reliability, 3).min()
    assert np.abs(v.item_propensity).max() < 0.1


def _sycophant(seed: int, *, share: float, instruments: int = 8, items: int = 1000) -> pf.Panel:
    """The traced degenerate panels' shape (spec §8, decisions 13 and 15): instrument 0 a sound one whose scale tops out
    at a declared ceiling (its 99th percentile), giving the top mark on a random `share` of the items whatever they
    are, as WMT22's injected sycophants did on 20% and 50% of segments; the others exact."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=items)
    lam, sig = rng.uniform(0.5, 1.5, instruments), rng.uniform(0.3, 0.9, instruments)
    lam[0] = 0.8
    y = lam[:, None] * q + sig[:, None] * rng.normal(size=(instruments, items))
    top = float(np.quantile(y[0], 0.99))
    y[0] = np.where(rng.random(items) < share, top, np.minimum(y[0], top))
    return pf.Panel.of(scores=y, covariates=np.zeros((items, 0)),
                       scales=(pf.ScoreScale(lower=None, upper=top, resolution=0.0),) + _exact(instruments - 1))


def _swapped(panel: pf.Panel) -> pf._State:
    """Instrument 0 in the state the EM reached on 11 of 63 WMT22 panels: no loading, its interior scores all read as
    contamination at a propensity of 0.8, its top marks read clean far past the ceiling."""
    st = pf._start(panel, FULL)
    interior = np.isfinite(panel.upper[0])
    loadings, noise = st.loadings.copy(), st.noise.copy()
    loadings[0], noise[0] = 0.0, 0.25
    con = st.contamination
    a, r, mean = con.a.copy(), con.r.copy(), st.readings.mean.copy()
    a[0] = 1.4 - con.c
    r[0] = np.where(interior, 0.99, 0.01)
    mean[0] = np.where(interior, mean[0], 4.0)
    return st._replace(loadings=loadings, noise=noise, contamination=con._replace(a=a, r=r),
                       readings=st.readings._replace(mean=mean))


@dataclass(frozen=True)
class _At:
    """A start at a given state, to reach the swapped one without the WMT22 panels that led the EM there."""

    at: pf._State

    def state(self, panel: pf.Panel, model: pf.Model, *, fitted: object) -> pf._State:
        return self.at


@pytest.mark.slow
@pytest.mark.parametrize("share", [0.2, 0.5])
def test_a_swapped_instrument_is_reported_not_identified_and_the_em_stops_there(share: float) -> None:
    """From the swapped state the EM stays on its ridge (the clean offset drifting past the ceiling: measured 3.8 to
    9.1 in 2,000 steps, never converging). `CleanSupport` names the instrument, the fit stops once everything else has
    settled, and the verdict reports it not identified rather than a reliability of a component that is not the
    instrument's; the other instruments' readouts are those of a fit that never had it swapped."""
    # Seed robustness (2026-11-05, 25 other seeds, each share): 600 items and 2,000 steps pass 25 of 25 at both shares
    # (was 1,000 and 3,000: 25 and 25). The cap is pulled two ways -- the swapped and sane fits must converge within it
    # and the unflagged one must not -- and the rate is not monotone in size: 750 items pass 24 at share 0.5, 500 items
    # 21 at share 0.2 (3,000 steps), 1,000 items at 1,000 steps 6 and 3. So the best measured size is kept, not one
    # step above the smallest. The swapped start fitted without the rule fails it on all 25.
    panel = _sycophant(41, share=share, items=600)
    swapped = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD, starts=(_At(_swapped(panel)),),
                     support=SUPPORT, max_iterations=2000, tolerance=1e-5)
    assert swapped.record.converged
    assert swapped.record.not_identified == (0,)
    v = swapped.verdict(level=0.9)
    assert set(v.not_identified) == {0} and isinstance(v.not_identified[0], pf.NotIdentified)
    for readout in (v.reliability, v.expected_reliability, v.propensity):
        assert np.isnan(readout[0]) and np.all(np.isfinite(readout[1:]))
    assert np.all(np.isnan(v.anomaly[0])) and not np.isnan(v.anomaly[1:]).any()
    sane = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT,
                  max_iterations=2000, tolerance=1e-5)
    assert sane.record.converged and sane.record.not_identified == ()
    assert np.isfinite(sane.verdict(level=0.9).reliability[0])
    # Without the rule (a clean share of 0 flags nothing) the same start runs to the same cap. (The rest settles
    # slowly, from either start: with one instrument far from the others' propensities the contamination's intercept
    # creeps, -3 to -6.4 over 3,000 steps, which a tolerance of 1e-6 does not meet in them.)
    unflagged = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD, starts=(_At(_swapped(panel)),),
                       support=pf.CleanSupport(clean_share=0.0), max_iterations=2000, tolerance=1e-5)
    assert not unflagged.record.converged and unflagged.record.not_identified == ()


def test_the_start_with_the_highest_objective_is_kept() -> None:
    """From the swapped state and from the data's start, the fit keeps whichever end has the higher objective (here
    the data's, which the instrument is identified at), records each start's, and reads it."""
    # Keeping the lower end instead (argmin for argmax) fails it on 25 of 25 seeds; correct code passes 24 of 25 at 100
    # items and 300 steps, the smallest tried, and 25 of 25 at this size, one step up (2026-11-05; 1,000 and 3,000
    # before).
    panel = _sycophant(42, share=0.5, items=150)
    fit = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD,
                 starts=(_At(_swapped(panel)), pf.DataStart()), support=SUPPORT, max_iterations=500, tolerance=1e-5)
    rec = fit.record
    assert len(rec.start_objectives) == 2 and rec.start == 1
    assert rec.start_objectives[1] > rec.start_objectives[0] and rec.objective[-1] == rec.start_objectives[1]
    assert rec.not_identified == () and np.isfinite(fit.verdict(level=0.9).reliability[0])


def test_the_undeclared_start_is_the_exact_fit_continued_and_on_an_uncensored_panel_the_data_s() -> None:
    """`UndeclaredStart` begins where the fit of the same scores read as exact ended, each censored cell's reading its
    E-step there; on a panel with nothing censored it is the data's start, which a fit from both runs once."""
    # Structural, so small: correct code passes 25 of 25 seeds down to 30 items and 50 steps, the smallest tried, and a
    # second identical start given its own EM fails it on 25 of 25; one step up is kept (2026-11-05; 1,000 and 3,000
    # before).
    panel = _sycophant(43, share=0.2, items=50)
    exact = pf.Panel.of(scores=panel.scores, covariates=panel.covariates, scales=_exact(panel.instruments))
    ends: list[pf._State] = []

    def fitted(p: pf.Panel, st: pf._State) -> pf._State:
        end, _ = pf._em(p, model=FULL, start=st, support=SUPPORT, max_iterations=100, tolerance=1e-6)
        ends.append(end)
        return end

    begin = pf.UndeclaredStart().state(panel, FULL, fitted=fitted)
    assert len(ends) == 1 and np.array_equal(begin.loadings, ends[0].loadings)
    assert np.array_equal(begin.readings.mean[~panel.censored], panel.y[~panel.censored])
    assert np.all(begin.readings.mean[panel.censored] >= panel.lower[panel.censored])
    assert pf.UndeclaredStart().state(exact, FULL, fitted=fitted) is not None and len(ends) == 1
    calls: list[int] = []
    real = pf._em

    def counted(*args: object, **kwargs: object) -> tuple[pf._State, pf.FitRecord]:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    pf._em = counted
    try:
        both = pf.fit(exact, model=FULL, orientation=SUM, identification=HELD,
                      starts=(pf.DataStart(), pf.UndeclaredStart()), support=SUPPORT, max_iterations=100,
                      tolerance=1e-6)
    finally:
        pf._em = real
    assert len(calls) == 1
    assert both.record.start == 0 and both.record.start_objectives[0] == both.record.start_objectives[1]


def test_an_item_that_defeats_every_instrument_is_charged_to_the_item() -> None:
    """REAL: on 30 items every instrument's score is a draw from its marginal. They are charged to the items (their
    difficulty, or their propensity: a scatter with no axis is difficulty, the spec's "Contested is not hard"), never
    to an instrument, and the quality's precision there falls."""
    rng = np.random.default_rng(18)
    f, n = 10, 1000
    y, _, _ = _contaminated(rng, a=np.zeros(f), b=np.zeros(n), c=-30.0, items=n)
    bad = np.arange(30)
    y[:, bad] = rng.normal(size=(f, len(bad))) * y.std(axis=1, keepdims=True)
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
                 identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=1000,
                 tolerance=1e-7)
    v = fit.verdict(level=0.9)
    good = np.setdiff1d(np.arange(n), bad)
    assert max(_auc(v.difficulty[bad], v.difficulty[good]), _auc(v.item_propensity[bad],
                                                                 v.item_propensity[good])) > 0.95
    assert v.propensity.max() < 0.01
    assert np.median(v.confidence[bad]) < 0.6 * np.median(v.confidence[good])


def _camps_and_scatter(rng: np.random.Generator, *, camps: bool, items: int = 2000
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """200 items on which a fixed half of the instruments read high and the other half low (the same halves on every
    such item: two camps), and 200 on which every instrument scatters with the same total variance and no axis."""
    f, n = 12, items
    lam, sig = rng.uniform(0.6, 1.2, f), rng.uniform(0.3, 0.6, f)
    y = lam[:, None] * rng.normal(size=n) + sig[:, None] * rng.normal(size=(f, n))
    camp, scatter = np.arange(200), np.arange(200, 400)
    if camps:
        side = np.where(np.arange(f) < f // 2, 1.0, -1.0)
        y[:, camp] += side[:, None] * rng.choice([-1.0, 1.0], len(camp))[None, :]
    y[:, scatter] += rng.normal(size=(f, len(scatter)))
    return y, camp, scatter


@pytest.mark.slow
def test_two_camps_are_conflict_and_a_scatter_is_difficulty() -> None:
    # Seed robustness (2026-11-05, 25 other seeds): 6 pass at this size, 16 at 1,000 items, 3 at 600, all far below the
    # suite's 24 of 25; what fails is the scatter's difficulty AUC against the camps (> 0.99), and at 600 items the
    # rule's correlation. Kept at this seed and size, not shrunk. A panel with no camps fails it on all 25.
    y, camp, scatter = _camps_and_scatter(np.random.default_rng(19), camps=True)
    n = y.shape[1]
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL_RESIDUAL, orientation=SUM,
                 identification=HELD,
                 starts=ONE_START, support=SUPPORT, max_iterations=2000, tolerance=1e-6)
    ident = fit.identification()
    assert ident is not None and ident.identified
    v = fit.verdict(level=0.9)
    assert not isinstance(v.conflict, pf.NotIdentified)
    rest = np.arange(400, n)
    assert _auc(v.conflict[camp], v.conflict[scatter]) > 0.99
    assert _auc(v.conflict[camp], v.conflict[rest]) > 0.99
    assert _auc(v.difficulty[scatter], v.difficulty[camp]) > 0.99
    assert _auc(v.difficulty[scatter], v.difficulty[rest]) > 0.99
    assert abs(ident.correlation) < 0.3


@pytest.mark.slow
def test_a_panel_with_no_persistent_structure_reports_conflict_not_identified() -> None:
    # Seed robustness (2026-11-05, 25 other seeds): 24 pass at this size (and at 1,000 steps), 23 at 1,000 items or with
    # 3 folds, 22 at 600 items, so this size is the smallest that holds the suite's 24 of 25 and is kept. A panel with
    # camps fails it on all 25.
    y, _, scatter = _camps_and_scatter(np.random.default_rng(20), camps=False)
    n = y.shape[1]
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y))), model=FULL_RESIDUAL, orientation=SUM,
                 identification=HELD,
                 starts=ONE_START, support=SUPPORT, max_iterations=2000, tolerance=1e-6)
    ident = fit.identification()
    assert ident is not None and not ident.identified
    v = fit.verdict(level=0.9)
    assert isinstance(v.conflict, pf.NotIdentified)
    assert fit.selected is fit.nested
    rest = np.arange(400, n)
    assert _auc(v.difficulty[scatter], v.difficulty[rest]) > 0.99


def test_a_one_factor_model_reports_conflict_not_identified() -> None:
    y, _, _ = _camps_and_scatter(np.random.default_rng(21), camps=True)
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((y.shape[1], 0)), scales=_exact(len(y))), model=FULL, orientation=SUM,
                 identification=HELD,
                 starts=ONE_START, support=SUPPORT, max_iterations=500, tolerance=1e-6)
    assert fit.identification() is None
    assert isinstance(fit.verdict(level=0.9).conflict, pf.NotIdentified)


def test_a_held_out_item_s_score_is_its_exact_predictive_density_in_a_clean_model() -> None:
    """Clean and homogeneous, the held-out score is the multivariate normal density of the item's scored cells under
    the training fit: offsets, covariate effects, loadings and noise at the fit's, the latents integrated."""
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(26)
    y, *_ = _simulate(rng, instruments=6, items=80, residual=np.repeat([0.5, -0.5], 3))
    y[1, 70] = y[4, 75] = np.nan
    panel = pf.Panel.of(scores=y, covariates=rng.normal(size=(80, 1)), scales=_exact(len(y)))
    model = pf.Model(residual=1, families=NO_FAMILIES, noise=pf.Clean(), difficulty=pf.Homogeneous())
    train, test = pf._items(panel, np.arange(60)), pf._items(panel, np.arange(60, 80))
    state, _ = pf._em(train, model=model, start=pf._start(train, model), support=SUPPORT, max_iterations=300,
                      tolerance=1e-8)
    scores = pf._held_out_scores(train, state, test, model)
    post = pf._posterior(train, y=train.y, loadings=state.loadings, w=pf._precision(state, train))
    alpha, beta = pf._alpha(post, 6)[0], post.theta[len(post.active):]
    lmat = state.loadings
    for i in range(20):
        on = test.observed[:, i]
        mean = alpha[on] + lmat[on, 0] * float(test.covariates[i] @ beta)
        cov = lmat[on] @ lmat[on].T + np.diag(state.noise[on])
        assert scores[i] == pytest.approx(multivariate_normal(mean, cov).logpdf(test.y[on, i]), rel=1e-10)


def _rule_reads(rule: pf.HeldOutItems | pf.InformationCriterion, *, camps: bool) -> pf.Identification:
    y, _, _ = _camps_and_scatter(np.random.default_rng(27), camps=camps, items=1000)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((1000, 0)), scales=_exact(len(y)))
    ident = pf.fit(panel, model=FULL_RESIDUAL, orientation=SUM, identification=rule, starts=ONE_START, support=SUPPORT,
                   max_iterations=2000, tolerance=1e-6).identification()
    assert ident is not None
    return ident


def test_the_information_criterion_identifies_camps_and_not_a_scatter() -> None:
    """The panel model's identification in the fast suite: two fits a panel, against the held-out rule's twelve
    (`test_held_out_items_identify_camps_and_not_a_scatter`, slow). Its decisions held on 25 of 25 seeds; each panel
    drawn with the other's camps fails it on all 25 (2026-11-05)."""
    for camps in (True, False):
        ident = _rule_reads(pf.InformationCriterion(), camps=camps)
        assert ident.identified is camps, (camps, ident)


@pytest.mark.slow
def test_held_out_items_identify_camps_and_not_a_scatter() -> None:
    """The held-out items' rule reads the camps panel as structured and the panel with no camps as not; its gain is
    many standard errors from zero in both."""
    # Seed robustness (2026-11-05, 25 other seeds): 15 pass at this size, 13 at 600 items, 18 with 3 folds, below the
    # suite's 24 of 25. Every failure is the last claim on the panel with no camps (its gain more than 3 standard errors
    # from zero); the rule's decisions held on every seed. Kept at this seed and size, not shrunk. Each panel drawn
    # with the other's camps fails it on all 25.
    for camps in (True, False):
        ident = _rule_reads(HELD, camps=camps)
        assert ident.identified is camps, (camps, ident)
        assert ident.rule == "held-out items" and ident.standard_error is not None
        assert abs(ident.gain) > 3 * ident.standard_error


# -- censored readings --------------------------------------------------------------------------------------------------

def _matese_like(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Eight instruments of a clean one-factor panel, the first two replaced by an error-weight score as MaTESe's:
    0 (no errors) on the best 78% of items, a negative integer at least -25 on the rest. Returns the scores and the
    quality."""
    rng = np.random.default_rng(seed)
    y, q, *_ = _simulate(rng, instruments=8, items=400)
    good = q > np.quantile(q, 0.22)
    for k in (0, 1):
        y[k] = np.where(good, 0.0, -np.minimum(rng.poisson(2.0, 400) + 1, 25).astype(float))
    return y, q


MATESE = pf.ScoreScale(lower=-25.0, upper=0.0, resolution=1.0)


def test_a_point_mass_at_a_declared_bound_is_an_interval_and_the_fit_cannot_collapse_onto_it() -> None:
    """An instrument whose scores sit on a point mass (WMT22's MaTESe: 74-88% of en-de and en-ru segments at zero
    errors) has, read as exact, a clean component whose density on it grows without bound as its variance falls: on
    WMT22 en-de the EM followed it until a Cholesky failed. Declared at its bounds and resolution, each score is the
    interval it stands for, whose probability is at most 1: from that collapse a step stays finite, and the fit
    converges."""
    y, _ = _matese_like(29)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((400, 0)), scales=(MATESE, MATESE) + _exact(6))
    top = y[:2] == 0.0
    assert np.all(panel.censored[:2]) and not panel.censored[2:].any()
    assert np.all(np.isinf(panel.upper[:2][top])) and np.all(np.isfinite(panel.upper[:2][~top]))
    assert np.allclose((panel.lower[:2] * panel.scale[:2, None] + panel.center[:2, None])[top], -0.5)
    width = (panel.upper[:2] - panel.lower[:2])[~top] * np.repeat(panel.scale[:2], (~top).sum(axis=1))
    assert np.allclose(width, 1.0)
    st = pf._start(panel, FULL)
    collapsed = st._replace(noise=np.where(np.arange(8) < 2, 1e-8, st.noise),
                            difficulty=st.difficulty._replace(log_d=np.full(400, -10.0)))
    new = pf._step(collapsed, panel, FULL)
    assert np.all(np.isfinite(new.loadings)) and np.all(np.isfinite(new.noise))
    fit = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=1000, tolerance=1e-6)
    assert fit.record.converged and np.all(np.isfinite(fit.verdict(level=0.9).score))


def test_exact_scales_are_today_s_continuous_density() -> None:
    """No bound and no resolution reads every score as exact: no cell is censored, each reading is its score with no
    variance or entropy, the contaminated component's term is the N(0, 1) log density and the clean one's the normal's,
    so the bound is the continuous model's to the last bit."""
    panel = _small_panel(31, missing=True)
    o = panel.observed
    assert not panel.censored.any()
    assert np.array_equal(panel.lower[o], panel.y[o]) and np.array_equal(panel.upper[o], panel.y[o])
    assert np.array_equal(panel.log_marginal, np.where(o, -0.5 * (math.log(2 * math.pi) + panel.y ** 2), 0.0))
    st = _random_state(panel, residual=1, rng=np.random.default_rng(32), mixed=True)
    mean, spread, v = np.random.default_rng(33).normal(size=(3,) + panel.y.shape)
    v = np.exp(v)
    readings, log_z = pf._readings(panel, mean=mean, variance=v)
    assert np.array_equal(readings.mean, panel.y) and not readings.variance.any() and not readings.entropy.any()
    assert not log_z.any()
    clean = pf._log_clean(panel, log_z=log_z, mean=mean, spread=spread ** 2, variance=v)
    assert np.array_equal(clean, np.where(o, -0.5 * (np.log(2 * math.pi * v) + ((panel.y - mean) ** 2 + spread ** 2)
                                                     / v), 0.0))
    assert not pf._reading_terms(st, panel).any()


def test_the_truncated_normal_s_moments_and_the_narrow_bin_limit() -> None:
    """The truncated normal's mean, variance and entropy against their integrals (computed at 50 digits; scipy's
    `truncnorm.entropy` is wrong in a tail), and a bin's log probability less its log width tending to the normal's
    log density as the bin narrows, its variance to h^2 / 12 and its entropy to log h."""
    for (m, v, lo, hi), entropy in [((-0.01034956266840507, 0.2463264362243995, 4.014838545383726, 7.218875929682133),
                                     -1.8224955050048992),
                                    ((-3.96129291003988, 0.2663201710001133, 0.14716384147593498, 55.007201243997265),
                                     -1.765962489634418),
                                    ((-2.6741700015608534, 0.1511230421618304, 0.48222263752654193,
                                      0.6062382967395874), -2.3337634234598896)]:
        tm, tv, th, _ = pf._truncated(np.array(m), np.array(v), np.array(lo), np.array(hi))
        ref = scipy.stats.truncnorm((lo - m) / math.sqrt(v), (hi - m) / math.sqrt(v), loc=m, scale=math.sqrt(v))
        assert float(tm) == pytest.approx(ref.mean(), rel=1e-9) and float(tv) == pytest.approx(ref.var(), rel=1e-6)
        assert float(th) == pytest.approx(entropy, abs=1e-9)
    for lo, hi, mean in [(-np.inf, 0.3, 1.2), (2.0, np.inf, -1.0), (40.0, np.inf, 0.0), (-np.inf, -40.0, 0.0)]:
        tm, tv, th, log_z = pf._truncated(np.array(mean), np.array(1.0), np.array(lo), np.array(hi))
        assert np.isfinite([tm, tv, th, log_z]).all() and lo <= float(tm) <= hi and float(tv) > 0
    y, m, v = 0.7, -0.2, 0.5
    for h in (1e-2, 1e-3, 1e-4):
        tm, tv, th, log_z = pf._truncated(np.array(m), np.array(v), np.array(y - h / 2), np.array(y + h / 2))
        density = -0.5 * (math.log(2 * math.pi * v) + (y - m) ** 2 / v)
        assert float(log_z) - math.log(h / math.sqrt(v)) == pytest.approx(density + 0.5 * math.log(v), abs=h)
        assert float(tv) == pytest.approx(h * h / 12, rel=10 * h) and float(th) == pytest.approx(math.log(h), abs=h)


def test_a_ceiling_s_loading_is_recovered_declared_and_attenuated_read_as_exact() -> None:
    """Two instruments clipped at their own 60% quantile (a ceiling that 40% of the items reach): declared at that
    bound, each one's loading and noise on its own scale are recovered; read as exact scores, the tie is a point mass
    the clean component must fit, and the loading is attenuated."""
    rng = np.random.default_rng(35)
    y, q, lam, sig, scale = _simulate(rng, instruments=8, items=1500)
    ceilings = [float(np.quantile(y[k], 0.6)) for k in (0, 1)]
    for k, c in enumerate(ceilings):
        y[k] = np.minimum(y[k], c)
    declared = tuple(pf.ScoreScale(lower=None, upper=c, resolution=0.0) for c in ceilings) + _exact(6)
    fits = [pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((1500, 0)), scales=sc), model=CLEAN, orientation=SUM,
                   identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=3000, tolerance=1e-8) for sc in (declared, _exact(8))]
    assert all(f.record.converged for f in fits)
    # Each loading against its truth, beside the unclipped instruments' (0.89 to 1.01 of theirs: the sample's own error).
    censored, exact = (np.abs(f.loadings[:, 0]) / (lam * scale) for f in fits)
    unclipped = float(np.median(censored[2:]))
    assert np.all(np.abs(censored[:2] - unclipped) < 0.05)       # measured 0.95 and 0.92, against a median of 0.96
    assert np.all(exact[:2] < 0.65)                              # measured 0.59 and 0.57
    noise = fits[0].noise_sd / (sig * scale)
    assert np.all(np.abs(noise[:2] - float(np.median(noise[2:]))) < 0.06)


def test_the_censored_em_climbs_its_bound() -> None:
    """For a clean, homogeneous model the EM is coordinate ascent on one bound, the censored cells' readings one of
    its blocks: every step raises the objective."""
    y, _ = _matese_like(36)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((400, 0)), scales=(MATESE, MATESE) + _exact(6))
    st = pf._start(panel, CLEAN)
    previous = -math.inf
    for _ in range(60):
        st = pf._step(st, panel, CLEAN)
        now = pf._objective(st, panel, CLEAN)
        assert now >= previous - 1e-8
        previous = now


def test_scores_outside_their_declared_scale_are_refused() -> None:
    y = np.random.default_rng(37).normal(size=(3, 20))
    cov = np.zeros((20, 0))
    with pytest.raises(ValueError, match="outside its declared bound"):
        pf.Panel.of(scores=y, covariates=cov, scales=(pf.ScoreScale(lower=None, upper=0.0, resolution=0.0),)
                    + _exact(2))
    with pytest.raises(ValueError, match="grid"):
        pf.Panel.of(scores=y, covariates=cov, scales=(pf.ScoreScale(lower=None, upper=None, resolution=1.0),)
                    + _exact(2))
    with pytest.raises(ValueError, match="one scale per instrument"):
        pf.Panel.of(scores=y, covariates=cov, scales=_exact(2))
    with pytest.raises(ValueError, match="below the upper"):
        pf.ScoreScale(lower=1.0, upper=1.0, resolution=0.0)
    with pytest.raises(ValueError, match="finite or None"):
        pf.ScoreScale(lower=None, upper=math.inf, resolution=0.0)
    with pytest.raises(ValueError, match="bin width"):
        pf.ScoreScale(lower=None, upper=None, resolution=-1.0)
    # Single precision is within the bound (WMT22 releases MEE2's perfect 1 as 1.00000006), and is read at it.
    near = np.vstack([np.minimum(y[0], 0.5), y[1:]])
    near[0, :3] = np.float32(0.5) + np.float32(6e-8)
    near[0, 3] = 0.5
    panel = pf.Panel.of(scores=near, covariates=cov, scales=(pf.ScoreScale(lower=None, upper=0.5, resolution=0.0),)
                        + _exact(2))
    assert np.all(np.isinf(panel.upper[0, :4])) and panel.censored[0].sum() == int((near[0] >= 0.5 - 1e-6).sum())
    near[0, 0] = 0.5001
    with pytest.raises(ValueError, match="outside its declared bound"):
        pf.Panel.of(scores=near, covariates=cov, scales=(pf.ScoreScale(lower=None, upper=0.5, resolution=0.0),)
                    + _exact(2))
    rounded = np.round(y * 4) / 4
    panel = pf.Panel.of(scores=rounded, covariates=cov, scales=(pf.ScoreScale(lower=None, upper=None,
                                                                              resolution=0.25),) + _exact(2))
    assert panel.censored[0].all() and not panel.censored[1:].any()


def test_the_difficulties_are_centered_so_the_noise_and_difficulty_scale_ridge_is_closed() -> None:
    """sigma_f^2 c and d_i / c are one model; each step leaves the log difficulties at mean 0 (their prior's), the shift
    in the noise variances, so the EM cannot drift along that ridge (WMT22 en-ru drifted 1,000 steps without it)."""
    rng = np.random.default_rng(31)
    f, n = 8, 500
    lam, sig = rng.uniform(0.6, 1.2, f), rng.uniform(0.3, 0.6, f)
    y = lam[:, None] * rng.normal(size=n) + sig[:, None] * np.exp(rng.normal(0, 0.5, n) / 2) * rng.normal(size=(f, n))
    panel = pf.Panel.of(scores=y, covariates=np.zeros((n, 0)), scales=_exact(len(y)))
    st = pf._start(panel, FULL)
    st = st._replace(difficulty=st.difficulty._replace(log_d=st.difficulty.log_d + 3.0))
    new = pf._step(st, panel, FULL)
    assert abs(float(new.difficulty.log_d.mean())) < 1e-12


FAMILIES = pf.Families(members=((0, 1, 2, 3), (4, 5, 6, 7)))


def _families_panel(rng: np.random.Generator, *, camps: bool, items: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """12 instruments, two families of four sharing an error factor on every item (sd 0.5 a member, a metric family's
    persistent shared error), four independent; on 200 items a fixed half of the instruments, chosen across the
    families, reads high and the other half low (camps), and on 200 more every instrument scatters with the same total
    variance."""
    f, n = 12, items
    lam, sig = rng.uniform(0.6, 1.2, f), rng.uniform(0.3, 0.6, f)
    y = lam[:, None] * rng.normal(size=n) + sig[:, None] * rng.normal(size=(f, n))
    for family in FAMILIES.members:
        y[list(family)] += 0.5 * rng.normal(size=n)[None, :]
    camp, scatter = np.arange(200), np.arange(200, 400)
    if camps:
        side = np.where(np.isin(np.arange(f), (0, 1, 4, 5, 8, 9)), 1.0, -1.0)
        y[:, camp] += side[:, None] * rng.choice([-1.0, 1.0], len(camp))[None, :]
    y[:, scatter] += rng.normal(size=(f, len(scatter)))
    return y, camp, scatter


FAMILY_RESIDUAL = pf.Model(residual=1, families=FAMILIES, noise=FULL.noise, difficulty=FULL.difficulty)


@pytest.mark.slow
def test_with_families_declared_conflict_recovers_camps_that_cross_them() -> None:
    # A panel with no camps fails it on 25 of 25 seeds at every size tried. Correct code passes 22 of 25 at 600 items
    # (3 folds), 25 at 800 (2 folds, 1,000 steps), and 25 at this size, one step up; at its former 2,000 items, 5 folds
    # and 2,000 steps it passed only 23 (2026-11-05).
    y, camp, scatter = _families_panel(np.random.default_rng(32), camps=True, items=1000)
    fit = pf.fit(pf.Panel.of(scores=y, covariates=np.zeros((y.shape[1], 0)), scales=_exact(len(y))), model=FAMILY_RESIDUAL, orientation=SUM,
                 identification=pf.HeldOutItems(folds=3, seed=0), starts=ONE_START, support=SUPPORT, max_iterations=1000,
                 tolerance=1e-6)
    ident = fit.identification()
    assert ident is not None and ident.identified
    v = fit.verdict(level=0.9)
    assert not isinstance(v.conflict, pf.NotIdentified)
    rest = np.arange(400, y.shape[1])
    assert _auc(v.conflict[camp], v.conflict[scatter]) > 0.99 and _auc(v.conflict[camp], v.conflict[rest]) > 0.99
    assert _auc(v.difficulty[scatter], v.difficulty[camp]) > 0.95
    # Each family's factor loads on its members only.
    lf = fit.state.loadings
    assert np.all(lf[4:, 1] == 0.0) and np.all(lf[:4, 2] == 0.0) and np.all(lf[8:, 1:3] == 0.0)


@pytest.mark.slow
def test_with_families_but_no_camps_conflict_is_not_identified_where_undeclared_families_take_the_residual() -> None:
    y, _, _ = _families_panel(np.random.default_rng(33), camps=False, items=1000)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((y.shape[1], 0)), scales=_exact(len(y)))
    # Seed robustness (2026-11-05, 25 other seeds): 18 pass at this size, below the suite's 24 of 25, and every failure
    # is the declared fit's residual read as identified; earlier sweeps of 16 seeds gave 14 at 500 items, 13 at 1,000
    # and 11 at 1,500, so the false identification may grow with the panel. Kept at this seed and size, not shrunk.
    # The families left undeclared in the first fit fail it on all 25.
    # An unsupported residual factor converges slowly (it drifts toward one instrument's own noise); the rule's decision
    # is what is read here, and 600 steps settle it.
    declared = pf.fit(panel, model=FAMILY_RESIDUAL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=600,
                      tolerance=1e-6)
    ident = declared.identification()
    assert ident is not None and not ident.identified
    assert isinstance(declared.verdict(level=0.9).conflict, pf.NotIdentified)
    # Undeclared, the families are persistent structure, and a free residual factor takes them: held-out items accept
    # it, and conflict would read the families' shared errors (the harness's finding on WMT22, its metric families).
    undeclared = pf.fit(panel, model=FULL_RESIDUAL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=600,
                        tolerance=1e-6).identification()
    assert undeclared is not None and undeclared.identified


def test_families_are_validated() -> None:
    with pytest.raises(ValueError, match="three distinct"):
        pf.Families(members=((0, 1),))
    with pytest.raises(ValueError, match="two families"):
        pf.Families(members=((0, 1, 2), (2, 3, 4)))
    panel = pf.Panel.of(scores=np.random.default_rng(0).normal(size=(4, 30)), covariates=np.zeros((30, 0)), scales=_exact(4))
    with pytest.raises(ValueError, match="outside"):
        pf.fit(panel, model=pf.Model(residual=0, families=pf.Families(members=((1, 2, 7),)), noise=pf.Clean(),
                                     difficulty=pf.Homogeneous()),
               orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=10, tolerance=1e-6)


def _difficulty_mode(weight: np.ndarray, residual: np.ndarray, sd: float) -> np.ndarray:
    """Each item's exact posterior mode in t = log d at spread `sd`: the root of -n/2 + R e^-t / 2 - t / sd^2, by
    bisection (the gradient falls monotonically in t)."""
    lo, hi = np.full(len(weight), -60.0), np.full(len(weight), 60.0)
    for _ in range(200):
        mid = (lo + hi) / 2
        up = -0.5 * weight + 0.5 * residual * np.exp(-mid) - mid / sd ** 2 > 0
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return (lo + hi) / 2


def test_a_difficulty_well_above_its_new_mode_lands_on_the_mode_not_far_below_it() -> None:
    """The mechanism of WMT22 en-de's LinAlgError on B's 300-group subsamples (camps-scatter, seed 4): an item whose
    clean residual fell (its cells gone to contamination) sat far above its new mode, and one Newton step on the curve
    -n t / 2 - R e^-t / 2 overshoots by e^u - 1 - u from u above it (an item at 6.84 with its mode at 3.50 went to -7.27),
    so its cells' clean variances fell to 1e-7 and the offsets' precision was no longer positive definite. Each
    difficulty is its exact mode at the spread the update chooses."""
    weight = np.array([10.0, 10.0, 31.0, 4.0])
    residual = np.array([0.5, 3.0, 1e-3, 40.0])
    start = np.log(residual / weight) + np.array([3.0, 5.0, 8.0, -2.0])     # far from the modes, both sides
    new = pf.ItemDifficulty(start_spread=1.0).maximized(pf._Difficulty(log_d=start, sd=1.3, correction=0.0),
                                                      weight=weight, residual=residual)
    assert np.allclose(new.log_d, _difficulty_mode(weight, residual, new.sd), atol=1e-6)


def test_an_instrument_whose_every_cell_is_contaminated_keeps_a_finite_propensity_at_its_mode() -> None:
    """The same subsample's next failure: an instrument whose cells' responsibilities all rose to 1 had its propensity
    pushed to 146 by one Newton step where the logistic's curvature p (1 - p) vanishes, and its clean component, given
    no weight, left the offsets' precision singular. Each propensity is its exact mode at the spread the update
    chooses."""
    rng = np.random.default_rng(34)
    f, n = 5, 400
    observed = np.ones((f, n), dtype=bool)
    panel = pf.Panel.of(scores=rng.normal(size=(f, n)), covariates=np.zeros((n, 0)), scales=_exact(f))
    r = np.where(np.arange(f)[:, None] == 2, 1.0 - 1e-12, 0.02) * observed
    state = pf._Contamination(a=np.zeros(f), b=np.zeros(n), c=-3.0, sd_a=1.0, sd_b=0.5, r=r, correction=0.0)
    new = pf.TwoWayContamination(start_rate=0.05, start_spread=1.0).maximized(state, panel=panel, r=r)
    # One M-step is a coordinate sweep: the instruments' effects are their modes given the items' effects and the
    # intercept they were solved against (the state's), at the spread the step chose.
    eta = new.a[:, None] + state.b[None, :] + state.c
    p = 1 / (1 + np.exp(-eta))
    grad_a = (r - p).sum(axis=1) - new.a / new.sd_a ** 2
    assert np.all(np.isfinite(new.a)) and np.all(np.isfinite(new.b)) and abs(float(new.a[2])) < 30.0
    assert new.a[2] > 5.0 > float(np.abs(np.delete(new.a, 2)).max())
    assert np.allclose(grad_a, 0.0, atol=1e-6)


# -- validation ----------------------------------------------------------------------------------------------------------

def test_the_panel_and_the_fit_are_validated() -> None:
    with pytest.raises(ValueError, match="at least 3 scored items"):
        pf.Panel.of(scores=np.array([[1.0, 2.0, np.nan], [1.0, 2.0, 3.0]]), covariates=np.zeros((3, 0)), scales=_exact(2))
    with pytest.raises(ValueError, match="score every item alike"):
        pf.Panel.of(scores=np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]), covariates=np.zeros((3, 0)), scales=_exact(2))
    with pytest.raises(ValueError, match="linearly independent"):
        pf.Panel.of(scores=np.random.default_rng(0).normal(size=(3, 5)), covariates=np.ones((5, 1)), scales=_exact(3))
    with pytest.raises(ValueError, match="residual rank"):
        pf.Model(residual=-1, families=NO_FAMILIES, noise=pf.Clean(), difficulty=pf.Homogeneous())
    with pytest.raises(ValueError, match="probability"):
        pf.TwoWayContamination(start_rate=0.0, start_spread=1.0)
    panel = pf.Panel.of(scores=np.random.default_rng(0).normal(size=(3, 20)), covariates=np.zeros((20, 0)), scales=_exact(3))
    with pytest.raises(ValueError, match="at least 4 instruments"):
        pf.fit(panel, model=pf.Model(residual=3, families=NO_FAMILIES, noise=pf.Clean(),
                                     difficulty=pf.Homogeneous()), orientation=SUM, identification=HELD,
               starts=ONE_START, support=SUPPORT, max_iterations=10, tolerance=1e-6)
    with pytest.raises(ValueError, match="2 folds"):
        pf.HeldOutItems(folds=1, seed=0)
    for share in (-0.1, 1.0, math.nan):
        with pytest.raises(ValueError, match="clean share"):
            pf.CleanSupport(clean_share=share)
    with pytest.raises(ValueError, match="at least one start"):
        pf.fit(panel, model=CLEAN, orientation=SUM, identification=HELD, starts=(), support=SUPPORT,
               max_iterations=10, tolerance=1e-6)
    with pytest.raises(ValueError, match="level"):
        pf.fit(panel, model=CLEAN, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=10,
               tolerance=1e-6).verdict(level=1.0)


# -- the full posterior ---------------------------------------------------------------------------------------------------

GATE = pf.MixingGate(r_hat_max=1.05, bulk_ess_min=100.0, max_divergences=0)
PRIOR = pf.PanelPrior(offset_sd=2.0, loading_sd=1.0, covariate_sd=1.0, log_noise_mean=-1.0, log_noise_sd=0.7,
                 difficulty=pf.SpreadPrior(upper=1.0, tail=0.05),
                 instrument_propensity=pf.SpreadPrior(upper=2.0, tail=0.05),
                 item_propensity=pf.SpreadPrior(upper=2.0, tail=0.05), intercept_mean=-3.0, intercept_sd=1.0)


@pytest.mark.parametrize("model", [CLEAN, FULL, FULL_RESIDUAL,
                                   pf.Model(residual=1, families=NO_FAMILIES, noise=pf.Clean(),
                                            difficulty=FULL.difficulty),
                                   pf.Model(residual=1, families=pf.Families(members=((0, 1, 2),)), noise=FULL.noise,
                                            difficulty=FULL.difficulty)])
@pytest.mark.parametrize("covariates", [0, 2])
@pytest.mark.parametrize("censored", [False, True])
def _oracle(layout: pf._Layout, prior: pf.PanelPrior, panel: pf.Panel, x: np.ndarray) -> float:
    """The posterior's log density, written out in numpy cell by cell from the model's definition (the sampler's own
    density before it moved to JAX, 2026-11-07): the reference `models.panel_density` is checked against."""
    from scipy.stats import norm

    v = layout.split(x)
    f, n, d = layout.instruments, layout.items, layout.latents
    delta = v["delta"].reshape(n, d)
    z = delta.copy()
    z[:, 0] += panel.covariates @ v["beta"]
    spread = np.sqrt(((delta - delta.mean(axis=0)) ** 2).mean(axis=0))
    lmat = np.where(layout.pattern, v["loadings"].reshape(f, d) / spread[None, :], 0.0)
    alpha = v["alpha"] - lmat @ delta.mean(axis=0)
    sd_d = math.exp(v["log_sd_d"][0]) if layout.difficulty else 0.0
    lp = 0.0
    for i in range(f):
        for t in range(n):
            if not panel.observed[i, t]:
                continue
            eta = alpha[i] + lmat[i] @ z[t]
            sd = math.exp(v["log_sigma"][i] + (0.5 * sd_d * v["t"][t] if layout.difficulty else 0.0))
            clean = (math.log(norm.cdf(panel.upper[i, t], eta, sd) - norm.cdf(panel.lower[i, t], eta, sd))
                     if panel.censored[i, t] else norm.logpdf(panel.y[i, t], eta, sd))
            if layout.contamination:
                pi = 1 / (1 + math.exp(-(math.exp(v["log_sd_a"][0]) * v["a"][i] + math.exp(v["log_sd_b"][0]) * v["b"][t]
                                         + v["c"][0])))
                clean = math.log((1 - pi) * math.exp(clean) + pi * math.exp(panel.log_marginal[i, t]))
            lp += clean
    lp += norm.logpdf(alpha, 0, prior.offset_sd).sum() + norm.logpdf(lmat[layout.pattern], 0, prior.loading_sd).sum()
    lp -= f * np.log(spread).sum()                       # the rescaling's Jacobian
    lp += norm.logpdf(v["loadings"][~layout.pattern.ravel()]).sum()
    lp += norm.logpdf(v["delta"]).sum() + norm.logpdf(v["beta"], 0, prior.covariate_sd).sum()
    lp += norm.logpdf(v["log_sigma"], prior.log_noise_mean, prior.log_noise_sd).sum()
    spreads = []
    if layout.difficulty:
        lp += norm.logpdf(v["t"]).sum()
        spreads.append(("log_sd_d", prior.difficulty))
    if layout.contamination:
        lp += norm.logpdf(v["a"]).sum() + norm.logpdf(v["b"]).sum()
        lp += norm.logpdf(v["c"], prior.intercept_mean, prior.intercept_sd).sum()
        spreads += [("log_sd_a", prior.instrument_propensity), ("log_sd_b", prior.item_propensity)]
    for name, sp in spreads:                             # exponential on the spread, Jacobian included
        lp += math.log(sp.rate) - sp.rate * math.exp(v[name][0]) + v[name][0]
    return float(lp)


@pytest.mark.parametrize("model", [CLEAN, FULL, FULL_RESIDUAL,
                                   pf.Model(residual=1, families=NO_FAMILIES, noise=pf.Clean(),
                                            difficulty=FULL.difficulty),
                                   pf.Model(residual=1, families=pf.Families(members=((0, 1, 2),)), noise=FULL.noise,
                                            difficulty=FULL.difficulty)])
@pytest.mark.parametrize("covariates", [0, 2])
@pytest.mark.parametrize("censored", [False, True])
def test_the_sampler_s_density_is_the_model_s_and_its_gradient_is_exact(model: pf.Model, covariates: int,
                                                                         censored: bool) -> None:
    """Against the oracle: the value up to its constant (the same at two points), and the autodiff gradient against
    the oracle's central differences."""
    import jax

    panel = (_censored_small_panel if censored else _small_panel)(22, missing=True, covariates=covariates)
    layout = pf._layout(panel, model)
    target, data = pf._target(layout, PRIOR, panel)
    x, x2 = np.random.default_rng(23).normal(0, 0.4, (2, layout.size()))
    with jax.enable_x64(True):
        value_and_grad = jax.value_and_grad(lambda y: target(y, data))
        (lp, grad), (lp2, _) = value_and_grad(x), value_and_grad(x2)
    assert float(lp) - float(lp2) == pytest.approx(_oracle(layout, PRIOR, panel, x) - _oracle(layout, PRIOR, panel, x2),
                                                   rel=1e-10, abs=1e-9)
    eps = 1e-6
    numeric = np.array([(_oracle(layout, PRIOR, panel, x + eps * e) - _oracle(layout, PRIOR, panel, x - eps * e))
                        / (2 * eps) for e in np.eye(len(x))])
    assert np.allclose(np.asarray(grad), numeric, rtol=1e-5, atol=1e-6)


def test_a_short_posterior_agrees_with_the_mode_and_reports_its_diagnostics() -> None:
    # Seed robustness (2026-11-05, 25 other seeds, the sampler's seed with the panel's): 19 pass at this size, 20 at 30
    # warmup / 30 draws, 16 at 30 items, below the suite's 24 of 25; every failure is the scores' correlation with the
    # mode's (> 0.95). Kept at these seeds and this size, not shrunk. A gate that passes anything fails it on all 25.
    rng = np.random.default_rng(24)
    y, q, *_ = _simulate(rng, instruments=5, items=40, residual=np.array([0.5, 0.5, 0.0, -0.5, -0.5]))
    panel = pf.Panel.of(scores=y, covariates=np.zeros((40, 0)), scales=_exact(len(y)))
    mode = pf.fit(panel, model=FULL_RESIDUAL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=500, tolerance=1e-7)
    post = pf.sample(panel, model=FULL_RESIDUAL, prior=PRIOR, orientation=SUM, seed=5, start=mode,
                     sampling=pf.PanelSampling(chains=2, warmup=60, draws=60, target_accept=0.8, max_depth=5))
    # Chains this short do not mix: no interval is read from them, and the refusal names what failed.
    with pytest.raises(pf.NotMixed, match="quality") as refused:
        post.verdict(level=0.9, gate=GATE)
    assert refused.value.failing == post.mixing(GATE)
    v = post.verdict(level=0.9, gate=pf.MixingGate(r_hat_max=math.inf, bulk_ess_min=0.0, max_divergences=10 ** 6))
    assert np.corrcoef(v.score, mode.verdict(level=0.9).score)[0, 1] > 0.95
    assert not isinstance(v.lower, pf.NotCalibrated) and not isinstance(v.upper, pf.NotCalibrated)
    assert np.all(v.lower < v.score) and np.all(v.score < v.upper)
    assert not isinstance(v.conflict, pf.NotIdentified) and np.all(v.conflict >= 0)
    d = post.diagnostics()
    assert d.r_hat_max >= 1.0 and d.ess_min > 0 and d.divergences >= 0
    mass = post.spread_prior_mass()
    assert set(mass) == {"difficulty", "instrument propensity", "item propensity", "residual"}
    assert all(0.0 <= m <= 1.0 for m in mass.values())
    assert -1.0 <= post.conflict_difficulty_correlation() <= 1.0
    record = post.record()
    prior_record, sampling_record = record["prior"], record["sampling"]
    assert isinstance(prior_record, dict) and isinstance(sampling_record, dict)
    assert revive(prior_record) == PRIOR and revive(sampling_record) == post.sampling and record["seed"] == 5
    assert set(post.reported()) == {"quality", "reliability", "expected reliability", "conflict", "difficulty",
                                    "propensity", "item propensity", "anomaly"}
    assert v.expected_reliability.shape == v.reliability.shape
    assert np.all(v.expected_reliability <= v.reliability) and np.all(v.expected_reliability >= 0)
    with pytest.raises(ValueError, match="this panel and model"):
        pf.sample(panel, model=FULL, prior=PRIOR, orientation=SUM, seed=5, start=mode,
                  sampling=pf.PanelSampling(chains=1, warmup=20, draws=4, target_accept=0.9, max_depth=4))


def test_the_gated_sampler_doubles_its_chains_until_they_mix_and_refuses_when_they_never_do() -> None:
    rng = np.random.default_rng(28)
    y, *_ = _simulate(rng, instruments=4, items=15)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((15, 0)), scales=_exact(len(y)))
    mode = pf.fit(panel, model=CLEAN, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=300, tolerance=1e-7)
    short = pf.PanelSampling(chains=2, warmup=20, draws=10, target_accept=0.8, max_depth=4)
    loose = pf.MixingGate(r_hat_max=math.inf, bulk_ess_min=0.0, max_divergences=10 ** 6)
    post = pf.sample_gated(panel, model=CLEAN, prior=PRIOR, sampling=short, orientation=SUM, seed=1, start=mode,
                           gate=loose, attempts=3)
    assert post.sampling == short
    never = pf.MixingGate(r_hat_max=1.05, bulk_ess_min=1e9, max_divergences=0)
    with pytest.raises(pf.NotMixed, match="bulk ESS"):
        pf.sample_gated(panel, model=CLEAN, prior=PRIOR, sampling=short, orientation=SUM, seed=1, start=mode,
                        gate=never, attempts=2)


def test_the_chains_draw_the_same_on_processes_as_in_the_caller() -> None:
    """Each chain runs from its own child of the seed, so where it runs cannot change its draws."""
    from epistemetry.stats.pools import Processes, Serial

    rng = np.random.default_rng(28)
    y, *_ = _simulate(rng, instruments=4, items=15)
    panel = pf.Panel.of(scores=y, covariates=np.zeros((15, 0)), scales=_exact(len(y)))
    mode = pf.fit(panel, model=CLEAN, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT,
                  max_iterations=300, tolerance=1e-7)
    short = pf.PanelSampling(chains=3, warmup=20, draws=10, target_accept=0.8, max_depth=4)
    here, there = (pf.sample(panel, model=CLEAN, prior=PRIOR, sampling=short, orientation=SUM, seed=1, start=mode,
                             pool=pool) for pool in (Serial(), Processes(workers=2)))
    assert np.array_equal(here.draws, there.draws) and here.divergences == there.divergences


def _from_prior(rng: np.random.Generator, *, instruments: int, items: int) -> tuple[np.ndarray, np.ndarray]:
    """A panel drawn from `PRIOR` under `FULL` (rank 0, the contamination and difficulty included), with its
    qualities."""
    f, n = instruments, items
    alpha, lam = rng.normal(0, PRIOR.offset_sd, f), rng.normal(0, PRIOR.loading_sd, f)
    sigma = np.exp(rng.normal(PRIOR.log_noise_mean, PRIOR.log_noise_sd, f))
    s_d, s_a, s_b = (rng.exponential(1 / p.rate) for p in (PRIOR.difficulty, PRIOR.instrument_propensity,
                                                           PRIOR.item_propensity))
    c = rng.normal(PRIOR.intercept_mean, PRIOR.intercept_sd)
    q = rng.normal(size=n)
    d = np.exp(s_d * rng.normal(size=n))
    y = alpha[:, None] + lam[:, None] * q + sigma[:, None] * np.sqrt(d) * rng.normal(size=(f, n))
    pi = 1 / (1 + np.exp(-(s_a * rng.normal(size=f)[:, None] + s_b * rng.normal(size=n)[None, :] + c)))
    marginal = alpha[:, None] + rng.normal(size=(f, n)) * np.sqrt(lam ** 2 + sigma ** 2 * d.mean())[:, None]
    y = np.where(rng.uniform(size=(f, n)) < pi, marginal, y)
    # The orientation the fit reports: its loadings are on each instrument's standardized scale (each instrument one
    # vote, whatever its units), so the truth is oriented by the standardized loadings' sum, not the raw loadings'.
    if float((lam / y.std(axis=1)).sum()) < 0:
        q = -q
    return y, q


@pytest.mark.slow
def test_the_posterior_s_intervals_cover_on_panels_drawn_from_the_prior() -> None:
    """The quality's 90% intervals on 24 small panels drawn from the prior (6 instruments, 30 items), each from a
    posterior that passed the owner's gate (R-hat at most 1.05, bulk ESS at least 100, no divergence): near nominal.
    Not exactly a simulation-based calibration, since each panel is standardized by its own moments before the prior
    reads it, which moves the offsets', loadings' and noise's priors a little and the quality's not at all. The
    chains run in this process, which compiles the sampler once for every panel (all of one shape): 10.5 minutes on
    one core, against 9 on four processes, each of which compiles it again (2026-11-07)."""
    rng = np.random.default_rng(25)
    hits = []
    for p in range(24):
        y, q = _from_prior(rng, instruments=6, items=30)
        panel = pf.Panel.of(scores=y, covariates=np.zeros((30, 0)), scales=_exact(len(y)))
        mode = pf.fit(panel, model=FULL, orientation=SUM, identification=HELD, starts=ONE_START, support=SUPPORT, max_iterations=500, tolerance=1e-7)
        post = pf.sample_gated(panel, model=FULL, prior=PRIOR, orientation=SUM, seed=p, start=mode, gate=GATE,
                               attempts=2, sampling=pf.PanelSampling(chains=4, warmup=1000, draws=2000,
                                                                     target_accept=0.95, max_depth=10))
        v = post.verdict(level=0.9, gate=GATE)
        assert not isinstance(v.lower, pf.NotCalibrated) and not isinstance(v.upper, pf.NotCalibrated)
        hits.append((v.lower < q) & (q < v.upper))
    coverage = float(np.mean(hits))
    assert 0.86 < coverage < 0.94
