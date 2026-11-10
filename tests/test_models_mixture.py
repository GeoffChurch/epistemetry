"""A noise that is a finite mixture of Gaussian components per observation (the latent-model spec, §3's mixture row, and
§11 question 7's EM over the components): each component's mean the latent predictor (tied) or a location of its own,
fitted by variational EM through the exact Gaussian path.

Given each observation's responsibilities (its q over components), the bound on the likelihood is the exact Gaussian
one at the tied components' effective variance plus what the noise adds (`bound`); it is checked here against the
evidence lower bound computed densely from its definition, E_q[log p(y, z, eta)] - E_q[log q(z) q(eta)], at the
Gaussian q(eta) the pseudo-observations give. The E-step, the held-out predictive density and the CDF of a held-out
mean are checked against their formulas, a quadrature and a sample."""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, FoldCheapest
from epistemetry.models.likelihoods import Components, GaussianMixture, KnownVariance, VarianceFunction
from tests import conftest
from tests.test_models_exact import OBSERVED_ROWS, THETA, TARGET_ROWS, _declarations, _dense, _units

M = len(OBSERVED_ROWS)


def _location_mixture(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> Components:
    """Converge or fail: tied N(eta, s^2 scale) with probability 1 - p, else N(at, w^2) whatever eta; an observation
    with `mixed` 0 has the tied component only."""
    m = len(cov["scale"])
    p = np.where(cov["mixed"] > 0, theta["p"], 0.0)
    with np.errstate(divide="ignore"):
        log_weight = np.log(np.column_stack([1 - p, p]))
    return Components(log_weight=log_weight, location=np.column_stack([np.full(m, np.nan), np.full(m, theta["at"])]),
                      variance=np.column_stack([theta["s"] ** 2 * cov["scale"], np.full(m, theta["w"] ** 2)]))


def _location_jacobian(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> dict[str, Components]:
    """`_location_mixture`'s derivatives; the failing component's log probability has none where an observation lacks
    it (`mixed` 0), which nothing reads."""
    m = len(cov["scale"])
    mixed = cov["mixed"] > 0
    zero = np.zeros((m, 2))
    first, second = np.column_stack([np.ones(m), np.zeros(m)]), np.column_stack([np.zeros(m), np.ones(m)])
    return {"at": Components(log_weight=zero, location=second, variance=zero),
            "p": Components(log_weight=np.column_stack([np.where(mixed, -1 / (1 - theta["p"]), 0.0),
                                                        np.where(mixed, 1 / theta["p"], np.nan)]),
                            location=zero, variance=zero),
            "s": Components(log_weight=zero, location=zero, variance=first * (2 * theta["s"] * cov["scale"])[:, None]),
            "w": Components(log_weight=zero, location=zero, variance=second * 2 * theta["w"])}


def _scale_mixture(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> Components:
    """Both components tied: N(eta, s^2) with probability 1 - e, N(eta, k^2 s^2) with probability e."""
    m = len(cov["scale"])
    v = theta["s"] ** 2 * cov["scale"]
    return Components(log_weight=np.log(np.tile([1 - theta["e"], theta["e"]], (m, 1))),
                      location=np.full((m, 2), np.nan), variance=np.column_stack([v, theta["k"] ** 2 * v]))


def _scale_jacobian(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> dict[str, Components]:
    m = len(cov["scale"])
    zero = np.zeros((m, 2))
    v = theta["s"] ** 2 * cov["scale"]
    return {"e": Components(log_weight=np.tile([-1 / (1 - theta["e"]), 1 / theta["e"]], (m, 1)), location=zero,
                            variance=zero),
            "k": Components(log_weight=zero, location=zero, variance=np.column_stack([np.zeros(m),
                                                                                      2 * theta["k"] * v])),
            "s": Components(log_weight=zero, location=zero,
                            variance=np.column_stack([2 * v / theta["s"], 2 * theta["k"] ** 2 * v / theta["s"]]))}


NOISE_THETA = {"p": 0.15, "at": 0.1, "w": 0.05, "s": 0.04, "e": 0.2, "k": 3.0}


def _covariates(m: int, *, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"scale": rng.uniform(0.5, 2.0, m), "mixed": (np.arange(m) % 3 != 0).astype(float)}


def _responsibilities(m: int, *, seed: int, mixed: np.ndarray) -> np.ndarray:
    r = np.random.default_rng(seed).uniform(0.05, 0.95, m)
    r = np.where(mixed > 0, r, 1.0)
    return np.column_stack([r, 1 - r])


def _mixture(kind: str, *, m: int = M, seed: int = 11) -> GaussianMixture:
    cov = _covariates(m, seed=seed)
    if kind == "location":
        return GaussianMixture(hyperparameters=("at", "p", "s", "w"), tied=(True, False), covariates=cov,
                               function=_location_mixture, jacobian=_location_jacobian,
                               responsibilities=_responsibilities(m, seed=seed + 1, mixed=cov["mixed"]))
    return GaussianMixture(hyperparameters=("e", "k", "s"), tied=(True, True), covariates=cov, function=_scale_mixture,
                           jacobian=_scale_jacobian,
                           responsibilities=_responsibilities(m, seed=seed + 1, mixed=np.ones(m)))


def _exact(noise: GaussianMixture | VarianceFunction | KnownVariance, *, folding: CarryAll | FoldCheapest
           ) -> tuple[ExactGaussian, np.ndarray]:
    rows = OBSERVED_ROWS + TARGET_ROWS
    design = Design.of(_declarations(draw=True, normal=False), _units(rows, normal=False))
    y = np.random.default_rng(3).normal(0.4, 0.2, M)
    return (ExactGaussian.of(design=design, observed=np.arange(M), y=y, noise=noise, folding=folding, hyperpriors=()),
            np.arange(M, len(rows)))


def _theta(noise: GaussianMixture) -> dict[str, float]:
    return {**THETA, "draw_sd": 0.05, "draw_length": 2.0, **{h: NOISE_THETA[h] for h in noise.hyperparameters}}


def _dense_elbo(model: ExactGaussian, theta: Mapping[str, float], beta: np.ndarray) -> float:
    """E_q[log p(y | z, eta)] + E_q[log p(z) - log q(z)] - KL(q(eta) || p(eta)), q(eta) the Gaussian posterior the
    pseudo-likelihood l(eta) = prod_i N(y_i; eta_i, 1 / P_i) gives, all from their definitions over the observed units.
    The prior covariance of the observed units' latents is singular here, so the KL is taken through q = l p / Z:
    -KL(q || p) = log Z - E_q[log l]."""
    noise = model.noise
    assert isinstance(noise, GaussianMixture)
    nt = {h: theta[h] for h in noise.hyperparameters}
    comp = noise.components(nt)
    r = noise.responsibilities
    latent, _, xf, _, _ = _dense(model, theta)
    o = model.observed
    k = latent[np.ix_(o, o)]
    mu0 = xf[o] @ beta
    precision = sum(r[:, j] / comp.variance[:, j] for j in range(2) if noise.tied[j])
    total = k + np.diag(1 / precision)
    gain = k @ np.linalg.inv(total)
    m = mu0 + gain @ (model.y - mu0)
    s = k - gain @ k
    log_z = float(multivariate_normal(mu0, total).logpdf(model.y))
    expect_l = float((-0.5 * np.log(2 * math.pi / precision)
                      - precision * ((model.y - m) ** 2 + np.diag(s)) / 2).sum())
    out = 0.0
    for i, j in itertools.product(range(len(o)), range(2)):
        if r[i, j] == 0.0:
            continue
        v = comp.variance[i, j]
        if noise.tied[j]:
            expect = -0.5 * math.log(2 * math.pi * v) - ((model.y[i] - m[i]) ** 2 + s[i, i]) / (2 * v)
        else:
            expect = float(norm.logpdf(model.y[i], comp.location[i, j], math.sqrt(v)))
        out += r[i, j] * (expect + comp.log_weight[i, j] - math.log(r[i, j]))
    return out + log_z - expect_l


@pytest.mark.parametrize("kind", ["location", "scale"])
@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
def test_the_bound_is_the_evidence_lower_bound_at_the_responsibilities(kind: str,
                                                                       folding: CarryAll | FoldCheapest) -> None:
    noise = _mixture(kind)
    model, _ = _exact(noise, folding=folding)
    theta = _theta(noise)
    beta = np.array([0.37])
    assert model.log_likelihood(theta, beta=beta) == pytest.approx(_dense_elbo(model, theta, beta), rel=1e-10)


@pytest.mark.parametrize("kind", ["location", "scale"])
def test_the_restricted_bound_is_the_pseudo_observations_reml_plus_the_noise_s_bound(kind: str) -> None:
    noise = _mixture(kind)
    model, _ = _exact(noise, folding=FoldCheapest())
    theta = _theta(noise)
    nt = {h: theta[h] for h in noise.hyperparameters}
    pseudo, _ = _exact(KnownVariance(values=noise.variance(nt)), folding=FoldCheapest())
    want = pseudo.restricted({h: theta[h] for h in pseudo.hyperparameters}) + noise.bound(nt, y=model.y)
    assert model.restricted(theta) == pytest.approx(want, rel=1e-12)


def test_a_one_component_mixture_is_its_gaussian() -> None:
    """A tied component alone: its variance is the noise's, the bound is nothing, the likelihood the Gaussian's."""
    cov = _covariates(M, seed=4)

    def one(theta: Mapping[str, float], c: Mapping[str, np.ndarray]) -> Components:
        return Components(log_weight=np.zeros((len(c["scale"]), 1)), location=np.full((len(c["scale"]), 1), np.nan),
                          variance=(theta["s"] ** 2 * c["scale"])[:, None])

    def slope(theta: Mapping[str, float], c: Mapping[str, np.ndarray]) -> dict[str, Components]:
        zero = np.zeros((len(c["scale"]), 1))
        return {"s": Components(log_weight=zero, location=zero, variance=(2 * theta["s"] * c["scale"])[:, None])}

    mixture = GaussianMixture(hyperparameters=("s",), tied=(True,), covariates=cov, function=one, jacobian=slope,
                              responsibilities=np.ones((M, 1)))
    gaussian = VarianceFunction(hyperparameters=("s",), covariates=cov,
                                function=lambda theta, c: theta["s"] ** 2 * c["scale"],
                                jacobian=lambda theta, c: {"s": 2 * theta["s"] * c["scale"]})
    a, _ = _exact(mixture, folding=FoldCheapest())
    b, _ = _exact(gaussian, folding=FoldCheapest())
    theta = {**THETA, "draw_sd": 0.05, "draw_length": 2.0, "s": 0.04}
    assert np.allclose(mixture.variance({"s": 0.04}), gaussian.variance({"s": 0.04}), rtol=1e-15)
    assert mixture.bound({"s": 0.04}, y=a.y) == 0.0
    assert a.restricted(theta) == pytest.approx(b.restricted(theta), rel=1e-14)


@pytest.mark.parametrize("kind", ["location", "scale"])
def test_the_e_step_gives_each_component_its_share_of_the_expected_density(kind: str) -> None:
    noise = _mixture(kind, m=6, seed=2)
    nt = {h: NOISE_THETA[h] for h in noise.hyperparameters}
    y = np.array([0.40, 0.11, 0.38, 0.95, 0.09, 0.42])
    mean = np.array([0.41, 0.42, 0.35, 0.40, 0.30, 0.43])
    var = np.array([1e-4, 4e-4, 2e-4, 1e-4, 3e-4, 5e-5])
    got = noise.updated(nt, y=y, mean=mean, var=var).responsibilities
    comp = noise.components(nt)
    for i in range(6):
        dens = []
        for j in range(2):
            v = comp.variance[i, j]
            if noise.tied[j]:
                ld = -0.5 * math.log(2 * math.pi * v) - ((y[i] - mean[i]) ** 2 + var[i]) / (2 * v)
            else:
                ld = float(norm.logpdf(y[i], comp.location[i, j], math.sqrt(v)))
            dens.append(math.exp(comp.log_weight[i, j] + ld))
        want = np.array(dens) / sum(dens)
        assert np.allclose(got[i], want, rtol=1e-9, atol=1e-12)
    assert np.allclose(got.sum(axis=1), 1.0)


def test_an_observation_without_a_component_takes_none_of_it() -> None:
    noise = _mixture("location", m=6, seed=2)
    nt = {h: NOISE_THETA[h] for h in noise.hyperparameters}
    got = noise.updated(nt, y=np.full(6, 0.1), mean=np.full(6, 0.9), var=np.full(6, 1e-4)).responsibilities
    alone = noise.covariates["mixed"] == 0
    assert alone.any()
    assert np.all(got[alone, 1] == 0.0) and np.all(got[alone, 0] == 1.0)


def test_a_tied_component_far_from_its_observation_keeps_a_floor_of_responsibility() -> None:
    """Forty sds off, the tied component's share underflows; it is held at the floor, so the effective variance stays
    finite and the observation stays in the exact path, barely informative."""
    noise = _mixture("location", m=6, seed=2)
    nt = {h: NOISE_THETA[h] for h in noise.hyperparameters}
    far = noise.updated(nt, y=np.full(6, 0.1), mean=np.full(6, 30.0), var=np.full(6, 1e-4))
    mixed = noise.covariates["mixed"] > 0
    assert np.all(far.responsibilities[mixed, 0] > 0)
    assert np.all(np.isfinite(far.variance(nt)))


@pytest.mark.parametrize("kind", ["location", "scale"])
def test_an_e_step_does_not_lower_the_bound(kind: str) -> None:
    """Coordinate ascent: q(z) updated from the posterior marginals of the q(eta) the current responsibilities give."""
    noise = _mixture(kind)
    model, _ = _exact(noise, folding=FoldCheapest())
    theta = _theta(noise)
    beta = np.array([0.37])
    before = model.log_likelihood(theta, beta=beta)
    m, cov = model.posterior(theta, beta=beta, targets=model.observed)
    nt = {h: theta[h] for h in noise.hyperparameters}
    after, _ = _exact(noise.updated(nt, y=model.y, mean=m, var=np.diag(cov).copy()), folding=FoldCheapest())
    assert after.log_likelihood(theta, beta=beta) >= before - 1e-9


@pytest.mark.parametrize("kind", ["location", "scale"])
def test_the_bound_stays_below_the_exact_evidence_and_e_steps_close_the_gap(kind: str) -> None:
    """Eight observations, few enough to enumerate every assignment: the exact log evidence is the noise's predictive
    density at the latent's prior (`log_predictive`). Variational EM's bound sits below it, and rises toward it."""
    rows = OBSERVED_ROWS[:8]
    design = Design.of(_declarations(draw=True, normal=False), _units(rows, normal=False))
    y = np.array([0.40, 0.12, 0.41, 0.38, 0.95, 0.44, 0.36, 0.43])
    noise = _mixture(kind, m=8, seed=5)
    theta = _theta(noise)
    nt = {h: theta[h] for h in noise.hyperparameters}
    beta = np.array([0.4])
    latent = design.covariance({h: theta[h] for h in design.hyperparameters})
    exact = noise.log_predictive(nt, y=y, mean=np.full(8, 0.4), cov=latent)
    bounds = []
    for _ in range(6):
        model = ExactGaussian.of(design=design, observed=np.arange(8), y=y, noise=noise, folding=CarryAll(), hyperpriors=())
        bounds.append(model.log_likelihood(theta, beta=beta))
        m, cov = model.posterior(theta, beta=beta, targets=model.observed)
        noise = noise.updated(nt, y=y, mean=m, var=np.diag(cov).copy())
    assert all(b <= exact + 1e-9 for b in bounds)
    assert all(b2 >= b1 - 1e-9 for b1, b2 in itertools.pairwise(bounds))
    assert exact - bounds[-1] < exact - bounds[0]


def _quadrature(noise: GaussianMixture, nt: Mapping[str, float], y: np.ndarray, mean: np.ndarray,
                cov: np.ndarray) -> float:
    """log of the integral of prod_i p(y_i | eta_i) N(eta; mean, cov) over a fine two-dimensional grid."""
    comp = noise.components(nt)
    sd = np.sqrt(np.diag(cov))
    grids = [np.linspace(mean[i] - 9 * sd[i], mean[i] + 9 * sd[i], 1201) for i in range(2)]
    e0, e1 = np.meshgrid(*grids, indexing="ij")
    prior = multivariate_normal(mean, cov).pdf(np.stack([e0, e1], axis=-1))
    like = np.ones_like(e0)
    for i, eta in enumerate((e0, e1)):
        p = np.zeros_like(eta)
        for j in range(comp.variance.shape[1]):
            w = math.exp(comp.log_weight[i, j])
            if w == 0.0:
                continue
            center = eta if noise.tied[j] else comp.location[i, j]
            p += w * norm.pdf(y[i], center, math.sqrt(comp.variance[i, j]))
        like *= p
    cell = (grids[0][1] - grids[0][0]) * (grids[1][1] - grids[1][0])
    return math.log(float((prior * like).sum() * cell))


@pytest.mark.parametrize("kind", ["location", "scale"])
def test_the_predictive_density_integrates_the_components_exactly(kind: str) -> None:
    noise = _mixture(kind, m=2, seed=8)
    nt = {h: NOISE_THETA[h] for h in noise.hyperparameters}
    mean, cov = np.array([0.40, 0.42]), np.array([[0.004, 0.003], [0.003, 0.005]])
    for y in (np.array([0.41, 0.39]), np.array([0.12, 0.44]), np.array([0.70, 0.05])):
        assert noise.log_predictive(nt, y=y, mean=mean, cov=cov) == pytest.approx(
            _quadrature(noise, nt, y, mean, cov), abs=2e-6)


def test_a_gaussian_noise_s_predictive_density_and_mean_cdf_are_the_normal_s() -> None:
    cov_ = {"scale": np.array([1.0, 2.0, 0.5])}
    noise = VarianceFunction(hyperparameters=("s",), covariates=cov_,
                             function=lambda theta, c: theta["s"] ** 2 * c["scale"],
                             jacobian=lambda theta, c: {"s": 2 * theta["s"] * c["scale"]})
    y, mean = np.array([0.30, 0.36, 0.33]), np.array([0.31, 0.33, 0.35])
    cov = 0.002 * np.ones((3, 3)) + 0.001 * np.eye(3)
    total = cov + np.diag(noise.variance({"s": 0.04}))
    assert noise.log_predictive({"s": 0.04}, y=y, mean=mean, cov=cov) == pytest.approx(
        multivariate_normal(mean, total).logpdf(y), rel=1e-12)
    assert noise.mean_cdf({"s": 0.04}, y=y, mean=mean, cov=cov) == pytest.approx(
        norm.cdf(y.mean(), mean.mean(), math.sqrt(total.sum()) / 3), rel=1e-12)
    known = KnownVariance(values=np.array([0.001, 0.002, 0.003]))
    assert known.bound({}, y=y) == 0.0 and noise.bound({"s": 0.04}, y=y) == 0.0
    assert known.log_predictive({}, y=y, mean=mean, cov=cov) == pytest.approx(
        multivariate_normal(mean, cov + np.diag([0.001, 0.002, 0.003])).logpdf(y), rel=1e-12)


@pytest.mark.parametrize("kind", ["location", "scale"])
def test_the_cdf_of_a_held_out_mean_is_its_draws_share_below(kind: str) -> None:
    noise = _mixture(kind, m=3, seed=8)
    nt = {h: NOISE_THETA[h] for h in noise.hyperparameters}
    comp = noise.components(nt)
    mean, cov = np.array([0.40, 0.42, 0.38]), 0.003 * np.ones((3, 3)) + 0.001 * np.eye(3)
    rng = np.random.default_rng(0)
    n = 400_000
    eta = rng.multivariate_normal(mean, cov, size=n)
    draws = np.empty((n, 3))
    for i in range(3):
        w = np.exp(comp.log_weight[i])
        z = rng.choice(2, size=n, p=w / w.sum())
        center = np.where(np.array(noise.tied)[z], eta[:, i], comp.location[i, z])
        draws[:, i] = center + np.sqrt(comp.variance[i, z]) * rng.standard_normal(n)
    for y in (np.array([0.41, 0.39, 0.40]), np.array([0.12, 0.44, 0.40]), np.array([0.30, 0.31, 0.29])):
        want = float((draws.mean(axis=1) <= y.mean()).mean())
        assert noise.mean_cdf(nt, y=y, mean=mean, cov=cov) == pytest.approx(want, abs=3e-3)


def test_a_mixture_refuses_responsibilities_that_are_not_a_distribution_over_its_components() -> None:
    cov = _covariates(4, seed=1)
    ok = np.tile([0.7, 0.3], (4, 1))
    # Too few rows: under shape checking (pytest --shapecheck, as CI runs) the annotation's `m` refuses them before the
    # constructor's own check, which is the refusal without it
    refusal: type[Exception]
    if conftest.SHAPE_CHECKING_OFF is None:
        from jaxtyping import TypeCheckError
        refusal, why = TypeCheckError, "responsibilities"
    else:
        refusal, why = ValueError, "one row per observation"
    with pytest.raises(refusal, match=why):
        GaussianMixture(hyperparameters=("p",), tied=(True, False), covariates=cov, function=_location_mixture,
                        jacobian=_location_jacobian,
                        responsibilities=ok[:3])
    with pytest.raises(ValueError, match="sums to 1"):
        GaussianMixture(hyperparameters=("p",), tied=(True, False), covariates=cov, function=_location_mixture,
                        jacobian=_location_jacobian,
                        responsibilities=np.tile([0.7, 0.4], (4, 1)))
    with pytest.raises(ValueError, match="tied"):
        GaussianMixture(hyperparameters=("p",), tied=(False, False), covariates=cov, function=_location_mixture,
                        jacobian=_location_jacobian,
                        responsibilities=ok)


def test_a_mixture_refuses_responsibility_on_a_component_an_observation_lacks() -> None:
    noise = _mixture("location", m=6, seed=2)
    nt = {h: NOISE_THETA[h] for h in noise.hyperparameters}
    bad = GaussianMixture(hyperparameters=noise.hyperparameters, tied=noise.tied, covariates=noise.covariates,
                          function=noise.function, jacobian=noise.jacobian,
                          responsibilities=np.tile([0.5, 0.5], (6, 1)))
    with pytest.raises(ValueError, match="lacks"):
        bad.variance(nt)


def test_a_mixture_s_components_must_be_a_distribution_with_positive_variances() -> None:
    cov = _covariates(3, seed=1)

    def unnormalized(theta: Mapping[str, float], c: Mapping[str, np.ndarray]) -> Components:
        return Components(log_weight=np.log(np.tile([0.5, 0.6], (3, 1))), location=np.full((3, 2), np.nan),
                          variance=np.ones((3, 2)))

    def negative(theta: Mapping[str, float], c: Mapping[str, np.ndarray]) -> Components:
        return Components(log_weight=np.log(np.tile([0.5, 0.5], (3, 1))), location=np.full((3, 2), np.nan),
                          variance=-np.ones((3, 2)))

    for function, match in ((unnormalized, "sum to 1"), (negative, "positive and finite")):
        noise = GaussianMixture(hyperparameters=(), tied=(True, True), covariates=cov, function=function,
                                jacobian=lambda theta, c: {},
                                responsibilities=np.tile([0.5, 0.5], (3, 1)))
        with pytest.raises(ValueError, match=match):
            noise.variance({})
