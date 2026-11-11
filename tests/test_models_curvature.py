"""The exact Hessian of the restricted log-likelihood and of the log prior, and the exact Jacobian of the targets'
posterior in the hyperparameters (`ExactGaussian.restricted_curvature`, `log_prior_curvature`, `posterior_tangents`),
checked against central differences of the exact gradient (`restricted_gradient`, `log_prior`) and of `posterior`;
the value and posterior one factorization gives (`restricted_posterior`) and the model's digest.

Each case is a design `test_models_reml_gradient` checks the gradient on, so between them they hold every piece with a
hyperparameter: spreads and kernel lengths carried and folded, normal-prior columns, grouped and scaled spreads,
shifted parts' offsets under each kernel, a variance function and a mixture's noise. Differences are Richardson's
extrapolation at `STEP` and twice it, on the search's scale."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
import pytest

from epistemetry.models.declarations import FinitePoolScale, PowerScale
from epistemetry.models.hyperpriors import ExchangeableLogNormal
from epistemetry.models.kernels import Exponential, FinitePoolNesting, Log2
from epistemetry.models.lgm import (
    CarryAll, Curvature, Design, ExactGaussian, FoldCheapest, PosteriorTangents, RestrictedPosterior,
)
from tests import test_models_exact as exact
from tests import test_models_mixture as mixture
from tests import test_models_offsets as offsets
from tests.test_models_reml_gradient import OFFSET_THETA, _nested_draws, positive

STEP = 1e-3
#: How far the exact Hessian may sit from the extrapolated differences of the exact gradient, as a share of its
#: largest entry. Measured at the build (2026-11-11) the worst case over the cases is 1.8e-8: the gradient's
#: rounding over the step, and the design's own second derivatives' differences at `lgm.CURVATURE_STEP`. A wrong
#: term moves an entry by a share of itself, which this cannot hide.
HESSIAN_TOLERANCE = 1e-6
#: The same for the posterior's Jacobian: measured worst 5.0e-8 (mean) and 1.4e-7 (covariance).
JACOBIAN_TOLERANCE = 1e-5


class Case:
    """A model with a theta, its targets, and the names on the log scale."""

    def __init__(self, model: ExactGaussian, theta: Mapping[str, float], targets: np.ndarray,
                 log_scale: frozenset[str]) -> None:
        self.model, self.theta, self.targets, self.log_scale = model, dict(theta), targets, log_scale


def _plain(folding: CarryAll | FoldCheapest, normal: bool) -> Case:
    model, targets = exact._model(draw=True, normal=normal, folding=folding)
    return Case(model, exact.THETAS[True], targets, positive(exact.THETAS[True]))


def _scaled(scale: FinitePoolScale | PowerScale, kernel: FinitePoolNesting | Exponential, draw: dict[str, float],
            folding: CarryAll | exact._FoldTheDraw) -> Case:
    model, targets = exact._scaled(scale, kernel, folding)
    theta = {**exact.THETA, **draw}
    return Case(model, theta, targets, positive(theta) - {"draw_exponent"})


def _bump(folding: CarryAll | FoldCheapest) -> Case:
    model, targets = exact._model(draw=True, normal=False, folding=folding, noise=exact._bump_noise())
    theta = {**exact.THETAS[True], "floor": 0.01, "peak": 0.06}
    return Case(model, theta, targets, positive(theta))


def _mixture(kind: str, folding: CarryAll | FoldCheapest) -> Case:
    noise = mixture._mixture(kind)
    model, _ = mixture._exact(noise, folding=folding)
    theta = mixture._theta(noise)
    return Case(model, theta, np.arange(4), positive(theta))


def _offsets(folding: CarryAll | FoldCheapest) -> Case:
    design = Design.of(offsets._declarations(shifted=True, coordinate=Log2()), offsets.units(offsets.ROWS))
    model = offsets._model(design, np.arange(len(offsets.ROWS)), folding=folding)
    return Case(model, OFFSET_THETA, np.arange(6), positive(OFFSET_THETA))


def _nested(folding: CarryAll | exact._FoldTheDraw) -> Case:
    theta = {"arm_sd": 0.3, "size_length": 1.6, "draw_sd": 0.12, "shift_sd": 0.8, "shift[venue=v1]": -0.4,
             "shift[venue=v2]": 0.6, "shift[venue=v3]": 0.25}
    return Case(_nested_draws(folding), theta, np.arange(6), frozenset({"arm_sd", "size_length", "draw_sd",
                                                                         "shift_sd"}))


def _grouped() -> Case:
    model, theta = exact._grouped()
    return Case(model, theta, np.arange(5), positive(theta))


def _wide_own_scale() -> Case:
    return Case(exact._wide(draw=True), exact.THETAS[True], np.arange(10), frozenset())


CASES: dict[str, Callable[[], Case]] = {
    "carried": lambda: _plain(CarryAll(), False),
    "carried+normal": lambda: _plain(CarryAll(), True),
    "folded": lambda: _plain(FoldCheapest(), False),
    "folded+normal": lambda: _plain(FoldCheapest(), True),
    "wide-own-scale": _wide_own_scale,
    "grouped": _grouped,
    **{f"scaled-{type(s).__name__}-{type(f).__name__}": (lambda s=s, k=k, d=d, f=f: _scaled(s, k, d, f))
       for s, k, d in exact.SCALES for f in (CarryAll(), exact._FoldTheDraw())},
    **{f"bump-{type(f).__name__}": (lambda f=f: _bump(f)) for f in (CarryAll(), FoldCheapest())},
    **{f"mixture-{kind}-{type(f).__name__}": (lambda kind=kind, f=f: _mixture(kind, f))
       for kind in ("location", "scale") for f in (CarryAll(), FoldCheapest())},
    **{f"offsets-{type(f).__name__}": (lambda f=f: _offsets(f)) for f in (CarryAll(), FoldCheapest())},
    **{f"nested-{type(f).__name__}": (lambda f=f: _nested(f)) for f in (CarryAll(), exact._FoldTheDraw())},
}


def _moved(theta: Mapping[str, float], name: str, d: float, log_scale: frozenset[str]) -> dict[str, float]:
    return {**theta, name: theta[name] * math.exp(d) if name in log_scale else theta[name] + d}


def _step(theta: Mapping[str, float], name: str, log_scale: frozenset[str]) -> float:
    return STEP if name in log_scale or theta[name] == 0.0 else STEP * abs(theta[name])


def differenced(value: Callable[[Mapping[str, float]], np.ndarray], theta: Mapping[str, float], *,
                names: tuple[str, ...], log_scale: frozenset[str]) -> np.ndarray:
    """`value`'s derivative in each of `names`, stacked on a new last axis: Richardson's extrapolation of the central
    differences at the name's step and twice it, on the search's scale."""
    out = []
    for name in names:
        h = _step(theta, name, log_scale)
        d = [(value(_moved(theta, name, s, log_scale)) - value(_moved(theta, name, -s, log_scale))) / (2 * s)
             for s in (h, 2 * h)]
        out.append((4 * d[0] - d[1]) / 3)
    return np.stack(out, axis=-1)


def _on_search(gradient: Mapping[str, float], theta: Mapping[str, float], names: tuple[str, ...],
               log_scale: frozenset[str]) -> np.ndarray:
    return np.array([gradient[h] * (theta[h] if h in log_scale else 1.0) for h in names])


def _share(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got - want).max() / np.abs(want).max())


@pytest.mark.parametrize("case", list(CASES))
def test_the_hessian_is_the_gradient_s_differences(case: str) -> None:
    c = CASES[case]()
    names = c.model.hyperparameters
    got = c.model.restricted_curvature(c.theta, names=names, log_scale=c.log_scale)
    assert isinstance(got, Curvature) and got.names == names and got.value == c.model.restricted(c.theta)
    gradient = c.model.restricted_gradient(c.theta).gradient
    assert np.allclose(got.gradient, _on_search(gradient, c.theta, names, c.log_scale), rtol=1e-12, atol=0.0)
    want = differenced(lambda t: _on_search(c.model.restricted_gradient(t).gradient, t, names, c.log_scale), c.theta,
                       names=names, log_scale=c.log_scale)
    assert np.array_equal(got.hessian, got.hessian.T)
    assert _share(got.hessian, (want + want.T) / 2) < HESSIAN_TOLERANCE


@pytest.mark.parametrize("case", list(CASES))
def test_the_posterior_s_jacobian_is_its_differences(case: str) -> None:
    c = CASES[case]()
    names = c.model.hyperparameters
    beta = c.model.gls(c.theta)
    got = c.model.posterior_tangents(c.theta, beta=beta, targets=c.targets, names=names, log_scale=c.log_scale)
    assert isinstance(got, PosteriorTangents) and got.names == names
    mean, cov = c.model.posterior(c.theta, beta=beta, targets=c.targets)
    assert np.allclose(got.mean, mean, rtol=1e-10, atol=1e-14) and np.allclose(got.cov, cov, rtol=1e-10, atol=1e-14)
    want_mean = differenced(lambda t: c.model.posterior(t, beta=beta, targets=c.targets)[0], c.theta, names=names,
                            log_scale=c.log_scale)
    want_cov = differenced(lambda t: c.model.posterior(t, beta=beta, targets=c.targets)[1], c.theta, names=names,
                           log_scale=c.log_scale)
    assert _share(got.mean_jacobian, want_mean) < JACOBIAN_TOLERANCE
    assert _share(got.cov_jacobian, np.moveaxis(want_cov, -1, 0)) < JACOBIAN_TOLERANCE
    assert np.array_equal(got.cov_jacobian, np.swapaxes(got.cov_jacobian, 1, 2))


def test_a_subset_of_names_is_the_full_curvature_s_block() -> None:
    """Names are a subset in any order: the Hessian and the Jacobian are the full ones' rows and columns there."""
    c = CASES["offsets-FoldCheapest"]()
    names = c.model.hyperparameters
    some = (names[3], names[0], names[-1])
    full = c.model.restricted_curvature(c.theta, names=names, log_scale=c.log_scale)
    part = c.model.restricted_curvature(c.theta, names=some, log_scale=c.log_scale & set(some))
    at = [names.index(h) for h in some]
    assert np.allclose(part.hessian, full.hessian[np.ix_(at, at)], rtol=1e-9, atol=1e-12)
    beta = c.model.gls(c.theta)
    jf = c.model.posterior_tangents(c.theta, beta=beta, targets=c.targets, names=names, log_scale=c.log_scale)
    jp = c.model.posterior_tangents(c.theta, beta=beta, targets=c.targets, names=some, log_scale=c.log_scale & set(some))
    assert np.allclose(jp.mean_jacobian, jf.mean_jacobian[:, at]) and np.allclose(jp.cov_jacobian, jf.cov_jacobian[at])


def test_the_curvature_refuses_names_it_cannot_read() -> None:
    c = CASES["carried"]()
    names = c.model.hyperparameters
    for bad, scale in (((names[0], names[0]), frozenset()), (("nope",), frozenset()), ((names[0],), {names[1]})):
        with pytest.raises(ValueError):
            c.model.restricted_curvature(c.theta, names=bad, log_scale=frozenset(scale))
        with pytest.raises(ValueError):
            c.model.log_prior_curvature(c.theta, names=bad, log_scale=frozenset(scale))
        with pytest.raises(ValueError):
            c.model.posterior_tangents(c.theta, beta=c.model.gls(c.theta), targets=c.targets, names=bad,
                                       log_scale=frozenset(scale))


@pytest.mark.parametrize("case", ["offsets-CarryAll", "nested-CarryAll"])
def test_the_log_prior_s_hessian_is_its_gradient_s_differences(case: str) -> None:
    """The offsets' normal prior and a hyperprior's, together: an exchangeable log-normal group over two spreads."""
    c = CASES[case]()
    group = ExchangeableLogNormal(name="g", spreads=("arm_sd", "draw_sd" if "nested" in case else "venue_sd"),
                                  tau=0.6)
    model = ExactGaussian.of(design=c.model.design, observed=c.model.observed, y=c.model.y, noise=c.model.noise,
                             folding=CarryAll(), hyperpriors=(group,))
    names = model.hyperparameters
    for log_scale in (c.log_scale, frozenset(group.spreads)):
        got = model.log_prior_curvature(c.theta, names=names, log_scale=log_scale)
        assert got.value == model.log_prior(c.theta).value
        assert np.allclose(got.gradient, _on_search(model.log_prior(c.theta).gradient, c.theta, names, log_scale))
        want = differenced(lambda t: _on_search(model.log_prior(t).gradient, t, names, log_scale), c.theta,
                           names=names, log_scale=log_scale)
        assert np.abs(got.hessian - want).max() < 1e-7 * max(1.0, np.abs(want).max())


def test_one_factorization_gives_the_value_and_the_posterior() -> None:
    c = CASES["folded+normal"]()
    beta = c.model.gls(c.theta)
    got = c.model.restricted_posterior(c.theta, beta=beta, targets=c.targets)
    mean, cov = c.model.posterior(c.theta, beta=beta, targets=c.targets)
    assert isinstance(got, RestrictedPosterior) and got.value == c.model.restricted(c.theta)
    assert np.array_equal(got.mean, mean) and np.array_equal(got.cov, cov)


def test_the_digest_is_the_model_s() -> None:
    """Equal for a model built twice from the same parts; different when a response, the noise or a hyperprior
    differs."""
    a, _ = exact._simulated()
    b, _ = exact._simulated()
    assert a.digest() == b.digest()
    fields = dict(design=a.design, observed=a.observed, noise=a.noise, folding=FoldCheapest())
    moved = ExactGaussian.of(**fields, y=a.y + np.eye(len(a.y))[0] * 1e-9, hyperpriors=())
    held = ExactGaussian.of(**fields, y=a.y, hyperpriors=(ExchangeableLogNormal(name="g", spreads=("arm_sd",),
                                                                               tau=1.0),))
    assert len({a.digest(), moved.digest(), held.digest()}) == 3
