"""The exact gradient of the restricted log-likelihood and of the log prior (`ExactGaussian.restricted_gradient`,
`log_prior`), checked against central finite differences
of the values they come with.

Finite differences live here only: `fit_reml` had them until this gradient. Each derivative is checked on the scale
`fit_reml` searches a name on, its own or its log (where the derivative is multiplied by the value), by Richardson's
extrapolation of two central differences, whose error is of the step's fourth power: at a step of 1e-3 of the name's
size that leaves the values' own rounding, and the comparison is held to `TOLERANCE`.

Every design is built through the production constructors, and between them they hold every piece with a
hyperparameter: each spread rule (`Spread`, `GroupedSpread`, `Loading`), each scale (`FinitePoolScale`,
`PowerScale`), each kernel in its hyperparameters and in its coordinates (a shifted part's offsets under
`SquaredExponential`, `Exponential` and `FinitePoolNesting`), each noise (`KnownVariance`, `VarianceFunction`,
`GaussianMixture` with a tied and an untied component), a folded factor, an orthogonal one, normal-prior and
flat-prior fixed columns and none."""
from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest

from epistemetry.models.declarations import (
    AbsentLevel, Categorical, Declarations, Factor, FinitePoolScale, FixedEffect, Flat, GroupedSpread, Intercept,
    Loading, Ordered, Orthogonal, Part, PerRow, PowerScale, Raw, ScaledSpread, ShiftedPart, Spread,
)
from epistemetry.models.kernels import Exponential, FinitePoolNesting, Identity, Log2, SquaredExponential
from epistemetry.models.lgm import (
    CarryAll, CompiledFactor, Design, ExactGaussian, FoldCheapest, RestrictedGradient, fit_reml,
)
from epistemetry.models.hyperpriors import LogPrior
from epistemetry.models.likelihoods import Components, GaussianMixture, KnownVariance, VarianceFunction
from tests import conftest
from tests import test_models_exact as exact
from tests import test_models_loading as loading
from tests import test_models_mixture as mixture
from tests import test_models_offsets as offsets
from tests import test_models_orthogonal as orthogonal

#: How far the exact gradient may sit from the extrapolated central difference: this much of the larger of 1 and the
#: derivative's size. The worst case here is 7e-8 (measured at the build, 2026-11-09: the values' rounding over the
#: step), so a wrong term, which moves a derivative by a share of itself, cannot hide under it.
TOLERANCE = 1e-6
STEP = 1e-3


def central_differences(value: Callable[[Mapping[str, float]], float], theta: Mapping[str, float], *,
                        log_scale: frozenset[str]) -> dict[str, float]:
    """`value`'s derivative in each name of `theta`, on the log of those in `log_scale`: Richardson's extrapolation
    (4 D(h) - D(2h)) / 3 of the central differences at steps `STEP` and twice it, a step on the log scale and, off
    it, a share of the name's own size (`STEP` itself at zero)."""
    out = {}
    for name, at in theta.items():
        on_log = name in log_scale
        h = STEP if on_log or at == 0.0 else STEP * abs(at)
        differences = []
        for step in (h, 2 * h):
            up, down = ((at * math.exp(d) if on_log else at + d) for d in (step, -step))
            differences.append((value({**theta, name: up}) - value({**theta, name: down})) / (2 * step))
        out[name] = (4 * differences[0] - differences[1]) / 3
    return out


def on_search_scale(gradient: Mapping[str, float], theta: Mapping[str, float], *,
                    log_scale: frozenset[str]) -> dict[str, float]:
    """`gradient` as `fit_reml` reads it: a name on the log scale has its derivative times its value."""
    return {name: d * theta[name] if name in log_scale else d for name, d in gradient.items()}


def assert_gradient(model: ExactGaussian, theta: Mapping[str, float], *, log_scale: frozenset[str]) -> None:
    """The restricted log-likelihood's and the log prior's exact gradients at `theta` are their values' central
    differences, name by name, and the values beside them are `restricted`'s and the prior's own."""
    got = model.restricted_gradient(theta)
    assert isinstance(got, RestrictedGradient) and got.value == model.restricted(theta)
    assert set(got.gradient) == set(model.hyperparameters)
    want = central_differences(model.restricted, theta, log_scale=log_scale)
    ours = on_search_scale(got.gradient, theta, log_scale=log_scale)
    worst = {name: abs(ours[name] - want[name]) / max(1.0, abs(want[name])) for name in theta}
    assert max(worst.values()) < TOLERANCE, {n: (ours[n], want[n]) for n, w in worst.items() if w >= TOLERANCE}
    prior = model.log_prior(theta)
    assert isinstance(prior, LogPrior) and set(prior.gradient) == set(model.hyperparameters)
    want = central_differences(lambda t: model.log_prior(t).value, theta, log_scale=log_scale)
    ours = on_search_scale(prior.gradient, theta, log_scale=log_scale)
    assert all(ours[n] == pytest.approx(want[n], rel=TOLERANCE, abs=TOLERANCE) for n in theta), (ours, want)


def positive(theta: Mapping[str, float]) -> frozenset[str]:
    """The names `fit_reml` could search on the log scale: those positive at `theta`."""
    return frozenset(name for name, at in theta.items() if at > 0)


SCALES = [frozenset[str](), None]       # every name on its own scale, or every positive one on its log


def _log_scale(theta: Mapping[str, float], scale: frozenset[str] | None) -> frozenset[str]:
    return positive(theta) if scale is None else scale


# -- kernels, spreads and fixed columns -------------------------------------------------------------------------------

@pytest.mark.parametrize("scale", SCALES, ids=["own", "log"])
@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()], ids=["carried", "folded"])
@pytest.mark.parametrize("normal", [False, True], ids=["flat", "flat+normal"])
def test_spreads_and_kernel_lengths(folding: CarryAll | FoldCheapest, normal: bool,
                                    scale: frozenset[str] | None) -> None:
    """`Spread`s, a `SquaredExponential` length two factors share and an `Exponential` one, with a flat-prior
    intercept and (normal) a normal-prior column: carried as latent cells, and with the seed draw folded."""
    model, _ = exact._model(draw=True, normal=normal, folding=folding)
    theta = exact.THETAS[True]
    assert_gradient(model, theta, log_scale=_log_scale(theta, scale))


def test_a_folded_draw_in_noise_blocks() -> None:
    """The wide design's seed draw is folded into the noise by the cheapest folding, its blocks one per venue and
    seed: its spread and its length are read through the blocks."""
    model = exact._wide(draw=True)
    assert "draw" in model.folded and len(model.blocks) > 1
    theta = exact.THETAS[True]
    assert_gradient(model, theta, log_scale=positive(theta))
    got = model.restricted_gradient(theta).gradient
    assert got["draw_sd"] != 0.0 and got["draw_length"] != 0.0


@pytest.mark.parametrize("scale", SCALES, ids=["own", "log"])
def test_grouped_spreads(scale: frozenset[str] | None) -> None:
    """A `GroupedSpread` by arm and one by size, so two cells read one factor at different spreads."""
    model, theta = exact._grouped()
    assert_gradient(model, theta, log_scale=_log_scale(theta, scale))


@pytest.mark.parametrize("folding", [CarryAll(), exact._FoldTheDraw()], ids=["carried", "folded"])
@pytest.mark.parametrize("scale, kernel, draw", exact.SCALES, ids=["finite-pool", "power"])
def test_scaled_spreads(scale: FinitePoolScale | PowerScale, kernel: FinitePoolNesting | Exponential,
                        draw: dict[str, float], folding: CarryAll | exact._FoldTheDraw) -> None:
    """A `ScaledSpread`: under `FinitePoolScale` with the `FinitePoolNesting` kernel (neither has a hyperparameter:
    the spread's derivative carries the weight), and under `PowerScale`, whose exponent is one."""
    model, _ = exact._scaled(scale, kernel, folding)
    theta = {**exact.THETA, **draw}
    assert_gradient(model, theta, log_scale=positive(theta) - {"draw_exponent"})


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()], ids=["carried", "folded"])
def test_loadings_of_either_sign(folding: CarryAll | FoldCheapest) -> None:
    """A `Loading` per instrument, one negative, under a flat-prior column per instrument."""
    theta = {"lambda[a]": 0.7, "lambda[b]": -1.3, "lambda[c]": 0.2}
    design = Design.of(loading._declarations(Loading(by="instrument", names=loading._names("lambda"))),
                       loading._units())
    rng = np.random.default_rng(5)
    model = ExactGaussian.of(design=design, observed=np.arange(design.units), y=rng.normal(size=design.units),
                             noise=KnownVariance(values=rng.uniform(0.2, 0.6, design.units)), folding=folding,
                              hyperpriors=())
    assert_gradient(model, theta, log_scale=frozenset())


@pytest.mark.parametrize("folding", [CarryAll(), orthogonal.FoldThese(names=frozenset({"a:b"}))],
                         ids=["carried", "folded"])
def test_an_orthogonal_factor_and_no_fixed_columns(folding: CarryAll | orthogonal.FoldThese) -> None:
    """An orthogonal factor's correlation is a constant (gain times Pi), so only its spread has a derivative; the
    design has no fixed column, so there is no REML term."""
    rows = [{k: v for k, v in r.items() if k != "item"} | {"seed": str(k)}
            for k, r in enumerate(orthogonal.unbalanced(2))]
    d = orthogonal.design(("a", "b", "seed"),
                          (orthogonal.main("a"), orthogonal.main("b"),
                           orthogonal.joint("a:b", "a", "b", centering=Orthogonal(weights=PerRow())),
                           orthogonal.main("seed")), rows)
    theta = {"a_sd": 0.4, "b_sd": 0.3, "a:b_sd": 0.7, "seed_sd": 0.2}
    n = len(rows)
    model = ExactGaussian.of(design=d, observed=np.arange(n), y=np.random.default_rng(5).normal(0.0, 1.0, n),
                             noise=KnownVariance(values=np.random.default_rng(4).uniform(0.01, 0.05, n)),
                             folding=folding, hyperpriors=())
    assert not len(model.flat)
    assert_gradient(model, theta, log_scale=positive(theta))


# -- shifted parts: the kernels in their coordinates ------------------------------------------------------------------

OFFSET_THETA = {**offsets.THETA, "shift_sd": 0.8, "shift[venue=v1]": -0.4, "shift[venue=v2]": 0.6,
                "shift[venue=v3]": 0.25}


@pytest.mark.parametrize("scale", SCALES, ids=["own", "log"])
@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()], ids=["carried", "folded"])
def test_offsets_move_squared_exponential_and_exponential_kernels(folding: CarryAll | FoldCheapest,
                                                                 scale: frozenset[str] | None) -> None:
    """One family of offsets under three factors, two `SquaredExponential` and one `Exponential`: the kernels in their
    coordinates, and the offsets' prior in the offsets and in its sd."""
    design = Design.of(offsets._declarations(shifted=True, coordinate=Log2()), offsets.units(offsets.ROWS))
    model = offsets._model(design, np.arange(len(offsets.ROWS)), folding=folding)
    assert_gradient(model, OFFSET_THETA, log_scale=_log_scale(OFFSET_THETA, scale))
    got = model.restricted_gradient(OFFSET_THETA).gradient
    assert all(got[o] != 0.0 for o in offsets.OFFSETS) and got["shift_sd"] == 0.0     # the sd is the prior's alone
    assert model.log_prior(OFFSET_THETA).gradient["shift_sd"] != 0.0


def _nested_draws(folding: CarryAll | exact._FoldTheDraw) -> ExactGaussian:
    """A seed draw nested in size (`FinitePoolNesting` under `FinitePoolScale`), each venue's sizes moved by its
    offset, over an arm's curve."""
    size = ShiftedPart(attribute="size", kernel=FinitePoolNesting(pool=200.0), by="venue", offsets="shift",
                       prior="shift_sd")
    d = Declarations(
        attributes=(exact.cat("arm"), exact.cat("venue"), exact.cat("seed"), exact.SIZE), implications=(), nestings=(),
        factors=(Factor(name="arm", parts=(Part(attribute="arm", kernel=Identity()),
                                           Part(attribute="size", kernel=SquaredExponential(length="size_length"))),
                        spread=Spread(name="arm_sd"), centering=Raw()),
                 Factor(name="draw", parts=(Part(attribute="seed", kernel=Identity()), size),
                        spread=ScaledSpread(spread=Spread(name="draw_sd"),
                                            scale=FinitePoolScale(attribute="size", pool=200.0)), centering=Raw())),
        fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),), covariates=())
    rows = offsets.ROWS
    return ExactGaussian.of(design=Design.of(d, offsets.units(rows)), observed=np.arange(len(rows)),
                            y=np.random.default_rng(3).normal(0.4, 0.2, len(rows)),
                            noise=KnownVariance(values=np.random.default_rng(5).uniform(0.001, 0.004, len(rows))),
                            folding=folding, hyperpriors=())


@pytest.mark.parametrize("folding", [CarryAll(), exact._FoldTheDraw()], ids=["carried", "folded"])
def test_offsets_move_a_finite_pool_nesting_kernel(folding: CarryAll | exact._FoldTheDraw) -> None:
    """The nesting kernel is not stationary: each of a pair's two coordinates has its own derivative."""
    model = _nested_draws(folding)
    theta = {"arm_sd": 0.3, "size_length": 1.6, "draw_sd": 0.12, "shift_sd": 0.8, "shift[venue=v1]": -0.4,
             "shift[venue=v2]": 0.6, "shift[venue=v3]": 0.25}
    assert_gradient(model, theta, log_scale=frozenset({"arm_sd", "size_length", "draw_sd", "shift_sd"}))
    assert all(model.restricted_gradient(theta).gradient[o] != 0.0 for o in offsets.OFFSETS)


def test_an_offset_no_observation_reads_has_no_slope() -> None:
    """v3 is held by targets only: the likelihood and the prior are flat in its offset, and the gradient is exactly
    zero there, so the search leaves it where it starts."""
    design = Design.of(offsets._declarations(shifted=True, coordinate=Log2()), offsets.units(offsets.ROWS))
    observed = np.array([u for u, r in enumerate(offsets.ROWS) if r["venue"] != "v3"])
    model = offsets._model(design, observed, folding=FoldCheapest())
    assert_gradient(model, OFFSET_THETA, log_scale=positive(OFFSET_THETA))
    unread = "shift[venue=v3]"
    assert model.restricted_gradient(OFFSET_THETA).gradient[unread] == 0.0
    assert model.log_prior(OFFSET_THETA).gradient[unread] == 0.0
    names = model.hyperparameters
    fit = fit_reml(model, start=OFFSET_THETA, lower={h: -4.0 if h in offsets.OFFSETS else 1e-2 for h in names},
                   upper={h: 4.0 for h in names}, log_scale=frozenset(names) - set(offsets.OFFSETS),
                   max_iterations=20)
    assert fit.theta[unread] == OFFSET_THETA[unread]


# -- noises -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()], ids=["carried", "folded"])
def test_a_variance_function_s_hyperparameters(folding: CarryAll | FoldCheapest) -> None:
    model, _ = exact._model(draw=True, normal=False, folding=folding, noise=exact._bump_noise())
    theta = {**exact.THETAS[True], "floor": 0.01, "peak": 0.06}
    assert_gradient(model, theta, log_scale=positive(theta))


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()], ids=["carried", "folded"])
@pytest.mark.parametrize("kind", ["location", "scale"])
def test_a_mixture_s_hyperparameters_at_its_held_responsibilities(kind: str, folding: CarryAll | FoldCheapest) -> None:
    """The effective variance and the bound, both at the responsibilities the noise holds: a tied component with an
    untied one at a location of its own (which some observations lack), and two tied ones."""
    noise = mixture._mixture(kind)
    model, _ = mixture._exact(noise, folding=folding)
    theta = mixture._theta(noise)
    assert_gradient(model, theta, log_scale=positive(theta))
    assert all(model.restricted_gradient(theta).gradient[h] != 0.0 for h in noise.hyperparameters)


def test_a_noise_s_derivatives_are_its_values() -> None:
    """Each noise's `variance_gradient` and `bound_gradient` against central differences of `variance` and `bound`."""
    y = np.random.default_rng(3).normal(0.4, 0.2, mixture.M)
    for noise, theta in ((mixture._mixture("location"), mixture.NOISE_THETA),
                         (mixture._mixture("scale"), mixture.NOISE_THETA),
                         (exact._bump_noise(), {"floor": 0.01, "peak": 0.06})):
        nt = {h: theta[h] for h in noise.hyperparameters}
        got_variance, got_bound = noise.variance_gradient(nt), noise.bound_gradient(nt, y=y)
        assert set(got_variance) == set(got_bound) == set(nt)
        on_log = frozenset(nt)                               # every one is positive: differenced on its log
        want_bound = central_differences(functools.partial(noise.bound, y=y), nt, log_scale=on_log)
        ours = on_search_scale(got_bound, nt, log_scale=on_log)
        for h in nt:
            up, down = nt[h] * math.exp(1e-5), nt[h] * math.exp(-1e-5)
            want = (noise.variance({**nt, h: up}) - noise.variance({**nt, h: down})) / (up - down)
            assert np.allclose(got_variance[h], want, rtol=1e-7, atol=1e-12)
            assert ours[h] == pytest.approx(want_bound[h], rel=TOLERANCE, abs=TOLERANCE)
    known = KnownVariance(values=np.full(3, 0.1))
    assert known.variance_gradient({}) == {} and known.bound_gradient({}, y=np.zeros(3)) == {}


def test_a_jacobian_names_exactly_its_noise_s_hyperparameters() -> None:
    cov = {"x": np.zeros(2)}
    with pytest.raises(ValueError, match="names exactly its hyperparameters"):
        VarianceFunction(hyperparameters=("s",), covariates=cov, function=lambda t, c: np.full(2, t["s"] ** 2),
                         jacobian=lambda t, c: {}).variance_gradient({"s": 1.0})
    with pytest.raises(ValueError, match="one finite derivative per observation"):
        VarianceFunction(hyperparameters=("s",), covariates=cov, function=lambda t, c: np.full(2, t["s"] ** 2),
                         jacobian=lambda t, c: {"s": np.zeros(3)}).variance_gradient({"s": 1.0})
    noise = mixture._mixture("scale", m=4, seed=2)
    nt = {h: mixture.NOISE_THETA[h] for h in noise.hyperparameters}
    with pytest.raises(ValueError, match="names exactly its hyperparameters"):
        dataclasses.replace(noise, jacobian=lambda t, c: {}).variance_gradient(nt)

    def short(t: Mapping[str, float], c: Mapping[str, np.ndarray]) -> dict[str, Components]:
        zero = np.zeros((3, 2))
        return {h: Components(log_weight=zero, location=zero, variance=zero) for h in t}

    with pytest.raises(ValueError, match="jacobian's components need shape"):
        dataclasses.replace(noise, jacobian=short).bound_gradient(nt, y=np.zeros(4))


# -- bounds -----------------------------------------------------------------------------------------------------------

def test_a_spread_at_zero_has_the_gradient_of_the_singular_prior() -> None:
    """A spread at 0, its box's edge: C is singular and its root the symmetric one, and the gradient is still the
    value's. A plain spread's own derivative there is exactly zero (the covariance is its square), and a loading's,
    which may cross zero, is its central difference."""
    model, _ = exact._model(draw=True, normal=True, folding=CarryAll())
    theta = {**exact.THETAS[True], "draw_sd": 0.0}
    got = model.restricted_gradient(theta)
    assert got.gradient["draw_sd"] == 0.0 and got.gradient["draw_length"] == 0.0
    rest = {k: v for k, v in theta.items() if k != "draw_sd"}
    want = central_differences(lambda t: model.restricted({**t, "draw_sd": 0.0}), rest, log_scale=frozenset())
    assert all(got.gradient[n] == pytest.approx(want[n], rel=TOLERANCE, abs=TOLERANCE) for n in rest)

    design = Design.of(loading._declarations(Loading(by="instrument", names=loading._names("lambda"))),
                       loading._units())
    rng = np.random.default_rng(5)
    signed = ExactGaussian.of(design=design, observed=np.arange(design.units), y=rng.normal(size=design.units),
                              noise=KnownVariance(values=rng.uniform(0.2, 0.6, design.units)), folding=CarryAll(),
                               hyperpriors=())
    at_zero = {"lambda[a]": 0.7, "lambda[b]": 0.0, "lambda[c]": 0.2}
    assert_gradient(signed, at_zero, log_scale=frozenset())
    assert signed.restricted_gradient(at_zero).gradient["lambda[b]"] != 0.0


def test_the_fit_holds_a_hyperparameter_at_its_bound() -> None:
    """A search whose optimum presses a spread against its lower bound stops there: the gradient at the bound points
    out of the box (whatever its size), every other name's is zero to the optimizer's tolerance, and L-BFGS-B says it
    converged."""
    model, truth = exact._simulated()
    start = {"arm_sd": 0.1, "venue_sd": 0.1, "interaction_sd": 0.1, "size_length": 1.0}
    lower = {"arm_sd": 1e-3, "venue_sd": 1e-3, "interaction_sd": 0.2, "size_length": 0.3}
    upper = {"arm_sd": 2.0, "venue_sd": 2.0, "interaction_sd": 2.0, "size_length": 10.0}
    fit = fit_reml(model, start=start, lower=lower, upper=upper, log_scale=frozenset(start), max_iterations=200)
    assert fit.converged and fit.theta["interaction_sd"] == pytest.approx(lower["interaction_sd"], rel=1e-12)
    got = on_search_scale(model.restricted_gradient(fit.theta).gradient, fit.theta, log_scale=frozenset(start))
    assert got["interaction_sd"] < -1.0
    free = [n for n in start if n != "interaction_sd"]
    assert all(abs(got[n]) < 1e-3 for n in free), got
    want = central_differences(model.restricted, fit.theta, log_scale=frozenset(start))
    assert all(got[n] == pytest.approx(want[n], rel=TOLERANCE, abs=TOLERANCE) for n in start)


# -- the pieces -------------------------------------------------------------------------------------------------------

def _first(factors: tuple[CompiledFactor, ...], name: str) -> CompiledFactor:
    (f,) = [f for f in factors if f.name == name]
    return f


@pytest.mark.parametrize("kernel, theta", [
    (SquaredExponential(length="l"), {"l": 1.3}), (Exponential(length="l"), {"l": 0.7}),
    (FinitePoolNesting(pool=200.0), {}), (Identity(), {})], ids=["se", "exponential", "nesting", "identity"])
def test_a_kernel_s_derivatives_are_its_pairs(kernel: SquaredExponential | Exponential | FinitePoolNesting | Identity,
                                             theta: dict[str, float]) -> None:
    """In each hyperparameter and in each of a pair's two values, at distinct values; zero at a held-apart level
    (NaN); and at equal values (a kink, for the kernels that have one) both are exactly zero."""
    a = np.array([0.5, 2.0, 3.25, 1.0, 4.5])
    b = np.array([1.5, 0.25, 3.0, 4.0, 2.5])
    got = kernel.pair_gradients(a, b, theta=theta)
    assert set(got.hyperparameters) == set(kernel.hyperparameters)
    h = 1e-5
    for name in theta:
        want = (kernel.pairs(a, b, theta={**theta, name: theta[name] + h})
                - kernel.pairs(a, b, theta={**theta, name: theta[name] - h})) / (2 * h)
        assert np.allclose(got.hyperparameters[name], want, rtol=1e-7, atol=1e-10)
    first = (kernel.pairs(a + h, b, theta=theta) - kernel.pairs(a - h, b, theta=theta)) / (2 * h)
    second = (kernel.pairs(a, b + h, theta=theta) - kernel.pairs(a, b - h, theta=theta)) / (2 * h)
    assert np.allclose(got.first, first, rtol=1e-7, atol=1e-10)
    assert np.allclose(got.second, second, rtol=1e-7, atol=1e-10)
    if not isinstance(kernel, Identity):            # an identity reads codes, and has no held-apart level
        apart = kernel.pair_gradients(np.array([math.nan, 1.0, math.nan]), np.array([1.0, math.nan, math.nan]),
                                      theta=theta)
        assert not np.any(apart.first) and not np.any(apart.second)
        assert all(not np.any(d) for d in apart.hyperparameters.values())
    same = kernel.pair_gradients(a, a, theta=theta)
    assert not np.any(same.first) and not np.any(same.second)
    # Under shape checking (pytest --shapecheck, as CI runs) the annotation's `p` refuses the second side before the
    # method's own check, which is the refusal without it
    refusal: type[Exception]
    if conftest.SHAPE_CHECKING_OFF is None:
        from jaxtyping import TypeCheckError
        refusal, why = TypeCheckError, "'b'"
    else:
        refusal, why = ValueError, "two values per pair"
    with pytest.raises(refusal, match=why):
        kernel.pair_gradients(a, b[:3], theta=theta)


def test_a_power_scale_s_derivative_is_its_weight_s() -> None:
    scale = PowerScale(attribute="size", exponent="g", at=3.0)
    at = np.array([1.0, 3.0, 5.0, 6.5])
    h = 1e-6
    want = (scale.weight(at, theta={"g": 0.7 + h}) - scale.weight(at, theta={"g": 0.7 - h})) / (2 * h)
    assert np.allclose(scale.weight_gradient(at, theta={"g": 0.7})["g"], want, rtol=1e-8)
    assert FinitePoolScale(attribute="size", pool=200.0).weight_gradient(at, theta={}) == {}


def test_a_factor_s_pullback_names_every_hyperparameter_it_reads() -> None:
    """Zero for one the quantity does not move through (here every derivative is asked at zero weight)."""
    design = Design.of(offsets._declarations(shifted=True, coordinate=Log2()), offsets.units(offsets.ROWS))
    f = _first(design.factors, "interaction")
    none = np.zeros(0, dtype=np.int64)
    got = f.pullback(OFFSET_THETA, readings=np.zeros(len(f.level_of)), level_a=none, level_b=none,
                     correlation=np.zeros(0))
    assert got == dict.fromkeys(f.hyperparameters, 0.0)


# -- the fit ----------------------------------------------------------------------------------------------------------

def test_the_fit_s_objective_is_flat_where_it_stops_inside_the_box() -> None:
    """At a converged fit strictly inside its box, the objective's exact gradient (the restricted log-likelihood's
    plus the prior's, on the search's scale) is zero to the optimizer's tolerance: the planted shift's curves."""
    model = offsets._curves()
    v1, v2 = "shift[venue=v1]", "shift[venue=v2]"
    start = {"curve_sd": 0.3, "length": 1.0, "shift_sd": 1.0, v1: 0.0, v2: 0.0}
    lower = {"curve_sd": 1e-3, "length": 0.1, "shift_sd": 1e-2, v1: -4.0, v2: -4.0}
    upper = {"curve_sd": 10.0, "length": 10.0, "shift_sd": 10.0, v1: 4.0, v2: 4.0}
    log_scale = frozenset({"curve_sd", "length", "shift_sd"})
    fit = fit_reml(model, start=start, lower=lower, upper=upper, log_scale=log_scale, max_iterations=500)
    assert fit.converged and all(lower[n] < fit.theta[n] < upper[n] for n in start)
    likelihood = on_search_scale(model.restricted_gradient(fit.theta).gradient, fit.theta, log_scale=log_scale)
    prior = on_search_scale(model.log_prior(fit.theta).gradient, fit.theta, log_scale=log_scale)
    assert all(abs(likelihood[n] + prior[n]) < 1e-3 for n in start), (likelihood, prior)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _NormalOnLog:
    """A consumer's hyperprior of its own on one spread: a normal on its log."""

    spread: str
    at: float
    sd: float

    @property
    def name(self) -> str:
        return self.spread

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.spread,)

    @property
    def log_scale(self) -> frozenset[str]:
        return frozenset({self.spread})

    def log_prior(self, theta: Mapping[str, float]) -> LogPrior:
        z = (math.log(theta[self.spread]) - self.at) / self.sd
        return LogPrior(value=-0.5 * z ** 2, gradient={self.spread: -z / (self.sd * theta[self.spread])})

    def log_prior_hessian(self, theta: Mapping[str, float]) -> np.ndarray:
        s = theta[self.spread]
        z = (math.log(s) - self.at) / self.sd
        return np.array([[(z * self.sd - 1.0) / (self.sd * s) ** 2]])

    def placed(self, theta: Mapping[str, float], *, members: Sequence[str]) -> dict[str, float]:
        return dict.fromkeys(members, math.exp(self.at))


def test_a_hyperprior_is_maximized_with_its_gradient() -> None:
    """The fit reads a hyperprior's density and gradient through the model's `log_prior`: a tight prior holds its
    spread where a loose one lets the likelihood take it, and the fit reports the prior's value."""
    base, _ = exact._simulated()
    start = {"arm_sd": 0.1, "venue_sd": 0.1, "interaction_sd": 0.1, "size_length": 1.0}
    lower = {"arm_sd": 1e-3, "venue_sd": 1e-3, "interaction_sd": 1e-4, "size_length": 0.3}
    upper = {"arm_sd": 2.0, "venue_sd": 2.0, "interaction_sd": 2.0, "size_length": 10.0}
    free = fit_reml(base, start=start, lower=lower, upper=upper, log_scale=frozenset(start), max_iterations=200)
    held, _ = exact._simulated(hyperpriors=(_NormalOnLog(spread="arm_sd", at=math.log(1.0), sd=0.01),))
    assert_gradient(held, start, log_scale=frozenset(start))
    fit = fit_reml(held, start=start, lower=lower, upper=upper, log_scale=frozenset(start), max_iterations=200)
    assert fit.converged and fit.theta["arm_sd"] == pytest.approx(1.0, rel=0.05)
    assert free.theta["arm_sd"] < 0.5
    assert fit.log_prior == held.log_prior(fit.theta).value and fit.reml == held.restricted(fit.theta)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HalfAGradient(_NormalOnLog):
    """A hyperprior whose gradient names a hyperparameter it does not read."""

    def log_prior(self, theta: Mapping[str, float]) -> LogPrior:
        return LogPrior(value=0.0, gradient={"venue_sd": 0.0})


def test_the_model_refuses_a_hyperprior_gradient_that_does_not_name_its_hyperparameters() -> None:
    model, truth = exact._simulated(hyperpriors=(_HalfAGradient(spread="arm_sd", at=0.0, sd=1.0),))
    with pytest.raises(ValueError, match="gradient must name exactly its hyperparameters"):
        model.log_prior(truth)
