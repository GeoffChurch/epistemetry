"""The Laplace posterior over an exact model's hyperparameters, kept online (`hyperposterior.LaplaceHyperposterior`).

A small history with a factor only the targets read (`fresh`: its spread additive, its part of the targets' covariance
s^2 K exactly) and venues whose sizes are shifted by an offset, one venue only the targets hold (its offset unread, at
its own normal prior). Checked: the coordinates' split; log p(x | H)'s and the results' gradient and Hessian against
their values' differences; the expansion's targets' posterior exact in the additive spread and first order in the
rest; and the update: with no results it is the history's mode, with results it moves and is trusted inside the
region, and results that pull past the region refit at its edge, or stop there untrusted with no refit left. Under a
seed tail the update alternates Newton with variational EM's E-step: an outlying result is read as the wide component
and barely moves the mode, the mode is the loop's fixed point, and the targets' posterior reads the results at their
responsibilities. Warm starts: results appended to those already read, and observations appended to the history, are
absorbed from the last mode (and its responsibilities) and agree with a fit from the start."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.models.declarations import (
    Categorical, Declarations, Factor, FixedEffect, Flat, Intercept, NotApplicable, Observation, Part, Raw,
    ShiftedPart, Spread,
)
from epistemetry.models.hyperposterior import Coordinates, LaplaceHyperposterior, Mode, TrustRegion
from epistemetry.models.hyperpriors import ExchangeableLogNormal
from epistemetry.models.kernels import Identity, SquaredExponential
from epistemetry.models.lgm import Design, ExactGaussian, FoldCheapest, fit_reml
from epistemetry.models.likelihoods import KnownVariance
from epistemetry.models.seed_tail import ContaminatedSeeds, EStep, GaussianSeeds, SeedTail, e_step, inflated
from tests import test_models_exact as exact

TRUTH = {"arm_sd": 0.3, "venue_sd": 0.2, "interaction_sd": 0.08, "size_length": 1.6, "fresh_sd": 0.25,
         "shift_sd": 0.5, "shift[venue=v1]": 0.2, "shift[venue=v2]": -0.3, "shift[venue=v3]": 0.1}
LOWER = {"arm_sd": 0.02, "venue_sd": 0.02, "interaction_sd": 0.005, "size_length": 0.3, "fresh_sd": 0.01,
         "shift_sd": 0.5, "shift[venue=v1]": -2.0, "shift[venue=v2]": -2.0, "shift[venue=v3]": -2.0}
UPPER = {**{h: 3.0 for h in LOWER}, "shift_sd": 0.5, "size_length": 8.0}
LOG = frozenset({"arm_sd", "venue_sd", "interaction_sd", "size_length", "fresh_sd"})
TRUST = TrustRegion(drift_sd=2.0, max_refits=3, tolerance=1e-6, max_steps=50, max_step=1.0)
FLOOR = 1e-6
GAUSS = GaussianSeeds()
TAIL = ContaminatedSeeds(wide=0.05, scale=10.0)
LOOP = EStep(passes=50, tolerance=1e-9)


def _declarations() -> Declarations:
    shifted = ShiftedPart(attribute="size", kernel=SquaredExponential(length="size_length"), by="venue",
                          offsets="shift", prior="shift_sd")
    d = Declarations(
        attributes=(exact.cat("arm"), exact.cat("venue"), Categorical(name="fresh", absent=NotApplicable()), exact.SIZE), implications=(),
        nestings=(),
        factors=(Factor(name="arm", parts=(Part(attribute="arm", kernel=Identity()), shifted),
                        spread=Spread(name="arm_sd"), centering=Raw()),
                 Factor(name="venue", parts=(Part(attribute="venue", kernel=Identity()),),
                        spread=Spread(name="venue_sd"), centering=Raw()),
                 Factor(name="interaction", parts=(Part(attribute="arm", kernel=Identity()),
                                                   Part(attribute="venue", kernel=Identity()), shifted),
                        spread=Spread(name="interaction_sd"), centering=Raw()),
                 Factor(name="fresh", parts=(Part(attribute="fresh", kernel=Identity()),),
                        spread=Spread(name="fresh_sd"), centering=Raw())),
        fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),), covariates=())
    return d


HISTORY = [{"arm": a, "venue": v, "size": z} for a in "abcde" for v in ("v1", "v2") for z in ("2", "8", "32")]
TARGETS = ([{"arm": a, "venue": "v1", "size": "16", "fresh": f} for a, f in zip("abc", "xyx", strict=True)]
           + [{"arm": a, "venue": "v3", "size": "8", "fresh": "y"} for a in "ad"])
#: Observations appended to the history: every arm at v1 and v2 at a size the history had not run.
GROWN = [{"arm": a, "venue": v, "size": "4"} for a in "abcde" for v in ("v1", "v2")]


def _exact(history: list[dict[str, str]], y: np.ndarray) -> tuple[ExactGaussian, np.ndarray]:
    design = Design.of(_declarations(), [Observation(levels=r, covariates={}) for r in history + TARGETS])
    n = len(history)
    model = ExactGaussian.of(design=design, observed=np.arange(n), y=y,
                             noise=KnownVariance(values=np.full(n, 0.03 ** 2)), folding=FoldCheapest(),
                             hyperpriors=(ExchangeableLogNormal(name="g", spreads=("venue_sd", "fresh_sd"), tau=1.0),))
    return model, np.arange(n, n + len(TARGETS))


def _history_y() -> np.ndarray:
    design = Design.of(_declarations(), [Observation(levels=r, covariates={}) for r in HISTORY + TARGETS])
    rng = np.random.default_rng(11)
    n = len(HISTORY)
    return 0.4 + rng.multivariate_normal(np.zeros(n), design.covariance(TRUTH)[:n, :n] + np.diag(np.full(n, 0.03 ** 2)))


def _model() -> tuple[ExactGaussian, np.ndarray]:
    """The history and its targets: arms a-e at venues v1, v2 over three sizes observed; the targets new sizes and
    venue v3, each at a level of `fresh`, which no observation records."""
    return _exact(HISTORY, _history_y())


def _grown_model() -> tuple[ExactGaussian, np.ndarray]:
    """The history with `GROWN` appended, their values drawn given the history's under the truth."""
    design = Design.of(_declarations(), [Observation(levels=r, covariates={}) for r in HISTORY + GROWN + TARGETS])
    n, k = len(HISTORY), len(GROWN)
    cov = design.covariance(TRUTH)[:n + k, :n + k] + np.diag(np.full(n + k, 0.03 ** 2))
    y = _history_y()
    gain = cov[n:, :n] @ np.linalg.inv(cov[:n, :n])
    mean = 0.4 + gain @ (y - 0.4)
    extra = np.random.default_rng(12).multivariate_normal(mean, cov[n:, n:] - gain @ cov[:n, n:])
    return _exact(HISTORY + GROWN, np.concatenate([y, extra]))


def _posterior(trust: TrustRegion = TRUST, tail: SeedTail = GAUSS) -> LaplaceHyperposterior:
    model, targets = _model()
    c = Coordinates.of(model, lower=LOWER, upper=UPPER, log_scale=LOG)
    return LaplaceHyperposterior(model, coordinates=c, targets=targets, point=TRUTH, trust=trust,
                                 precision_floor=FLOOR, tail=tail, loop=LOOP)


def test_the_coordinates_split_the_additive_spread_and_hold_the_pinned() -> None:
    model, _ = _model()
    c = Coordinates.of(model, lower=LOWER, upper=UPPER, log_scale=LOG)
    assert c.additive == ("fresh_sd",) and c.names[-1] == "fresh_sd"
    assert c.held == {"shift_sd": 0.5} and "shift_sd" not in c.names
    assert set(c.names) == set(model.hyperparameters) - {"shift_sd"}
    x = c.x_of(TRUTH)
    assert c.theta(x, additive_zero=False) == pytest.approx({**TRUTH, "shift_sd": 0.5})
    assert c.theta(x, additive_zero=True)["fresh_sd"] == 0.0
    assert c.inside(x) and not c.inside(c.upper + 1.0)
    with pytest.raises(ValueError, match="bound every"):
        Coordinates.of(model, lower={}, upper=UPPER, log_scale=LOG)
    with pytest.raises(ValueError, match="positive lower"):
        Coordinates.of(model, lower={**LOWER, "shift[venue=v1]": -1.0}, upper=UPPER, log_scale=LOG | {"shift[venue=v1]"})


def _differences(f, x: np.ndarray, step: float) -> np.ndarray:
    """Central differences, Richardson-extrapolated, of `f` (an array) in each coordinate of `x`."""
    out = []
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = step
        d = [(f(x + s * e) - f(x - s * e)) / (2 * s * step) for s in (1.0, 2.0)]
        out.append((4 * d[0] - d[1]) / 3)
    return np.stack(out, axis=-1)


def test_the_history_s_gradient_and_hessian_are_its_value_s_differences() -> None:
    """log p(x | H) with the unread offset's prior (v3's: only the targets hold it) and the hyperprior's."""
    post = _posterior()
    x = post.coordinates.x_of(TRUTH)
    value, gradient, hessian = post.log_history(x)
    assert np.allclose(gradient, _differences(lambda z: np.array(post.log_history(z)[0]), x, 1e-3), rtol=1e-6,
                       atol=1e-6)
    want = _differences(lambda z: post.log_history(z)[1], x, 1e-3)
    assert np.abs(hessian - (want + want.T) / 2).max() < 1e-6 * np.abs(want).max()
    unread = post.coordinates.names.index("shift[venue=v3]")
    assert gradient[unread] == pytest.approx(-TRUTH["shift[venue=v3]"] / 0.5 ** 2)


def _results(post: LaplaceHyperposterior, *, shift: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every target measured once at noise 0.02, at the history's posterior mean moved by `shift` sds of the target."""
    e = post.expansion
    mean, cov = e.targets(e.x)
    rows = np.eye(len(mean))
    values = mean + shift * np.sqrt(np.diag(cov) + 0.02 ** 2)
    return rows, np.eye(len(mean)) * 0.02 ** 2, values


def _given(post: LaplaceHyperposterior, *, shift: float) -> dict[str, np.ndarray]:
    """`_results` as `update`'s arguments, every result on the base component to start."""
    rows, noise, values = _results(post, shift=shift)
    return {"rows": rows, "noise": noise, "values": values, "responsibilities": np.zeros(len(values))}


def test_the_results_gradient_and_hessian_are_their_value_s_differences() -> None:
    post = _posterior()
    rows, noise, values = _results(post, shift=1.5)
    projected = post._projected(post.expansion, rows, noise, values)
    x = post.expansion.x + 0.05 * np.linspace(-1.0, 1.0, len(post.expansion.x))
    value, gradient, hessian = post.log_results(x, projected)
    assert np.allclose(gradient, _differences(lambda z: np.array(post.log_results(z, projected)[0]), x, 1e-4),
                       rtol=1e-6, atol=1e-7)
    want = _differences(lambda z: post.log_results(z, projected)[1], x, 1e-4)
    assert np.abs(hessian - (want + want.T) / 2).max() < 1e-6 * np.abs(want).max()


def test_the_expansion_s_targets_are_exact_in_the_additive_spread_and_first_order_in_the_rest() -> None:
    post = _posterior()
    c, e = post.coordinates, post.expansion
    fresh = c.names.index("fresh_sd")
    moved = e.x.copy()
    moved[fresh] += 0.7
    mean, cov = e.targets(moved)
    want_mean, want_cov = post.model.posterior(c.theta(moved, additive_zero=False), beta=e.beta, targets=post.targets)
    assert np.allclose(mean, want_mean, atol=1e-12) and np.allclose(cov, want_cov, atol=1e-12)
    errors = []
    for h in (1e-2, 2e-2):
        step = e.x + h * np.where(np.arange(len(e.x)) < c.linearized, 1.0, 0.0)
        m, k = e.targets(step)
        wm, wk = post.model.posterior(c.theta(step, additive_zero=False), beta=e.beta, targets=post.targets)
        errors.append(max(np.abs(m - wm).max(), np.abs(k - wk).max()))
    assert errors[1] / errors[0] == pytest.approx(4.0, rel=0.25)          # second order: the first is exact


def test_with_no_results_the_mode_is_the_history_s() -> None:
    """From the history's own mode (the fit's, with the hyperprior), no results leave it there, trusted."""
    model, targets = _model()
    c = Coordinates.of(model, lower=LOWER, upper=UPPER, log_scale=LOG)
    linear = [h for h in c.names[:c.linearized]]
    fit = fit_reml(model, start=TRUTH, lower=LOWER, upper=UPPER, log_scale=LOG, max_iterations=500)
    post = LaplaceHyperposterior(model, coordinates=c, targets=targets, point=fit.theta, trust=TRUST,
                                 precision_floor=FLOOR, tail=GAUSS, loop=LOOP)
    mode = post.update(rows=np.zeros((0, len(targets))), noise=np.zeros((0, 0)), values=np.zeros(0),
                       responsibilities=np.zeros(0))
    assert isinstance(mode, Mode) and mode.trusted and mode.refits == 0
    unread = c.names.index("shift[venue=v3]")       # the fit leaves it where it starts; its own prior centers it
    read = [i for i in range(len(linear)) if i != unread]
    assert np.abs(mode.x[read] - c.x_of(fit.theta)[read]).max() < 1e-3 and abs(mode.x[unread]) < 1e-6


def test_results_move_the_mode_within_the_region_and_it_is_trusted() -> None:
    post = _posterior(TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-6, max_steps=50, max_step=1.0))
    start = post.x.copy()
    mode = post.update(**_given(post, shift=1.0))
    assert mode.trusted and mode.converged and mode.positive_definite and mode.refits == 0
    assert not np.allclose(mode.x, start)
    assert np.all(np.linalg.eigvalsh(mode.covariance) > 0)
    assert mode.theta == pytest.approx(post.coordinates.theta(mode.x, additive_zero=False))
    again = post.update(**_given(post, shift=1.0))
    assert again.iterations <= 1 and np.allclose(again.x, mode.x, atol=1e-6)     # from the last mode


def test_results_that_pull_past_the_region_refit_at_its_edge() -> None:
    """A tight region: the mode reaches its edge and expands again there; with no refit left it stops at the edge,
    untrusted."""
    tight = TrustRegion(drift_sd=0.5, max_refits=30, tolerance=1e-6, max_steps=50, max_step=1.0)
    post = _posterior(tight)
    first = post.expansion
    results = _given(post, shift=4.0)
    mode = post.update(**results)
    assert mode.refits >= 1 and post.expansion is not first and mode.trusted
    assert post.expanded(first.x) is first                                  # kept by point
    stuck = _posterior(TrustRegion(drift_sd=0.5, max_refits=0, tolerance=1e-6, max_steps=50, max_step=1.0))
    edge = stuck.update(**results)
    assert edge.at_edge and not edge.trusted and edge.refits == 0


def test_the_digest_is_the_model_s_and_the_settings_are_checked() -> None:
    post = _posterior()
    assert post.digest == post.model.digest()
    for bad in (dict(drift_sd=0.0), dict(max_refits=-1), dict(tolerance=0.0), dict(max_steps=0), dict(max_step=0.0)):
        with pytest.raises(ValueError):
            TrustRegion(**({"drift_sd": 1.0, "max_refits": 1, "tolerance": 1e-6, "max_steps": 5, "max_step": 1.0}
                           | bad))
    model, targets = _model()
    c = Coordinates.of(model, lower=LOWER, upper=UPPER, log_scale=LOG)
    with pytest.raises(ValueError, match="floor"):
        LaplaceHyperposterior(model, coordinates=c, targets=targets, point=TRUTH, trust=TRUST, precision_floor=0.0,
                              tail=GAUSS, loop=LOOP)
    with pytest.raises(ValueError, match="inside the box"):
        LaplaceHyperposterior(model, coordinates=c, targets=targets, point={**TRUTH, "arm_sd": 10.0}, trust=TRUST,
                              precision_floor=FLOOR, tail=GAUSS, loop=LOOP)


def test_a_point_where_the_carried_covariance_is_indefinite_is_outside_the_region() -> None:
    """Far enough along the coordinate that moves the targets' covariance most, the first-order carry turns
    indefinite: the results' density refuses the point, which the update treats as past the region's edge."""
    post = _posterior()
    e = post.expansion
    rows, noise, values = _results(post, shift=0.0)
    projected = post._projected(e, rows, noise, values)
    i = int(np.argmax([np.abs(np.linalg.eigvalsh(j)).max() for j in e.cov_jacobian]))
    step = np.zeros(len(e.x))
    step[i] = -float(np.sign(np.trace(e.cov_jacobian[i])))
    far = next(k for k in np.arange(0.5, 50.0, 0.5)
               if np.linalg.eigvalsh(e.targets(e.x + k * step)[1])[0] < -1e-6)
    with pytest.raises(np.linalg.LinAlgError, match="indefinite"):
        post.log_results(e.x + far * step, projected)


def test_a_mode_held_at_a_bound_is_found_where_the_metric_couples_it() -> None:
    """With a coordinate's lower bound above where the results pull it, the mode sits on that bound, and Newton must
    find it over the other coordinates: a step solved over all of them with the outward part zeroed need not descend
    when the precision couples the held coordinate to the rest, and Newton then stalls unconverged and untrusted."""
    wide = TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-8, max_steps=100, max_step=1.0)
    free = _posterior(wide)
    results = _given(free, shift=1.0)
    mode = free.update(**results)
    c = free.coordinates
    sd = np.sqrt(np.diag(mode.covariance))
    correlation = mode.covariance / np.outer(sd, sd)
    np.fill_diagonal(correlation, 0.0)
    i = int(np.argmax(np.abs(correlation[:c.linearized, :c.linearized]).max(axis=1)))
    name = c.names[i]
    raised = math.exp(mode.x[i] + 0.5 * sd[i]) if name in c.log_scale else mode.x[i] + 0.5 * sd[i]
    model, targets = _model()
    held = Coordinates.of(model, lower={**LOWER, name: raised}, upper=UPPER, log_scale=LOG)
    start = {**TRUTH, name: max(TRUTH[name], raised)}
    post = LaplaceHyperposterior(model, coordinates=held, targets=targets, point=start,
                                 trust=TrustRegion(drift_sd=2.0, max_refits=30, tolerance=1e-8, max_steps=100,
                                                   max_step=1.0), precision_floor=FLOOR, tail=GAUSS, loop=LOOP)
    got = post.update(**results)
    assert got.trusted and got.converged
    assert held.at_bound(got.x)[i]
    projected = post._projected(post.expansion, results["rows"], results["noise"], results["values"])
    _, gradient, _ = post._objective(got.x, projected)
    others = np.arange(len(got.x)) != i
    assert np.abs(gradient[others]).max() < 1e-4 and gradient[i] > 0       # stationary off the bound, pushed into it


# -- the seed tail -----------------------------------------------------------------------------------------------------

WIDE = TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-8, max_steps=100, max_step=1.0)
REFITS = TrustRegion(drift_sd=2.0, max_refits=30, tolerance=1e-8, max_steps=100, max_step=1.0)


def _sds(mode: Mode, x: np.ndarray) -> float:
    """How far `x` is from `mode`, the largest coordinate's move in the mode's posterior sds."""
    return float(np.abs((x - mode.x) / np.sqrt(np.diag(mode.covariance))).max())


def _with_outlier(post: LaplaceHyperposterior, *, by: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every target measured three times (three units, noise 0.02), about half an sd above the history's posterior
    mean, and the first target's last measurement again `by` noise sds above that: the results with the outlier, and
    without it."""
    e = post.expansion
    mean, cov = e.targets(e.x)
    t = len(mean)
    rows = np.repeat(np.eye(t), 3, axis=0)
    values = rows @ (mean + 0.5 * np.sqrt(np.diag(cov))) + 0.02 * np.random.default_rng(5).normal(size=3 * t)
    noise = np.eye(3 * t) * 0.02 ** 2
    bad = values.copy()
    bad[2] += by * 0.02
    clean = np.arange(3 * t) != 2
    return ({"rows": rows, "noise": noise, "values": bad, "responsibilities": np.zeros(3 * t)},
            {"rows": rows[clean], "noise": noise[np.ix_(clean, clean)], "values": values[clean],
             "responsibilities": np.zeros(3 * t - 1)})


def test_under_gaussian_seeds_no_result_is_wide_and_nothing_alternates() -> None:
    post = _posterior(REFITS)
    results, _ = _with_outlier(post, by=15.0)
    mode = post.update(**results)
    assert not mode.responsibilities.any() and mode.alternations == 0 and mode.trusted and mode.tail_converged


def _first_target(tail: SeedTail, results: dict[str, np.ndarray]) -> tuple[float, float, Mode]:
    post = _posterior(REFITS, tail)
    mode = post.update(**results)
    given = post.targets_given(mode, rows=results["rows"], noise=results["noise"], values=results["values"])
    return float(given.mean[0]), math.sqrt(float(given.cov[0, 0])), mode


def test_an_outlying_result_is_read_as_the_wide_component_and_barely_moves_its_target() -> None:
    """One of the first target's three results 15 noise sds off: the Gaussian moves the target's posterior mean
    about 7.6 of its sds from where the other two put it, the tail about 0.1, and moves the hyperparameters less."""
    results, clean = _with_outlier(_posterior(REFITS), by=15.0)
    gauss, _, gauss_mode = _first_target(GAUSS, results)
    tailed, _, tailed_mode = _first_target(TAIL, results)
    without, sd, without_mode = _first_target(TAIL, clean)
    assert tailed_mode.trusted and tailed_mode.alternations >= 1
    assert tailed_mode.responsibilities[2] > 0.99 and np.delete(tailed_mode.responsibilities, 2).max() < 0.1
    assert abs(gauss - without) > 5 * sd and abs(tailed - without) < 0.2 * sd
    assert _sds(without_mode, tailed_mode.x) < _sds(without_mode, gauss_mode.x)


def test_the_tailed_mode_is_the_e_loop_s_fixed_point() -> None:
    post = _posterior(REFITS, TAIL)
    results, _ = _with_outlier(post, by=15.0)
    mode = post.update(**results)
    mean, cov = post.predicted(mode.x, rows=results["rows"])
    again = e_step(TAIL, mean=mean, cov=cov, noise=results["noise"], values=results["values"],
                   start=mode.responsibilities, held=np.zeros(len(mode.responsibilities), dtype=bool), loop=LOOP)
    assert np.abs(again.responsibilities - mode.responsibilities).max() <= 1e-8
    # and Newton's: the objective at the mode's responsibilities is stationary there
    noise = inflated(results["noise"], TAIL.inflation(mode.responsibilities))
    projected = post._projected(post.expansion, results["rows"], noise, results["values"])
    _, gradient, _ = post._objective(mode.x, projected)
    assert np.abs(gradient).max() < 1e-5


def test_the_targets_posterior_reads_the_results_at_their_responsibilities() -> None:
    post = _posterior(REFITS, TAIL)
    results, _ = _with_outlier(post, by=15.0)
    mode = post.update(**results)
    got = post.targets_given(mode, rows=results["rows"], noise=results["noise"], values=results["values"])
    mean, cov = post.expansion.targets(mode.x)
    r = results["rows"]
    s = r @ cov @ r.T + inflated(results["noise"], TAIL.inflation(mode.responsibilities))
    gain = cov @ r.T @ np.linalg.inv(s)
    assert np.allclose(got.mean, mean + gain @ (results["values"] - r @ mean), atol=1e-10)
    assert np.allclose(got.cov, cov - gain @ r @ cov, atol=1e-10)
    other = _posterior(REFITS, TAIL)
    with pytest.raises(ValueError, match="last mode"):
        other.targets_given(mode, rows=results["rows"], noise=results["noise"], values=results["values"])


def test_responsibilities_are_one_per_result_and_probabilities() -> None:
    post = _posterior(REFITS, TAIL)
    results = _given(post, shift=0.5)
    with pytest.raises(ValueError, match="responsibilities"):
        post.update(**{**results, "responsibilities": np.zeros(2)})
    with pytest.raises(ValueError, match="responsibilities"):
        post.update(**{**results, "responsibilities": np.full(len(results["values"]), 1.5)})


def _cold(model: ExactGaussian, targets: np.ndarray, at: LaplaceHyperposterior, tail: SeedTail,
          results: dict[str, np.ndarray]) -> Mode:
    """A fit with no mode of its own: a new posterior at `at`'s expansion point, from it, the results from their
    given responsibilities."""
    c = at.coordinates
    cold = LaplaceHyperposterior(model, coordinates=c, targets=targets,
                                 point=c.theta(at.expansion.x, additive_zero=False), trust=REFITS,
                                 precision_floor=FLOOR, tail=tail, loop=LOOP)
    return cold.update(**results)


@pytest.mark.parametrize("tail", [GAUSS, TAIL], ids=["gaussian", "tailed"])
def test_results_appended_are_absorbed_from_the_last_mode_as_by_a_cold_fit(tail: SeedTail) -> None:
    """The first two targets' results read, then every target's from that mode and its responsibilities: the same mode
    and responsibilities, to Newton's and the E-loop's tolerances, as a cold fit at the same expansion."""
    results, _ = _with_outlier(_posterior(REFITS), by=15.0)
    first = {k: v[:6] if v.ndim == 1 or k == "rows" else v[:6, :6] for k, v in results.items()}
    warm = _posterior(REFITS, tail)
    before = warm.update(**first)
    rest = len(results["values"]) - 6
    mode = warm.update(**{**results, "responsibilities": np.concatenate([before.responsibilities, np.zeros(rest)])})
    model, targets = _model()
    cold = _cold(model, targets, warm, tail, results)                    # every result from the base component
    assert mode.trusted and cold.trusted and cold.refits == 0
    assert _sds(cold, mode.x) < 1e-5
    assert np.abs(mode.responsibilities - cold.responsibilities).max() < 1e-6


@pytest.mark.parametrize("tail", [GAUSS, TAIL], ids=["gaussian", "tailed"])
def test_a_grown_history_is_absorbed_from_the_last_mode_as_by_a_cold_fit(tail: SeedTail) -> None:
    """Observations appended to the history: the posterior over the grown history expanded at the last mode, its
    results read from the last responsibilities, agrees with a cold fit at the same expansion from the same
    responsibilities to Newton's and the E-loop's tolerances.

    What a warm start does not promise: the E-loop has more than one fixed point. Under the tail a cold fit from every
    result on the base component, at this expansion or at the start, reads all three of the first target's results
    as wide (the grown history moves the target away from all three), where the warm fit keeps reading only the
    outlier as wide. Under the Gaussian there is one fixed point, and a fit from the start differs from the warm one
    only by where it expands."""
    post = _posterior(REFITS, tail)
    results, _ = _with_outlier(post, by=15.0)
    before = post.update(**results)
    grown, targets = _grown_model()
    c = Coordinates.of(grown, lower=LOWER, upper=UPPER, log_scale=LOG)
    warm = post.with_history(grown, coordinates=c, targets=targets, start=TRUTH)
    assert np.allclose(warm.expansion.x, before.x) and warm.digest == grown.digest() != post.digest
    given = {**results, "responsibilities": before.responsibilities}
    mode = warm.update(**given)
    cold = _cold(grown, targets, warm, tail, given)
    assert mode.trusted and cold.trusted and cold.refits == 0
    assert _sds(cold, mode.x) < 1e-5
    assert np.abs(mode.responsibilities - cold.responsibilities).max() < 1e-6


# ---- refresh: the expansion rebuilt at the mode ------------------------------------------------------------------------

def test_refresh_expands_again_at_each_pass_s_mode_until_it_settles() -> None:
    """Each pass is a new posterior expanded at the mode the last reached, updated from there with the last pass's
    responsibilities; passes stop once one moves the mode by less than the tolerance. The posterior refreshed is left
    as it was, and each pass's mode is its own posterior's last, so its targets can be read there."""
    post = _posterior(TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-8, max_steps=50, max_step=1.0), TAIL)
    given = _given(post, shift=1.5)
    mode = post.update(**given)
    assert not np.array_equal(post.expansion.x, mode.x)                  # the update moved off its expansion
    kept_x, kept_expansion = post.x.copy(), post.expansion
    out = post.refresh(mode, rows=given["rows"], noise=given["noise"], values=given["values"], tolerance=1e-6,
                       max_passes=50)
    assert out.settled and 1 <= len(out.passes) < 50 and out.passes[-1].move < 1e-6
    at = mode.x
    for p in out.passes:
        np.testing.assert_allclose(p.posterior.expansion.x, at, rtol=0, atol=1e-12)   # through theta: an ulp
        assert p.move == float(np.abs(p.mode.x - at).max())
        p.posterior.targets_given(p.mode, rows=given["rows"], noise=given["noise"], values=given["values"])
        at = p.mode.x
    assert out.posterior is out.passes[-1].posterior and out.mode is out.passes[-1].mode
    np.testing.assert_array_equal(post.x, kept_x)
    assert post.expansion is kept_expansion
    # the first pass is the expansion at the mode and one update from it, with the mode's responsibilities
    first = post.with_history(post.model, coordinates=post.coordinates, targets=post.targets, start={})
    again = first.update(rows=given["rows"], noise=given["noise"], values=given["values"],
                         responsibilities=mode.responsibilities)
    np.testing.assert_array_equal(out.passes[0].mode.x, again.x)


def test_refresh_stops_at_its_cap_and_says_whether_it_settled() -> None:
    post = _posterior(TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-8, max_steps=50, max_step=1.0))
    given = _given(post, shift=1.5)
    mode = post.update(**given)
    out = post.refresh(mode, rows=given["rows"], noise=given["noise"], values=given["values"], tolerance=1e-12,
                       max_passes=1)
    assert len(out.passes) == 1 and out.settled == (out.passes[0].move < 1e-12)


def test_refresh_refuses_a_stale_mode_and_needs_a_positive_tolerance_and_a_pass() -> None:
    post = _posterior()
    given = _given(post, shift=1.0)
    mode = post.update(**given)
    args = {"rows": given["rows"], "noise": given["noise"], "values": given["values"]}
    with pytest.raises(ValueError, match="last mode"):
        post.refresh(mode._replace(x=mode.x + 0.1), **args, tolerance=1e-6, max_passes=3)
    with pytest.raises(ValueError, match="tolerance"):
        post.refresh(mode, **args, tolerance=0.0, max_passes=3)
    with pytest.raises(ValueError, match="pass"):
        post.refresh(mode, **args, tolerance=1e-6, max_passes=0)
