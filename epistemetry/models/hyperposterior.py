"""A Laplace posterior over every hyperparameter of an exact model, given its history, kept online as results arrive
(`LaplaceHyperposterior`).

The history H is an `lgm.ExactGaussian`; the results T are any linear measurements of some targets' latent values,
with their noise (`update(rows=, noise=, values=)`). log p(theta | H) is the restricted log-likelihood and the model's
log prior (`ExactGaussian.log_prior`: the offsets the observations read and the model's `hyperpriors`), with each
offset no observation reads at its own N(0, sd^2) prior, which the model leaves out (it does not move the likelihood)
but which the targets read; the search's box is the support. Everything is in the search's coordinates
(`Coordinates`): a name on the log scale on its log.

THE EXPANSION. At a point x0, log p(x | H) to second order (its value, its exact gradient and Hessian:
`ExactGaussian.restricted_curvature`, `log_prior_curvature`) and the targets' posterior given H to first order in every
coordinate the observations read (`ExactGaussian.posterior_tangents`: one factorization, where central differences cost
two per coordinate). A spread no observation reads whose factors read no other spread is additive: it adds s^2 K over
the targets, exactly, so it is held apart (`Coordinates.additive`) and the posterior is first order in the rest only.
The expansion is the costly part, a refit; everything else reads it.

THE UPDATE. log p(x | H, T) on the expansion's model is its quadratic history part plus the results' Gaussian log
density under the targets' linearized posterior at x, whose gradient and Hessian are analytic. `update` moves the mode
by Newton steps from the last one: a trust region, steps held within `TrustRegion.drift_sd` of the expansion's point in
the history posterior's sds (its Laplace covariance in the linearized coordinates, floored and with the box's own
precision), and a point where the results' linearized covariance is indefinite is outside the region. A step that
reaches the region's edge expands again there and goes on (the refit, and the only one; at most `max_refits` per
update). The mode is trusted when Newton converged inside the region with the precision positive definite over the
coordinates off the box's bounds. The covariance's first-order carry is the plain sum C0 + sum_i d_i dC/dx_i, and the
region is what keeps it safe.

THE SEED TAIL (`seed_tail.SeedTail`, a Strategy given at construction). Under a tail each result is one unit's, its
deviation the base Gaussian or, by its responsibility, wider: variational EM. The update alternates Newton, on the
results' noise inflated at the current responsibilities, with the E-step at Newton's mode (each result's
responsibility from its deviation's second moment under the targets' linearized posterior there), until no
responsibility moves by more than `EStep.tolerance` (at most `EStep.passes` alternations, each E-step at most as many
passes). Newton's objective at fixed responsibilities is the bound's part in x exactly; the mode's precision is the
inflated Gaussian's, not the bound's after the responsibilities respond. Under `GaussianSeeds` every responsibility is 0
and the update is Newton alone. The targets' posterior given H and T at the mode reads the results at their
responsibilities (`targets_given`).

WARM STARTS. `update` starts from the last mode and the responsibilities it is given, so results appended to those
already read are absorbed from the last mode (the consumer passes the last `Mode.responsibilities` with the new
results' after them). A history that grew is a new model: `with_history` is the posterior over it expanded at this
one's mode (the expansion is the cost a refit pays; Newton then starts where the last fit ended), where a fit from the
start expands at its start and reaches the mode by refits at the region's edge.

REFRESH. Inside the trust region the update reads the targets on an expansion made elsewhere, to first order. That
error can be small in every predictive density and still large in a functional a decision thresholds (a probability
of regret read on draws of the targets), and the region never sees it while the mode stays inside. `refresh` reads it
away: a new posterior expanded at the mode, updated again from there with the mode's responsibilities, pass after pass
until a pass moves the mode by less than a tolerance or a cap on passes is reached. Each pass is kept (its posterior,
its mode, how far it moved), so a consumer can read whatever it thresholds after each.

On a 58-hyperparameter model with a few thousand observations, central differences of the exact gradient took about
450 s per Hessian and the Jacobian 2-4 minutes per expansion; the exact ones here are measured by
`experiments/hyperposterior_cost.py`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from epistemetry._shape import Float, Int
from epistemetry.models.lgm import ExactGaussian
from epistemetry.models.seed_tail import EStep, SeedTail, e_step, inflated
from epistemetry.stats.records import Recordable

_LOG_2PI = math.log(2 * math.pi)

#: An eigenvalue below -NOT_PD times the largest (at least 1) makes a precision indefinite. Rounding-level: it tells
#: a matrix that is positive definite in exact arithmetic from one that is not, and moves nothing else.
NOT_PD = 1e-9

#: How close to a bound, in the search's coordinates, a coordinate sits at it: rounding-level, as `NOT_PD`.
AT_BOUND = 1e-9


@dataclass(frozen=True, kw_only=True)
class Coordinates:
    """Every hyperparameter the box moves, in the search's coordinates (a name in `log_scale` on its log): the
    linearized ones (the first `linearized` of `names`) and then the additive ones, spreads no observation reads whose
    factors read no other spread, whose part of the targets' covariance is s^2 K exactly. `held` is every other
    hyperparameter's value (the box's lower bound equal to its upper). `lower` and `upper` are the box, the support."""

    names: tuple[str, ...]
    linearized: int
    log_scale: frozenset[str]
    lower: Float[np.ndarray, "p"]
    upper: Float[np.ndarray, "p"]
    held: Mapping[str, float]

    @classmethod
    def of(cls, model: ExactGaussian, *, lower: Mapping[str, float], upper: Mapping[str, float],
           log_scale: frozenset[str]) -> Coordinates:
        """The coordinates of `model` in the box `lower` to `upper` (every hyperparameter's, finite), each in
        `log_scale` on its log."""
        names = model.hyperparameters
        missing = sorted(h for h in names if h not in lower or h not in upper)
        if missing:
            raise ValueError(f"the box must bound every hyperparameter, and {missing} are not")
        bad = sorted(h for h in names if not (math.isfinite(lower[h]) and math.isfinite(upper[h])
                                              and lower[h] <= upper[h]))
        if bad:
            raise ValueError(f"the box must be finite with lower <= upper, and is not at {bad}")
        unknown = sorted(log_scale - set(names))
        if unknown:
            raise ValueError(f"the log scale names {unknown}, which are not the model's hyperparameters")
        nonpositive = sorted(h for h in log_scale if not lower[h] > 0)
        if nonpositive:
            raise ValueError(f"a name on the log scale needs a positive lower bound: {nonpositive}")
        free = [h for h in names if lower[h] < upper[h]]
        additive = [h for h in free if _additive(model, h)]
        linear = [h for h in free if h not in additive]
        ordered = (*linear, *additive)

        def on(bound: Mapping[str, float]) -> np.ndarray:
            return np.array([math.log(bound[h]) if h in log_scale else float(bound[h]) for h in ordered])

        return cls(names=ordered, linearized=len(linear), log_scale=log_scale & frozenset(ordered), lower=on(lower),
                   upper=on(upper), held={h: float(lower[h]) for h in names if lower[h] == upper[h]})

    @property
    def additive(self) -> tuple[str, ...]:
        return self.names[self.linearized:]

    def theta(self, x: Float[np.ndarray, "p"], *, additive_zero: bool) -> dict[str, float]:
        """The hyperparameters at `x`: the held ones at their values, and (`additive_zero`) every additive spread at 0,
        the targets' posterior's base."""
        out = dict(self.held)
        for i, (h, v) in enumerate(zip(self.names, np.asarray(x, dtype=np.float64), strict=True)):
            out[h] = 0.0 if additive_zero and i >= self.linearized else (math.exp(v) if h in self.log_scale
                                                                         else float(v))
        return out

    def x_of(self, theta: Mapping[str, float]) -> Float[np.ndarray, "p"]:
        return np.array([math.log(theta[h]) if h in self.log_scale else float(theta[h]) for h in self.names])

    def inside(self, x: Float[np.ndarray, "... p"]) -> np.ndarray:
        """Whether each point is in the box, the support."""
        return np.all((x >= self.lower) & (x <= self.upper), axis=-1)

    def at_bound(self, x: Float[np.ndarray, "p"]) -> np.ndarray:
        return (x <= self.lower + AT_BOUND) | (x >= self.upper - AT_BOUND)

    def box_precision(self) -> Float[np.ndarray, "p"]:
        """12 / width^2 per coordinate: the precision of the uniform on the box's side, moment-matched. Added to a
        Laplace precision, it keeps a direction the data leave flat (a spread whose likelihood plateaus toward 0) no
        wider than its box."""
        return np.asarray(12.0 / (self.upper - self.lower) ** 2)


def _additive(model: ExactGaussian, name: str) -> bool:
    """Whether `name` is a spread no observation reads and every factor naming it reads no other spread: its part of
    the targets' covariance is then s^2 K (K at the factor's other hyperparameters, which it may share with factors the
    observations read, held at the expansion's point)."""
    naming = [f for f in model.design.factors if name in f.spreads]
    if not naming or name in model.noise.hyperparameters:
        return False
    return all(len(f.spreads) == 1 and not np.any(f.level_of[model.observed] >= 0) for f in naming)


@dataclass(frozen=True, kw_only=True)
class TrustRegion(Recordable, namespace="epistemetry"):
    """How `LaplaceHyperposterior.update` moves the mode. `drift_sd`: the region's radius, in the history posterior's
    sds in the linearized coordinates. `max_refits`: how many times one update may expand again at the region's edge.
    `tolerance`: Newton stops once a step is below this many posterior sds. `max_steps`: Newton's steps per expansion.
    `max_step`: the longest step in any one coordinate (a log sd, a doubling)."""

    drift_sd: float
    max_refits: int
    tolerance: float
    max_steps: int
    max_step: float

    def __post_init__(self) -> None:
        if not (self.drift_sd > 0 and self.tolerance > 0 and self.max_step > 0):
            raise ValueError(f"drift_sd, tolerance and max_step must be positive: {self}")
        if self.max_refits < 0 or self.max_steps < 1:
            raise ValueError(f"max_refits must be at least 0 and max_steps at least 1: {self}")


@dataclass(frozen=True, kw_only=True)
class Expansion:
    """log p(x | H) to second order at `x` (`value`, `gradient`, `precision` = minus its Hessian), and the targets'
    posterior given H at `x` with every additive spread at 0 (`mean`, `cov`, the flat columns at their GLS estimate
    `beta`), with its first derivatives in the linearized coordinates (`mean_jacobian` (t, n), `cov_jacobian`
    (n, t, t)), and each additive spread's covariance over the targets at spread 1 (`additive`)."""

    x: Float[np.ndarray, "p"]
    value: float
    gradient: Float[np.ndarray, "p"]
    precision: Float[np.ndarray, "p p"]
    beta: Float[np.ndarray, "b"]
    mean: Float[np.ndarray, "t"]
    cov: Float[np.ndarray, "t t"]
    mean_jacobian: Float[np.ndarray, "t n"]
    cov_jacobian: Float[np.ndarray, "n t t"]
    additive: Float[np.ndarray, "a t t"]

    def quadratic(self, x: Float[np.ndarray, "... p"]) -> np.ndarray:
        """log p(x | H) on the model, less its value at the expansion's point."""
        d = np.asarray(x) - self.x
        return np.asarray(d @ self.gradient - 0.5 * np.einsum("...i,ij,...j->...", d, self.precision, d))

    def targets(self, x: Float[np.ndarray, "p"]) -> tuple[Float[np.ndarray, "t"], Float[np.ndarray, "t t"]]:
        """The targets' posterior given H at `x` on the model: first order in the linearized coordinates, exact in the
        additive ones (each adds exp(2 x_a) K_a)."""
        n = self.mean_jacobian.shape[1]
        d = np.asarray(x[:n]) - self.x[:n]
        cov = self.cov + np.tensordot(d, self.cov_jacobian, axes=1)
        if len(self.additive):
            cov = cov + np.tensordot(np.exp(2.0 * np.asarray(x[n:])), self.additive, axes=1)
        return self.mean + self.mean_jacobian @ d, (cov + cov.T) / 2


class Mode(NamedTuple):
    """Where `LaplaceHyperposterior.update` left the mode: `x` and its hyperparameters `theta`; the model's precision
    there (`precision`, minus the Hessian of log p(x | H, T) at the results' responsibilities) and the covariance a
    consumer reads (`covariance`, the precision's eigenvalues held at the floor and the box's precision added); whether
    it is `trusted` (Newton `converged` inside the region, the precision is positive definite off the box's bounds, and
    the tail's alternation settled: `tail_converged`), whether it stopped at the region's edge with no refit left
    (`at_edge`), Newton's steps in its last run, the refits it took, each result's `responsibilities` and the
    alternations of Newton with the E-step it took."""

    x: Float[np.ndarray, "p"]
    theta: Mapping[str, float]
    precision: Float[np.ndarray, "p p"]
    covariance: Float[np.ndarray, "p p"]
    trusted: bool
    converged: bool
    positive_definite: bool
    at_edge: bool
    iterations: int
    refits: int
    responsibilities: Float[np.ndarray, "r"]
    alternations: int
    tail_converged: bool


class RefreshPass(NamedTuple):
    """One pass of `LaplaceHyperposterior.refresh`: the posterior expanded at the last pass's mode, the mode its update
    reached (that posterior's last, so `targets_given` reads it), and the largest move of any coordinate from the
    expansion point to it."""

    posterior: LaplaceHyperposterior
    mode: Mode
    move: float


class Refreshed(NamedTuple):
    """`LaplaceHyperposterior.refresh`'s result: the last pass's posterior and mode, every pass in order, and whether
    the last pass moved the mode by less than the tolerance (else the cap stopped it)."""

    posterior: LaplaceHyperposterior
    mode: Mode
    passes: tuple[RefreshPass, ...]
    settled: bool


class TargetsGiven(NamedTuple):
    """The targets' posterior given the history and the results at a mode, on the expansion's model."""

    mean: Float[np.ndarray, "t"]
    cov: Float[np.ndarray, "t t"]


class _Projected(NamedTuple):
    """The results' rows applied to an expansion's model, once per update: R m, R J, R C R^T, R dC_i R^T, R K_a R^T,
    and the results' noise and values."""

    mean: np.ndarray
    jacobian: np.ndarray
    cov: np.ndarray
    cov_jacobian: np.ndarray
    additive: np.ndarray
    noise: np.ndarray
    values: np.ndarray


class _Step(NamedTuple):
    """Newton's end on one expansion: the point, its objective, gradient and precision, the steps, and how it ended."""

    x: np.ndarray
    precision: np.ndarray
    iterations: int
    converged: bool
    at_edge: bool


class LaplaceHyperposterior:
    """The posterior over `coordinates` given the history `model`, by Laplace at an expansion, updated online as
    results arrive (the module docstring), the results read under the seed tail `tail` with the E-loop `loop`. Mutable:
    it holds its expansions (by point, each a pure function of it) and the last mode. `digest` is the model's: a
    consumer asks whether this is the history it expanded by comparing it."""

    def __init__(self, model: ExactGaussian, *, coordinates: Coordinates, targets: Int[np.ndarray, "t"],
                 point: Mapping[str, float], trust: TrustRegion, precision_floor: float, tail: SeedTail,
                 loop: EStep) -> None:
        if not precision_floor > 0:
            raise ValueError(f"the precision floor must be positive, got {precision_floor}")
        self.model = model
        self.coordinates = coordinates
        self.targets = np.asarray(targets, dtype=np.int64)
        self.trust = trust
        self.precision_floor = precision_floor
        self.tail = tail
        self.loop = loop
        self.digest = model.digest()
        self._unread = {o: sd for o, sd in model.design.offsets.items() if o not in model.offsets}
        self._expansions: dict[bytes, Expansion] = {}
        x = coordinates.x_of({**point, **coordinates.held})
        if not coordinates.inside(x):
            raise ValueError("the point must be inside the box")
        self.expansion = self.expanded(x)
        self.x = x

    def with_history(self, model: ExactGaussian, *, coordinates: Coordinates, targets: Int[np.ndarray, "t"],
                     start: Mapping[str, float]) -> LaplaceHyperposterior:
        """The posterior over a history that grew (`model`, its `coordinates` and `targets`), expanded at this one's
        last mode: every hyperparameter both posteriors move at its value here, any other at `start`, clipped into the
        new box. The trust region, floor, tail and loop are this one's."""
        here = self.coordinates.theta(self.x, additive_zero=False)
        shared = {h: here[h] for h in coordinates.names if h in self.coordinates.names}
        point = coordinates.theta(np.clip(coordinates.x_of({**start, **coordinates.held, **shared}), coordinates.lower,
                                          coordinates.upper), additive_zero=False)
        return LaplaceHyperposterior(model, coordinates=coordinates, targets=targets, point=point, trust=self.trust,
                                     precision_floor=self.precision_floor, tail=self.tail, loop=self.loop)

    # -- the history's part ------------------------------------------------------------------------------------------

    def log_history(self, x: Float[np.ndarray, "p"]) -> tuple[float, np.ndarray, np.ndarray]:
        """log p(x | H) up to a constant, with its exact gradient and Hessian: the restricted log-likelihood, the
        model's log prior, and each unread offset's N(0, sd^2)."""
        c = self.coordinates
        theta = c.theta(x, additive_zero=False)
        restricted = self.model.restricted_curvature(theta, names=c.names, log_scale=c.log_scale)
        prior = self.model.log_prior_curvature(theta, names=c.names, log_scale=c.log_scale)
        value = restricted.value + prior.value
        gradient = restricted.gradient + prior.gradient
        hessian = restricted.hessian + prior.hessian
        index = {h: i for i, h in enumerate(c.names)}
        for o, sd in self._unread.items():
            d, s = theta[o], theta[sd]
            value += -0.5 * (d / s) ** 2 - math.log(s) - 0.5 * _LOG_2PI
            grad = {o: -d / s ** 2, sd: d ** 2 / s ** 3 - 1.0 / s}
            hess = {(o, o): -1.0 / s ** 2, (o, sd): 2 * d / s ** 3, (sd, o): 2 * d / s ** 3,
                    (sd, sd): 1.0 / s ** 2 - 3 * d ** 2 / s ** 4}
            chain = {h: theta[h] if h in c.log_scale else 1.0 for h in grad}
            for h, g in grad.items():
                if h in index:
                    gradient[index[h]] += g * chain[h]
                    if h in c.log_scale:
                        hessian[index[h], index[h]] += g * chain[h]
            for (a, b), v in hess.items():
                if a in index and b in index:
                    hessian[index[a], index[b]] += v * chain[a] * chain[b]
        return value, gradient, (hessian + hessian.T) / 2

    def log_prior(self, x: Float[np.ndarray, "p"]) -> float:
        """log p(x | H)'s prior part alone: the model's log prior and each unread offset's. Everything a move in the
        additive spreads changes, since no observation reads them."""
        theta = self.coordinates.theta(x, additive_zero=False)
        return self.model.log_prior(theta).value + math.fsum(
            -0.5 * (theta[o] / theta[sd]) ** 2 - math.log(theta[sd]) - 0.5 * _LOG_2PI for o, sd in self._unread.items())

    def expanded(self, x: Float[np.ndarray, "p"]) -> Expansion:
        """The expansion at `x` (the module docstring), made once per point."""
        key = np.asarray(x, dtype=np.float64).tobytes()
        if key in self._expansions:
            return self._expansions[key]
        c = self.coordinates
        value, gradient, hessian = self.log_history(x)
        base = c.theta(x, additive_zero=True)
        beta = self.model.gls(base)
        linear = c.names[:c.linearized]
        tangents = self.model.posterior_tangents(base, beta=beta, targets=self.targets, names=linear,
                                                 log_scale=c.log_scale & frozenset(linear))
        additive = np.array([self._additive_cov(base, a) for a in c.additive]).reshape(
            len(c.additive), len(self.targets), len(self.targets))
        e = Expansion(x=np.array(x, dtype=np.float64), value=value, gradient=gradient, precision=-hessian, beta=beta,
                      mean=tangents.mean, cov=tangents.cov, mean_jacobian=tangents.mean_jacobian,
                      cov_jacobian=tangents.cov_jacobian, additive=additive)
        self._expansions[key] = e
        return e

    def _additive_cov(self, theta: Mapping[str, float], spread: str) -> np.ndarray:
        at = {**theta, spread: 1.0}
        out = sum((f.cross(at, self.targets, self.targets) for f in self.model.design.factors if spread in f.spreads),
                  np.zeros((len(self.targets), len(self.targets))))
        return (out + out.T) / 2

    def floored(self, precision: Float[np.ndarray, "p p"]) -> tuple[np.ndarray, np.ndarray]:
        """The covariance and precision a consumer reads: the precision's eigenvalues held at least the floor, and the
        box's own precision added."""
        lam, v = np.linalg.eigh((precision + precision.T) / 2)
        prec = (v * np.clip(lam, self.precision_floor, None)) @ v.T + np.diag(self.coordinates.box_precision())
        prec = (prec + prec.T) / 2
        cov = np.linalg.inv(prec)
        return (cov + cov.T) / 2, prec

    def history_metric(self, e: Expansion) -> np.ndarray:
        """The trust region's metric: the history posterior's precision in the linearized coordinates, marginal (its
        floored covariance's block, inverted)."""
        n = self.coordinates.linearized
        cov, _ = self.floored(e.precision)
        return np.linalg.inv(cov[:n, :n]) if n else np.zeros((0, 0))

    # -- the results' part -------------------------------------------------------------------------------------------

    def _projected(self, e: Expansion, rows: np.ndarray, noise: np.ndarray, values: np.ndarray) -> _Projected:
        cov_jacobian = np.einsum("rt,itu,su->irs", rows, e.cov_jacobian, rows, optimize=True)
        additive = np.einsum("rt,atu,su->ars", rows, e.additive, rows, optimize=True)
        return _Projected(mean=rows @ e.mean, jacobian=rows @ e.mean_jacobian, cov=rows @ e.cov @ rows.T,
                          cov_jacobian=cov_jacobian, additive=additive, noise=noise, values=values)

    def _latent(self, x: Float[np.ndarray, "p"], projected: _Projected) -> tuple[np.ndarray, np.ndarray]:
        """The results' mean and covariance through the targets given H at `x`, before their noise: R m(x) and
        R C(x) R^T on the expansion's model."""
        n = self.coordinates.linearized
        d = np.asarray(x[:n]) - self.expansion.x[:n]
        scale = np.exp(2.0 * np.asarray(x[n:]))
        latent = projected.cov + np.tensordot(d, projected.cov_jacobian, axes=1)
        if len(scale):
            latent = latent + np.tensordot(scale, projected.additive, axes=1)
        return projected.mean + projected.jacobian @ d, (latent + latent.T) / 2

    def predicted(self, x: Float[np.ndarray, "p"], *, rows: Float[np.ndarray, "r t"]) -> tuple[
            Float[np.ndarray, "r"], Float[np.ndarray, "r r"]]:
        """R m(x) and R C(x) R^T for results with `rows`, on the current expansion's model: what the E-step reads."""
        rows = np.asarray(rows, dtype=np.float64)
        r = len(rows)
        return self._latent(x, self._projected(self.expansion, rows, np.zeros((r, r)), np.zeros(r)))

    def refresh(self, mode: Mode, *, rows: Float[np.ndarray, "r t"], noise: Float[np.ndarray, "r r"],
                values: Float[np.ndarray, "r"], tolerance: float, max_passes: int) -> Refreshed:
        """The posterior expanded again at `mode` (this posterior's last, reached from the results `rows`, `noise`,
        `values`) and updated from there with its responsibilities, pass after pass, each at the last pass's mode, until
        a pass moves no coordinate by `tolerance` or more, or `max_passes` passes are made. This posterior is left as it
        was. See the module docstring ("REFRESH")."""
        if not np.array_equal(mode.x, self.x):
            raise ValueError("a refresh starts at this posterior's last mode, and this is not it")
        if not tolerance > 0:
            raise ValueError(f"the tolerance must be positive, got {tolerance}")
        if max_passes < 1:
            raise ValueError(f"a refresh makes at least one pass, got max_passes={max_passes}")
        posterior: LaplaceHyperposterior = self
        passes: list[RefreshPass] = []
        for _ in range(max_passes):
            at = mode.x
            posterior = posterior.with_history(posterior.model, coordinates=posterior.coordinates,
                                               targets=posterior.targets, start={})
            mode = posterior.update(rows=rows, noise=noise, values=values, responsibilities=mode.responsibilities)
            passes.append(RefreshPass(posterior=posterior, mode=mode, move=float(np.abs(mode.x - at).max())))
            if passes[-1].move < tolerance:
                break
        return Refreshed(posterior=posterior, mode=mode, passes=tuple(passes), settled=passes[-1].move < tolerance)

    def targets_given(self, mode: Mode, *, rows: Float[np.ndarray, "r t"], noise: Float[np.ndarray, "r r"],
                      values: Float[np.ndarray, "r"]) -> TargetsGiven:
        """The targets' posterior given H and the results at `mode` (this posterior's last), on its expansion's
        model, each result's noise inflated at its responsibility."""
        if not np.array_equal(mode.x, self.x):
            raise ValueError("the targets' posterior is read at this posterior's last mode, and this is not it")
        rows, noise, values = (np.asarray(a, dtype=np.float64) for a in (rows, noise, values))
        mean, cov = self.expansion.targets(mode.x)
        s = rows @ cov @ rows.T + inflated(noise, self.tail.inflation(mode.responsibilities))
        gain = np.linalg.solve((s + s.T) / 2, rows @ cov).T
        post = cov - gain @ rows @ cov
        return TargetsGiven(mean=mean + gain @ (values - rows @ mean), cov=(post + post.T) / 2)

    def log_results(self, x: Float[np.ndarray, "p"], projected: _Projected) -> tuple[float, np.ndarray, np.ndarray]:
        """log p(T | H, x) on the expansion's model, with its gradient and Hessian in x. With S the results'
        covariance, alpha = S^-1 (values - R m), S_i its derivative and a_i = R J_i + S_i alpha:
            g_i = (R J_i)^T alpha + (alpha^T S_i alpha - tr(S^-1 S_i)) / 2,
            H_ij = -a_i^T S^-1 a_j + tr(S^-1 S_i S^-1 S_j) / 2 + (alpha^T S_ij alpha - tr(S^-1 S_ij)) / 2,
        S_ij non-zero only on an additive spread's diagonal (2 S_a). Raises LinAlgError where the results' latent
        covariance R C(x) R^T is indefinite, before the noise is added: the first-order carry has left its range there,
        and with a small noise S would be near singular, its log determinant a well no posterior has."""
        p = len(x)
        n = self.coordinates.linearized
        r = len(projected.values)
        if not r:
            return 0.0, np.zeros(p), np.zeros((p, p))
        d = np.asarray(x[:n]) - self.expansion.x[:n]
        scale = np.exp(2.0 * np.asarray(x[n:]))
        _, latent = self._latent(x, projected)
        ev = np.linalg.eigvalsh(latent)
        if ev[0] < -NOT_PD * max(abs(ev[-1]), 1.0):
            raise np.linalg.LinAlgError("the results' linearized covariance is indefinite here")
        s = latent + projected.noise
        root = np.linalg.cholesky(s)
        resid = projected.values - projected.mean - projected.jacobian @ d
        inverse = np.linalg.inv(s)
        inverse = (inverse + inverse.T) / 2
        alpha = inverse @ resid
        value = -0.5 * (float(resid @ alpha) + 2.0 * float(np.log(np.diag(root)).sum()) + r * _LOG_2PI)
        slopes = np.concatenate([projected.cov_jacobian, 2.0 * scale[:, None, None] * projected.additive])
        means = np.hstack([projected.jacobian, np.zeros((r, len(scale)))])
        s_alpha = np.einsum("irs,s->ir", slopes, alpha)
        si = np.einsum("rs,isu->iru", inverse, slopes)
        gradient = means.T @ alpha + 0.5 * (s_alpha @ alpha - np.einsum("irr->i", si))
        a = means.T + s_alpha
        hessian = -a @ inverse @ a.T + 0.5 * np.einsum("iru,jur->ij", si, si)
        for k in range(len(scale)):
            i = n + k
            hessian[i, i] += 0.5 * (2.0 * float(alpha @ s_alpha[i]) - 2.0 * float(np.trace(si[i])))
        return value, gradient, (hessian + hessian.T) / 2

    # -- the update -----------------------------------------------------------------------------------------------

    def update(self, *, rows: Float[np.ndarray, "r t"], noise: Float[np.ndarray, "r r"], values: Float[np.ndarray, "r"],
               responsibilities: Float[np.ndarray, "r"]) -> Mode:
        """The mode of log p(x | H, T) given the results T (`rows` of the targets, measured with `noise`, at
        `values`), by trust-region Newton from the last mode, expanding again where it reaches the region's edge (at
        most `TrustRegion.max_refits` times), alternated with the tail's E-step from `responsibilities` (each result's
        start: the last mode's for results it read, 0 for new ones). See the module docstring."""
        rows, noise, values, rho = (np.asarray(a, dtype=np.float64) for a in (rows, noise, values, responsibilities))
        t = len(self.targets)
        if rows.ndim != 2 or rows.shape[1] != t or noise.shape != (len(rows),) * 2 or values.shape != (len(rows),):
            raise ValueError(f"the results need rows (r, {t}), noise (r, r) and values (r,), got {rows.shape}, "
                             f"{noise.shape} and {values.shape}")
        if rho.shape != (len(rows),) or np.any((rho < 0) | (rho > 1)):
            raise ValueError(f"the responsibilities are one probability per result, got shape {rho.shape}")
        x = self.x
        refits = alternations = 0
        settled = True
        base: _Projected | None = None
        for_expansion: Expansion | None = None
        while True:
            if for_expansion is not self.expansion:
                base, for_expansion = self._projected(self.expansion, rows, noise, values), self.expansion
            assert base is not None
            projected = base._replace(noise=inflated(noise, self.tail.inflation(rho)))
            try:
                self.log_results(x, projected)
            except np.linalg.LinAlgError:                     # the last mode is outside this expansion's range
                self.expansion = self.expanded(x)
                continue
            step = self._newton(x, projected)
            x = step.x
            if step.at_edge and refits < self.trust.max_refits:
                refits += 1
                self.expansion = self.expanded(x)
                continue
            mean, cov = self._latent(x, base)
            fit = e_step(self.tail, mean=mean, cov=cov, noise=noise, values=values, start=rho,
                         held=np.zeros(len(rho), dtype=bool), loop=self.loop)
            moved = float(np.abs(fit.responsibilities - rho).max()) if len(rho) else 0.0
            settled = moved <= self.loop.tolerance
            if not settled and alternations < self.loop.passes:
                alternations += 1
                rho = fit.responsibilities
                continue
            break
        self.x = x
        c = self.coordinates
        free = ~c.at_bound(x)
        sub = step.precision[np.ix_(free, free)]
        positive = True
        if sub.size:
            ev = np.linalg.eigvalsh(sub)
            positive = bool(ev.min() >= -NOT_PD * max(abs(ev.max()), 1.0))
        cov, _ = self.floored(step.precision)
        return Mode(x=x, theta=c.theta(x, additive_zero=False), precision=step.precision, covariance=cov,
                    trusted=step.converged and positive and not step.at_edge and settled, converged=step.converged,
                    positive_definite=positive, at_edge=step.at_edge, iterations=step.iterations, refits=refits,
                    responsibilities=rho, alternations=alternations, tail_converged=settled)

    def _objective(self, x: np.ndarray, projected: _Projected) -> tuple[float, np.ndarray, np.ndarray]:
        """-log p(x | H, T) on the model, less a constant, its gradient, and its Hessian (the model's precision)."""
        value, gradient, hessian = self.log_results(x, projected)
        e = self.expansion
        d = x - e.x
        return (-(float(e.quadratic(x)) + value), -(e.gradient - e.precision @ d + gradient),
                (e.precision - hessian + (e.precision - hessian).T) / 2)

    def _newton(self, x0: np.ndarray, projected: _Projected) -> _Step:
        """Newton from `x0` on the expansion's model, within the box and the trust region: each step in the
        precision's metric with every eigenvalue taken by its size and at least the floor (a direction the model curves
        up in is descended), solved over the coordinates not held at a bound (`_bounded_step`), none moved more than
        `max_step`, halved until
        the objective falls; stopped once a step is below `tolerance` posterior sds. A step that would leave the region
        is cut to its edge, and Newton stops there; a point where the results' linearized covariance is indefinite is
        outside the region too, so a step halved away from one also stops Newton, at the edge."""
        c, trust = self.coordinates, self.trust
        metric = self.history_metric(self.expansion)
        x = np.clip(x0, c.lower, c.upper)
        f, g, h = self._objective(x, projected)
        for it in range(trust.max_steps):
            step, length = _bounded_step(h, g, x, c, floor=self.precision_floor)
            if length < trust.tolerance:
                return _Step(x=x, precision=h, iterations=it, converged=True, at_edge=False)
            size = min(1.0, trust.max_step / float(np.abs(step).max()))
            edge = _to_edge(x - self.expansion.x, step, metric=metric, radius=trust.drift_sd,
                            linearized=c.linearized)
            if edge < 1e-6:
                return _Step(x=x, precision=h, iterations=it, converged=False, at_edge=True)
            cut = edge < size
            size = min(size, edge)
            blocked = False
            while size >= 1e-6:
                moved = np.clip(x + size * step, c.lower, c.upper)
                try:
                    fn, gn, hn = self._objective(moved, projected)
                except np.linalg.LinAlgError:                 # outside the region: its edge is nearer than the step
                    fn, blocked = math.inf, True
                if fn < f:
                    break
                size /= 2
                cut = False
            else:
                return _Step(x=x, precision=h, iterations=it, converged=False, at_edge=blocked)
            x, f, g, h = moved, fn, gn, hn
            if cut or blocked:
                return _Step(x=x, precision=h, iterations=it + 1, converged=False, at_edge=True)
        return _Step(x=x, precision=h, iterations=trust.max_steps, converged=False, at_edge=False)


def _bounded_step(h: np.ndarray, g: np.ndarray, x: np.ndarray, c: Coordinates, *,
                  floor: float) -> tuple[np.ndarray, float]:
    """A Newton step for the objective with gradient `g` and Hessian `h` at `x` in the box, and its length in its
    metric: the coordinates at a bound that the step would push out of the box held (an active set, grown until no
    free coordinate at a bound is pushed out), the step solved over the rest in the Hessian's metric with every
    eigenvalue taken by its size and at least `floor`. Solved over the free coordinates, not zeroed after a solve over
    all of them: a full step with its outward components zeroed need not descend when the metric couples them."""
    lower, upper = x <= c.lower + AT_BOUND, x >= c.upper - AT_BOUND
    held = (lower & (g > 0)) | (upper & (g < 0))
    while True:
        free = np.flatnonzero(~held)
        step = np.zeros(len(x))
        if not len(free):
            return step, 0.0
        lam, v = np.linalg.eigh(h[np.ix_(free, free)])
        lam = np.clip(np.abs(lam), floor, None)
        part = -(v / lam) @ (v.T @ g[free])
        step[free] = part
        out = (lower & (step < 0)) | (upper & (step > 0))
        if not out.any():
            return step, math.sqrt(float(((v.T @ part) ** 2 * lam).sum()))
        held |= out


def _to_edge(a: np.ndarray, step: np.ndarray, *, metric: np.ndarray, radius: float, linearized: int) -> float:
    """The largest t >= 0 with the expansion's offset a + t step within `radius` in `metric` over the linearized
    coordinates: infinite if the step does not leave the region, 0 if a is already outside it."""
    a, b = a[:linearized], step[:linearized]
    qa, qb, qab = float(a @ metric @ a), float(b @ metric @ b), float(a @ metric @ b)
    if qb <= 0:
        return math.inf
    disc = qab * qab - qb * (qa - radius * radius)
    if disc < 0 or qa > radius * radius:
        return 0.0
    return max((-qab + math.sqrt(disc)) / qb, 0.0)

