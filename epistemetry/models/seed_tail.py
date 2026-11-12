"""A heavy tail for the noise of replicated results: a result's deviation from its target is Gaussian, or now and then
much wider.

A unit's results (a run's, say, under one random seed) deviate from the target they measure by the model's Gaussian
N(0, N), N the results' noise; under a `SeedTail` each unit's rows and columns of N are scaled by a factor of its own, a
Gaussian scale mixture. `ContaminatedSeeds` is the contaminated normal: the factor is 1, or with probability `wide` it is
`scale`. `GaussianSeeds` is no tail. The tail is a Strategy, resolved once by the consumer and handed to everything that
reads results under it.

THE TREATMENT is mean-field variational EM. Each unit's component is a latent with its own distribution q, its
responsibility rho (the probability it is wide). Given q, the bound on the results' log density depends on the targets
and the hyperparameters only through the Gaussian with each unit's deviation scaled by 1 / sqrt(E[w]), w its precision
scale (`ContaminatedSeeds.inflation`): so a consumer's Gaussian machinery runs unchanged on the inflated noise
(`inflated`). Given that Gaussian, each rho is the wide component's posterior share at the deviation's posterior second
moment E[e^2] (`ContaminatedSeeds.responsibilities`, `e_step`). Each unit's q is updated from its own E[e^2] alone: the
correlation between units' deviations enters the Gaussian but not q's update (the mean-field approximation).
`tailed_belief` runs a belief to the loop's fixed point.

THE PREDICTIVE of a result not yet read is the mixture over its unit's components (`components`, each a Gaussian:
`Predictive`), scored exactly (`mixture_score`): its log density, and its z, the standard normal quantile of its PIT,
which for one component is the usual z.

THE PARAMETERS. A campaign reads a unit or two from the tail in a hundred results, which cannot place `wide`; replicated
cells of a history can. `contamination_mle` is their maximum likelihood over cells of two or more replicates
(`TailCell`), each cell's mean flat and integrated out (`restricted_cell`) and every assignment of its replicates to the
two components summed exactly.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
from scipy import optimize, special

from epistemetry._shape import Bool, Float
from epistemetry.stats.belief import LinearGaussian
from epistemetry.stats.records import Recordable

_LOG_2PI = math.log(2 * math.pi)

#: The most replicates of one cell `contamination_mle` sums the assignments of (2^n each).
MAX_REPLICATES = 14


class Component(NamedTuple):
    """One component of a result's predictive: its `weight`, and the responsibility its unit is held at (0 the base
    component, 1 the wide one)."""

    weight: float
    responsibility: float


@runtime_checkable
class SeedTail(Protocol):
    """How far a unit's results may stray from their target. `wide`: the prior probability of the wide component.
    `responsibilities`: each unit's posterior probability of it, given its deviation's E[e^2] and its base variance.
    `inflation`: the sd factor a responsibility gives the unit's deviation in the variational Gaussian. `components`:
    a fresh result's predictive components, given its unit's probability of the wide one."""

    @property
    def wide(self) -> float: ...

    def responsibilities(self, e2: Float[np.ndarray, "r"], var: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]: ...

    def inflation(self, rho: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]: ...

    def components(self, p_wide: float) -> tuple[Component, ...]: ...


@dataclass(frozen=True, kw_only=True)
class GaussianSeeds(Recordable, namespace="epistemetry"):
    """No tail: every unit's deviation the base Gaussian."""

    @property
    def wide(self) -> float:
        return 0.0

    def responsibilities(self, e2: Float[np.ndarray, "r"], var: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]:
        return np.zeros(len(e2))

    def inflation(self, rho: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]:
        return np.ones(len(rho))

    def components(self, p_wide: float) -> tuple[Component, ...]:
        return (Component(weight=1.0, responsibility=0.0),)


@dataclass(frozen=True, kw_only=True)
class ContaminatedSeeds(Recordable, namespace="epistemetry"):
    """The contaminated normal: a unit's deviation is the base N(0, N_uu), or with probability `wide` N(0, scale^2
    N_uu)."""

    wide: float
    scale: float

    def __post_init__(self) -> None:
        if not (0.0 < self.wide < 1.0 and self.scale > 1.0):
            raise ValueError(f"a contaminated normal has 0 < wide < 1 and scale > 1, got {self.wide}, {self.scale}")

    def responsibilities(self, e2: Float[np.ndarray, "r"], var: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]:
        lw = math.log(self.wide) - math.log(self.scale) - e2 / (2.0 * self.scale ** 2 * var)
        lb = math.log1p(-self.wide) - e2 / (2.0 * var)
        return np.asarray(np.exp(lw - np.logaddexp(lw, lb)))

    def inflation(self, rho: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]:
        return np.asarray(1.0 / np.sqrt((1.0 - rho) + rho / self.scale ** 2))

    def components(self, p_wide: float) -> tuple[Component, ...]:
        return (Component(weight=1.0 - p_wide, responsibility=0.0), Component(weight=p_wide, responsibility=1.0))


@dataclass(frozen=True, kw_only=True)
class EStep(Recordable, namespace="epistemetry"):
    """The E-loop's budget: at most `passes` passes, stopped once no responsibility moves by more than `tolerance`."""

    passes: int
    tolerance: float

    def __post_init__(self) -> None:
        if self.passes < 1 or not self.tolerance >= 0:
            raise ValueError(f"an E-step takes at least one of its passes and a tolerance >= 0: {self}")


class TailFit(NamedTuple):
    """Where an E-loop stopped: the responsibilities, its passes, and whether it converged within them."""

    responsibilities: Float[np.ndarray, "r"]
    passes: int
    converged: bool


def inflated(noise: Float[np.ndarray, "r r"], factors: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r r"]:
    """`noise` with each result's row and column scaled by its factor (`noise` itself where every factor is 1)."""
    if np.all(factors == 1.0):
        return noise
    return np.asarray(factors[:, None] * noise * factors[None, :])


def second_moments(mean: Float[np.ndarray, "r"], cov: Float[np.ndarray, "r r"], noise: Float[np.ndarray, "r r"],
                   values: Float[np.ndarray, "r"]) -> Float[np.ndarray, "r"]:
    """E[e_r^2] of each result's deviation e = y - z under y = z + e, z ~ N(`mean`, `cov`), e ~ N(0, `noise`), given
    y = `values`: E[e | y] = N S^-1 (y - mean), Cov = N - N S^-1 N, S = cov + N."""
    s = cov + noise
    s = (s + s.T) / 2
    sol = np.linalg.solve(s, np.column_stack([values - mean, noise]))
    em = noise @ sol[:, 0]
    ev = np.diag(noise) - np.einsum("ij,ji->i", noise, sol[:, 1:])
    return np.asarray(em ** 2 + np.clip(ev, 0.0, None))


def e_step(tail: SeedTail, *, mean: Float[np.ndarray, "r"], cov: Float[np.ndarray, "r r"],
           noise: Float[np.ndarray, "r r"], values: Float[np.ndarray, "r"], start: Float[np.ndarray, "r"],
           held: Bool[np.ndarray, "r"], loop: EStep) -> TailFit:
    """Variational EM's E-loop over results given their targets' distribution N(`mean`, `cov`), each result its own
    unit: from responsibilities `start`, each pass reads the Gaussian at their inflation (the base noise `noise` scaled
    row and column) and sets every result not `held` to the wide component's posterior share at its E[e^2], its base
    variance `noise`'s diagonal."""
    rho = np.array(start, dtype=np.float64)
    var = np.diag(noise)
    for it in range(1, loop.passes + 1):
        if not len(rho):
            return TailFit(responsibilities=rho, passes=it, converged=True)
        e2 = second_moments(mean, cov, inflated(noise, tail.inflation(rho)), values)
        new = np.where(held, rho, tail.responsibilities(e2, var))
        moved = float(np.abs(new - rho).max())
        rho = new
        if moved <= loop.tolerance:
            return TailFit(responsibilities=rho, passes=it, converged=True)
    return TailFit(responsibilities=rho, passes=loop.passes, converged=False)


class TailedBelief(NamedTuple):
    """A belief at its E-loop's fixed point, each read unit's responsibility, and how the loop ended (over the units
    not held)."""

    belief: LinearGaussian
    responsibilities: dict[Hashable, float]
    fit: TailFit


def tailed_belief(tail: SeedTail, belief_of: Callable[[Mapping[Hashable, float]], LinearGaussian], *,
                  units: Sequence[Hashable], held: Mapping[Hashable, float], loop: EStep) -> TailedBelief:
    """A belief's E-loop. `belief_of` is the belief at given responsibilities (a unit it is not given is on the base
    component); `units` names the unit of each of its measurements. Each pass sets the responsibilities of the units
    present measurements read, but those `held`, from those measurements' E[e^2] under the belief, each base variance
    the belief's noise over the inflation squared. Each unit is read through at most one present measurement."""
    probe = belief_of(held)
    present = np.flatnonzero(probe.present)
    read = [units[int(i)] for i in present]
    if len(set(read)) != len(read):
        raise ValueError("a unit is read through more than one present measurement")
    free = [(k, u) for k, u in enumerate(read) if u not in held]
    rho: dict[Hashable, float] = {**held, **{u: 0.0 for _, u in free}}
    rows = np.array([k for k, _ in free], dtype=np.int64)

    def fit(converged: bool, passes: int) -> TailFit:
        return TailFit(responsibilities=np.array([rho[u] for _, u in free]), passes=passes, converged=converged)

    for it in range(1, loop.passes + 1):
        b = belief_of(rho)
        if not free:
            return TailedBelief(belief=b, responsibilities=rho, fit=fit(True, it))
        h = b.rows[present]
        noise = b.noise_cov[np.ix_(present, present)]
        e2 = second_moments(h @ b.prior_mean, h @ b.prior_cov @ h.T, noise, b.values[present])
        f = tail.inflation(np.array([rho[u] for _, u in free]))
        new = tail.responsibilities(e2[rows], np.diag(noise)[rows] / f ** 2)
        moved = max(abs(float(v) - rho[u]) for v, (_, u) in zip(new, free, strict=True))
        rho = {**rho, **{u: float(v) for v, (_, u) in zip(new, free, strict=True)}}
        if moved <= loop.tolerance:
            return TailedBelief(belief=belief_of(rho), responsibilities=rho, fit=fit(True, it))
    return TailedBelief(belief=belief_of(rho), responsibilities=rho, fit=fit(False, loop.passes))


class Predictive(NamedTuple):
    """One Gaussian component of a result's predictive."""

    weight: float
    mean: float
    sd: float


class Score(NamedTuple):
    """A result scored by its predictive: the predictive's mean and sd, the result's z (the standard normal quantile of
    its PIT) and its log density."""

    mean: float
    sd: float
    z: float
    log_density: float


def mixture_score(parts: Sequence[Predictive], *, value: float) -> Score:
    """`value` scored by the mixture of `parts` (weights summing to 1): its log density, and its z from the PIT in log
    space (the lower tail's log or the upper's, whichever is smaller, so a result far out keeps a finite z). One
    component is the Gaussian score exactly."""
    if not math.isclose(math.fsum(p.weight for p in parts), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"the components' weights must sum to 1, got {[p.weight for p in parts]}")
    if len(parts) == 1:
        (_, mu, sd), = parts
        z = (value - mu) / sd
        return Score(mean=mu, sd=sd, z=z, log_density=-0.5 * z * z - math.log(sd * math.sqrt(2 * math.pi)))
    kept = [p for p in parts if p.weight > 0.0]
    lw = np.log([p.weight for p in kept])
    zs = np.array([(value - p.mean) / p.sd for p in kept])
    sds = np.array([p.sd for p in kept])
    log_density = float(special.logsumexp(lw - 0.5 * zs ** 2 - np.log(sds * math.sqrt(2 * math.pi))))
    mean = math.fsum(p.weight * p.mean for p in kept)
    sd = math.sqrt(max(math.fsum(p.weight * (p.sd ** 2 + p.mean ** 2) for p in kept) - mean * mean, 0.0))
    lower = float(special.logsumexp(lw + special.log_ndtr(zs)))
    upper = float(special.logsumexp(lw + special.log_ndtr(-zs)))
    z = float(special.ndtri_exp(lower)) if lower < upper else -float(special.ndtri_exp(upper))
    return Score(mean=mean, sd=sd, z=z, log_density=log_density)


class TailCell(NamedTuple):
    """A cell's replicates: their values and each one's base variance."""

    values: Float[np.ndarray, "n"]
    variances: Float[np.ndarray, "n"]


def _restricted(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    """`restricted_cell` over leading axes: -1/2 [(n-1) log 2 pi + sum log d + log A + c - b^2 / A], A = sum 1/d,
    b = sum y/d, c = sum y^2/d (y centred first: the density does not depend on the centre)."""
    n = y.shape[-1]
    y = y - y.mean(axis=-1, keepdims=True)
    a = (1.0 / d).sum(-1)
    b = (y / d).sum(-1)
    c = (y * y / d).sum(-1)
    return np.asarray(-0.5 * ((n - 1) * _LOG_2PI + np.log(d).sum(-1) + np.log(a) + c - b * b / a))


def restricted_cell(cell: TailCell) -> float:
    """log of N(values; mu 1, diag(variances)) with mu flat and integrated out."""
    return float(_restricted(cell.values[None, :], cell.variances[None, :])[0])


class TailEstimate(NamedTuple):
    """`contamination_mle`'s answer: the tail's parameters, the log-likelihood there and the Gaussian's (no tail), and
    which parameters sit at their search's bound."""

    wide: float
    scale: float
    log_lik: float
    gaussian_log_lik: float
    at_bound: tuple[str, ...]

    def tail(self) -> ContaminatedSeeds:
        return ContaminatedSeeds(wide=self.wide, scale=self.scale)


def contamination_mle(cells: Sequence[TailCell], *, wide_bounds: tuple[float, float],
                      scale_bounds: tuple[float, float], grid_points: int) -> TailEstimate:
    """The contaminated normal's (wide, scale) by maximum likelihood over the cells' within-cell scatter: each cell's
    replicates N(mu, d_i), d_i its base variance times scale^2 for a replicate in the wide component, each replicate's
    component independent with probability `wide`, mu flat and integrated out, the assignments summed exactly. A grid
    of `grid_points` a side over log wide x log scale in the bounds, then L-BFGS-B from its best point."""
    groups: dict[int, list[TailCell]] = {}
    for c in cells:
        n = len(c.values)
        if n > MAX_REPLICATES:
            raise ValueError(f"a cell of {n} replicates: at most {MAX_REPLICATES} are summed over")
        if n < 2:
            raise ValueError("a cell needs two replicates or more: one has no scatter to read")
        groups.setdefault(n, []).append(c)
    if grid_points < 1:
        raise ValueError(f"the grid needs a point a side, got {grid_points}")
    packed = []
    for n, cs in groups.items():
        z = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
        packed.append((n, np.array([c.values for c in cs]), np.array([c.variances for c in cs]), z))

    def log_lik(lw: float, lk: float) -> float:
        total = 0.0
        for n, y, v, z in packed:
            d = v[:, None, :] * np.exp(2.0 * lk * z)[None, :, :]
            lr = _restricted(np.broadcast_to(y[:, None, :], d.shape), d)
            k = z.sum(1)
            prior = k * lw + (n - k) * math.log1p(-math.exp(lw))
            total += float(special.logsumexp(lr + prior[None, :], axis=1).sum())
        return total

    gaussian = math.fsum(float(_restricted(y, v).sum()) for _, y, v, _ in packed)
    lo = np.log([wide_bounds[0], scale_bounds[0]])
    hi = np.log([wide_bounds[1], scale_bounds[1]])
    grid = [(float(a), float(b)) for a in np.linspace(lo[0], hi[0], grid_points)
            for b in np.linspace(lo[1], hi[1], grid_points)]
    best = max(grid, key=lambda p: log_lik(*p))
    def negative(p: Float[np.ndarray, "2"]) -> float:
        return -log_lik(float(p[0]), float(p[1]))

    res = optimize.minimize(negative, np.array(best, dtype=np.float64), method="L-BFGS-B",
                            bounds=[(float(a), float(b)) for a, b in zip(lo, hi, strict=True)])
    x = res.x if -res.fun >= log_lik(*best) else np.array(best)
    at = tuple(name for name, v, a, b in (("wide", x[0], lo[0], hi[0]), ("scale", x[1], lo[1], hi[1]))
               if v - a < 1e-3 or b - v < 1e-3)
    return TailEstimate(wide=math.exp(float(x[0])), scale=math.exp(float(x[1])),
                        log_lik=log_lik(float(x[0]), float(x[1])), gaussian_log_lik=gaussian, at_bound=at)

