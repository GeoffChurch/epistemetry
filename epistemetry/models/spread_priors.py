"""The priors on a model's spreads, as Strategies over named hyperparameters (the latent-model spec, §7; step 3's plan,
D3): which spreads share a prior, and what that prior is, chosen once where the caller is configured.

A treatment claims spreads by name and owns the coordinates they are carried in: the position a sampler moves and the
point a mode fit optimises. It gives each claimed spread's log from its coordinates, the log prior density of the
coordinates (every Jacobian included, every normalising constant included, so a log evidence is a proper one), and that
density's gradient with the gradient of the rest of a log density in the log spreads pulled back to the coordinates.

- `JointDivision`: the quality's spreads under one prior (`epistemetry.stats.shares`, a consumer's
  benchmark spec decision 36): the total W, Gamma(2) with its mode stated, and its division, the residual's
  share Beta(2, 1) and the factors' shares of the rest Dirichlet(1).
- `PenalizedComplexity`: independent exponential priors at a stated rate (Simpson et al., 2017): a term is off unless
  the data demand it.
- `Pooled`: each group's log spreads drawn from a population whose mean and scale are themselves learned, so a spread
  with little data borrows from its group's. A group is named (`SpreadGroup`), and its coordinates by its name.

**The mode fit reads each spread's density on its own scale, not its log's** (`on_log_scale` names the coordinates
that are logs of a spread or a scale). A penalized-complexity prior's mode on the spread's own scale is zero, the term
absent, which is the point of it; on the log scale its Jacobian would move the mode off zero. A mode fit therefore
subtracts those coordinates from the log prior (`mode_log_prior`); a sampler reads the log prior as it is.

`floor`, `cap` and every start are required: each changes a fit where the data are thin.
"""
from __future__ import annotations

import math
from collections.abc import Set
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.special import gammaln

from epistemetry._shape import Float
from epistemetry.stats import shares
from epistemetry.stats.records import Recordable

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

#: A coordinate's bounds for a mode fit: (lower, upper), None where it is unbounded.
Bound = tuple[float | None, float | None]


@runtime_checkable
class Treatment(Protocol):
    @property
    def spreads(self) -> tuple[str, ...]:
        """The spreads it claims, in the order `log_spreads` gives them."""
        ...

    @property
    def coordinates(self) -> tuple[str, ...]:
        """Its coordinates' names, in order."""
        ...

    @property
    def on_log_scale(self) -> tuple[bool, ...]:
        """Per coordinate, whether it is the log of a spread or a scale (the mode fit reads those on their own
        scale)."""
        ...

    def over(self, used: Set[str]) -> Treatment:
        """The same prior over the spreads among `used` (a design's, where the drop rule left a factor out)."""
        ...

    def log_spreads(self, x: Float[np.ndarray, "*b c"]) -> Float[np.ndarray, "*b s"]:
        """Each claimed spread's log at coordinates `x`."""
        ...

    def log_prior(self, x: Float[np.ndarray, "c"],
                  g: Float[np.ndarray, "s"]) -> tuple[float, Float[np.ndarray, "c"]]:
        """The log prior density of `x`, and its gradient plus `g` (the rest's gradient in each claimed log spread)
        pulled back to `x`."""
        ...

    def bounds(self) -> tuple[Bound, ...]:
        """Each coordinate's bounds in a mode fit."""
        ...

    def start(self) -> Float[np.ndarray, "c"]:
        """Where a mode fit starts, and what a sampler's chains start around."""
        ...

    def sample(self, rng: np.random.Generator, n: int) -> Float[np.ndarray, "n s"]:
        """`n` draws of the claimed spreads from the prior."""
        ...


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x))))


def mode_log_prior(t: Treatment, x: Float[np.ndarray, "c"],
                   g: Float[np.ndarray, "s"]) -> tuple[float, Float[np.ndarray, "c"]]:
    """The log prior a mode fit maximises: each spread's density on its own scale (`log_prior` less the log-scale
    coordinates' Jacobians), with its gradient as `log_prior`'s."""
    lp, grad = t.log_prior(x, g)
    on = np.asarray(t.on_log_scale, dtype=bool)
    return lp - float(np.sum(x[on])), grad - on


def _positive(name: str, x: float) -> None:
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {x}")


def _floor_cap(floor: float, cap: float) -> None:
    _positive("floor", floor)
    _positive("cap", cap)
    if not floor < cap:
        raise ValueError(f"the floor {floor} must lie below the cap {cap}")


def _distinct(names: tuple[str, ...], what: str) -> None:
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"{what} names {twice} twice")


@dataclass(frozen=True, kw_only=True)
class JointDivision(Recordable, namespace="epistemetry"):
    """The residual's spread and the factors' under one prior on their total and its division
    (`epistemetry.stats.shares`): W^2 = residual^2 + sum of the factors' squares, W ~ Gamma(2) with mode `total_mode`,
    the residual's share of W^2 Beta(2, 1), the factors' shares of the rest Dirichlet(1). Its coordinates are log W,
    then the division's (`shares.divide`). With no factors the residual is W. In a mode fit log W lies in
    [log floor, log cap], and starts at log `start` with an even division."""

    total: str               #: W's name, for readouts: no factor reads it
    residual: str
    factors: tuple[str, ...]
    total_mode: float
    floor: float
    cap: float
    start_total: float

    def __post_init__(self) -> None:
        _distinct((self.total, self.residual, *self.factors), "a joint division")
        _positive("total_mode", self.total_mode)
        _floor_cap(self.floor, self.cap)
        if not self.floor <= self.start_total <= self.cap:
            raise ValueError(f"the total's start {self.start_total} must lie in [{self.floor}, {self.cap}]")

    @property
    def spreads(self) -> tuple[str, ...]:
        return (self.residual, *self.factors)

    @property
    def coordinates(self) -> tuple[str, ...]:
        k = len(self.factors)
        division = (f"logit share[{self.residual}]",
                    *(f"log share[{f}] / share[{self.factors[-1]}]" for f in self.factors[:-1])) if k else ()
        return (f"log {self.total}", *division)

    @property
    def on_log_scale(self) -> tuple[bool, ...]:
        return (True, *(False,) * shares.n_coords(len(self.factors)))

    def over(self, used: Set[str]) -> JointDivision:
        if self.residual not in used:
            raise ValueError(f"the joint division's residual {self.residual!r} is read by no factor of the design")
        return JointDivision(total=self.total, residual=self.residual,
                             factors=tuple(f for f in self.factors if f in used), total_mode=self.total_mode,
                             floor=self.floor, cap=self.cap, start_total=self.start_total)

    def log_spreads(self, x: Float[np.ndarray, "*b c"]) -> Float[np.ndarray, "*b s"]:
        """In logs throughout (log rho = -softplus(-c), log(1 - rho) = -softplus(c), log pi by log-sum-exp), so a
        coordinate far out, where a sampler's warmup may step, gives a finite log rather than the log of an
        underflowed share."""
        x = np.asarray(x, dtype=np.float64)
        k = len(self.factors)
        log_w = x[..., :1]
        if k == 0:
            return log_w
        c = x[..., 1:2]
        y = np.concatenate([x[..., 2:], np.zeros((*x.shape[:-1], 1))], axis=-1)
        top = y.max(axis=-1, keepdims=True)
        log_pi = y - (top + np.log(np.sum(np.exp(y - top), axis=-1, keepdims=True)))
        return np.concatenate([log_w - 0.5 * _softplus(-c), log_w + 0.5 * (-_softplus(c) + log_pi)], axis=-1)

    def log_prior(self, x: Float[np.ndarray, "c"],
                  g: Float[np.ndarray, "s"]) -> tuple[float, Float[np.ndarray, "c"]]:
        k = len(self.factors)
        c = x[1:]
        w = math.exp(float(x[0]))
        # Gamma(2, scale m) in log W, its Jacobian W included: W^2 exp(-W / m) / m^2.
        lp = 2.0 * float(x[0]) - w / self.total_mode - 2.0 * math.log(self.total_mode)
        if k:   # Beta(2, 1)'s normaliser 2, Dirichlet(1)'s Gamma(k); `shares.log_prior` holds the rest
            lp += math.log(2.0) + float(gammaln(k)) + shares.log_prior(c, k)
        grad = np.empty(len(x))
        grad[0] = float(g[0]) + float(np.sum(g[1:])) + 2.0 - w / self.total_mode
        grad[1:] = shares.gradient(c, k, float(g[0]), np.asarray(g[1:], dtype=np.float64))
        return lp, grad

    def bounds(self) -> tuple[Bound, ...]:
        return ((math.log(self.floor), math.log(self.cap)), *((None, None),) * shares.n_coords(len(self.factors)))

    def start(self) -> Float[np.ndarray, "c"]:
        return np.concatenate([[math.log(self.start_total)], np.zeros(shares.n_coords(len(self.factors)))])

    def sample(self, rng: np.random.Generator, n: int) -> Float[np.ndarray, "n s"]:
        w = rng.gamma(2.0, self.total_mode, n)
        res, fac = shares.spreads(np.log(w), shares.sample(rng, len(self.factors), n))
        return np.concatenate([res[:, None], fac], axis=1)


@dataclass(frozen=True, kw_only=True)
class PenalizedComplexity(Recordable, namespace="epistemetry"):
    """Each of `spreads` exponential at `rate`, independently, in its log as a coordinate. In a mode fit each lies in
    [floor, cap] and starts at `start`; the prior's mode there is the floor, the term absent."""

    spreads: tuple[str, ...]
    rate: float
    floor: float
    cap: float
    start_spread: float

    def __post_init__(self) -> None:
        _distinct(self.spreads, "a penalized-complexity prior")
        _positive("rate", self.rate)
        _floor_cap(self.floor, self.cap)
        if not self.floor <= self.start_spread <= self.cap:
            raise ValueError(f"the start {self.start_spread} must lie in [{self.floor}, {self.cap}]")

    @property
    def coordinates(self) -> tuple[str, ...]:
        return tuple(f"log {s}" for s in self.spreads)

    @property
    def on_log_scale(self) -> tuple[bool, ...]:
        return (True,) * len(self.spreads)

    def over(self, used: Set[str]) -> PenalizedComplexity:
        return PenalizedComplexity(spreads=tuple(s for s in self.spreads if s in used), rate=self.rate,
                                   floor=self.floor, cap=self.cap, start_spread=self.start_spread)

    def log_spreads(self, x: Float[np.ndarray, "*b c"]) -> Float[np.ndarray, "*b s"]:
        return np.asarray(x, dtype=np.float64)

    def log_prior(self, x: Float[np.ndarray, "c"],
                  g: Float[np.ndarray, "s"]) -> tuple[float, Float[np.ndarray, "c"]]:
        sig = np.exp(x)
        return (float(np.sum(math.log(self.rate) - self.rate * sig + x)),
                np.asarray(g, dtype=np.float64) + 1.0 - self.rate * sig)

    def bounds(self) -> tuple[Bound, ...]:
        return ((math.log(self.floor), math.log(self.cap)),) * len(self.spreads)

    def start(self) -> Float[np.ndarray, "c"]:
        return np.full(len(self.spreads), math.log(self.start_spread))

    def sample(self, rng: np.random.Generator, n: int) -> Float[np.ndarray, "n s"]:
        return rng.exponential(1.0 / self.rate, size=(n, len(self.spreads)))


@dataclass(frozen=True, kw_only=True)
class SpreadGroup(Recordable, namespace="epistemetry"):
    """One population of a pooled prior: its `name`, which names its coordinates (`Pooled.mean_coordinate`,
    `Pooled.scale_coordinate`), and the spreads drawn from it."""

    name: str
    spreads: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Pooled(Recordable, namespace="epistemetry"):
    """Each group's log spreads from a population: log sigma_i = m_g + s_g eps_i, m_g ~ N(mean, mean_sd^2), s_g
    half-normal with `scale`, eps_i ~ N(0, 1). A spread with little data then sits near its group's, not at a
    penalized-complexity prior's zero (consumer's weakly informative choice: mean log 0.25, mean_sd 1.5, scale 1, each
    term's instruments a group). Coordinates per group: m_g, log s_g, then each spread's eps, each named by the group
    or the spread, so a reader finds a group's coordinates by name, never by position. Starts at m_g = log
    `start_spread`, s_g = `start_scale`, eps = 0; unbounded."""

    groups: tuple[SpreadGroup, ...]
    mean: float
    mean_sd: float
    scale: float
    start_spread: float
    start_scale: float

    def __post_init__(self) -> None:
        _distinct(tuple(s for g in self.groups for s in g.spreads), "a pooled prior")
        _distinct(tuple(g.name for g in self.groups), "a pooled prior's groups")
        if any(not g.spreads for g in self.groups):
            raise ValueError("a pooled prior's group needs at least one spread")
        if not math.isfinite(self.mean):
            raise ValueError(f"mean must be finite, got {self.mean}")
        for name, v in (("mean_sd", self.mean_sd), ("scale", self.scale), ("start_spread", self.start_spread),
                        ("start_scale", self.start_scale)):
            _positive(name, v)

    @staticmethod
    def mean_coordinate(group: str) -> str:
        """The name of group `group`'s mean m_g among the coordinates."""
        return f"mean[{group}]"

    @staticmethod
    def scale_coordinate(group: str) -> str:
        """The name of group `group`'s log scale, log s_g, among the coordinates."""
        return f"log scale[{group}]"

    @property
    def spreads(self) -> tuple[str, ...]:
        return tuple(s for g in self.groups for s in g.spreads)

    @property
    def coordinates(self) -> tuple[str, ...]:
        return tuple(c for g in self.groups
                     for c in (self.mean_coordinate(g.name), self.scale_coordinate(g.name),
                               *(f"eps[{s}]" for s in g.spreads)))

    @property
    def on_log_scale(self) -> tuple[bool, ...]:
        return tuple(b for g in self.groups for b in (False, True, *(False,) * len(g.spreads)))

    def over(self, used: Set[str]) -> Pooled:
        kept = (SpreadGroup(name=g.name, spreads=tuple(s for s in g.spreads if s in used)) for g in self.groups)
        return Pooled(groups=tuple(g for g in kept if g.spreads), mean=self.mean, mean_sd=self.mean_sd,
                      scale=self.scale, start_spread=self.start_spread, start_scale=self.start_scale)

    def _split(self) -> list[tuple[int, int]]:
        """Each group's (start of its coordinates, its size)."""
        out, at = [], 0
        for g in self.groups:
            out.append((at, len(g.spreads)))
            at += 2 + len(g.spreads)
        return out

    def log_spreads(self, x: Float[np.ndarray, "*b c"]) -> Float[np.ndarray, "*b s"]:
        x = np.asarray(x, dtype=np.float64)
        return np.concatenate([x[..., a:a + 1] + np.exp(x[..., a + 1:a + 2]) * x[..., a + 2:a + 2 + n]
                               for a, n in self._split()], axis=-1) if self.groups else np.empty((*x.shape[:-1], 0))

    def log_prior(self, x: Float[np.ndarray, "c"],
                  g: Float[np.ndarray, "s"]) -> tuple[float, Float[np.ndarray, "c"]]:
        lp = 0.0
        grad = np.empty(len(x))
        at = 0
        for a, n in self._split():
            m, ls, eps = float(x[a]), float(x[a + 1]), x[a + 2:a + 2 + n]
            s = math.exp(ls)
            gs = np.asarray(g[at:at + n], dtype=np.float64)
            lp += (-0.5 * ((m - self.mean) / self.mean_sd) ** 2 - math.log(self.mean_sd) - _HALF_LOG_2PI
                   + math.log(2.0) - math.log(self.scale) - _HALF_LOG_2PI - 0.5 * (s / self.scale) ** 2 + ls
                   - 0.5 * float(eps @ eps) - n * _HALF_LOG_2PI)
            grad[a] = -(m - self.mean) / self.mean_sd ** 2 + float(gs.sum())
            grad[a + 1] = -(s / self.scale) ** 2 + 1.0 + s * float(gs @ eps)
            grad[a + 2:a + 2 + n] = -eps + gs * s
            at += n
        return lp, grad

    def bounds(self) -> tuple[Bound, ...]:
        return ((None, None),) * len(self.coordinates)

    def start(self) -> Float[np.ndarray, "c"]:
        return np.concatenate([[math.log(self.start_spread), math.log(self.start_scale), *np.zeros(len(g.spreads))]
                               for g in self.groups]) if self.groups else np.empty(0)

    def sample(self, rng: np.random.Generator, n: int) -> Float[np.ndarray, "n s"]:
        out = [np.exp(rng.normal(self.mean, self.mean_sd, (n, 1))
                      + np.abs(rng.normal(0.0, self.scale, (n, 1))) * rng.standard_normal((n, len(g.spreads))))
               for g in self.groups]
        return np.concatenate(out, axis=1) if out else np.empty((n, 0))


@dataclass(frozen=True, kw_only=True)
class Treatments(Recordable, namespace="epistemetry"):
    """A model's treatments together, each spread claimed by exactly one: itself a treatment over every spread they
    claim, its coordinates theirs in turn."""

    treatments: tuple[Treatment, ...]

    def __post_init__(self) -> None:
        _distinct(self.spreads, "the treatments together")

    @property
    def spreads(self) -> tuple[str, ...]:
        return tuple(s for t in self.treatments for s in t.spreads)

    @property
    def coordinates(self) -> tuple[str, ...]:
        return tuple(c for t in self.treatments for c in t.coordinates)

    @property
    def on_log_scale(self) -> tuple[bool, ...]:
        return tuple(b for t in self.treatments for b in t.on_log_scale)

    def claim(self, spreads: Set[str]) -> None:
        """Refuse unless the treatments claim exactly `spreads` (every spread a model's factors declare)."""
        unclaimed = sorted(spreads - set(self.spreads))
        foreign = sorted(set(self.spreads) - spreads)
        if unclaimed or foreign:
            raise ValueError(f"every declared spread is claimed by one treatment: unclaimed {unclaimed}, claimed but "
                             f"not declared {foreign}")

    def over(self, used: Set[str]) -> Treatments:
        return Treatments(treatments=tuple(t.over(used) for t in self.treatments))

    def _cuts(self) -> list[tuple[int, int, int, int]]:
        """Each treatment's (coordinate start, stop, spread start, stop)."""
        out, c, s = [], 0, 0
        for t in self.treatments:
            nc, ns = len(t.coordinates), len(t.spreads)
            out.append((c, c + nc, s, s + ns))
            c, s = c + nc, s + ns
        return out

    def log_spreads(self, x: Float[np.ndarray, "*b c"]) -> Float[np.ndarray, "*b s"]:
        x = np.asarray(x, dtype=np.float64)
        parts = [t.log_spreads(x[..., a:b]) for t, (a, b, _, _) in zip(self.treatments, self._cuts(), strict=True)]
        return np.concatenate(parts, axis=-1) if parts else np.empty((*x.shape[:-1], 0))

    def log_prior(self, x: Float[np.ndarray, "c"],
                  g: Float[np.ndarray, "s"]) -> tuple[float, Float[np.ndarray, "c"]]:
        lp = 0.0
        grad = np.empty(len(x))
        for t, (a, b, p, q) in zip(self.treatments, self._cuts(), strict=True):
            v, grad[a:b] = t.log_prior(x[a:b], g[p:q])
            lp += v
        return lp, grad

    def bounds(self) -> tuple[Bound, ...]:
        return tuple(b for t in self.treatments for b in t.bounds())

    def start(self) -> Float[np.ndarray, "c"]:
        parts = [t.start() for t in self.treatments]
        return np.concatenate(parts) if parts else np.empty(0)

    def sample(self, rng: np.random.Generator, n: int) -> Float[np.ndarray, "n s"]:
        parts = [t.sample(rng, n) for t in self.treatments]
        return np.concatenate(parts, axis=1) if parts else np.empty((n, 0))
