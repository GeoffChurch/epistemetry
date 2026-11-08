"""Readings: what turns a fit into a table's numbers (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md
§0), each computed and tested here once rather than per figure. numpy and the standard library only.

- `Marginal`: a belief at units, a centre and an interval each (the slice's intervals read it: `Credible`,
  `Predictive`, `Observed`, `Estimated`).
- `Joint`: joint draws of units' values, and the probability of events on them: each unit's rank
  (`rank_probabilities`).
- `Scored`: forecasts and their outcomes, a score each: z, the standardized error under both variances, and the
  probability integral transform's interval (the predictive's CDF just below and at the value).
- `Grouped`: scored observations summarized by a window, by bins or by cells, each with its interval: the running root
  mean square of z (`CalibrationDrift`'s reading); the PIT's histogram with its binomial band (`pit_histogram`); binary
  outcomes' frequency in groups of equal count with its Jeffreys interval (`reliability`); a cell's standardized
  residual (`standardized_sum`).

And the quantiles they need, computed without scipy (`viz` loads numpy alone, tests/test_layout.py): Student's t and
Beta, by the regularized incomplete beta function inverted to the last bit, and the binomial's, by its summed mass.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue

# ---------------------------------------------------------------------------------------------------------------------
# Marginal: a belief at units
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class Marginal(ByValue):
    """An interval's reading of some units, on the model's scale: each one's centre and ends (NaN where there is
    none), and a note where the table should say why."""

    centre: Float[np.ndarray, "k"]
    lo: Float[np.ndarray, "k"]
    hi: Float[np.ndarray, "k"]
    notes: tuple[str, ...]


# ---------------------------------------------------------------------------------------------------------------------
# Scored: each forecast against its outcome
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class Scored(ByValue):
    """Forecasts scored against their outcomes: each value, its predictive's mean and variance for an exact
    measurement, the value's own realized measurement variance, z = (value - mean) / sqrt(var + measurement_var), and
    the probability integral transform's interval [pit_lo, pit_hi] (equal ends for a continuous predictive)."""

    value: Float[np.ndarray, "k"]
    mean: Float[np.ndarray, "k"]
    var: Float[np.ndarray, "k"]
    measurement_var: Float[np.ndarray, "k"]
    z: Float[np.ndarray, "k"]
    pit_lo: Float[np.ndarray, "k"]
    pit_hi: Float[np.ndarray, "k"]


def score(*, value: Sequence[float], mean: Sequence[float], var: Sequence[float], measurement_var: Sequence[float],
          pit_lo: Sequence[float], pit_hi: Sequence[float]) -> Scored:
    """Each forecast's z, under its predictive's variance and the value's own, beside its PIT interval."""
    v, m, s, e, lo, hi = (np.array(a, dtype=float) for a in (value, mean, var, measurement_var, pit_lo, pit_hi))
    return Scored(value=v, mean=m, var=s, measurement_var=e, z=(v - m) / np.sqrt(s + e), pit_lo=lo, pit_hi=hi)


def normal_cdf(x: Float[np.ndarray, "k"]) -> Float[np.ndarray, "k"]:
    """The standard normal's CDF, elementwise, by the standard library's erfc (numpy has none)."""
    return np.array([0.5 * math.erfc(-v / math.sqrt(2.0)) for v in np.ravel(x)], dtype=float).reshape(x.shape)


# ---------------------------------------------------------------------------------------------------------------------
# Joint: events on joint draws
# ---------------------------------------------------------------------------------------------------------------------


def rank_probabilities(draws: Float[np.ndarray, "d u"], *, descending: bool) -> Float[np.ndarray, "u r"]:
    """P(unit j holds rank r + 1), the share of the joint draws in which it does, rank 1 the largest when
    `descending` and the smallest otherwise; units tied in a draw share the ranks they span equally."""
    v = -draws if descending else draws
    d, u = v.shape
    out = np.zeros((u, u))
    ordered = np.sort(v, axis=1)
    for i in range(d):
        below = np.searchsorted(ordered[i], v[i], side="left")
        ties = np.searchsorted(ordered[i], v[i], side="right") - below
        lone = ties == 1
        out[np.nonzero(lone)[0], below[lone]] += 1.0
        for j in np.nonzero(~lone)[0]:
            out[j, below[j]:below[j] + ties[j]] += 1.0 / ties[j]
    return out / d


# ---------------------------------------------------------------------------------------------------------------------
# Grouped: scored observations by a window
# ---------------------------------------------------------------------------------------------------------------------


def running_rms(z: Float[np.ndarray, "k"], *, window: int) -> Float[np.ndarray, "k"]:
    """The root mean square of each window of `window` consecutive z's, ending at each z (NaN before the window is
    full), computed as `CalibrationDrift.reading` computes it, so the two agree to the bit."""
    out = np.full(z.shape, np.nan)
    for i in range(window - 1, len(z)):
        recent = z[i - window + 1:i + 1]
        out[i] = float(np.sqrt(np.mean(recent ** 2)))
    return out


@dataclass(frozen=True, eq=False, kw_only=True)
class Grouped(ByValue):
    """Scored observations summarized group by group (bins of [0, 1], groups of equal count): each group's
    forecasts, its summary (a bin's mass, a group's frequency) and its interval's ends."""

    n: Float[np.ndarray, "g"]
    summary: Float[np.ndarray, "g"]
    lo: Float[np.ndarray, "g"]
    hi: Float[np.ndarray, "g"]


def pit_histogram(lo: Float[np.ndarray, "k"], hi: Float[np.ndarray, "k"], *, bins: int,
                  level: float) -> Grouped:
    """The nonrandomized PIT's histogram over `bins` equal bins of [0, 1] (Czado, Gneiting and Held 2009): each
    forecast's unit mass at its PIT when its interval [lo, hi] has no width, else spread uniformly over it, so the
    histogram is deterministic and its total the forecasts' number. Each bin's band is the central `level` interval of
    a Binomial(n, 1 / bins) count, the flat height n / bins its centre under calibration."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    mass = np.zeros(bins)
    point = hi <= lo
    at = np.clip(np.searchsorted(edges, lo[point], side="right") - 1, 0, bins - 1)
    np.add.at(mass, at, 1.0)
    a, b = lo[~point], hi[~point]
    overlap = np.clip(np.minimum(b[:, None], edges[None, 1:]) - np.maximum(a[:, None], edges[None, :-1]), 0.0, None)
    mass += (overlap / (b - a)[:, None]).sum(axis=0)
    n = len(lo)
    lo_, hi_ = binomial_quantile((1 - level) / 2, n=n, p=1 / bins), binomial_quantile((1 + level) / 2, n=n, p=1 / bins)
    return Grouped(n=np.full(bins, float(n)), summary=mass, lo=np.full(bins, float(lo_)), hi=np.full(bins, float(hi_)))


def equal_count(p: Float[np.ndarray, "k"], *, groups: int) -> list[np.ndarray]:
    """The indices of `p` sorted by it (ties in their given order) and split into `groups` of equal count, as near as
    the count allows (sizes differing by at most one)."""
    if groups > len(p):
        raise ValueError(f"{len(p)} forecasts cannot make {groups} groups of equal count")
    return list(np.array_split(np.argsort(p, kind="stable"), groups))


class Ends(NamedTuple):
    """An interval's two ends."""

    lo: float
    hi: float


class Groups(NamedTuple):
    """Observations in groups: each group's indices (`members`), and its reading (`grouped`)."""

    members: list[np.ndarray]
    grouped: Grouped


def reliability(p: Float[np.ndarray, "k"], value: Float[np.ndarray, "k"], *, groups: int, level: float) -> Groups:
    """Binary outcomes in `groups` groups of equal count by their forecast `p` (`equal_count`), each group's observed
    frequency with its Jeffreys interval at `level`, the Beta(k + 1/2, n - k + 1/2) distribution's central quantiles;
    and the groups' indices."""
    split = equal_count(p, groups=groups)
    n = np.array([len(g) for g in split], dtype=float)
    k = np.array([float(value[g].sum()) for g in split])
    ends = [jeffreys(int(kk), int(nn), level=level) for kk, nn in zip(k, n, strict=True)]
    return Groups(members=split, grouped=Grouped(n=n, summary=k / n, lo=np.array([e.lo for e in ends]),
                                                 hi=np.array([e.hi for e in ends])))


def jeffreys(k: int, n: int, *, level: float) -> Ends:
    """The Jeffreys interval of `k` successes in `n`: Beta(k + 1/2, n - k + 1/2)'s quantiles at (1 -+ level) / 2."""
    a, b = k + 0.5, n - k + 0.5
    return Ends(lo=beta_quantile((1 - level) / 2, a=a, b=b), hi=beta_quantile((1 + level) / 2, a=a, b=b))


def standardized_sum(*, value: Float[np.ndarray, "k"], mean: Float[np.ndarray, "k"], var: Float[np.ndarray, "k"],
                     measurement_var: Float[np.ndarray, "k"]) -> float:
    """A cell's total standardized: sum(value - mean) / sqrt(sum(var + measurement_var)), about N(0, 1) under a
    calibrated forecast when the cell's forecasts are independent."""
    return float(np.sum(value - mean) / math.sqrt(float(np.sum(var + measurement_var))))


# ---------------------------------------------------------------------------------------------------------------------
# Quantiles without scipy
# ---------------------------------------------------------------------------------------------------------------------


def t_quantile(p: float, *, dof: int) -> float:
    """Student's t quantile at `p` with `dof` degrees of freedom, without scipy: the upper tail is half a regularized
    incomplete beta function, I_{dof/(dof+t^2)}(dof/2, 1/2), inverted by bisection to the last bit."""
    if not 0.0 < p < 1.0 or dof < 1:
        raise ValueError(f"a t quantile needs p in (0, 1) and at least one degree of freedom, got p={p}, dof={dof}")
    if p < 0.5:
        return -t_quantile(1.0 - p, dof=dof)
    tail = 1.0 - p
    lo, hi = 0.0, 1.0
    while _t_upper(hi, dof) > tail:
        lo, hi = hi, 2.0 * hi
    while True:
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            return mid
        if _t_upper(mid, dof) > tail:
            lo = mid
        else:
            hi = mid


def beta_quantile(q: float, *, a: float, b: float) -> float:
    """The Beta(a, b) quantile at `q`, without scipy: the regularized incomplete beta function inverted by bisection
    to the last bit."""
    if not 0.0 < q < 1.0 or a <= 0 or b <= 0:
        raise ValueError(f"a Beta quantile needs q in (0, 1) and positive shapes, got q={q}, a={a}, b={b}")
    lo, hi = 0.0, 1.0
    while True:
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            return mid
        if beta_regularized(a, b, mid) < q:
            lo = mid
        else:
            hi = mid


def binomial_quantile(q: float, *, n: int, p: float) -> int:
    """The Binomial(n, p) quantile at `q`: the least k whose cumulative mass reaches q."""
    if not 0.0 < q < 1.0 or not 0.0 < p < 1.0 or n < 0:
        raise ValueError(f"a binomial quantile needs q and p in (0, 1) and n >= 0, got q={q}, p={p}, n={n}")
    total = 0.0
    for k in range(n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p)
                          + (n - k) * math.log1p(-p))
        if total >= q:
            return k
    return n


def _t_upper(t: float, dof: int) -> float:
    """P(T > t) for t >= 0."""
    return 0.5 * beta_regularized(dof / 2, 0.5, dof / (dof + t * t))


def beta_regularized(a: float, b: float, x: float) -> float:
    """I_x(a, b) by its continued fraction (Numerical Recipes' betacf, Lentz's method), on the side where it
    converges fast."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1.0 - x) / b


def _nonzero(v: float) -> float:
    """`v`, or the smallest number the continued fraction divides by in its place (Lentz's method)."""
    tiny = 1e-300
    return tiny if abs(v) < tiny else v


def _beta_fraction(a: float, b: float, x: float) -> float:
    c, d = 1.0, 1.0 / _nonzero(1.0 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, 1000):
        for aa in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                   -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 / _nonzero(1.0 + aa * d)
            c = _nonzero(1.0 + aa / c)
            h *= d * c
        if abs(d * c - 1.0) < 1e-16:
            return h
    raise ArithmeticError(f"the incomplete beta fraction did not converge (a={a}, b={b}, x={x})")
