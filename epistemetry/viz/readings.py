"""Readings: what turns a fit into a table's numbers (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md
§0), each computed and tested here once rather than per figure. numpy and the standard library only.

- `Marginal`: a belief at units, a centre and an interval each (the slice's intervals read it: `Credible`,
  `Predictive`, `Observed`).
- `Scored`: forecasts and their outcomes, a score each: z, the standardized error under both variances.
- `Grouped`: scored observations summarized by a window: the running root mean square of z
  (`CalibrationDrift`'s reading).

And the quantiles they need, computed without scipy (`viz` loads numpy alone, tests/test_layout.py): Student's t, by
its regularized incomplete beta function inverted to the last bit.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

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
    measurement, the value's own realized measurement variance, and z = (value - mean) / sqrt(var +
    measurement_var)."""

    value: Float[np.ndarray, "k"]
    mean: Float[np.ndarray, "k"]
    var: Float[np.ndarray, "k"]
    measurement_var: Float[np.ndarray, "k"]
    z: Float[np.ndarray, "k"]


def score(*, value: Sequence[float], mean: Sequence[float], var: Sequence[float],
          measurement_var: Sequence[float]) -> Scored:
    """Each forecast's z, under its predictive's variance and the value's own."""
    v, m, s, e = (np.array(a, dtype=float) for a in (value, mean, var, measurement_var))
    return Scored(value=v, mean=m, var=s, measurement_var=e, z=(v - m) / np.sqrt(s + e))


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
