"""Pareto-smoothed importance sampling: the largest importance weights replaced by the order statistics of a generalized
Pareto distribution fitted to them, and the fitted shape, k-hat, which says whether the weights can be trusted.

Vehtari, Simpson, Gelman, Yao and Gabry (2024), "Pareto smoothed importance sampling", *Journal of Machine Learning
Research* 25(72); the shape and scale by Zhang and Stephens (2009), "A new and efficient estimation method for the
generalized Pareto distribution", *Technometrics* 51(3), with the paper's weak prior on the shape.

Raw importance weights with a heavy upper tail have a mean a few draws decide. The tail's shape k is how heavy: the
weights have 1/k finite moments, and the paper finds the smoothed estimate reliable for k below about 0.7 at the sample
sizes a posterior has. So k-hat is both the repair's parameter and its diagnostic, and a caller compares it with a
threshold it states (`epistemetry.ratings.lfo.AboveKHat`).

The steps, each the published one, and each checked against ArviZ 0.23.4's `psislw` on fixed inputs
(tests/test_psis.py):

1. The tail is the M largest weights, M = ceil(min(S / 5, 3 sqrt(S))) of S draws: the paper's size at a relative
   efficiency of 1, which is what a caller with no estimate of it uses. The tail is every weight strictly above the
   (M + 1)-th largest, so ties at the cut are left in the body.
2. The tail's excesses over the cut, on the weights' own scale, are fitted by Zhang and Stephens' estimate: a
   posterior mean of the generalized Pareto's b = k / sigma over a grid of 30 + sqrt(M) values under a data-dependent
   prior, then k as the mean log excess ratio at it, shrunk toward 0.5 with the weight of ten observations.
3. The tail's weights are replaced, in their order, by the fitted distribution's quantiles at (j - 1/2) / M, and
   none is left above the largest raw weight.

A tail of fewer than five weights, or one the fit gives no finite shape for (every excess equal), is left as it is and
its k-hat is infinite: nothing says those weights can be trusted, so a threshold on k-hat fails them.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from epistemetry._shape import Float

#: Zhang and Stephens' prior on b = k / sigma: its scale is this many times the excesses' lower quartile.
_PRIOR_SCALE = 3.0
#: The paper's weak prior on the shape: k-hat is shrunk toward 0.5 with the weight of this many observations.
_PRIOR_OBSERVATIONS = 10.0
#: A tail smaller than this is not fitted.
_SMALLEST_TAIL = 5


class Smoothed(NamedTuple):
    """Importance weights after Pareto smoothing."""

    log_weights: np.ndarray     #: (S,), normalized: their exponentials sum to 1
    k_hat: float                #: the fitted tail's shape; inf where the tail could not be fitted

    @property
    def effective_draws(self) -> float:
        """Kish's effective sample size of the weights: 1 over the sum of their squares, the draws' count for
        uniform weights."""
        w = np.exp(self.log_weights)
        return float(1.0 / (w @ w))


class _Tail(NamedTuple):
    """A generalized Pareto distribution fitted to a tail's excesses."""

    shape: float
    scale: float


def tail_size(draws: int) -> int:
    """How many of `draws` weights are the tail: ceil(min(S / 5, 3 sqrt(S)))."""
    return math.ceil(min(draws / 5.0, 3.0 * math.sqrt(draws)))


def _fit_tail(excess: Float[np.ndarray, "m"]) -> _Tail:
    """Zhang and Stephens' estimate of a generalized Pareto distribution's shape and scale from `excess`, sorted
    ascending and positive, the shape under the paper's weak prior."""
    n = len(excess)
    grid = 30 + int(math.sqrt(n))
    b = 1.0 - np.sqrt(grid / (np.arange(1, grid + 1, dtype=np.float64) - 0.5))
    b = b / (_PRIOR_SCALE * excess[int(n / 4 + 0.5) - 1]) + 1.0 / excess[-1]
    k = np.log1p(-b[:, None] * excess).mean(axis=1)
    profile = n * (np.log(-(b / k)) - k - 1.0)
    weights = 1.0 / np.exp(profile - profile[:, None]).sum(axis=1)
    keep = weights >= 10.0 * np.finfo(np.float64).eps
    weights, b = weights[keep], b[keep]
    b_mean = float(np.sum(b * weights / weights.sum()))
    shape = float(np.log1p(-b_mean * excess).mean())
    return _Tail(shape=(n * shape + _PRIOR_OBSERVATIONS * 0.5) / (n + _PRIOR_OBSERVATIONS), scale=-shape / b_mean)


def _quantiles(tail: _Tail, m: int) -> np.ndarray:
    """The fitted distribution's quantiles at (j - 1/2) / m, j = 1..m: the expected order statistics, nearly."""
    log_survival = np.log1p(-(np.arange(0.5, m) / m))
    if abs(tail.shape) < np.finfo(np.float64).eps:
        return np.asarray(-tail.scale * log_survival)
    return np.asarray(tail.scale * np.expm1(-tail.shape * log_survival) / tail.shape)


def smooth(log_weights: Float[np.ndarray, "S"]) -> Smoothed:
    """`log_weights` (unnormalized, one per draw) with their upper tail Pareto-smoothed, and the tail's k-hat."""
    x = np.asarray(log_weights, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError(f"one log weight per draw, of at least two draws, got shape {x.shape}")
    if np.isnan(x).any() or not np.isfinite(x.max()):
        raise ValueError("a log weight is NaN, or none is finite")
    x = x - x.max()
    order = np.argsort(x)
    cut = max(float(x[order[-tail_size(len(x)) - 1]]), math.log(np.finfo(np.float64).tiny))
    tail = order[x[order] > cut]                        # the tail's draws, ascending by weight
    k_hat = math.inf
    if len(tail) >= _SMALLEST_TAIL:
        with np.errstate(divide="ignore", invalid="ignore"):   # a degenerate tail is reported by its shape
            fitted = _fit_tail(np.exp(x[tail]) - math.exp(cut))
        if math.isfinite(fitted.shape) and math.isfinite(fitted.scale) and fitted.scale > 0.0:
            k_hat = fitted.shape
            x = x.copy()
            x[tail] = np.minimum(np.log(_quantiles(fitted, len(tail)) + math.exp(cut)), 0.0)
    # the largest log weight is 0, so the sum is at least 1 and its log loses nothing
    return Smoothed(log_weights=np.asarray(x - math.log(float(np.exp(x).sum()))), k_hat=k_hat)
