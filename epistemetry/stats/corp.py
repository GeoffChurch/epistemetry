"""CORP: a reliability diagram without bins, and the score decomposition it carries.

Dimitriadis, Gneiting and Jordan, "Stable reliability diagrams for probabilistic classifiers",
PNAS 118(8), 2021. A binary forecast is calibrated when, among the cases it gives probability p,
the event happens a share p of the time. Every outcome is 0 or 1, so that share has to be
estimated, and binning the forecasts makes the estimate depend on where the bin edges fall.
CORP estimates it by isotonic regression of the outcomes on the forecasts (pool-adjacent-
violators): the non-decreasing step function nearest the outcomes in squared error, with no
tuning parameter. It is the recalibrated forecast, and the diagram is it against the forecast.

Ties first: every forecast value is one point, its outcomes' mean weighted by their count, so
equal forecasts get one recalibrated value (the regression of a sorted list would not
guarantee it).

The decomposition, for a proper score S averaged over the calls (lower is better):

    S(forecast) = MCB - DSC + UNC
    MCB = S(forecast) - S(recalibrated)     miscalibration, >= 0
    DSC = S(climatology) - S(recalibrated)  discrimination, >= 0
    UNC = S(climatology)                    the base rate's own score

where climatology forecasts every call at the base rate. The identity holds by definition; the
signs are what the isotonic fit buys (it is the optimal non-decreasing recalibration under every
proper score, not only the squared error it is fitted by).

Under the log score a recalibrated value can be exactly 0 or 1: PAV gives a block the mean of
its outcomes, so 0 only where every outcome in the block is 0, and 1 only where every one is 1.
Each term is then 0 * log 0, which is 0 (the limit, `scipy.special.xlogy`), so nothing is
clipped and the decomposition stays exact.

numpy only, like the rest of `stats`: `pav` is the pool-adjacent-violators algorithm, and `log_loss`
takes 0 log 0 as 0 by masking. A FORECAST of exactly 0 or 1 with the other outcome
scores infinity, as the log score says it should; it is reported, not clipped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True, kw_only=True)
class Curve:
    """The reliability curve: at each distinct forecast `p` (ascending), its `recalibrated`
    probability and the `n` calls forecast at it."""

    p: Floats
    recalibrated: Floats
    n: npt.NDArray[np.int64]


@dataclass(frozen=True, kw_only=True)
class Decomposition:
    """One proper score's mean over the calls, and its three parts (module doc)."""

    score: float
    mcb: float
    dsc: float
    unc: float


@dataclass(frozen=True, kw_only=True)
class Corp:
    """The curve, the base rate, and the log and Brier decompositions of one set of calls."""

    curve: Curve
    calls: int
    base_rate: float
    log: Decomposition
    brier: Decomposition


def _xlogx(c: Floats, x: Floats) -> Floats:
    """c * log x, 0 where c is 0 whatever x is (the limit)."""
    with np.errstate(divide="ignore"):
        out: Floats = np.where(c == 0.0, 0.0, c * np.log(np.where(c == 0.0, 1.0, x)))
    return out


def log_loss(p: Floats, y: Floats) -> Floats:
    """Each call's log score in nats, with 0 * log 0 = 0 (module doc)."""
    out: Floats = -(_xlogx(y, p) + _xlogx(1.0 - y, 1.0 - p))
    return out


def pav(values: Floats, *, weights: Floats) -> Floats:
    """The non-decreasing sequence nearest `values` in `weights`-weighted squared error: each run
    of order violators pooled to its weighted mean (pool-adjacent-violators, one pass with a stack
    of blocks)."""
    means: list[float] = []
    totals: list[float] = []
    sizes: list[int] = []
    for v, w in zip(values.tolist(), weights.tolist(), strict=True):
        means.append(v)
        totals.append(w)
        sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            w2, m2, n2 = totals.pop(), means.pop(), sizes.pop()
            w1 = totals[-1]
            means[-1] = (means[-1] * w1 + m2 * w2) / (w1 + w2)
            totals[-1] = w1 + w2
            sizes[-1] += n2
    out: Floats = np.repeat(np.array(means, dtype=np.float64), sizes)
    return out


def brier(p: Floats, y: Floats) -> Floats:
    out: Floats = (p - y) ** 2
    return out


def corp(*, p: Floats, outcome: Floats) -> Corp:
    """CORP over forecasts `p` of the event `outcome` (each 0 or 1), one pair per call."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1 or not len(p):
        raise ValueError(f"corp: needs as many outcomes as forecasts, at least one; "
                         f"got {p.shape} and {y.shape}")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("corp: every outcome is 0 or 1")
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("corp: every forecast is a probability")
    values, index, counts = np.unique(p, return_inverse=True, return_counts=True)
    means = np.bincount(index, weights=y) / counts
    # each block's value is a weighted mean of outcomes in [0, 1], up to rounding
    step = np.clip(pav(means, weights=counts.astype(np.float64)), 0.0, 1.0)
    recalibrated = step[index]
    base = float(y.mean())
    climatology = np.full_like(y, base)
    return Corp(curve=Curve(p=values, recalibrated=step, n=counts.astype(np.int64)),
                calls=len(p), base_rate=base,
                log=_parts(log_loss(p, y), log_loss(recalibrated, y), log_loss(climatology, y)),
                brier=_parts(brier(p, y), brier(recalibrated, y), brier(climatology, y)))


def _parts(at_p: Floats, at_r: Floats, at_c: Floats) -> Decomposition:
    s, r, c = float(at_p.mean()), float(at_r.mean()), float(at_c.mean())
    return Decomposition(score=s, mcb=s - r, dsc=c - r, unc=c)
