"""One-step-ahead forecasts of a sequence of comparisons from as few fits as the data allow: approximate
leave-future-out cross-validation (GeoffChurch/epistemetry#27).

Bürkner, Gabry and Vehtari (2020), "Approximate leave-future-out cross-validation for Bayesian time series models",
*Journal of Statistical Computation and Simulation* 90(14), on Pareto-smoothed importance sampling
(`epistemetry.stats.psis`).

The exact forecast of a sequence's call i is a fit on everything before it: the base (every comparison outside the
sequence) and the sequence's calls before i. A sequence of n calls is then n fits. But one new verdict multiplies the
posterior by its likelihood, so the posterior given the calls before i is a fit made at an earlier call L with its
draws weighted by the likelihood of calls L..i-1's recorded verdicts, and call i's forecast is the weighted mean of its
win probability over the draws. The weights grow more uneven as calls accumulate. Their upper tail is Pareto-smoothed,
and the fitted tail's shape, k-hat, says when they can no longer be trusted: there the `Refit` rule asks for a fit at
call i, and the sequence continues from it.

An effect the fit holds no column for (a pair it never compared, an item under an instrument that never rated it, a
new instrument's terms and spreads) is drawn from its prior under each draw by `Posterior.win_draws`, once per effect
for all the calls forecast from one fit. The weights act on the draws and those drawn effects together: importance
sampling on the joint space, exact in the same sense. Such effects make the weights uneven sooner (a new instrument's
terms are wholly prior), which k-hat reports, so the rule covers them with no special case.

The fit is the caller's (`fit`): this module never knows how one is made, gated or cached. Each posterior carries the
digest of what it is a fit of, and the unseen effects' draws seed from it as `Posterior.predict`'s do, so a sequence's
forecasts are a function of the data, the fit, the rule and the order. No sequence runs in parallel with another
here, and no fit is kept: a caller with many sequences runs one `forecasts` per sequence in its own processes.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings.pairwise import Comparison, ComparisonData, Instrument, Item
from epistemetry.ratings.posterior import Posterior
from epistemetry.stats import psis
from epistemetry.stats.records import Recordable


@dataclass(frozen=True, kw_only=True)
class Unjudged:
    """A held-out call that recorded no verdict (a failed call), in `data`'s indices: it is forecast where it stands
    in the sequence, and tells the calls after it nothing. Never equal to a `Comparison`, whatever fields either
    holds."""

    instrument: int
    first: int
    second: int
    first_affine: float
    second_affine: float


@dataclass(frozen=True, kw_only=True)
class Forecast:
    """One held-out call's forecast, made from the comparisons before it."""

    comparison: Comparison | Unjudged   #: the held-out call, in `data`'s indices
    p: float                        #: the probability that its first item wins
    k_hat: float | None             #: the weights' Pareto shape; None at a fit, where the weights are uniform
    effective_draws: float          #: the weights' effective sample size (Kish's); the fit's draws at a fit
    refitted: bool                  #: whether the forecast comes from a fit made at this call


@runtime_checkable
class Refit(Protocol):
    """When a forecast is made from a new fit and not from the last one's weighted draws: a Strategy, resolved where
    the caller is configured."""

    def smoothed(self, log_weights: Float[np.ndarray, "D"]) -> psis.Smoothed | None:
        """The weights a forecast is made from, given the log likelihood under each draw of the verdicts recorded
        since the last fit; None where the forecast is to come from a new fit."""
        ...

    def record(self) -> dict[str, object]: ...


@dataclass(frozen=True, kw_only=True)
class AboveKHat(Recordable, namespace="epistemetry"):
    """Refit where k-hat exceeds `threshold`: the paper's rule, at its 0.7. A stricter threshold refits more and
    approximates less. A forecast whose k-hat is above the threshold is never returned, and weights whose tail could
    not be fitted (`psis.smooth`'s infinite k-hat) are above every threshold."""

    threshold: float

    def smoothed(self, log_weights: Float[np.ndarray, "D"]) -> psis.Smoothed | None:
        smoothed = psis.smooth(log_weights)
        return smoothed if smoothed.k_hat <= self.threshold else None


@dataclass(frozen=True, kw_only=True)
class AboveKHatOrFewDraws(Recordable, namespace="epistemetry"):
    """Refit where k-hat exceeds `threshold`, or where the smoothed weights' effective sample size (Kish's) falls
    below `effective_draws`. k-hat reads the tail's shape and not how few draws carry the weight: a forecast can sit far
    from the exact one with k-hat well under the threshold when only a small share of the draws carry the weight."""

    threshold: float
    effective_draws: float

    def smoothed(self, log_weights: Float[np.ndarray, "D"]) -> psis.Smoothed | None:
        smoothed = psis.smooth(log_weights)
        return (smoothed if smoothed.k_hat <= self.threshold and smoothed.effective_draws >= self.effective_draws
                else None)


@dataclass(frozen=True, kw_only=True)
class Always(Recordable, namespace="epistemetry"):
    """Refit at every call: the exact forecasts, each `fit` on its prefix followed by `Posterior.predict`, bit for
    bit. The reference the approximation is measured against."""

    def smoothed(self, log_weights: Float[np.ndarray, "D"]) -> psis.Smoothed | None:
        return None


def _win_draws(post: Posterior[Item, Instrument], data: ComparisonData[Item, Instrument],
               calls: Sequence[Comparison | Unjudged]) -> Float[np.ndarray, "D n"]:
    """Each of `calls`' win probability under each of `post`'s draws, every effect `post` has no column for drawn once
    for all of them, from the stream `Posterior.predict` draws from. An instrument `post`'s data do not hold is
    declared new with the levels `data`'s instrument decomposition records for it, which `win_draws` resolves; an item
    it does not hold carries the covariates' values `data` records for it."""
    held = set(post.data.instruments)
    new = {data.instruments[c.instrument]: data.instrument_decomposition.levels[c.instrument]
           for c in calls if data.instruments[c.instrument] not in held}
    candidates = [Candidate(instrument=data.instruments[c.instrument], first=data.items[c.first],
                            second=data.items[c.second], first_affine=c.first_affine, second_affine=c.second_affine)
                  for c in calls]
    held_items = set(post.data.items)
    unseen = sorted({t for c in calls for t in (c.first, c.second) if data.items[t] not in held_items})
    covariates = {data.items[t]: {cv.name: cv.values[t] for cv in data.decomposition.covariates} for t in unseen}
    return post.win_draws(candidates, np.random.default_rng(int(post.digest[8:16], 16)), new=new,
                          covariates=covariates)


def _log_likelihood(win: Float[np.ndarray, "D"], first_won: float) -> Float[np.ndarray, "D"]:
    """A recorded verdict's log likelihood under each draw, as `models.likelihoods.BernoulliContrast` states it: the
    verdict is 0 or 1 (`forecasts` refuses any other, as the fit does). A draw that gave the verdict no probability
    in floating point has log likelihood -inf, and weight zero."""
    with np.errstate(divide="ignore"):
        return np.asarray(np.log(win) if first_won == 1.0 else np.log1p(-win))


def _exact(call: Comparison | Unjudged, win: Float[np.ndarray, "D n"]) -> Forecast:
    """The forecast of the first of the calls `win` holds, at the fit `win` is drawn under: `Posterior.predict`'s, to
    the last bit (the mean of a one-column array, as `predict` takes it of a single candidate)."""
    p = np.ascontiguousarray(win[:, :1]).mean(axis=0)
    return Forecast(comparison=call, p=float(p[0]), k_hat=None, effective_draws=float(win.shape[0]), refitted=True)


def forecasts(data: ComparisonData[Item, Instrument], held_out: Sequence[Comparison | Unjudged], *,
              fit: Callable[[ComparisonData[Item, Instrument]], Posterior[Item, Instrument]],
              refit: Refit) -> tuple[Forecast, ...]:
    """The forecast of each of `held_out` from the comparisons before it, in `held_out`'s order.

    `data` is everything, base and sequence together; `held_out` is the sequence in the order its calls were made, each
    one of `data.comparisons` or `Unjudged` (a call that recorded no verdict, which `data` does not hold), and the base
    is every other comparison. An unjudged call is forecast where it stands and leaves the weights as they are. The first call is forecast from `fit` of the
    base alone. Each later call i is forecast from the last fit's draws, weighted by the likelihood of the verdicts
    recorded since and Pareto-smoothed, unless `refit` gives no weights for it (their k-hat is too high): then from
    `fit(data.restricted(base + held_out[:i]))`, and the sequence continues from that fit.

    `fit` is the caller's: `sample_gated` under its settings, or a store of gated fits read by digest. Whatever it
    raises propagates (`NotMixed`), so no forecast rests on chains that did not mix. `refit` is `AboveKHat`,
    `AboveKHatOrFewDraws` or `Always()`, required: it decides which forecasts are approximate."""
    calls = tuple(held_out)
    judged = [c for c in calls if isinstance(c, Comparison)]        # the input's kind, not a configured mode
    undecided = [c for c in judged if c.first_won not in (0.0, 1.0)]
    if undecided:
        raise ValueError(f"{undecided[0]} records no verdict of 0 or 1: a Bernoulli verdict is 0 or 1")
    spare = Counter(data.comparisons)
    spare.subtract(judged)
    extra = sorted(c for c, k in spare.items() if k < 0)
    if extra:
        raise ValueError(f"{extra[:3]} are not among the data's comparisons (as often as held out)")
    if not calls:
        return ()
    base = sorted(spare.elements())
    start = 0
    win = _win_draws(fit(data.restricted(base)), data, calls)             # (D, n - start): the calls from `start` on
    log_weights = np.zeros(win.shape[0])
    out = [_exact(calls[0], win)]
    for i in range(1, len(calls)):
        last = calls[i - 1]
        if isinstance(last, Comparison):
            log_weights = log_weights + _log_likelihood(win[:, i - 1 - start], last.first_won)
        smoothed = refit.smoothed(log_weights)
        if smoothed is None:
            start = i
            win = _win_draws(fit(data.restricted([*base, *(c for c in calls[:i] if isinstance(c, Comparison))])), data, calls[i:])
            log_weights = np.zeros(win.shape[0])
            out.append(_exact(calls[i], win))
        else:
            weights = np.exp(smoothed.log_weights)
            out.append(Forecast(comparison=calls[i], p=float(weights @ win[:, i - start]), k_hat=smoothed.k_hat,
                                effective_draws=smoothed.effective_draws, refitted=False))
    return tuple(out)
