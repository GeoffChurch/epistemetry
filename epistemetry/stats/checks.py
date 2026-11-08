"""Is the model telling the truth? Checks a caller runs on its estimates.

docs/superpowers/specs/2026-09-25-pairwise-priors-checks-design.md §3. a consumer runs
`calibration` on its audit picks and a consumer on held-out claims; `log_score` scores
held-out outcomes; `stable_across_starts` is the check consumer's decisiveness term failed (optima
from 0.02 to 90 depending on where the optimiser began) and a consumer's ambiguity term must pass.

Each takes arrays or callables a caller supplies and knows nothing about what was fitted.

`BoundOnZ` and `DriftOfZ` mark a rule as reading standardized errors (`epistemetry.design.escalate`'s `Surprise` and
`CalibrationDrift`), so a figure (`epistemetry.viz.forecast`) can draw it from the rule itself: nominal bases here,
under both parts, since `viz` does not import `design`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple, TypeVar

import numpy as np

from epistemetry._shape import Float, Real

#: `log_score` clips predictions to [LOG_SCORE_CLIP, 1 - LOG_SCORE_CLIP], so one confident miss
#: costs ln(1e-6) = -13.8 rather than an infinite penalty that swamps every other outcome.
LOG_SCORE_CLIP = 1e-6


class BoundOnZ(ABC):
    """A rule reading one standardized error z against a `bound` on |z|: met, by its own `met_reading`, on a reading
    `{"max_abs_z": |z|}`. Inheriting it marks a rule as reading z this way, so a figure can draw it (lines at
    +-bound, each observation it is met on marked); a rule merely holding a `bound` is not one. The subclass's
    dataclass field is the `bound`."""

    bound: float

    @abstractmethod
    def met_reading(self, r: Mapping[str, float | None]) -> bool:
        """Whether the rule is met on a recorded reading (a non-finite number recorded as None, never met)."""


class DriftOfZ(ABC):
    """A rule reading the root mean square of the last `window` standardized errors against 1 (a calibrated
    belief's), with a tolerance above it (`too_sure`) and below it (`too_unsure`): met, by its own `met_reading`, on
    a reading `{"rms_recent_z": rms, "n_recent": n}`. Inheriting it marks a rule as reading z this way, so a figure
    can draw it (the running rms, its lines at 1 + too_sure and 1 - too_unsure, each point it is met on marked). The
    subclass's dataclass fields are the window and the tolerances."""

    window: int
    too_sure: float
    too_unsure: float

    @abstractmethod
    def met_reading(self, r: Mapping[str, float | None]) -> bool:
        """Whether the rule is met on a recorded reading (a non-finite number recorded as None, never met)."""


class CalibrationBin(NamedTuple):
    """One equal-count bin: the range of predictions it holds, how many, and the mean prediction
    against the mean outcome. A calibrated model has `mean_predicted == mean_observed` up to
    binomial noise."""

    lo: float
    hi: float
    n: int
    mean_predicted: float
    mean_observed: float


def _probabilities(predicted: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(observed, dtype=float)
    if p.size == 0:
        raise ValueError("no predictions")
    if np.any((p < 0) | (p > 1)) or np.any((y < 0) | (y > 1)):
        raise ValueError("predictions and outcomes must lie in [0, 1]")
    return p, y


def calibration(predicted: Float[np.ndarray, "N"], observed: Real[np.ndarray, "N"],
                bins: int = 10) -> tuple[CalibrationBin, ...]:
    """Predicted probabilities against observed outcomes, in `bins` equal-count bins sorted by
    prediction (fewer when there are fewer predictions than bins). Outcomes are in [0, 1]: a
    0/1 result, or a share such as a tie's 0.5. Ties in the prediction are split by input order,
    so neighbouring bins may share an endpoint."""
    if bins < 1:
        raise ValueError(f"bins must be positive, got {bins}")
    p, y = _probabilities(predicted, observed)
    order = np.argsort(p, kind="stable")
    return tuple(
        CalibrationBin(lo=float(p[idx[0]]), hi=float(p[idx[-1]]), n=len(idx),
                       mean_predicted=float(p[idx].mean()), mean_observed=float(y[idx].mean()))
        for idx in np.array_split(order, min(bins, len(order))))


def log_score(predicted: Float[np.ndarray, "N"], observed: Real[np.ndarray, "N"]) -> float:
    """The mean log-likelihood of `observed` under `predicted`, higher is better and 0 is
    perfect: `mean(y log p + (1 - y) log(1 - p))`, with p clipped by `LOG_SCORE_CLIP`."""
    p, y = _probabilities(predicted, observed)
    p = np.clip(p, LOG_SCORE_CLIP, 1.0 - LOG_SCORE_CLIP)
    return float(np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))


class Stability(NamedTuple):
    """Whether fits from different starts agree. `spread` is the largest range, across starts,
    of any component of the summary; `summaries` holds each start's summary in start order."""

    agreed: bool
    spread: float
    summaries: tuple[Any, ...]


Start = TypeVar("Start")
Fitted = TypeVar("Fitted")


def stable_across_starts(fit_from: Callable[[Start], Fitted], starts: Iterable[Start],
                         summary: Callable[[Fitted], Any], tolerance: float) -> Stability:
    """Fit once from each start and compare a caller-chosen summary of each fit (a scalar or an
    array of fixed shape). Agreed when every component's range across starts is within
    `tolerance`. A summary that is NaN at any start never agrees. Needs two starts at least:
    one start cannot disagree with itself, and a check that cannot fail checks nothing."""
    summaries = tuple(summary(fit_from(s)) for s in starts)
    if len(summaries) < 2:
        raise ValueError(f"need at least two starts, got {len(summaries)}")
    values = np.asarray([np.asarray(v, dtype=float) for v in summaries])
    spread = float(np.max(values.max(axis=0) - values.min(axis=0)))
    return Stability(agreed=bool(spread <= tolerance), spread=spread, summaries=summaries)


def pit(draws: Float[np.ndarray, "d"], truth: float) -> float:
    """The probability integral transform of `truth` under the predictive `draws`: uniform when calibrated."""
    return float(np.mean(draws < truth))


def pit_shares(pits: Float[np.ndarray, "n"], *, bins: int) -> np.ndarray:
    """The share of PITs in each of `bins` equal bins: 1 / bins each when calibrated."""
    counts, _ = np.histogram(pits, bins=bins, range=(0.0, 1.0))
    return np.asarray(counts / len(pits))


def held_out_folds(groups: Sequence[Hashable], *, k: int, seed: int) -> dict[Hashable, int]:
    """Assign each distinct group to one of `k` folds, a seeded permutation of the groups in a canonical order, so a
    group's units are never split (their errors are correlated, and row-level splits overstate calibration)."""
    distinct = sorted(set(groups), key=repr)
    if len(distinct) < k:
        raise ValueError(f"{len(distinct)} groups cannot fill {k} folds")
    order = np.random.default_rng(seed).permutation(len(distinct))
    return {distinct[i]: int(rank % k) for rank, i in enumerate(order)}
