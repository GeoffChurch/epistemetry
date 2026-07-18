"""The Aggregator abstraction (design doc
docs/superpowers/specs/2026-07-18-aggregator-monoid-generalization-design.md, Task 1 of
docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md) -- generalizes
`kernelcore.opinion.Opinion`/`merge`'s fiber-retaining monoid to a family of `prepare`/`combine`/
`present` aggregators that differ in what their accumulator RETAINS, not in the monoid shape
itself. `Opinion` keeps the exact per-frame fiber (`values`/`weights`) alongside the moment
sufficient statistics because the ROBUST verdict functionals (weighted median/IQR) are not exactly
mergeable in fixed dimension; this module's family collapses immediately to just the moments
(`kernelcore.opinion.MomentAcc`) because a weighted MEAN and a Σw confidence readout ARE exact
functions of a finite sufficient statistic -- no fiber needed, O(1) combine, O(1) storage
regardless of frame count.

Only numpy is imported here (tests/test_hygiene.py enforces that repo-wide).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from kernelcore.opinion import MomentAcc, merge_moment


class Aggregator(ABC):
    """prepare/combine/present monoid. `prepare` is called ONCE on the full (F,N,C) `values` stack
    and (F,N) `weights` stack over the frame `axis` -- bulk numpy over the whole array, never a
    scalar prepare + Python fold over frames. The accumulator TYPE an aggregator's `prepare`/
    `combine` return IS its retention policy: a collapsing accumulator (e.g. `MomentAcc`, see this
    module's `WeightedMean`/`Confidence`) keeps only a finite sufficient statistic; a retaining one
    (e.g. `kernelcore.opinion.Opinion`) keeps the exact per-frame fiber too, for functionals (median,
    IQR) that are not exactly mergeable in fixed dimension.
    """

    @abstractmethod
    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> Any:
        """Build this aggregator's accumulator from a full (frame-axis-included) `values`/
        `weights` stack in one vectorized call."""
        ...

    @abstractmethod
    def combine(self, a: Any, b: Any) -> Any:
        """The monoid op: combine two accumulators (of this aggregator's own accumulator type)
        into one, associatively, with `identity()` as the two-sided identity element."""
        ...

    @abstractmethod
    def present(self, acc: Any) -> Any:
        """Read the aggregator's output value out of an accumulator."""
        ...

    @abstractmethod
    def identity(self) -> Any:
        """The two-sided identity element of `combine` (an empty accumulator)."""
        ...


def _moment_prepare(values: np.ndarray, weights: np.ndarray, axis: int) -> MomentAcc:
    """Shared `prepare` body for the moment (collapsing) aggregator family: move the frame axis to
    position 0, then reduce it in one vectorized pass to the (n, Σw, Σw·x, Σw·x²) sufficient
    statistic -- no per-frame fiber is retained past this call."""
    v = np.moveaxis(np.asarray(values, dtype=float), axis, 0)  # (F,N,C)
    w = np.moveaxis(np.asarray(weights, dtype=float), axis, 0)  # (F,N)
    return MomentAcc(
        int(v.shape[0]),
        w.sum(0),
        np.einsum("fn,fnc->nc", w, v),
        np.einsum("fn,fnc->nc", w, v**2),
    )


class WeightedMean(Aggregator):
    """Collapsing aggregator: presents the reliability-weighted mean `Σw·x / Σw` per (language,
    concept), NaN where a language has (near-)zero total weight (`sum_w<=1e-9`) rather than a
    divide-by-zero artifact."""

    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> MomentAcc:
        return _moment_prepare(values, weights, axis)

    def combine(self, a: MomentAcc, b: MomentAcc) -> MomentAcc:
        return merge_moment(a, b)

    def present(self, acc: MomentAcc) -> np.ndarray:
        keep = acc.sum_w > 1e-9
        return np.where(
            keep[:, None], acc.sum_wx / np.where(keep, acc.sum_w, 1.0)[:, None], np.nan
        )

    def identity(self) -> MomentAcc:
        return MomentAcc.EMPTY


class Confidence(Aggregator):
    """Collapsing aggregator: presents `Σw` per language -- the same moment accumulator as
    `WeightedMean` (both are functions of the identical sufficient statistic), just a different
    `present` readout."""

    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> MomentAcc:
        return _moment_prepare(values, weights, axis)

    def combine(self, a: MomentAcc, b: MomentAcc) -> MomentAcc:
        return merge_moment(a, b)

    def present(self, acc: MomentAcc) -> np.ndarray:
        return acc.sum_w

    def identity(self) -> MomentAcc:
        return MomentAcc.EMPTY
