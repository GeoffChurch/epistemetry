"""The Aggregator abstraction -- generalizes
`epistemetry.panel.opinion.Opinion`/`merge`'s fiber-retaining monoid to a family of `prepare`/`combine`/
`present` aggregators that differ in what their accumulator RETAINS, not in the monoid shape
itself. Two accumulator families live in this module:

  - The COLLAPSING (moment) family (`WeightedMean`, `Confidence`): accumulator is
    `epistemetry.panel.opinion.MomentAcc`, the finite sufficient statistic (Σw, Σw·x, Σw·x²) -- a
    weighted MEAN and a Σw confidence readout ARE exact functions of it, so `prepare` reduces the
    frame axis immediately, `combine` is O(1) elementwise addition, and no per-frame fiber is ever
    retained.
  - The RETAINING (fiber) family (`WeightedMedian`, `WeightedIQR`, `Consensus`):
    accumulator is `epistemetry.panel.opinion.Opinion` itself -- kept because the ROBUST verdict
    functionals (weighted median/IQR) are order statistics with no finite sufficient statistic
    (not exactly mergeable in fixed dimension), so `combine` (`opinion.merge`) concatenates the
    exact fiber along the frame axis (O(F)) instead of collapsing it. `Consensus` is the
    `ConsensusResult` triple (score=median, confidence=Σw/r, conflict=IQR) as ONE aggregator over
    that shared fiber accumulator; its `present` reproduces `epistemetry.panel.verdict.verdict`
    bit-identically (atol=0) -- see `Consensus`'s own docstring.

There is no `needs_fiber` flag anywhere in this surface: the accumulator TYPE an aggregator's
`prepare`/`combine` return IS its retention policy, structurally.

Only numpy is imported here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from epistemetry.panel.moments import weighted_quantile
from epistemetry.panel.opinion import MomentAcc, Opinion, merge, merge_moment
from epistemetry.panel.redundancy import FrameCounting


@dataclass(frozen=True, eq=False, kw_only=True)     # eq=False: don't autogenerate the raising __eq__
class ConsensusResult:
    """The cross-frame consensus verdict as a bilattice element per cell: `score` is the truth coordinate (the
    reliability-weighted-median anomaly); `confidence` (per language) is the ⊥/coverage axis — low =
    unobserved/ignorance; `conflict` (per cell) is the ⊤ axis, the reliability-weighted inter-quartile width of the
    frames' scores. It is meant as disagreement among reliable frames, and two of its measured behaviors fall short:
    it is the spread of the scores' MAGNITUDE, so frames that all flag a cell by different amounts read as conflict
    (a unanimous error reads at AUC 0.96 on simulated embedder panels, `experiments/panel_battery.py`), and on
    three frames or fewer a lone dissenter is inside the IQR and reads as conflict; from four frames on a lone
    dissenter, or down-weighted dissent, reads 0 (`tests/test_panel_battery.py`). The design under evaluation is
    `docs/specs/2026-11-10-panel-evaluation.md`.
    A struct, not a tuple, so a field can be added without shifting the others."""
    score: np.ndarray            # (N, C) reliability-weighted-median consensus anomaly (truth)
    confidence: np.ndarray       # (N,)   REDUNDANCY-CORRECTED reliability per language -- see n_eff
    conflict: np.ndarray         # (N, C) reliability-weighted inter-quartile width across frames (⊤ when high)
    n_eff: float                 # the panel's effective frame count, Σᵢ 1/rᵢ

    def __post_init__(self) -> None:
        N, C = self.score.shape
        if self.conflict.shape != (N, C):
            raise ValueError(f"conflict {self.conflict.shape} != score {(N, C)}")
        if self.confidence.shape != (N,):
            raise ValueError(f"confidence {self.confidence.shape} != ({N},)")

    def __eq__(self, other: object) -> bool:
        """Content equality, exact (atol=0) -- NOT the dataclass-default field-tuple `==`, which
        raises on ndarray fields (comparing two unequal-identity ndarrays via `==` yields an
        array, and tuple equality then tries to `bool()` it, ambiguous for >1 element). Mirrors
        epistemetry.panel.opinion.Opinion.__eq__."""
        if not isinstance(other, ConsensusResult):
            return NotImplemented
        return (
            np.array_equal(self.score, other.score)
            and np.array_equal(self.confidence, other.confidence)
            and np.array_equal(self.conflict, other.conflict)
            and self.n_eff == other.n_eff
        )


class Aggregator(ABC):
    """prepare/combine/present monoid. `prepare` is called ONCE on the full (F,N,C) `values` stack
    and (F,N) `weights` stack over the frame `axis` -- bulk numpy over the whole array, never a
    scalar prepare + Python fold over frames. The accumulator TYPE an aggregator's `prepare`/
    `combine` return IS its retention policy: a collapsing accumulator (e.g. `MomentAcc`, see this
    module's `WeightedMean`/`Confidence`) keeps only a finite sufficient statistic; a retaining one
    (e.g. `epistemetry.panel.opinion.Opinion`) keeps the exact per-frame fiber too, for functionals (median,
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
        n=int(v.shape[0]),
        sum_w=w.sum(0),
        sum_wx=np.einsum("fn,fnc->nc", w, v),
        sum_wx2=np.einsum("fn,fnc->nc", w, v**2),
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
    `present` readout.

    THIS IS THE UNCORRECTED COUNT, necessarily. `Σw` treats correlated frames as independent
    evidence, and the redundancy correction `Consensus` applies needs the per-frame values to
    correlate frames against each other -- which `MomentAcc` does not retain, by design. So this
    aggregator cannot compute it, and that is the accumulator-type-is-the-retention-policy rule
    reporting a real constraint rather than an oversight: `Σw` is exactly mergeable and
    `Σw · n_eff/F` is not. Reach for `Consensus` (or `epistemetry.panel.redundancy.effective_frames`) when
    the coverage number has to mean "how much INDEPENDENT evidence"; reach for this one when a
    mergeable weight total is what you want."""

    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> MomentAcc:
        return _moment_prepare(values, weights, axis)

    def combine(self, a: MomentAcc, b: MomentAcc) -> MomentAcc:
        return merge_moment(a, b)

    def present(self, acc: MomentAcc) -> np.ndarray:
        return acc.sum_w

    def identity(self) -> MomentAcc:
        return MomentAcc.EMPTY


def moment_prior(tau: float, prior: np.ndarray, *, shape: tuple[int, int]) -> MomentAcc:
    """A conjugate prior as ONE pseudo-observation of weight `tau` at value `prior` (N,C) -- a
    Dirichlet/Normal-Inverse-Gamma prior expressed in the same `MomentAcc` sufficient-statistic
    coordinates real evidence lives in, so `merge_moment(moment_prior(...), source_acc)` fuses it by
    the identical O(1) addition any two accumulators combine through, and the closed-form posterior
    mean falls straight out of `WeightedMean().present` on the merged result -- `(tau*prior +
    Σw*x) / (tau + Σw)`. Aggregators themselves take NO prior parameter anywhere in their surface
    (`WeightedMean`/`Confidence` above); the prior enters only here, at merge time, as ordinary
    pseudo-evidence. `n=1`: one pseudo-observation, not one per language -- `sum_w`/`sum_wx`/
    `sum_wx2` are (N,C)-shaped (broadcasting a scalar/under-shaped `prior` across `shape`'s N
    languages via `np.broadcast_to`) exactly like a single real frame's contribution would be."""
    N, C = shape
    prior = np.broadcast_to(np.asarray(prior, dtype=float), (N, C))
    return MomentAcc(n=1, sum_w=np.full(N, float(tau)), sum_wx=tau * prior, sum_wx2=tau * prior**2)


def _fiber_prepare(values: np.ndarray, weights: np.ndarray, axis: int,
                   counting: FrameCounting) -> Opinion:
    """Shared `prepare` body for the fiber (retaining) aggregator family: move the frame axis to
    position 0, then hand the (F,N,C)/(F,N) stack to `Opinion.from_fiber` -- unlike
    `_moment_prepare`, nothing is reduced or discarded past this call; `Opinion.from_fiber` keeps
    the exact fiber (`values`/`weights`) alongside the same moment sufficient statistics the
    collapsing family computes. `list(v)` (not the raw moved-axis array) is passed because
    `from_fiber`'s contract is a list of per-frame (N,C) arrays -- mirroring the shape
    `consensus_anomaly` itself builds from (`S = np.stack(scores)`, `scores` a Python list).
    `counting` sees the frame-first weights, so a stated multiplicity or discrepancy is frame-first
    too, whatever `axis` the values arrive on."""
    v = np.moveaxis(np.asarray(values, dtype=float), axis, 0)  # (F,N,C)
    w = np.moveaxis(np.asarray(weights, dtype=float), axis, 0)  # (F,N)
    return Opinion.from_fiber(list(v), w, multiplicity=counting.multiplicity(w))


def _fiber_qtiles(opinion: Opinion) -> tuple[np.ndarray, np.ndarray]:
    """`verdict.py`'s exact `Sf`/`Wf` reshape, op-for-op: move the frame axis to LAST position (the
    `weighted_quantile` contract) rather than first, and broadcast `Wf` over the concept axis --
    shared by every `present` in this family so all three readouts reduce identically."""
    Sf = np.moveaxis(opinion.values, 0, -1)  # (N,C,F)
    Wf = np.moveaxis(opinion.weights, 0, -1)[:, None, :]  # (N,1,F) broadcasts to (N,C,F)
    return Sf, Wf


@dataclass(frozen=True, kw_only=True)
class WeightedMedian(Aggregator):
    """Retaining aggregator: presents the reliability-weighted LOWER median across frames per
    (language, concept), NaN where a language has (near-)zero total weight (`sum_w<=1e-9`) --
    exactly `epistemetry.panel.verdict.verdict`'s `score` field, factored out as its own aggregator. The
    lower-median is a deliberate, NOT-a-bug choice (adversarial-floor robustness against a single
    outlier embedder) -- see `verdict.verdict`'s own docstring; this class does not re-derive that
    choice, it reproduces it."""

    counting: FrameCounting
    """How the frames `prepare` stacks are counted, recorded on the `Opinion` it builds. It does not
    change this readout, but the accumulator is an Opinion, which a `Consensus` may later read."""

    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> Opinion:
        return _fiber_prepare(values, weights, axis, self.counting)

    def combine(self, a: Opinion, b: Opinion) -> Opinion:
        return merge(a, b)

    def present(self, acc: Opinion) -> np.ndarray:
        Sf, Wf = _fiber_qtiles(acc)
        keep = (acc.sum_w > 1e-9)[:, None]
        return np.where(keep, weighted_quantile(Sf, Wf, 0.5), np.nan)

    def identity(self) -> Opinion:
        return Opinion.EMPTY


@dataclass(frozen=True, kw_only=True)
class WeightedIQR(Aggregator):
    """Retaining aggregator: presents the reliability-weighted inter-quartile WIDTH (q0.75-q0.25)
    across frames per (language, concept) -- exactly `epistemetry.panel.verdict.verdict`'s `conflict`
    field. Wide ONLY when reliable frames genuinely disagree (see `epistemetry.panel.moments.
    weighted_quantile`'s docstring for why IQR, not weighted MAD, isolates that from ⊥/low
    coverage and from a lone outlier)."""

    counting: FrameCounting
    """How the frames `prepare` stacks are counted, recorded on the `Opinion` it builds. It does not
    change this readout, but the accumulator is an Opinion, which a `Consensus` may later read."""

    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> Opinion:
        return _fiber_prepare(values, weights, axis, self.counting)

    def combine(self, a: Opinion, b: Opinion) -> Opinion:
        return merge(a, b)

    def present(self, acc: Opinion) -> np.ndarray:
        Sf, Wf = _fiber_qtiles(acc)
        keep = (acc.sum_w > 1e-9)[:, None]
        return np.where(
            keep, weighted_quantile(Sf, Wf, 0.75) - weighted_quantile(Sf, Wf, 0.25), np.nan
        )

    def identity(self) -> Opinion:
        return Opinion.EMPTY


@dataclass(frozen=True, kw_only=True)
class Consensus(Aggregator):
    """The `ConsensusResult` triple (score=median, confidence, conflict=IQR) as ONE aggregator
    over the shared fiber accumulator `Opinion` -- retains the fiber because median/IQR need it
    (Pitman-Koopman-Darmois: order statistics have no finite sufficient statistic, unlike the
    moment family's mean/confidence). `present` reproduces `epistemetry.panel.verdict.verdict` (hence
    `epistemetry.panel.verdict.consensus_anomaly`) bit-identically (atol=0): same `moveaxis(·,0,-1)` +
    last-axis `weighted_quantile` calls, same `sum_w>1e-9` degenerate-language mask, computed
    inline in `consensus_readout` (mirroring `verdict.verdict`'s own body) rather than by composing
    `WeightedMedian`/`WeightedIQR` -- avoids reshaping the fiber via `_fiber_qtiles` twice for one
    `present` call, matching `verdict.verdict`'s own single-Sf/Wf structure exactly."""

    counting: FrameCounting
    """How the frames `prepare` stacks are counted, recorded on the Opinion as the multiplicity
    `present` divides each frame's weight by. Required, because the uncorrected count overstates a
    correlated panel's evidence."""

    def prepare(self, values: np.ndarray, weights: np.ndarray, *, axis: int = 0) -> Opinion:
        return _fiber_prepare(values, weights, axis, self.counting)

    def combine(self, a: Opinion, b: Opinion) -> Opinion:
        return merge(a, b)

    def present(self, acc: Opinion) -> ConsensusResult:
        return consensus_readout(acc)

    def identity(self) -> Opinion:
        return Opinion.EMPTY


def consensus_readout(acc: Opinion) -> ConsensusResult:
    """`Consensus.present`, as a function of the Opinion alone: the readout needs nothing but what
    the Opinion holds, its multiplicity included, so a stored Opinion reads back without an
    aggregator (`epistemetry.panel.verdict.verdict`)."""
    Sf, Wf = _fiber_qtiles(acc)
    keep = (acc.sum_w > 1e-9)[:, None]  # (N,1) degenerate-language mask
    score = weighted_quantile(Sf, Wf, 0.5)
    conflict = weighted_quantile(Sf, Wf, 0.75) - weighted_quantile(Sf, Wf, 0.25)
    # The redundancy correction. `multiplicity` rides on the Opinion rather than on an aggregator
    # because it is a property of the evidence's panel, not of the reduction -- which is also what
    # lets a STORED Opinion be read back corrected.
    return ConsensusResult(
        score=np.where(keep, score, np.nan),
        confidence=(acc.weights / acc.multiplicity[:, None]).sum(0),
        conflict=np.where(keep, conflict, np.nan),
        n_eff=float((1.0 / acc.multiplicity).sum()),
    )
