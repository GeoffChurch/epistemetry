"""The mergeable Opinion object -- the Scorer basis's stored primitive (design doc
a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md §2 `opinion.py`, theory
neural-free-mt.md §12.3, both in the consumer repo). BUILD-NEW, not a relocation: `epistemetry.panel.verdict.consensus_anomaly` builds the per-cell
facet-fiber transiently --

    S = np.stack(scores)                            # (F, N, C) per-frame anomaly
    W = frame_reliability(np.asarray(noise_floors))  # (F, N)    per-frame-per-language reliability

-- reduces it over frames via a single last-axis `weighted_quantile` (median for `score`, IQR
width for `conflict`) and `W.sum(0)` for `confidence`, then DISCARDS S/W. `Opinion` is that fiber turned into a stored,
mergeable object: it keeps S (`values`) and W (`weights`) EXACTLY, so a verdict-time reduction
(Task 1.8's `verdict.py`) reproduces consensus_anomaly bit-for-bit -- lossy sketches are a
documented, NOT-built, future swap-point (YAGNI today) -- plus the moment sufficient statistics
(`n`, `sum_w` == Σw, `sum_wx` == Σw·x, `sum_wx2` == Σw·x²) that make confidence/mean cheap and give
`merge` an O(1) stat-combination step alongside the unavoidable O(F) fiber concatenation.

Per §12.3: in moment coordinates (Σw, Σw·x, Σw·x²) is an exact commutative monoid -- the
sufficient statistic of a Normal-Inverse-Gamma opinion (subjective-logic style, fused by
addition). The ROBUST verdict functionals (weighted median / IQR) are NOT exactly mergeable in
fixed dimension (median-of-merged != f(medians)), so the exact fiber is kept ALONGSIDE the
moments: laws live in this object, robustness lives in the verdict-time readout (out of scope
here -- Task 1.8).

Only numpy is imported here (`epistemetry.panel.moments`
would also be permitted -- same package -- but opinion.py doesn't need it: `from_fiber` takes
ALREADY-reliability-weighted `weights`, not raw noise floors, and the exact-quantile verdict
readout is Task 1.8's job, not this module's).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


@dataclass(frozen=True, eq=False, kw_only=True)
class Opinion:
    """The per-cell facet-fiber, lossless + mergeable. `values` (F,N,C) and `weights` (F,N) are
    consensus_anomaly's S/W kept instead of discarded: reducing the frame axis of `values` /
    `weights` through epistemetry.panel.moments.weighted_quantile (last-axis) at q in {0.5, 0.75, 0.25}
    reproduces `score` / `conflict` exactly, and `sum_w` IS `confidence`
    (`W.sum(0)` in the source) directly, no reduction needed.

    `n` / `sum_w` / `sum_wx` / `sum_wx2` are stored fields, not derived properties, so `merge`
    combines them by O(1) addition rather than an O(F) recompute over the (already O(F) to
    concatenate) fiber. They are redundant with `values`/`weights` TODAY -- nothing here ever
    summarizes away a frame -- but that redundancy is deliberate: it is the swap-point the design
    doc flags for a future lossy/sketch representation that keeps the moments but drops the exact
    fiber (documented, not built -- YAGNI).

    Fields:
        values:   (F, N, C) per-frame anomaly stack (== consensus_anomaly's `S`).
        weights:  (F, N)    per-frame-per-language reliability (== consensus_anomaly's `W`,
                  ALREADY passed through frame_reliability -- see `from_fiber`).
        n:        frames folded into this opinion (== values.shape[0]); an unweighted raw count,
                  distinct from `sum_w`'s reliability-weighted total.
        sum_w:    (N,)    Σ weights over frames == `confidence` in ConsensusResult.
        sum_wx:   (N, C)  Σ weights·values over frames (sufficient stat for the weighted mean).
        sum_wx2:  (N, C)  Σ weights·values² over frames (sufficient stat for the weighted variance).
    """

    EMPTY: ClassVar[Opinion]            #: `merge`'s identity, bound below the class

    values: np.ndarray
    weights: np.ndarray
    n: int
    sum_w: np.ndarray
    sum_wx: np.ndarray
    sum_wx2: np.ndarray
    multiplicity: np.ndarray | None = None
    """(F,) per-frame duplicate multiplicity `r`, or None for "not measured".

    PANEL PROVENANCE, NOT A MEASUREMENT. `r_i` says how many near-copies of frame i this panel
    contains, so it is a fact about which INSTRUMENTS produced this evidence rather than about the
    cells they scored. It lives here because it has to travel and persist with the evidence: a
    stored Opinion read back by `epistemetry.panel.verdict.verdict` must still know its panel's redundancy,
    and an aggregator constructed at readout time cannot know it.

    Supply it and `Consensus` reports the redundancy-corrected `confidence = Σᵢ w[i]/rᵢ`; leave it
    None and `confidence` is plain `Σw`, which overstates evidence on a correlated panel. Build it
    with `epistemetry.panel.redundancy.frame_multiplicity` -- and read that module's docstring first,
    because it is only validated on PRE-`two_way_spike` discrepancies, which is NOT what `values`
    holds. Nothing here can check that provenance; it is the one thing the caller must get right.

    `merge` sets it to None: see that function."""

    def __post_init__(self) -> None:
        if self.values.ndim != 3:
            raise ValueError(f"values must be 3-D (F,N,C), got shape {self.values.shape}")
        F, N, C = self.values.shape
        if self.weights.shape != (F, N):
            raise ValueError(f"weights shape {self.weights.shape} != values.shape[:2] {(F, N)}")
        if self.n != F:
            raise ValueError(f"n={self.n} != values.shape[0]={F}")
        if self.sum_w.shape != (N,):
            raise ValueError(f"sum_w shape {self.sum_w.shape} != (N,)={(N,)}")
        if self.sum_wx.shape != (N, C):
            raise ValueError(f"sum_wx shape {self.sum_wx.shape} != (N,C)={(N, C)}")
        if self.sum_wx2.shape != (N, C):
            raise ValueError(f"sum_wx2 shape {self.sum_wx2.shape} != (N,C)={(N, C)}")
        if self.multiplicity is not None:
            if self.multiplicity.shape != (F,):
                raise ValueError(
                    f"multiplicity shape {self.multiplicity.shape} != (F,)={(F,)}")
            if (self.multiplicity < 1.0).any():
                raise ValueError("multiplicity entries must be >= 1 (a frame duplicates itself)")

    def __eq__(self, other: object) -> bool:
        """Content equality, exact (atol=0) -- NOT the dataclass-default field-tuple `==`, which
        raises on ndarray fields (comparing two unequal-identity ndarrays via `==` yields an
        array, and tuple equality then tries to `bool()` it, ambiguous for >1 element)."""
        if not isinstance(other, Opinion):
            return NotImplemented
        return (
            self.n == other.n
            and np.array_equal(self.values, other.values)
            and np.array_equal(self.weights, other.weights)
            and np.array_equal(self.sum_w, other.sum_w)
            and np.array_equal(self.sum_wx, other.sum_wx)
            and np.array_equal(self.sum_wx2, other.sum_wx2)
            and (other.multiplicity is None if self.multiplicity is None
                 else other.multiplicity is not None
                 and np.array_equal(self.multiplicity, other.multiplicity))
        )

    @staticmethod
    def from_fiber(scores: list[np.ndarray], weights: np.ndarray,
                    multiplicity: np.ndarray | None = None) -> Opinion:
        """Build an Opinion from exactly what `consensus_anomaly` stacks-and-discards: `scores`
        is its per-frame (N,C) anomaly list (`np.stack`-ed here into `values`, `S` in the
        source); `weights` is its ALREADY-reliability-weighted (F,N) array (`W` in the source,
        i.e. the caller's own `frame_reliability(noise_floors)`) -- this function does not call
        frame_reliability itself, mirroring consensus_anomaly's own line order (`S =
        np.stack(scores)` then `W = frame_reliability(noise_floors)`, computed by the caller).
        `weights` is copied (`np.array`, not `np.asarray`): `np.stack` already copies `scores` into
        a fresh `values` array, but a bare `np.asarray(weights)` would alias an ndarray the caller
        already holds, so this Opinion (a frozen value object) could change out from under it if
        the caller later mutates its own array in place."""
        values = np.stack(scores)
        w = np.array(weights)
        if values.ndim != 3:
            raise ValueError(f"scores must stack to 3-D (F,N,C), got shape {values.shape}")
        if w.shape != values.shape[:2]:
            raise ValueError(f"weights shape {w.shape} != values.shape[:2] {values.shape[:2]}")
        sum_w = w.sum(axis=0)
        sum_wx = np.einsum("fn,fnc->nc", w, values)
        sum_wx2 = np.einsum("fn,fnc->nc", w, values**2)
        return Opinion(
            values=values,
            weights=w,
            n=int(values.shape[0]),
            sum_w=sum_w,
            sum_wx=sum_wx,
            sum_wx2=sum_wx2,
            multiplicity=None if multiplicity is None
            else np.array(multiplicity, dtype=float),
        )

    def to_dict(self) -> dict[str, Any]:
        """Lossless wire-boundary serialization (owner convention: a dataclass in memory,
        `dataclasses.asdict()` at the boundary -- never a bespoke hand-rolled dict).

        An unmeasured `multiplicity` is OMITTED rather than written as None, because a caller
        handing this dict straight to `np.savez` would turn None into a 0-d object array that only
        reloads under `allow_pickle=True`. Absent-means-unmeasured round-trips through `from_dict`
        without an encoding to remember. (The in-repo `store.write_opinion` that originally
        motivated this was deleted unused in 2026-09; the hazard is a property of `np.savez`, not
        of that module, and tests/test_redundancy.py still exercises the round-trip.)"""
        return {k: v for k, v in dataclasses.asdict(self).items() if v is not None}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Opinion:
        """Inverse of `to_dict`: `Opinion.from_dict(o.to_dict())` reproduces `o` exactly.
        `np.array` (not `np.asarray`) converts AND copies unconditionally: it still turns nested
        lists into ndarrays for a dict that came back through a serialization layer (json/npz),
        but it also protects against `d` holding ndarrays the caller still has a live reference to
        (not every `d` here is fresh from `to_dict` -- a hand-built dict is a valid input too) --
        `np.asarray` would alias those instead of copying, letting this frozen Opinion change out
        from under the caller."""
        return Opinion(
            values=np.array(d["values"]),
            weights=np.array(d["weights"]),
            n=int(d["n"]),
            sum_w=np.array(d["sum_w"]),
            sum_wx=np.array(d["sum_wx"]),
            sum_wx2=np.array(d["sum_wx2"]),
            multiplicity=(None if d.get("multiplicity") is None
                          else np.array(d["multiplicity"], dtype=float)),
        )


def merge(a: Opinion, b: Opinion) -> Opinion:
    """The monoid op (§12.3): concatenate the exact fibers along the frame axis + add the
    sufficient stats. Short-circuits on either side being the empty/identity opinion (`n == 0`,
    returning the OTHER operand directly) rather than concatenating: `EMPTY`'s `values`/`weights`
    carry degenerate (0,0)-language/concept dims by construction (see `EMPTY` below), which would
    fail a same-trailing-shape `np.concatenate` against a real `(F,N,C)` opinion of any other
    shape -- the identity element of this monoid family is naturally parametrized by (N,C), and
    short-circuiting is what lets ONE `EMPTY` constant serve every shape without the caller
    having to construct a shape-matched zero-frame dummy.

    For two non-empty opinions, concatenation preserves order (A-frames then B-frames) regardless
    of how a chain of merges is associated, so `values`/`weights` end up bit-identical under any
    grouping (pure data movement, no arithmetic). `n`/`sum_w`/`sum_wx`/`sum_wx2` are plain sums
    (addition) -- exactly associative for the exactly-representable (dyadic) fixture values this
    module's own tests use; real QC floats would be associative only up to float64's ~1e-16
    relative rounding, inconsequential for a confidence/mean readout, but noted here as the one
    place this monoid is not bit-for-bit associative in full generality (concatenation, the other
    half of the merge, IS exactly associative for any values, not just nice ones).

    `merge` assumes `a` and `b` are INDEPENDENT evidence (disjoint frames). It is the free-monoid
    union, NOT idempotent: `merge(a, a)` is well-defined but doubles the counts (`n`, `sum_w`,
    `sum_wx`, `sum_wx2`) -- it is not a no-op. Correlated or duplicate frames (e.g. an accidental
    retry re-submitting the same evidence) double-count; independence-correction belongs at the
    readout layer (a redundancy-adjusted re-weighting), not here.

    `multiplicity` on the result is None -- UNMEASURED, not "no redundancy". `r` describes
    correlations among one panel's frames, and merging two panels says nothing about correlations
    ACROSS them: two independently-assembled embedder suites may share half their members. There
    is no way to combine the two `r` vectors without data neither Opinion carries, so the honest
    result is to drop to unmeasured and let a caller who can re-estimate do so. That also means a
    merged Opinion's `confidence` falls back to plain `Σw` -- which overstates, so re-estimate
    before leaning on it."""
    if a.n == 0:
        return b
    if b.n == 0:
        return a
    return Opinion(
        values=np.concatenate([a.values, b.values], axis=0),
        weights=np.concatenate([a.weights, b.weights], axis=0),
        n=a.n + b.n,
        sum_w=a.sum_w + b.sum_w,
        sum_wx=a.sum_wx + b.sum_wx,
        sum_wx2=a.sum_wx2 + b.sum_wx2,
    )


EMPTY = Opinion(
    values=np.zeros((0, 0, 0)),
    weights=np.zeros((0, 0)),
    n=0,
    sum_w=np.zeros(0),
    sum_wx=np.zeros((0, 0)),
    sum_wx2=np.zeros((0, 0)),
)
Opinion.EMPTY = EMPTY  # also reachable as Opinion.EMPTY, mirroring Opinion.from_fiber/from_dict


@dataclass(frozen=True, eq=False, kw_only=True)
class MomentAcc:
    """Collapsing accumulator: the moment sufficient statistics only, NO fiber. Retention-free --
    mean/variance/confidence are functions of a finite sufficient statistic (exponential family), so
    this monoid combines in O(1) and never stores per-frame values."""

    EMPTY: ClassVar[MomentAcc]          #: `merge_moment`'s identity, bound below the class

    n: int
    sum_w: np.ndarray  # (N,)
    sum_wx: np.ndarray  # (N,C)
    sum_wx2: np.ndarray  # (N,C)

    def __post_init__(self) -> None:
        if self.sum_w.ndim != 1:
            raise ValueError(f"sum_w must be 1-D (N,), got shape {self.sum_w.shape}")
        N = self.sum_w.shape[0]
        if self.sum_wx.ndim != 2 or self.sum_wx.shape[0] != N:
            raise ValueError(
                f"sum_wx must be 2-D (N,C) with N={N} (matching sum_w), got shape "
                f"{self.sum_wx.shape}"
            )
        if self.sum_wx2.shape != self.sum_wx.shape:
            raise ValueError(
                f"sum_wx2 shape {self.sum_wx2.shape} != sum_wx.shape {self.sum_wx.shape}"
            )
        if not isinstance(self.n, int):
            raise ValueError(f"n must be an int, got {type(self.n)}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MomentAcc):
            return NotImplemented
        return (
            self.n == other.n
            and np.array_equal(self.sum_w, other.sum_w)
            and np.array_equal(self.sum_wx, other.sum_wx)
            and np.array_equal(self.sum_wx2, other.sum_wx2)
        )


def merge_moment(a: MomentAcc, b: MomentAcc) -> MomentAcc:
    if a.n == 0:
        return b
    if b.n == 0:
        return a
    return MomentAcc(n=a.n + b.n, sum_w=a.sum_w + b.sum_w, sum_wx=a.sum_wx + b.sum_wx, sum_wx2=a.sum_wx2 + b.sum_wx2)


EMPTY_MOMENT = MomentAcc(n=0, sum_w=np.zeros(0), sum_wx=np.zeros((0, 0)), sum_wx2=np.zeros((0, 0)))
MomentAcc.EMPTY = EMPTY_MOMENT
