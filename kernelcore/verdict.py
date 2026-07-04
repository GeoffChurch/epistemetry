"""verdict.py -- the moment-triple readout (Task 1.8 of
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). TWO
pieces, per the task brief:

  (a) `ConsensusResult` / `consensus_anomaly` -- `ConsensusResult` relocated VERBATIM from the
      former consumer/scorer.py (~121-161): the dataclass is copied byte-for-byte, including
      `frozen=True` and `__post_init__`'s shape validation. `consensus_anomaly` was likewise a
      verbatim relocation, then VECTORIZED in P2.1 (one last-axis `weighted_quantile` reduction,
      per-language loop removed) -- external contract unchanged. Only the imports are rewired:
      `frame_reliability` and `weighted_quantile` now come from `kernelcore.moments` (Task 1.2,
      itself a verbatim relocation from consumer/relational.py, byte-verified there) instead of
      `consumer.relational` -- resolving `frame_reliability`'s former dual-home. Neither
      function's body carries an inline comment on the median/quantile lower-tie-break convention;
      that note lives in `kernelcore.moments.weighted_quantile`'s own docstring and travels for
      free with the import, unchanged.

  (b) `verdict(opinion)` -- BUILD-NEW: the same readout, but over a stored `kernelcore.opinion.
      Opinion` (Task 1.3) instead of a transient `(scores, noise_floors)` pair. `consensus_anomaly`
      builds S/W, reduces them, and DISCARDS them; `Opinion` is that fiber kept instead of discarded
      (see opinion.py's module docstring), so `verdict` re-runs the identical reduction
      directly over `opinion.values`/`opinion.weights`. `opinion.weights` is already the
      reliability-weighted `W` (`Opinion.from_fiber` takes the caller's own
      `frame_reliability(noise_floors)` output, not raw noise floors), so `verdict` does not call
      `frame_reliability` a second time. `confidence` is read off the cached `opinion.sum_w`
      sufficient stat (== Σw, the 0th moment, exactly `W.sum(0)` by construction) rather than
      re-summing `opinion.weights` -- the O(1) cheap path the design doc calls out. This mirrors
      `kernelcore/tests/test_opinion.py`'s own `_reduce_like_consensus_anomaly` helper (written in
      Task 1.3 to prove the Opinion's stored fiber is *sufficient* for this reduction, explicitly
      flagged there as "what Task 1.8's verdict.py will own permanently"); `verdict` is that
      reduction promoted to the real, shipped entry point.

      `verdict` returns a `ConsensusResult`, the SAME type `consensus_anomaly` returns -- not a
      separate `Verdict` dataclass. The triple this function computes (Σw / weighted-median /
      weighted-IQR) is exactly the bilattice element `ConsensusResult` already names (score=truth,
      confidence=⊥/coverage, conflict=⊤); a parallel type duplicating those three fields would be
      exactly the kind of accommodation-shim migrate-never-accommodate forbids.

Only numpy + kernelcore.moments + kernelcore.opinion are imported here (tests/test_hygiene.py
enforces numpy-only repo-wide).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kernelcore.moments import frame_reliability, weighted_quantile
from kernelcore.opinion import Opinion

# ---------------------------------------------------------------------------------------------
# (a) `ConsensusResult` relocated verbatim from the former consumer/scorer.py (~121-161).
# `consensus_anomaly` was relocated then vectorized in P2.1 (last-axis reduction) -- the former
# "upstream" consumer.scorer no longer exists; this is the canonical implementation.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)     # eq=False: don't autogenerate the raising __eq__
class ConsensusResult:
    """The cross-frame consensus verdict as a bilattice element per cell (docs/2026-06-20-scorer-codomain
    §5): `score` is the truth coordinate (the reliability-weighted-median anomaly); `confidence` (per
    language) is the ⊥/coverage axis — low = unobserved/ignorance; `conflict` (per cell) is the ⊤ axis =
    reliable-frame disagreement, the inter-quartile width across frames, high ONLY when reliable frames
    split (a lone outlier or down-weighted dissent reads ≈0). A struct, not a tuple: `conflict` was added
    without shifting `score`/`confidence` (the old 2-tuple was unpacked `out, conf` / `out, _` at every
    call site)."""
    score: np.ndarray            # (N, C) reliability-weighted-median consensus anomaly (truth)
    confidence: np.ndarray       # (N,)   total reliability per language (knowledge: ⊥ when low)
    conflict: np.ndarray         # (N, C) reliability-weighted inter-quartile width across frames (⊤ when high)

    def __post_init__(self):
        N, C = self.score.shape
        if self.conflict.shape != (N, C):
            raise ValueError(f"conflict {self.conflict.shape} != score {(N, C)}")
        if self.confidence.shape != (N,):
            raise ValueError(f"confidence {self.confidence.shape} != ({N},)")

    def __eq__(self, other: object) -> bool:
        """Content equality, exact (atol=0) -- NOT the dataclass-default field-tuple `==`, which
        raises on ndarray fields (comparing two unequal-identity ndarrays via `==` yields an
        array, and tuple equality then tries to `bool()` it, ambiguous for >1 element). Mirrors
        kernelcore.opinion.Opinion.__eq__."""
        if not isinstance(other, ConsensusResult):
            return NotImplemented
        return (
            np.array_equal(self.score, other.score)
            and np.array_equal(self.confidence, other.confidence)
            and np.array_equal(self.conflict, other.conflict)
        )


def consensus_anomaly(scores: list[np.ndarray], noise_floors: np.ndarray) -> ConsensusResult:
    """Reliability-weighted-median consensus across frames (the soft replacement for hard-gate + plain
    median). scores: per-frame (N,C) anomaly; noise_floors: (frames, N) → per-frame reliabilities.
    Returns a ConsensusResult: the weighted-median anomaly (score (N,C)), per-language total reliability
    (confidence (N,) = the ⊥/coverage axis) and the per-cell reliability-weighted inter-quartile width
    (conflict (N,C) = the ⊤ axis — reliable frames disagreeing, distinct from low coverage). Weighted
    median/quantiles keep the agreement-requiring robustness while weighting unreliable frames toward
    zero — no threshold, graceful in sparse coverage."""
    S = np.stack(scores)                                    # (F, N, C)
    W = frame_reliability(np.asarray(noise_floors))         # (F, N)
    Sf = np.moveaxis(S, 0, -1)                              # (N, C, F)
    Wf = np.moveaxis(W, 0, -1)[:, None, :]                  # (N, 1, F) broadcasts to (N,C,F)
    score = weighted_quantile(Sf, Wf, 0.5)                  # (N, C)
    conflict = weighted_quantile(Sf, Wf, 0.75) - weighted_quantile(Sf, Wf, 0.25)
    keep = (W.sum(0) > 1e-9)[:, None]                       # (N, 1) degenerate-lang mask
    return ConsensusResult(np.where(keep, score, np.nan), W.sum(0), np.where(keep, conflict, np.nan))


# ---------------------------------------------------------------------------------------------
# (b) Build-new: the same readout over a stored Opinion (kernelcore.opinion, Task 1.3).
# ---------------------------------------------------------------------------------------------


def verdict(opinion: Opinion) -> ConsensusResult:
    """The Scorer-basis moment-triple readout over a stored `Opinion`: `confidence` = Σw (the 0th
    moment), `score` = the weighted LOWER median (the robust 1st-moment analogue), `conflict` =
    weighted_quantile(.75) - weighted_quantile(.25) (the robust 2nd-moment analogue, an
    inter-quartile WIDTH). Reproduces `consensus_anomaly`'s (score, confidence, conflict) triple
    bit-for-bit (atol=0) from `opinion`'s kept fiber -- see `Opinion.from_fiber`'s docstring: the
    fiber is stored precisely so this reduction can happen at verdict time instead of transiently
    inside consensus_anomaly.

    `opinion.weights` is ALREADY reliability-weighted (`from_fiber` takes the caller's own
    `frame_reliability(noise_floors)` output, not raw noise floors) -- this function does not call
    `frame_reliability` again. `confidence` is read off the cached `opinion.sum_w` sufficient stat
    (== Σw by construction) rather than re-summed from `opinion.weights`.

    The lower-median is a deliberate, NOT-a-bug choice -- do not "fix" it to a (weighted) mean:
    "The lower-median (pessimistic quantile) breaks the clean moment story deliberately —
    document as an adversarial-floor choice so nobody "fixes" it to a mean (the mean is the
    measured-wrong ⊕: AUC 0.89 artifact leak vs the median's filtering)." (neural-free-mt.md §12.2,
    consumer repo -- the mean leaks a single artifact embedder's outlier straight into the
    verdict; the median/quantile family filters it, which is the entire reason this readout is
    robust rather than a plain weighted average of the moments already cached in `opinion.sum_wx`.)
    """
    Sf = np.moveaxis(opinion.values, 0, -1)                 # (N, C, F)
    Wf = np.moveaxis(opinion.weights, 0, -1)[:, None, :]    # (N, 1, F) broadcasts to (N,C,F)
    # ADVERSARIAL-FLOOR CHOICE -- do not "fix" to a weighted mean; see the docstring above.
    score = weighted_quantile(Sf, Wf, 0.5)
    conflict = weighted_quantile(Sf, Wf, 0.75) - weighted_quantile(Sf, Wf, 0.25)
    keep = (opinion.sum_w > 1e-9)[:, None]                  # (N, 1) degenerate-lang mask
    return ConsensusResult(
        score=np.where(keep, score, np.nan),
        confidence=opinion.sum_w,
        conflict=np.where(keep, conflict, np.nan),
    )
