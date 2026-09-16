"""verdict.py -- the moment-triple readout (Task 1.8 of
a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). Task 3
of docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md migrated both entry
points below onto the `kernelcore.aggregate.Consensus` aggregator -- neither one carries its own
reduction body anymore, both DELEGATE:

  (a) `ConsensusResult` -- relocated VERBATIM from the former consumer/scorer.py (~121-161): the
      dataclass is copied byte-for-byte, including `frozen=True` and `__post_init__`'s shape
      validation. This dataclass stays defined HERE (not moved into `kernelcore.aggregate`, which
      imports it from here) even though `aggregate.py` is now the module that actually builds one --
      relocating a certified, byte-verified dataclass to resolve an import-direction convenience
      is exactly the kind of churn migrate-never-accommodate doesn't require; the two-module cycle
      this would otherwise create is resolved with a lazy import instead (see `consensus_anomaly`/
      `verdict` below).

      `consensus_anomaly(scores, noise_floors)` still builds the `Opinion` itself (applying
      `frame_reliability` first, matching the pre-migration line order: `S = np.stack(scores)`
      then `W = frame_reliability(noise_floors)`), then hands it to `Consensus().present` --
      the same triple `Consensus` computes over ANY Opinion, this fixture's transient one included.

  (b) `verdict(opinion)` -- the same readout over an ALREADY-stored `kernelcore.opinion.Opinion`
      (Task 1.3): `opinion.weights` is already reliability-weighted (`Opinion.from_fiber` takes the
      caller's own `frame_reliability(noise_floors)` output, not raw noise floors), so this does not
      call `frame_reliability` again -- it is `Consensus().present(opinion)`, verbatim.

      Both functions return a `ConsensusResult`, the SAME type -- not a separate `Verdict`
      dataclass. The triple `Consensus` computes (Σw / weighted-median / weighted-IQR) is exactly
      the bilattice element `ConsensusResult` already names (score=truth, confidence=⊥/coverage,
      conflict=⊤); a parallel type duplicating those three fields would be exactly the kind of
      accommodation-shim migrate-never-accommodate forbids.

`Consensus` is imported LAZILY, inside each function body, not at module level: `aggregate.py`
imports `ConsensusResult` from THIS module (`from kernelcore.verdict import ConsensusResult`), so a
top-level `from kernelcore.aggregate import Consensus` here would be a circular import
(verdict->aggregate->verdict). The lazy import breaks the cycle without touching either module's
public surface -- by the time `consensus_anomaly`/`verdict` are actually CALLED, both modules have
finished importing, so the deferred `from kernelcore.aggregate import Consensus` inside the
function body resolves cleanly.

Only numpy + kernelcore.moments + kernelcore.opinion (+ the lazy kernelcore.aggregate import,
resolved at call time) are imported here (tests/test_hygiene.py enforces numpy-only repo-wide).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kernelcore.moments import frame_reliability
from kernelcore.opinion import Opinion

# ---------------------------------------------------------------------------------------------
# (a) `ConsensusResult` relocated verbatim from the former consumer/scorer.py (~121-161).
# `consensus_anomaly`/`verdict` below now delegate to `kernelcore.aggregate.Consensus` (Task 3) --
# the former "upstream" consumer.scorer no longer exists; `Consensus.present` is the canonical
# implementation, this module is its two thin, signature-preserving entry points.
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
    confidence: np.ndarray       # (N,)   REDUNDANCY-CORRECTED reliability per language -- see n_eff
    conflict: np.ndarray         # (N, C) reliability-weighted inter-quartile width across frames (⊤ when high)
    n_eff: float = 0.0           # the panel's effective frame count; `confidence` is Σw · n_eff/F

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
            and self.n_eff == other.n_eff
        )


def consensus_anomaly(scores: list[np.ndarray], noise_floors: np.ndarray,
                       discrepancies: np.ndarray | None = None) -> ConsensusResult:
    """Reliability-weighted-median consensus across frames (the soft replacement for hard-gate + plain
    median). scores: per-frame (N,C) anomaly; noise_floors: (frames, N) → per-frame reliabilities.
    Returns a ConsensusResult: the weighted-median anomaly (score (N,C)), per-language total reliability
    (confidence (N,) = the ⊥/coverage axis) and the per-cell reliability-weighted inter-quartile width
    (conflict (N,C) = the ⊤ axis — reliable frames disagreeing, distinct from low coverage). Weighted
    median/quantiles keep the agreement-requiring robustness while weighting unreliable frames toward
    zero — no threshold, graceful in sparse coverage.

    DELEGATES to `kernelcore.aggregate.Consensus` (Task 3): builds the `Opinion` exactly as before
    (`frame_reliability` applied first, matching the pre-migration `S = np.stack(scores)` / `W =
    frame_reliability(noise_floors)` line order) and hands it to `Consensus().present`, which owns
    the reduction body this function used to carry inline. `Consensus` is imported here, not at
    module level -- see the module docstring for why (import-cycle with `aggregate.py`).

    `discrepancies` (F,N,C) OPTIONALLY corrects `confidence` for panel redundancy. Pass the panel's
    per-frame PRE-`two_way_spike` row-discrepancy field -- `AnomalyResult.discrepancy`, stacked over
    frames -- and `confidence` becomes `Σᵢ w[i]/rᵢ` instead of `Σw`, which otherwise counts
    correlated frames as independent evidence (on the pinned-14 panel, appending exact duplicates
    makes `Σw` RISE, slope +0.5552, and consensus variance falls as only F**-0.79 where
    independence gives F**-1). Omit it and `confidence` is exactly `Σw`, unchanged.

    THE PARAMETER IS NAMED AFTER THE INPUT IT REQUIRES, deliberately. The estimator is validated
    ONLY on discrepancies: `two_way_spike` is a clipped double-robust-z that destroys the linear
    common-factor structure it depends on, and re-running the Phase-A validity gate on K built from
    the post-spike SCORES reads 1.5072 +- 0.0187 against a <=1.3 band -- no better than the
    confounded form it replaces, while the same estimator on discrepancies reads 1.0867. Nothing
    downstream can detect the difference, so the parameter name is the only place that requirement
    can live. Passing `scores` here would silently produce an invalid discount. See
    `kernelcore.redundancy`."""
    from kernelcore.aggregate import Consensus
    from kernelcore.redundancy import common_factor_residual, frame_gram, frame_multiplicity

    W = frame_reliability(np.asarray(noise_floors))
    r = None
    if discrepancies is not None:
        disc = np.asarray(discrepancies, dtype=float)
        if disc.shape[:2] != W.shape:
            raise ValueError(f"discrepancies {disc.shape} must be (F,N,C) matching noise_floors "
                             f"{W.shape}")
        r = frame_multiplicity(frame_gram(common_factor_residual(disc, W), W))
    opinion = Opinion.from_fiber(scores, W, multiplicity=r)
    return Consensus().present(opinion)


# ---------------------------------------------------------------------------------------------
# (b) The same readout over a stored Opinion (kernelcore.opinion, Task 1.3) -- delegates to
# kernelcore.aggregate.Consensus (Task 3), same as (a).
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
    `frame_reliability` again.

    The lower-median is a deliberate, NOT-a-bug choice -- do not "fix" it to a (weighted) mean:
    "The lower-median (pessimistic quantile) breaks the clean moment story deliberately —
    document as an adversarial-floor choice so nobody "fixes" it to a mean (the mean is the
    measured-wrong ⊕: AUC 0.89 artifact leak vs the median's filtering)." (neural-free-mt.md §12.2,
    consumer repo -- the mean leaks a single artifact embedder's outlier straight into the
    verdict; the median/quantile family filters it, which is the entire reason this readout is
    robust rather than a plain weighted average of the moments already cached in `opinion.sum_wx`.)
    This adversarial-floor choice now lives in `kernelcore.aggregate.Consensus.present` (Task 3),
    which this function DELEGATES to verbatim -- `Consensus` is imported here, not at module level,
    to break the import cycle (see the module docstring)."""
    from kernelcore.aggregate import Consensus

    # ADVERSARIAL-FLOOR CHOICE -- do not "fix" to a weighted mean; see the docstring above.
    return Consensus().present(opinion)
