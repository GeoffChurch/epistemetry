"""verdict.py -- the moment-triple readout (Task 1.8 of
a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). Task 3
of docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md migrated both entry
points below onto the `epistemetry.panel.aggregate.Consensus` aggregator -- neither one carries its own
reduction body anymore, both DELEGATE:

  (a) `consensus_anomaly(scores, noise_floors)` -- returns a `ConsensusResult`, which is defined in
      `epistemetry.panel.aggregate` beside `Consensus`, the aggregator that builds it (it moved there
      from this module when the package split into parts, ending the verdict<->aggregate import
      cycle a lazy import used to break).

      `consensus_anomaly(scores, noise_floors)` still builds the `Opinion` itself (applying
      `frame_reliability` first, matching the pre-migration line order: `S = np.stack(scores)`
      then `W = frame_reliability(noise_floors)`), then hands it to `Consensus().present` --
      the same triple `Consensus` computes over ANY Opinion, this fixture's transient one included.

  (b) `verdict(opinion)` -- the same readout over an ALREADY-stored `epistemetry.panel.opinion.Opinion`
      (Task 1.3): `opinion.weights` is already reliability-weighted (`Opinion.from_fiber` takes the
      caller's own `frame_reliability(noise_floors)` output, not raw noise floors), so this does not
      call `frame_reliability` again -- it is `Consensus().present(opinion)`, verbatim.

      Both functions return a `ConsensusResult`, the SAME type -- not a separate `Verdict`
      dataclass. The triple `Consensus` computes (Σw / weighted-median / weighted-IQR) is exactly
      the bilattice element `ConsensusResult` already names (score=truth, confidence=⊥/coverage,
      conflict=⊤); a parallel type duplicating those three fields would be exactly the kind of
      accommodation-shim migrate-never-accommodate forbids.
"""
from __future__ import annotations

import numpy as np

from epistemetry.panel.aggregate import Consensus, ConsensusResult
from epistemetry.panel.moments import frame_reliability
from epistemetry.panel.opinion import Opinion
from epistemetry.panel.redundancy import estimate_multiplicity


def consensus_anomaly(scores: list[np.ndarray], noise_floors: np.ndarray,
                       discrepancies: np.ndarray | None = None) -> ConsensusResult:
    """Reliability-weighted-median consensus across frames (the soft replacement for hard-gate + plain
    median). scores: per-frame (N,C) anomaly; noise_floors: (frames, N) → per-frame reliabilities.
    Returns a ConsensusResult: the weighted-median anomaly (score (N,C)), per-language total reliability
    (confidence (N,) = the ⊥/coverage axis) and the per-cell reliability-weighted inter-quartile width
    (conflict (N,C) = the ⊤ axis — reliable frames disagreeing, distinct from low coverage). Weighted
    median/quantiles keep the agreement-requiring robustness while weighting unreliable frames toward
    zero — no threshold, graceful in sparse coverage.

    DELEGATES to `epistemetry.panel.aggregate.Consensus` (Task 3): builds the `Opinion` exactly as before
    (`frame_reliability` applied first, matching the pre-migration `S = np.stack(scores)` / `W =
    frame_reliability(noise_floors)` line order) and hands it to `Consensus().present`, which owns
    the reduction body this function used to carry inline.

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
    `epistemetry.panel.redundancy`."""
    W = frame_reliability(np.asarray(noise_floors))
    r = None
    if discrepancies is not None:
        disc = np.asarray(discrepancies, dtype=float)
        if disc.shape[:2] != W.shape:
            raise ValueError(f"discrepancies {disc.shape} must be (F,N,C) matching noise_floors "
                             f"{W.shape}")
        r = estimate_multiplicity(disc, W)
    opinion = Opinion.from_fiber(scores, W, multiplicity=r)
    return Consensus().present(opinion)


# ---------------------------------------------------------------------------------------------
# (b) The same readout over a stored Opinion (epistemetry.panel.opinion, Task 1.3) -- delegates to
# epistemetry.panel.aggregate.Consensus (Task 3), same as (a).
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
    This adversarial-floor choice now lives in `epistemetry.panel.aggregate.Consensus.present` (Task 3),
    which this function DELEGATES to verbatim."""
    # ADVERSARIAL-FLOOR CHOICE -- do not "fix" to a weighted mean; see the docstring above.
    return Consensus().present(opinion)
