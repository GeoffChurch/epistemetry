"""verdict.py -- the moment-triple readout. Both entry points below DELEGATE to the
`epistemetry.panel.aggregate.Consensus` aggregator -- neither one carries its own reduction body:

  (a) `consensus_anomaly(scores, noise_floors, counting=...)` -- returns a `ConsensusResult`, which is defined in
      `epistemetry.panel.aggregate` beside `Consensus`, the aggregator that builds it.

      It builds the `Opinion` itself (applying `frame_reliability` first: `S = np.stack(scores)`
      then `W = frame_reliability(noise_floors)`, and `counting.multiplicity(W)`), then hands it to
      `consensus_readout` -- the same triple `Consensus` computes over ANY Opinion,
      this transient one included.

  (b) `verdict(opinion)` -- the same readout over an ALREADY-stored `epistemetry.panel.opinion.Opinion`:
      `opinion.weights` is already reliability-weighted (`Opinion.from_fiber` takes the caller's own
      `frame_reliability(noise_floors)` output, not raw noise floors), so this does not call
      `frame_reliability` again -- it is `consensus_readout(opinion)`, verbatim.

      Both functions return a `ConsensusResult`, the SAME type -- not a separate `Verdict`
      dataclass. The triple `Consensus` computes (Σw/r / weighted-median / weighted-IQR) is exactly
      the bilattice element `ConsensusResult` already names (score=truth, confidence=⊥/coverage,
      conflict=⊤); a parallel type duplicating those three fields would add nothing.
"""
from __future__ import annotations

import numpy as np

from epistemetry.panel.aggregate import ConsensusResult, consensus_readout
from epistemetry.panel.moments import frame_reliability
from epistemetry.panel.opinion import Opinion
from epistemetry.panel.redundancy import FrameCounting


def consensus_anomaly(scores: list[np.ndarray], noise_floors: np.ndarray, *,
                      counting: FrameCounting) -> ConsensusResult:
    """Reliability-weighted-median consensus across frames (the soft replacement for hard-gate + plain
    median). scores: per-frame (N,C) anomaly; noise_floors: (frames, N) → per-frame reliabilities.
    Returns a ConsensusResult: the weighted-median anomaly (score (N,C)), per-language total reliability
    (confidence (N,) = the ⊥/coverage axis) and the per-cell reliability-weighted inter-quartile width
    (conflict (N,C) = the ⊤ axis — reliable frames disagreeing, distinct from low coverage). Weighted
    median/quantiles keep the agreement-requiring robustness while weighting unreliable frames toward
    zero — no threshold, graceful in sparse coverage.

    DELEGATES to `epistemetry.panel.aggregate.consensus_readout`: builds the `Opinion`
    (`frame_reliability` applied first, `S = np.stack(scores)` / `W = frame_reliability(noise_floors)`)
    and hands it over; the readout owns the reduction.

    `counting` says how the frames count as evidence, and `confidence` is `Σᵢ w[i]/rᵢ` over its
    multiplicities. There is no default: plain `Σw` (`IndependentFrames`) counts correlated frames
    as independent evidence (on the pinned-14 panel, appending exact duplicates makes `Σw` RISE,
    slope +0.5552, and consensus variance falls as only F**-0.79 where independence gives F**-1),
    and a caller who forgot the argument would never see it.

    `EstimatedMultiplicity` is validated ONLY on the PRE-`two_way_spike` row-discrepancy field
    (`AnomalyResult.discrepancy`, stacked over frames): `two_way_spike` is a clipped
    double-robust-z that destroys the linear common-factor structure it depends on, and re-running
    the validity gate on K built from the post-spike SCORES reads 1.5072 +- 0.0187 against a <=1.3
    band -- no better than the confounded form it replaces, while the same estimator on
    discrepancies reads 1.0867. Nothing downstream can detect the difference, so its field name is
    the only place that requirement can live. See
    `epistemetry.panel.redundancy`."""
    W = frame_reliability(np.asarray(noise_floors))
    return consensus_readout(Opinion.from_fiber(scores, W, multiplicity=counting.multiplicity(W)))


# ---------------------------------------------------------------------------------------------
# (b) The same readout over a stored Opinion (epistemetry.panel.opinion) -- delegates to
# epistemetry.panel.aggregate.Consensus, same as (a).
# ---------------------------------------------------------------------------------------------


def verdict(opinion: Opinion) -> ConsensusResult:
    """The Scorer-basis moment-triple readout over a stored `Opinion`: `confidence` = Σw/r (the 0th
    moment), `score` = the weighted LOWER median (the robust 1st-moment analog), `conflict` =
    weighted_quantile(.75) - weighted_quantile(.25) (the robust 2nd-moment analog, an
    inter-quartile WIDTH). Reproduces `consensus_anomaly`'s (score, confidence, conflict) triple
    bit-for-bit (atol=0) from `opinion`'s kept fiber -- see `Opinion.from_fiber`'s docstring: the
    fiber is stored precisely so this reduction can happen at verdict time instead of transiently
    inside consensus_anomaly.

    `opinion.weights` is ALREADY reliability-weighted (`from_fiber` takes the caller's own
    `frame_reliability(noise_floors)` output, not raw noise floors) -- this function does not call
    `frame_reliability` again.

    The lower-median is a deliberate, NOT-a-bug choice -- do not "fix" it to a (weighted) mean. The
    lower-median (pessimistic quantile) breaks the clean moment story deliberately, as an adversarial
    floor: the mean is the measured-wrong ⊕ (AUC 0.89 artifact leak vs the median's filtering) -- it
    leaks a single artifact embedder's outlier straight into the verdict; the median/quantile family
    filters it, which is the entire reason this readout is robust rather than a plain weighted average
    of the moments already cached in `opinion.sum_wx`. This adversarial-floor choice lives in
    `epistemetry.panel.aggregate.consensus_readout`, which this function DELEGATES to verbatim."""
    # ADVERSARIAL-FLOOR CHOICE -- do not "fix" to a weighted mean; see the docstring above.
    return consensus_readout(opinion)
