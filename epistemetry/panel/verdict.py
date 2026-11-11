"""verdict.py -- the moment-triple readout. Both entry points below read through
`epistemetry.panel.aggregate.consensus_readout`, the function the `Consensus` aggregator presents with -- neither
carries its own reduction body:

  (a) `consensus_anomaly(scores, noise_floors, reduction=..., counting=...)` -- builds the `Opinion` itself, its
      weights `reduction.weight` of the noise floors and its multiplicity `counting`'s, and reads it through
      `reduction.readout`.

  (b) `verdict(opinion, readout=...)` -- the same readout over an ALREADY-stored `epistemetry.panel.opinion.Opinion`,
      whose weights were fixed when it was built (`Opinion.from_fiber` takes the caller's weights).

Both return a `ConsensusResult`, the bilattice element (score=truth, confidence=⊥/coverage, conflict=⊤). Every choice
in the reduction is the caller's, resolved once upstream: `epistemetry.panel.reduction` has the Strategies, the
presets, and what each was measured to trade.
"""
from __future__ import annotations

import numpy as np

from epistemetry.panel.aggregate import ConsensusResult, consensus_readout
from epistemetry.panel.opinion import Opinion
from epistemetry.panel.reduction import Readout, Reduction
from epistemetry.panel.redundancy import FrameCounting


def consensus_anomaly(scores: list[np.ndarray], noise_floors: np.ndarray, *, reduction: Reduction,
                      counting: FrameCounting) -> ConsensusResult:
    """The consensus across frames. scores: per-frame (N,C) anomaly; noise_floors: (frames, N), each frame's weight
    `reduction.weight` of its floor. Returns a ConsensusResult: the score (N,C), `reduction.readout`'s location of the
    frames' scaled scores; the per-language confidence (N,), the ⊥/coverage axis; and the per-cell weighted
    inter-quartile width of the scaled scores (conflict (N,C), the ⊤ axis, whose meaning depends on the scale: see
    `ConsensusResult`). No threshold anywhere: an unreliable frame is weighted toward zero, not dropped.

    `reduction` is required: `epistemetry.panel.reduction.BALANCED` and `ROBUST` are the presets, and any
    combination of its Strategies may be stated instead.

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
    W = reduction.weight.weights(np.asarray(noise_floors))
    opinion = Opinion.from_fiber(scores, W, multiplicity=counting.multiplicity(W))
    return consensus_readout(opinion, readout=reduction.readout)


def verdict(opinion: Opinion, *, readout: Readout) -> ConsensusResult:
    """The readout over a stored `Opinion`: `confidence` = Σw/r (the 0th moment), `score` = `readout.location` of the
    fiber on `readout.scale`, `conflict` = its weighted inter-quartile width. Reproduces `consensus_anomaly` exactly
    (atol=0) on the Opinion it would have built, under the same readout: the fiber is stored precisely so this
    reduction can happen at verdict time.

    `opinion.weights` are the weights it was built with (`Opinion.from_fiber` takes them as given), so the readout
    states only the scale and the location."""
    return consensus_readout(opinion, readout=readout)
