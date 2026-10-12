"""Many disagreeing instruments over the same items: per item a score, a confidence and a conflict.

The Scorer basis (deviation generators: residual / spectral / coherence, plus anchor/ABS, the opinion object, the
aggregators and the verdict readout) extracted from a consumer's validated QC modules (that repo's
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md; its injection/golden certifier is
the consumer's ``kernelcore_cert/``), and ``redundancy``: how many independent instruments a panel really has.

This module is a PURE re-export surface: every public name of the panel's modules is reachable directly off
``kernelcore.panel`` (``from kernelcore.panel import consensus_anomaly``), so callers need not know which module
houses a name. ``__all__`` is the authoritative surface; ``tests/test_api.py`` pins it against the names
the consumer imports. numpy only.
"""
from __future__ import annotations

from kernelcore.panel.aggregate import (
    Aggregator,
    Confidence,
    Consensus,
    ConsensusResult,
    WeightedIQR,
    WeightedMean,
    WeightedMedian,
    moment_prior,
)
from kernelcore.panel.anchor import anchored_confirm, forward_accuracy
from kernelcore.panel.coherence import (
    CollisionFidelityEstimator,
    Fidelity,
    half_life,
    hop0_pca_project,
    mean_pairwise_dispersion,
)
from kernelcore.panel.moments import frame_reliability, robust_z, weighted_median, weighted_quantile
from kernelcore.panel.opinion import MomentAcc, Opinion, merge, merge_moment
from kernelcore.panel.redundancy import (
    clip_bias,
    common_factor_residual,
    debias_multiplicity,
    effective_frames,
    effective_weight,
    estimate_multiplicity,
    frame_gram,
    frame_multiplicity,
    n_eff_members,
)
from kernelcore.panel.residual import (
    AnomalyResult,
    EmbedderScorer,
    anomaly_from_stack,
    coembedding_em,
    fit_psd_lowrank,
    loo_median,
    relational_anomaly,
    row_discrepancy,
    row_discrepancy_loo,
    stack_matrices,
    two_way_spike,
    weighted_pearson_rows,
)
from kernelcore.panel.spectral import DifferenceSpectrum, difference_spectrum
from kernelcore.panel.verdict import consensus_anomaly, verdict

__all__ = [
    # kernelcore.panel.moments
    "frame_reliability",
    "robust_z",
    "weighted_median",
    "weighted_quantile",
    # kernelcore.panel.residual
    "AnomalyResult",
    "EmbedderScorer",
    "anomaly_from_stack",
    "coembedding_em",
    "fit_psd_lowrank",
    "loo_median",
    "relational_anomaly",
    "row_discrepancy",
    "row_discrepancy_loo",
    "stack_matrices",
    "two_way_spike",
    "weighted_pearson_rows",
    # kernelcore.panel.spectral
    "DifferenceSpectrum",
    "difference_spectrum",
    # kernelcore.panel.coherence
    "CollisionFidelityEstimator",
    "Fidelity",
    "half_life",
    "hop0_pca_project",
    "mean_pairwise_dispersion",
    # kernelcore.panel.anchor
    "anchored_confirm",
    "forward_accuracy",
    # kernelcore.panel.opinion
    "MomentAcc",
    "Opinion",
    "merge",
    "merge_moment",
    # kernelcore.panel.redundancy
    "clip_bias",
    "debias_multiplicity",
    "estimate_multiplicity",
    "common_factor_residual",
    "effective_frames",
    "effective_weight",
    "frame_gram",
    "frame_multiplicity",
    "n_eff_members",
    # kernelcore.panel.verdict
    "consensus_anomaly",
    "verdict",
    # kernelcore.panel.aggregate
    "Aggregator",
    "Confidence",
    "Consensus",
    "WeightedIQR",
    "WeightedMean",
    "WeightedMedian",
    "moment_prior",
    "ConsensusResult",
]
