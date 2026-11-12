"""Many disagreeing instruments over the same items: per item a score, a confidence and a conflict.

The Scorer basis (deviation generators: residual / spectral / coherence, plus anchor/ABS, the opinion object, the
aggregators and the verdict readout), and ``redundancy``: how many independent instruments a panel really has.

This module is a PURE re-export surface: every public name of the panel's modules is reachable directly off
``epistemetry.panel`` (``from epistemetry.panel import consensus_anomaly``), so callers need not know which module
houses a name. ``__all__`` is the authoritative surface; ``tests/test_api.py`` pins it. numpy only.
"""
from __future__ import annotations

from epistemetry.panel.aggregate import (
    Aggregator,
    Confidence,
    Conflict,
    Consensus,
    ConsensusResult,
    WeightedMean,
    WeightedMedian,
    consensus_readout,
    moment_prior,
)
from epistemetry.panel.anchor import anchored_confirm, forward_accuracy
from epistemetry.panel.first_order import (
    FirstOrderAnomaly,
    LowerTail,
    SquaredExcess,
    TailFraction,
    TailStatistic,
    first_order_anomaly,
    lower_tail,
)
from epistemetry.panel.coherence import (
    CollisionFidelityEstimator,
    Fidelity,
    half_life,
    hop0_pca_project,
    mean_pairwise_dispersion,
)
from epistemetry.panel.moments import frame_reliability, robust_z, weighted_median, weighted_quantile
from epistemetry.panel.opinion import MomentAcc, Opinion, merge, merge_moment
from epistemetry.panel.reduction import (
    BALANCED,
    LOADING,
    PRECISION,
    R_SQUARED,
    ROBUST,
    UNIFORM,
    AboveScore,
    CoflaggedShare,
    Disagreement,
    FactorWeight,
    Flag,
    FlagShare,
    FrameScale,
    InterquartileWidth,
    Location,
    LowerMedian,
    Mean,
    RawScores,
    Readout,
    Reduction,
    StatedShare,
    TopShare,
    VoteSplit,
    WithinFramePercentile,
)
from epistemetry.panel.redundancy import (
    CommonComponent,
    CorrelationReading,
    DeclaredMultiplicity,
    EstimatedMultiplicity,
    FrameCounting,
    IndependentFrames,
    LeaveOneOutMean,
    MEMBER_SUM,
    MaxDiversityShare,
    MemberCount,
    MultiplicityWeightedMean,
    PositivePart,
    Redundancy,
    RowSum,
    SharedVariance,
    common_factor_residual,
    debias_multiplicity,
    effective_frames,
    effective_weight,
    estimate_multiplicity,
    frame_gram,
    n_eff_members,
)
from epistemetry.panel.residual import (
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
from epistemetry.panel.scope import AUDITING, POOLING, ReliabilityScope
from epistemetry.panel.spectral import DifferenceSpectrum, difference_spectrum
from epistemetry.panel.verdict import consensus_anomaly, verdict

__all__ = [
    # epistemetry.panel.moments
    "frame_reliability",
    "robust_z",
    "weighted_median",
    "weighted_quantile",
    # epistemetry.panel.residual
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
    # epistemetry.panel.scope
    "ReliabilityScope",
    "POOLING",
    "AUDITING",
    # epistemetry.panel.first_order
    "FirstOrderAnomaly",
    "LowerTail",
    "SquaredExcess",
    "TailFraction",
    "TailStatistic",
    "first_order_anomaly",
    "lower_tail",
    # epistemetry.panel.spectral
    "DifferenceSpectrum",
    "difference_spectrum",
    # epistemetry.panel.coherence
    "CollisionFidelityEstimator",
    "Fidelity",
    "half_life",
    "hop0_pca_project",
    "mean_pairwise_dispersion",
    # epistemetry.panel.anchor
    "anchored_confirm",
    "forward_accuracy",
    # epistemetry.panel.opinion
    "MomentAcc",
    "Opinion",
    "merge",
    "merge_moment",
    # epistemetry.panel.reduction
    "FactorWeight",
    "UNIFORM",
    "LOADING",
    "R_SQUARED",
    "PRECISION",
    "FrameScale",
    "RawScores",
    "WithinFramePercentile",
    "Location",
    "LowerMedian",
    "Mean",
    "Disagreement",
    "InterquartileWidth",
    "VoteSplit",
    "Flag",
    "TopShare",
    "AboveScore",
    "FlagShare",
    "StatedShare",
    "CoflaggedShare",
    "Readout",
    "Reduction",
    "BALANCED",
    "ROBUST",
    # epistemetry.panel.redundancy
    "DeclaredMultiplicity",
    "EstimatedMultiplicity",
    "FrameCounting",
    "IndependentFrames",
    "debias_multiplicity",
    "CommonComponent",
    "CorrelationReading",
    "LeaveOneOutMean",
    "MEMBER_SUM",
    "MaxDiversityShare",
    "MemberCount",
    "MultiplicityWeightedMean",
    "PositivePart",
    "Redundancy",
    "RowSum",
    "SharedVariance",
    "estimate_multiplicity",
    "common_factor_residual",
    "effective_frames",
    "effective_weight",
    "frame_gram",
    "n_eff_members",
    # epistemetry.panel.verdict
    "consensus_anomaly",
    "verdict",
    # epistemetry.panel.aggregate
    "Aggregator",
    "Confidence",
    "Consensus",
    "Conflict",
    "WeightedMean",
    "WeightedMedian",
    "moment_prior",
    "ConsensusResult",
    "consensus_readout",
]
