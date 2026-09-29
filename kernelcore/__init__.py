"""kernelcore -- the Scorer-basis QC engine, and the pairwise model, priors and checks.

The Scorer basis (deviation generators: residual / spectral / coherence, plus anchor/ABS, the
opinion object, and the verdict moment-readout) extracted from the ``consumer`` repo's validated
QC modules. Populated bit-identically over Phase 1; Task 1.9 fills this ``__init__`` with the full
re-export surface. Design spec: a consumer's ``docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md``
(in the ``consumer`` repo); the injection/golden certifier lives in ``consumer/kernelcore_cert/``.

This module is a PURE re-export surface -- no logic, no computation of its own. It exists so Task
1.12 (re-pointing the consumer's importers) is a single-line-per-file change: every public QC symbol
is reachable directly off top-level ``kernelcore`` (``from kernelcore import X``), not just off the
submodule that happens to define it (``from kernelcore.residual import X``) -- callers should not
need to know which of the submodules below houses a given name.

``__all__`` is the authoritative surface: every public symbol each extracted module defines, i.e.
the union of (a) every QC symbol the consumer's dependent files (``scripts/*.py``, ``tests/*.py``,
``consumer/*.py``) import from ``consumer.{scorer,geometry,telephone,estimator,relational}``
and (b) the handful of symbols that exist in kernelcore but were not yet promoted to a name any
the consumer caller imports directly (e.g. ``forward_accuracy``/``anchored_confirm``, first promoted
from inline script logic by Task 1.7; ``AnomalyResult``/``fit_psd_lowrank``/``row_discrepancy``,
``DifferenceSpectrum``, ``Fidelity`` -- return types / internal helpers of already-exported
functions). Two names dependents import from ``consumer.telephone`` are deliberately NOT
re-exported here: ``load_originals`` (FLORES-corpus IO) and ``telephone_trajectory``
(translator/embedder/index run-orchestration) -- both are IO/orchestration that
``kernelcore/coherence.py``'s own module docstring documents as left behind in ``consumer``
(panel/orchestration territory, Task 1.11/1.12), not numpy-only core numerics.

``priors`` and ``checks`` came later (``docs/superpowers/specs/2026-09-25-pairwise-priors-checks-
design.md``), shared by a consumer and a consumer, and are re-exported with their
constants (``PC_RATE``, ``LOG_SCORE_CLIP``).

``pairwise`` and ``selection`` ARE NOT RE-EXPORTED: they are the modules that need scipy, and a
consumer imports them by name (``from kernelcore.pairwise import fit``). Re-exporting
``pairwise`` made every ``import kernelcore.priors`` load scipy's sparse, optimize and stats
packages, 1.01 s where numpy alone takes 0.10, and a consumer imports ``priors`` and
``checks`` on every command.

The posterior modules follow the same rule: the numpy-only ``nuts`` (a no-U-turn sampler),
``diagnostics`` (``Gate`` is what a fit must pass to be stored) and ``spread_priors`` are
re-exported, while ``posterior`` (``from kernelcore.posterior import Sampling, sample``) and
``candidate`` (``from kernelcore.candidate import Candidate``) build on ``pairwise`` and are imported by name.
"""
from __future__ import annotations

from kernelcore.aggregate import (
    Aggregator,
    Confidence,
    Consensus,
    WeightedIQR,
    WeightedMean,
    WeightedMedian,
    moment_prior,
)
from kernelcore.anchor import anchored_confirm, forward_accuracy
from kernelcore.checks import (
    LOG_SCORE_CLIP,
    CalibrationBin,
    Stability,
    calibration,
    log_score,
    stable_across_starts,
)
from kernelcore.coherence import (
    CollisionFidelityEstimator,
    Fidelity,
    half_life,
    hop0_pca_project,
    mean_pairwise_dispersion,
)
from kernelcore.diagnostics import (
    Diagnostics,
    Gate,
    diagnose,
    effective_sample_size,
    split_r_hat,
)
from kernelcore.moments import (
    frame_reliability,
    robust_z,
    weighted_median,
    weighted_quantile,
)
from kernelcore.nuts import ChainResult, LogpGrad, run_chain
from kernelcore.opinion import MomentAcc, Opinion, merge, merge_moment
from kernelcore.priors import PC_RATE, beta_shrink, pc_rate, shrink, shrink_chain
from kernelcore.redundancy import (
    clip_bias,
    debias_multiplicity,
    estimate_multiplicity,
    common_factor_residual,
    effective_frames,
    effective_weight,
    frame_gram,
    frame_multiplicity,
    n_eff_members,
)
from kernelcore.residual import (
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
from kernelcore.spectral import DifferenceSpectrum, difference_spectrum
from kernelcore.spread_priors import PENALIZED_COMPLEXITY, PenalizedComplexity, Pooled, SpreadPrior
from kernelcore.verdict import ConsensusResult, consensus_anomaly, verdict

__all__ = [
    # kernelcore.moments
    "robust_z",
    "frame_reliability",
    "weighted_quantile",
    "weighted_median",
    # kernelcore.residual
    "two_way_spike",
    "weighted_pearson_rows",
    "stack_matrices",
    "row_discrepancy",
    "row_discrepancy_loo",
    "loo_median",
    "anomaly_from_stack",
    "relational_anomaly",
    "coembedding_em",
    "EmbedderScorer",
    "AnomalyResult",
    "fit_psd_lowrank",
    # kernelcore.spectral
    "difference_spectrum",
    "DifferenceSpectrum",
    # kernelcore.coherence
    "CollisionFidelityEstimator",
    "Fidelity",
    "mean_pairwise_dispersion",
    "half_life",
    "hop0_pca_project",
    # kernelcore.anchor
    "forward_accuracy",
    "anchored_confirm",
    # kernelcore.opinion
    "Opinion",
    "merge",
    "MomentAcc",
    "merge_moment",
    # kernelcore.redundancy
    "clip_bias",
    "debias_multiplicity",
    "effective_frames",
    "estimate_multiplicity",
    "effective_weight",
    "frame_gram",
    "frame_multiplicity",
    "common_factor_residual",
    "n_eff_members",
    # kernelcore.verdict
    "verdict",
    "consensus_anomaly",
    "ConsensusResult",
    # kernelcore.aggregate
    "Aggregator",
    "WeightedMean",
    "WeightedMedian",
    "WeightedIQR",
    "Consensus",
    "Confidence",
    "moment_prior",
    # kernelcore.priors
    "pc_rate",
    "PC_RATE",
    "shrink",
    "shrink_chain",
    "beta_shrink",
    # kernelcore.checks
    "calibration",
    "CalibrationBin",
    "log_score",
    "LOG_SCORE_CLIP",
    "stable_across_starts",
    "Stability",
    # kernelcore.nuts
    "run_chain",
    "ChainResult",
    "LogpGrad",
    # kernelcore.diagnostics
    "split_r_hat",
    "effective_sample_size",
    "Diagnostics",
    "diagnose",
    "Gate",
    # kernelcore.spread_priors
    "SpreadPrior",
    "PenalizedComplexity",
    "Pooled",
    "PENALIZED_COMPLEXITY",
]
