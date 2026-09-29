"""Tests for kernelcore's top-level `__init__.py` re-export surface (Task 1.9 of docs/superpowers/
specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). The design goal: Task
1.12 re-points the consumer's importers with a single-line-per-file change (`from consumer.scorer
import X` -> `from kernelcore import X`), so every QC symbol the consumer's dependent files need must
be reachable directly off the top-level `kernelcore` package -- not just off its submodules.

Three checks:
  1. `test_api_surface_complete` -- every name in `kernelcore.__all__` is importable from top-level
     `kernelcore` and is callable or a class/type (i.e. actually a function/dataclass, not e.g. a
     stray module or constant left over from a copy-paste), unless it is one of the public
     `CONSTANTS` declared below.
  2. `test_all_matches_reexports` -- `set(__all__)` matches what's ACTUALLY bound in the `kernelcore`
     namespace (excluding dunders and the implicitly-bound submodule objects themselves, e.g.
     `kernelcore.moments` -- Python binds a package's submodules as attributes of the package as a
     side effect of `from .moments import X`, regardless of `__all__`). Catches drift in either
     direction: a name re-exported but not listed, or listed but not actually bound.
  3. `test_covers_dependent_imports` -- a hardcoded (golden) union of every name the consumer's
     dependent files (`scripts/*.py`, `tests/*.py`, `consumer/*.py`) import from
     `consumer.{scorer,geometry,telephone,estimator,relational}`, derived by grepping the
     consumer repo (2026-07-04), MINUS the two documented left-behind IO/orchestration names
     (`load_originals`, `telephone_trajectory` -- FLORES corpus IO and translator/embedder/index
     run-orchestration, neither of which belongs in the numpy-only core; both stay in `consumer`,
     to be handled at Task 1.11/1.12). This pins the 1.12 contract: if a future edit to `__init__.py`
     drops one of these names, this test catches it even though `test_api_surface_complete` only
     checks `__all__` against itself.
"""
from __future__ import annotations

import __future__
import types

import kernelcore

# ---------------------------------------------------------------------------------------------
# Golden: the union of names the consumer's dependent files import from consumer.{scorer,
# geometry,telephone,estimator,relational}, grepped 2026-07-04 across scripts/*.py, tests/*.py,
# and consumer/*.py in the consumer repo (including the QC modules' own cross-imports of
# each other, e.g. scorer.py importing from relational.py -- also part of the union). Excludes
# `load_originals` and `telephone_trajectory` (consumer.telephone): FLORES-corpus IO and
# translator/embedder/index run-orchestration, deliberately left behind (kernelcore/coherence.py's
# own module docstring documents both as NOT relocated) -- panel/orchestration territory for Task
# 1.11/1.12, not the numpy-only core this task re-exports.
DEPENDENT_IMPORTS = {
    # consumer.scorer
    "consensus_anomaly",
    "relational_anomaly",
    "coembedding_em",
    "anomaly_from_stack",
    "ConsensusResult",
    "EmbedderScorer",
    "stack_matrices",
    # consumer.geometry
    "difference_spectrum",
    # consumer.telephone (load_originals, telephone_trajectory excluded -- see module docstring)
    "half_life",
    "mean_pairwise_dispersion",
    "hop0_pca_project",
    # consumer.relational
    "frame_reliability",
    "weighted_median",
    "weighted_quantile",
    "weighted_pearson_rows",
    "two_way_spike",
    # consumer.estimator
    "CollisionFidelityEstimator",
}


# The public CONSTANTS, the one kind of symbol that is neither callable nor a type. Listed by name
# so a stray constant left over from a copy-paste still fails `test_api_surface_complete`, while a
# constant a consumer is meant to read (the PC prior's rate, the interval's z, the term names) is
# reachable from the top level like every other public symbol.
CONSTANTS = {
    # kernelcore.pairwise
    "TERMS", "BIAS_SD", "SPREAD_FLOOR", "SPREAD_CAP", "SPREAD_START", "QUALITY_SPREAD_START",
    "QUALITY_SPREAD_MODE", "INTEGRATED", "PLUG_IN", "Z95",
    # kernelcore.priors
    "PC_RATE",
    # kernelcore.checks
    "LOG_SCORE_CLIP",
    # kernelcore.posterior
    "SAMPLER_VERSION",
}

# The public INSTANCES: a Strategy built once, for a consumer to hand down (`SpreadPrior`s).
INSTANCES = {
    # kernelcore.spread_priors
    "PENALIZED_COMPLEXITY",
}


def test_api_surface_complete():
    assert kernelcore.__all__, "kernelcore.__all__ must not be empty"
    for name in kernelcore.__all__:
        # `name` comes from iterating a declared list (an open set here), so dynamic access is
        # right -- and it has no default, so a listed-but-unbound name raises.
        obj = getattr(kernelcore, name)
        if name in INSTANCES:
            assert not isinstance(obj, type) and not callable(obj), (
                f"kernelcore.{name} is declared an instance but is {obj!r}"
            )
            continue
        if name in CONSTANTS:
            assert isinstance(obj, (int, float, tuple)), (
                f"kernelcore.{name} is declared a constant but is {obj!r}"
            )
            continue
        assert callable(obj) or isinstance(obj, type), (
            f"kernelcore.{name} is neither callable nor a class/type: {obj!r}"
        )


def test_every_declared_constant_is_exported():
    declared = CONSTANTS | INSTANCES
    assert declared <= set(kernelcore.__all__), declared - set(kernelcore.__all__)


def test_all_matches_reexports():
    # Exclude two import-machinery side effects, neither an intentional re-export: (1) submodule
    # objects Python binds onto a package as an attribute of importing from them (e.g. `from
    # .moments import X` also binds `kernelcore.moments` to the submodule itself); (2) the
    # `annotations` name `from __future__ import annotations` binds at module scope (a
    # `__future__._Feature` instance) -- this file uses that future-import for consistency with
    # every other kernelcore module, so the stray binding is expected, not drift.
    reexported = {
        name
        for name, val in vars(kernelcore).items()
        if not name.startswith("_")
        and not isinstance(val, types.ModuleType)
        and not isinstance(val, __future__._Feature)
    }
    assert set(kernelcore.__all__) == reexported, (
        f"__all__ drifted from what's actually re-exported: "
        f"in __all__ only={set(kernelcore.__all__) - reexported}, "
        f"re-exported only={reexported - set(kernelcore.__all__)}"
    )


def test_covers_dependent_imports():
    missing = DEPENDENT_IMPORTS - set(kernelcore.__all__)
    assert not missing, (
        f"kernelcore.__all__ is missing symbols the consumer's dependent files import: {missing}"
    )


def test_init_reexports_aggregate():
    """Task 4 (plan docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md), the
    KNOWN gap Task 3 flagged: the `kernelcore.aggregate`/`kernelcore.opinion` public surface must be
    reachable directly off top-level `kernelcore`, same as every other submodule's surface already
    is (this file's own header docstring) -- not just off `kernelcore.aggregate`/`kernelcore.opinion`
    themselves."""
    from kernelcore import Consensus, MomentAcc, WeightedMean, moment_prior

    assert Consensus is kernelcore.aggregate.Consensus
    assert WeightedMean is kernelcore.aggregate.WeightedMean
    assert moment_prior is kernelcore.aggregate.moment_prior
    assert MomentAcc is kernelcore.opinion.MomentAcc
