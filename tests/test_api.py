"""Tests for `epistemetry.panel`'s re-export surface (Task 1.9 of a consumer's
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md). The design goal: the consumer's importers name a QC
symbol off the panel without knowing which of its modules houses it (`from epistemetry.panel import X`). Until the
package split into parts, this surface was its top level.

Three checks:
  1. `test_api_surface_complete` -- every name in `panel.__all__` is bound on `epistemetry.panel` and is callable or
     a class/type (not a stray module or constant left over from a copy-paste).
  2. `test_all_matches_reexports` -- `set(__all__)` matches what is ACTUALLY bound in the `epistemetry.panel`
     namespace (excluding dunders and the implicitly-bound submodule objects, e.g. `epistemetry.panel.moments`:
     Python binds a package's submodules as attributes of the package as a side effect of importing from them,
     regardless of `__all__`). Catches drift either way: a name re-exported but not listed, or listed but unbound.
  3. `test_covers_dependent_imports` -- a hardcoded (golden) union of every name the consumer's dependent files
     (`scripts/*.py`, `tests/*.py`, `consumer/*.py`) imported from
     `consumer.{scorer,geometry,telephone,estimator,relational}`, grepped 2026-07-04, MINUS the two documented
     left-behind IO/orchestration names (`load_originals`, `telephone_trajectory`). If a future edit to
     `__init__.py` drops one of these names, this catches it, though `test_api_surface_complete` only checks
     `__all__` against itself.
"""
from __future__ import annotations

import __future__
import types

import epistemetry.panel as panel

# ---------------------------------------------------------------------------------------------
# Golden: the union of names the consumer's dependent files import from consumer.{scorer,
# geometry,telephone,estimator,relational}, grepped 2026-07-04 across scripts/*.py, tests/*.py,
# and consumer/*.py in the consumer repo (including the QC modules' own cross-imports of
# each other, e.g. scorer.py importing from relational.py -- also part of the union). Excludes
# `load_originals` and `telephone_trajectory` (consumer.telephone): FLORES-corpus IO and
# translator/embedder/index run-orchestration, deliberately left behind (epistemetry/panel/coherence.py's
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


def test_api_surface_complete():
    assert panel.__all__, "epistemetry.panel.__all__ must not be empty"
    for name in panel.__all__:
        # `name` comes from iterating a declared list (an open set here), so dynamic access is
        # right -- and it has no default, so a listed-but-unbound name raises.
        obj = getattr(panel, name)
        # The reliability scope's named presets are configured instances, exported on purpose.
        assert callable(obj) or isinstance(obj, (type, panel.ReliabilityScope)), (
            f"epistemetry.panel.{name} is neither callable nor a class/type: {obj!r}"
        )


def test_all_matches_reexports():
    # Exclude two import-machinery side effects, neither an intentional re-export: (1) submodule
    # objects Python binds onto a package as an attribute of importing from them (e.g. `from
    # .moments import X` also binds `epistemetry.panel.moments` to the submodule itself); (2) the
    # `annotations` name `from __future__ import annotations` binds at module scope (a
    # `__future__._Feature` instance) -- this file uses that future-import for consistency with
    # every other epistemetry module, so the stray binding is expected, not drift.
    reexported = {
        name
        for name, val in vars(panel).items()
        if not name.startswith("_")
        and not isinstance(val, types.ModuleType)
        and not isinstance(val, __future__._Feature)
    }
    assert set(panel.__all__) == reexported, (
        f"__all__ drifted from what's actually re-exported: "
        f"in __all__ only={set(panel.__all__) - reexported}, "
        f"re-exported only={reexported - set(panel.__all__)}"
    )


def test_covers_dependent_imports():
    missing = DEPENDENT_IMPORTS - set(panel.__all__)
    assert not missing, (
        f"panel.__all__ is missing symbols the consumer's dependent files import: {missing}"
    )


def test_init_reexports_aggregate():
    """Task 4 (plan docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md), the
    KNOWN gap Task 3 flagged: the `epistemetry.panel.aggregate`/`epistemetry.panel.opinion` public surface must be
    reachable directly off `epistemetry.panel`, same as every other panel module's surface (this file's
    own header docstring) -- not just off `epistemetry.panel.aggregate`/`epistemetry.panel.opinion` themselves."""
    from epistemetry.panel import Consensus, MomentAcc, WeightedMean, moment_prior

    assert Consensus is panel.aggregate.Consensus
    assert WeightedMean is panel.aggregate.WeightedMean
    assert moment_prior is panel.aggregate.moment_prior
    assert MomentAcc is panel.opinion.MomentAcc
