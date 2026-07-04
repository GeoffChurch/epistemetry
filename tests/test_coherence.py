"""Tests for kernelcore.coherence -- GENERATOR 3 (telephone retention/dispersion/half-life +
collision/fidelity), relocated VERBATIM from two consumer repo sources (Task 1.6 of
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo):

  - consumer/telephone.py (~19-47): ONLY the three numpy-only numeric helpers --
    mean_pairwise_dispersion, half_life, hop0_pca_project. NOT relocated: `load_originals`
    (~50-54, FLORES-corpus IO -- belongs to panel/Task 1.11) and `telephone_trajectory` (~57-126,
    orchestrates a translator/embedder/index -- run machinery, stays in `consumer`). Neither
    left-behind symbol is referenced by the three relocated functions (verified by reading the
    whole file), so telephone.py's original `from consumer.estimator import
    CollisionFidelityEstimator` and `from consumer.frame import draw_order, load_flores` import
    lines are both correctly absent from kernelcore.coherence.
  - consumer/estimator.py (ALL of it, ~1-89): `Fidelity` and `CollisionFidelityEstimator`.
    stdlib-only (`dataclasses`, `math.comb`), copied whole.

Following Task 1.2-1.5's precedent, kernelcore is a STANDALONE repo: this file deliberately does
NOT import `consumer` anywhere in its required (non-skippable) tests -- that would couple the
two repos and break at the Task-1.12 flip, when the consumer's own copies of these functions are
deleted. Instead every `expected` literal below is FROZEN, captured from consumer.telephone's /
consumer.estimator's real functions -- the SOURCE OF TRUTH -- on the exact fixed inputs given
in the same test, via a throwaway (uncommitted) script equivalent to:

    import dataclasses, math
    import numpy as np
    from consumer.telephone import mean_pairwise_dispersion, half_life, hop0_pca_project
    from consumer.estimator import Fidelity, CollisionFidelityEstimator

    # -- mean_pairwise_dispersion --
    print(mean_pairwise_dispersion(np.zeros((0, 4))))                      # n=0
    print(mean_pairwise_dispersion(np.array([[1.0, 0.0, 0.0, 0.0]])))      # n=1
    print(mean_pairwise_dispersion(np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)))) # identical rows
    print(mean_pairwise_dispersion(np.eye(3)))                             # orthonormal rows
    rng = np.random.default_rng(1); V = rng.standard_normal((5, 6))
    print(mean_pairwise_dispersion(V / np.linalg.norm(V, axis=1, keepdims=True)))

    # -- half_life --
    hops = [{"hop": k, "mrr": m} for k, m in zip(range(5), [1.0, 0.8, 0.55, 0.4, 0.2])]
    print(half_life(hops, key="mrr", threshold=0.5))                       # crosses at hop 3
    print(half_life([{"hop": 0, "mrr": 1.0}], key="mrr", threshold=0.5))   # never crosses -> None
    print(half_life([{"hop": "a", "mrr": 0.9}, {"hop": "b", "mrr": 0.3}])) # default key/threshold
    print(half_life([]))                                                  # empty -> None

    # -- hop0_pca_project --
    rng = np.random.default_rng(0); n, d = 10, 8
    emb0 = np.zeros((n, d)); emb0[:, :2] = rng.standard_normal((n, 2))
    embK = emb0.copy(); embK[:, 2] += 5.0                # shift OUTSIDE hop-0's fixed plane
    proj = hop0_pca_project([emb0, embK])
    print(proj[0].tolist(), proj[1].tolist())
    hop0_pca_project([np.zeros((1, 3))])                 # raises ValueError (n<2)
    hop0_pca_project([np.zeros((5, 1))])                 # raises ValueError (d<2)

    # -- Fidelity / CollisionFidelityEstimator --
    print(dataclasses.asdict(Fidelity(mrr=0.42, dist_ratio=1.5, escape_rate=0.1, n=7)))
    est = CollisionFidelityEstimator(golden_ids={0, 1, 2})
    for i, (ids, dists, g) in enumerate([([0, 9], [0.1, 0.5], 0), ([0, 9], [0.1, 0.5], 1),
                                          ([1, 9], [0.1, 0.5], 1), ([2, 9], [0.1, 0.5], 2)]):
        est.update(i, ids, dists, g)
    print(est.collision(), dataclasses.asdict(est.fidelity()))

which printed (numpy 1.26.4, python 3.12.9) the literals embedded in the tests below. The
CollisionFidelityEstimator fixtures mirror consumer/tests/test_estimator.py's own scenarios
(known_histogram, mrr_and_distance_ratio, escape_when_top1_is_doping) plus one new "mixed_branches"
fixture exercising two branches those didn't cover: the golden-is-nn1-at-zero-distance dist_ratio
case and the "true ratio is +inf -> skip" case (both in `update`'s d_nn1==0 handling).

Comparisons are exact (atol=0): identical numpy/stdlib ops on identical inputs are bit-reproducible
on the same numpy version/hardware (already validated in-repo by Tasks 1.4/1.5), so any drift from
a byte-identical copy shows up immediately.

NOTE on cross-module dataclass equality (same issue as Task 1.5's spectral.py): comparing
`kernelcore.coherence.Fidelity` instances directly against `consumer.estimator.Fidelity`
instances would NOT work even for identical field values -- the generated `__eq__` short-circuits
on `other.__class__ is self.__class__`, False for two independently-defined dataclasses of the
same shape -- so every cross-module comparison below goes through `dataclasses.asdict()` first.

The final block below is optional extra rigor: live cross-checks against consumer.telephone /
consumer.estimator that skip cleanly (pytest.importorskip) when the consumer isn't installed --
e.g. after Task 1.12 deletes the consumer's originals. They are not the gate; the frozen-literal
tests above are.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from kernelcore.coherence import (
    CollisionFidelityEstimator,
    Fidelity,
    half_life,
    hop0_pca_project,
    mean_pairwise_dispersion,
)

# =================================================================================================
# mean_pairwise_dispersion
# =================================================================================================


def test_mean_pairwise_dispersion_n0_is_zero():
    # captured: consumer.telephone.mean_pairwise_dispersion(np.zeros((0, 4)))
    assert mean_pairwise_dispersion(np.zeros((0, 4))) == 0.0


def test_mean_pairwise_dispersion_n1_is_zero():
    # captured: consumer.telephone.mean_pairwise_dispersion(np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert mean_pairwise_dispersion(np.array([[1.0, 0.0, 0.0, 0.0]])) == 0.0


def test_mean_pairwise_dispersion_identical_rows_exact_zero():
    # captured: consumer.telephone.mean_pairwise_dispersion(4 copies of the same unit vector)
    same = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (4, 1))
    assert mean_pairwise_dispersion(same) == 0.0


def test_mean_pairwise_dispersion_orthonormal_rows_exact_one():
    # captured: consumer.telephone.mean_pairwise_dispersion(np.eye(3))
    assert mean_pairwise_dispersion(np.eye(3)) == 1.0


def test_mean_pairwise_dispersion_generic_matches_translation():
    # captured: consumer.telephone.mean_pairwise_dispersion(V) with V = rng(1).standard_normal
    # ((5, 6)) L2-row-normalized
    rng = np.random.default_rng(1)
    V = rng.standard_normal((5, 6))
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    assert mean_pairwise_dispersion(V) == 0.8597983273565519


def test_mean_pairwise_dispersion_tight_cluster_below_distinct_cloud():
    # captured: consumer.telephone.mean_pairwise_dispersion on a tight cluster (small isotropic
    # perturbation around a fixed vector, seed 0) vs a distinct/near-orthogonal cloud (seed 2) --
    # the measure must order expansion above contraction.
    rng2 = np.random.default_rng(0)
    tight = np.zeros((5, 32))
    tight[:, 0] = 1.0
    tight[:, 1:] += 0.02 * rng2.standard_normal((5, 31))
    tight /= np.linalg.norm(tight, axis=1, keepdims=True)
    distinct_rng = np.random.default_rng(2)
    distinct = distinct_rng.standard_normal((6, 32))
    distinct /= np.linalg.norm(distinct, axis=1, keepdims=True)
    assert mean_pairwise_dispersion(tight) == 0.011536582730818035
    assert mean_pairwise_dispersion(distinct) == 0.9485565488618285
    assert mean_pairwise_dispersion(tight) < mean_pairwise_dispersion(distinct)


# =================================================================================================
# half_life
# =================================================================================================


def test_half_life_crosses_at_hop_3():
    # captured: consumer.telephone.half_life(hops, key="mrr", threshold=0.5)
    hops = [{"hop": k, "mrr": m} for k, m in zip(range(5), [1.0, 0.8, 0.55, 0.4, 0.2])]
    assert half_life(hops, key="mrr", threshold=0.5) == 3


def test_half_life_never_crosses_returns_none():
    # captured: consumer.telephone.half_life([{"hop": 0, "mrr": 1.0}], key="mrr", threshold=0.5)
    assert half_life([{"hop": 0, "mrr": 1.0}], key="mrr", threshold=0.5) is None


def test_half_life_default_key_and_threshold_returns_hop_value_verbatim():
    # captured: consumer.telephone.half_life([...]) with no key/threshold kwargs (defaults
    # "mrr"/0.5); "hop" values are non-integer strings to prove h["hop"] is returned literally.
    hops = [{"hop": "a", "mrr": 0.9}, {"hop": "b", "mrr": 0.3}]
    assert half_life(hops) == "b"


def test_half_life_custom_key_retention():
    # captured: consumer.telephone.half_life(hops, key="retention", threshold=0.8)
    hops = [{"hop": 0, "retention": 0.95}, {"hop": 1, "retention": 0.85}, {"hop": 2, "retention": 0.75}]
    assert half_life(hops, key="retention", threshold=0.8) == 2


def test_half_life_empty_hops_returns_none():
    # captured: consumer.telephone.half_life([])
    assert half_life([]) is None


# =================================================================================================
# hop0_pca_project
# =================================================================================================

_RNG0 = np.random.default_rng(0)
_N, _D = 10, 8
_EMB0 = np.zeros((_N, _D))
_EMB0[:, :2] = _RNG0.standard_normal((_N, 2))
_EMBK = _EMB0.copy()
_EMBK[:, 2] += 5.0   # shift in a dim OUTSIDE hop-0's fixed plane -- must be invisible after project

_EXPECTED_PROJ0 = [
    [-0.36238705837544644, -0.32852858658628475], [-0.9277615962305472, -0.3663609739104292],
    [-0.017408969678417794, 0.42125748345665165], [-1.9131726066789816, 0.05621289721222074],
    [0.9078915955034625, -0.9275374505468172], [0.21262211382078558, 0.18181514578368654],
    [1.8317281964257073, 0.7667349927665127], [1.1292885173712022, -0.20008214824804063],
    [0.3141540851881291, -0.1700813699233771], [-1.1749542773458939, 0.5665700099958773],
]
# The out-of-plane shift is invisible: proj1 equals proj0 (consumer.telephone confirms too).
_EXPECTED_PROJ1 = _EXPECTED_PROJ0


def test_hop0_pca_project_fits_frame_on_hop0_shift_invisible():
    # captured: consumer.telephone.hop0_pca_project([_EMB0, _EMBK])
    proj = hop0_pca_project([_EMB0, _EMBK])
    assert proj[0].shape == (_N, 2) and proj[1].shape == (_N, 2)
    assert proj[0].tolist() == _EXPECTED_PROJ0
    assert proj[1].tolist() == _EXPECTED_PROJ1
    assert np.allclose(proj[0], proj[1], atol=1e-4)


_RNG7 = np.random.default_rng(7)
_SMALL0 = _RNG7.standard_normal((3, 2))
_RNG8 = np.random.default_rng(8)
_SMALL1 = _SMALL0 + 0.1 * _RNG8.standard_normal((3, 2))

_EXPECTED_SMALL_PROJ0 = [
    [0.8617293200812508, -0.008271246788795455],
    [-0.35617791354269557, 0.07571032913951833],
    [-0.5055514065385551, -0.06743908235072282],
]
_EXPECTED_SMALL_PROJ1 = [
    [0.6831264924720989, -0.13548315761902946],
    [-0.4295576470934495, -0.044197449987238444],
    [-0.5911562535773307, -0.2830984603009504],
]


def test_hop0_pca_project_minimal_n2_d2_boundary_matches_translation():
    # captured: consumer.telephone.hop0_pca_project([_SMALL0, _SMALL1]) -- n=3, d=2 (just above
    # the n>=2/d>=2 floor), second hop perturbed rather than shifted out-of-plane.
    proj = hop0_pca_project([_SMALL0, _SMALL1])
    assert proj[0].tolist() == _EXPECTED_SMALL_PROJ0
    assert proj[1].tolist() == _EXPECTED_SMALL_PROJ1


def test_hop0_pca_project_raises_on_n_lt_2():
    # captured: consumer.telephone.hop0_pca_project([np.zeros((1, 3))]) -> ValueError
    with pytest.raises(ValueError) as exc:
        hop0_pca_project([np.zeros((1, 3))])
    assert str(exc.value) == "hop0_pca_project needs n>=2 and d>=2; got (1, 3)"


def test_hop0_pca_project_raises_on_d_lt_2():
    # captured: consumer.telephone.hop0_pca_project([np.zeros((5, 1))]) -> ValueError
    with pytest.raises(ValueError) as exc:
        hop0_pca_project([np.zeros((5, 1))])
    assert str(exc.value) == "hop0_pca_project needs n>=2 and d>=2; got (5, 1)"


# =================================================================================================
# Fidelity
# =================================================================================================


def test_fidelity_fields_match_translation():
    # captured: dataclasses.asdict(consumer.estimator.Fidelity(mrr=0.42, dist_ratio=1.5,
    # escape_rate=0.1, n=7))
    f = Fidelity(mrr=0.42, dist_ratio=1.5, escape_rate=0.1, n=7)
    assert dataclasses.asdict(f) == {"mrr": 0.42, "dist_ratio": 1.5, "escape_rate": 0.1, "n": 7}


def test_fidelity_is_frozen_dataclass():
    # captured: consumer.estimator.Fidelity(...).n = 999 -> raises FrozenInstanceError
    # ("cannot assign to field 'n'")
    f = Fidelity(mrr=0.42, dist_ratio=1.5, escape_rate=0.1, n=7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.n = 999


# =================================================================================================
# CollisionFidelityEstimator
# =================================================================================================


def _feed(est, rows):
    for i, (ids, dists, g) in enumerate(rows):
        est.update(i, ids, dists, g)


def test_collision_fidelity_fresh_estimator_zero_updates():
    # captured: est = consumer.estimator.CollisionFidelityEstimator(golden_ids={0}); no updates
    # -> collision() == (0.0, 0.0); fidelity(): mrr=0.0, escape_rate=0.0, n=0, dist_ratio=nan (the
    # `n = max(1, self._n)` div-by-zero guard and the dist_ratio_k==0 -> nan branch).
    est = CollisionFidelityEstimator(golden_ids={0})
    assert est.collision() == (0.0, 0.0)
    fid = est.fidelity()
    assert (fid.mrr, fid.escape_rate, fid.n) == (0.0, 0.0, 0)
    assert math.isnan(fid.dist_ratio)


def test_collision_fidelity_known_histogram_matches_translation():
    # captured: mirrors consumer/tests/test_estimator.py::test_collision_known_histogram, plus
    # the full fidelity() readout.
    est = CollisionFidelityEstimator(golden_ids={0, 1, 2})
    _feed(est, [
        ([0, 9], [0.1, 0.5], 0),
        ([0, 9], [0.1, 0.5], 1),
        ([1, 9], [0.1, 0.5], 1),
        ([2, 9], [0.1, 0.5], 2),
    ])
    assert est.collision() == (0.16666666666666666, 0.041666666666666664)
    assert dataclasses.asdict(est.fidelity()) == {
        "mrr": 0.75, "dist_ratio": 1.0, "escape_rate": 0.0, "n": 4,
    }


def test_collision_fidelity_mrr_and_distance_ratio_matches_translation():
    # captured: mirrors consumer/tests/test_estimator.py::test_mrr_and_distance_ratio; n=1 also
    # exercises collision()'s `self._n < 2` short-circuit.
    est = CollisionFidelityEstimator(golden_ids={0, 1})
    _feed(est, [([0, 1], [0.2, 0.4], 1)])
    assert est.collision() == (0.0, 0.0)
    assert dataclasses.asdict(est.fidelity()) == {
        "mrr": 0.5, "dist_ratio": 2.0, "escape_rate": 0.0, "n": 1,
    }


def test_collision_fidelity_escape_when_top1_is_doping_matches_translation():
    # captured: mirrors consumer/tests/test_estimator.py::test_escape_when_top1_is_doping.
    est = CollisionFidelityEstimator(golden_ids={0, 1})
    _feed(est, [([99, 0], [0.1, 0.2], 0)])
    assert est.collision() == (0.0, 0.0)
    assert dataclasses.asdict(est.fidelity()) == {
        "mrr": 0.5, "dist_ratio": 2.0, "escape_rate": 1.0, "n": 1,
    }


def test_collision_fidelity_mixed_branches_matches_translation():
    # captured: a fixture new relative to consumer/tests/test_estimator.py, exercising two
    # `update()` branches those tests never hit: golden-IS-nn1-at-zero-distance (dist_ratio_sum +=
    # 1.0 via the `elif d_gold == 0` arm) and the "true ratio is +inf -> skip" arm (neither
    # dist_ratio branch fires). Also n=3 exercises `_collision_var`'s full formula (n>=3), not the
    # n<3 -> 0.0 short-circuit.
    est = CollisionFidelityEstimator(golden_ids={5, 6, 7})
    _feed(est, [
        ([5], [0.0], 5),        # nn==golden==5, both at distance 0 -> dist_ratio_sum += 1.0
        ([5, 6], [0.0, 0.3], 6),  # nn=5 at 0.0, golden=6 at 0.3 -> d_nn1==0 < d_gold -> skipped
        ([7], [0.4], 7),
    ])
    assert est.collision() == (0.3333333333333333, 0.11111111111111112)
    assert dataclasses.asdict(est.fidelity()) == {
        "mrr": 0.8333333333333334, "dist_ratio": 1.0, "escape_rate": 0.0, "n": 3,
    }


def test_collision_fidelity_order_independent_and_mutable_dataclass():
    # Structural check (bonus, not a frozen-literal gate): CollisionFidelityEstimator is a plain
    # (non-frozen) @dataclass in the source -- mutating a field directly must succeed, unlike
    # Fidelity above. Also re-confirms order-independence of the final histogram-based values
    # (consumer/tests/test_estimator.py::test_collision_order_independent_final /
    # test_var_order_independent), which the relocated `collision()`/`_collision_var()` bodies
    # preserve unchanged.
    rows = [([0], [0.1], 0), ([0], [0.1], 0), ([1], [0.1], 1)]
    a = CollisionFidelityEstimator(golden_ids={0, 1})
    _feed(a, rows)
    b = CollisionFidelityEstimator(golden_ids={0, 1})
    _feed(b, list(reversed(rows)))
    assert a.collision() == b.collision()
    a._n = 999  # would raise FrozenInstanceError if this were frozen like Fidelity
    assert a._n == 999


# =================================================================================================
# Optional extra rigor (not the gate): live cross-checks against consumer.telephone /
# consumer.estimator, if `consumer` happens to be installed in this environment. Skip
# cleanly otherwise -- including after Task 1.12 deletes the consumer's originals.
# =================================================================================================


def test_live_cross_check_mean_pairwise_dispersion_against_translation_telephone():
    mod = pytest.importorskip(
        "consumer.telephone",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    rng = np.random.default_rng(3)
    V = rng.standard_normal((7, 5))
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    assert mean_pairwise_dispersion(V) == mod.mean_pairwise_dispersion(V)


def test_live_cross_check_half_life_against_translation_telephone():
    mod = pytest.importorskip(
        "consumer.telephone",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    hops = [{"hop": k, "mrr": m} for k, m in zip(range(5), [1.0, 0.8, 0.55, 0.4, 0.2])]
    assert half_life(hops, key="mrr", threshold=0.5) == mod.half_life(hops, key="mrr", threshold=0.5)


def test_live_cross_check_hop0_pca_project_against_translation_telephone():
    mod = pytest.importorskip(
        "consumer.telephone",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    local = hop0_pca_project([_EMB0, _EMBK])
    live = mod.hop0_pca_project([_EMB0, _EMBK])
    for a, b in zip(local, live):
        assert np.array_equal(a, b)


def test_live_cross_check_fidelity_against_translation_estimator():
    mod = pytest.importorskip(
        "consumer.estimator",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    local = Fidelity(mrr=0.42, dist_ratio=1.5, escape_rate=0.1, n=7)
    live = mod.Fidelity(mrr=0.42, dist_ratio=1.5, escape_rate=0.1, n=7)
    assert dataclasses.asdict(local) == dataclasses.asdict(live)  # asdict first: see module docstring


@pytest.mark.parametrize(
    "golden_ids, rows",
    [
        pytest.param({0, 1, 2}, [([0, 9], [0.1, 0.5], 0), ([0, 9], [0.1, 0.5], 1),
                                  ([1, 9], [0.1, 0.5], 1), ([2, 9], [0.1, 0.5], 2)], id="known_histogram"),
        pytest.param({0, 1}, [([0, 1], [0.2, 0.4], 1)], id="mrr_dist_ratio"),
        pytest.param({0, 1}, [([99, 0], [0.1, 0.2], 0)], id="escape"),
        pytest.param({5, 6, 7}, [([5], [0.0], 5), ([5, 6], [0.0, 0.3], 6), ([7], [0.4], 7)], id="mixed_branches"),
    ],
)
def test_live_cross_check_collision_fidelity_estimator_against_translation(golden_ids, rows):
    mod = pytest.importorskip(
        "consumer.estimator",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    local = CollisionFidelityEstimator(golden_ids=set(golden_ids))
    _feed(local, rows)
    live = mod.CollisionFidelityEstimator(golden_ids=set(golden_ids))
    _feed(live, rows)
    assert local.collision() == live.collision()
    assert dataclasses.asdict(local.fidelity()) == dataclasses.asdict(live.fidelity())
