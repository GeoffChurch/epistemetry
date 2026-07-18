"""Tests for kernelcore.aggregate -- the Aggregator ABC + the moment (collapsing) family
(design doc docs/superpowers/specs/2026-07-18-aggregator-monoid-generalization-design.md, Task 1 of
docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md).

`Aggregator.prepare`/`combine`/`present` is a monoid over an accumulator type; the accumulator TYPE
an aggregator returns IS its retention policy. This module's family (`WeightedMean`, `Confidence`)
both return `MomentAcc` -- the COLLAPSING accumulator: mean/variance/confidence are functions of a
finite sufficient statistic (Σw, Σw·x, Σw·x²), so the monoid combines in O(1) and never retains the
per-frame fiber (`values`/`weights`), unlike `kernelcore.opinion.Opinion` which keeps both the fiber
AND the same moments. `prepare` is called ONCE on the full (F,N,C) stack over the frame axis (bulk
numpy, vectorized) -- never a scalar prepare + Python fold over frames.
"""
from __future__ import annotations

import numpy as np

from kernelcore.aggregate import Confidence, WeightedMean
from kernelcore.opinion import EMPTY_MOMENT, MomentAcc, merge_moment

# -------------------------------------------------------------------------------------------
# 1. WeightedMean / Confidence collapse + match a hand-written reference reduction
# -------------------------------------------------------------------------------------------


def test_weighted_mean_collapses_and_matches_reference():
    # 2 frames, N=1 language, C=2 concepts
    values = np.array([[[2.0, 4.0]], [[6.0, 8.0]]])  # (F=2, N=1, C=2)
    weights = np.array([[1.0], [3.0]])  # (F=2, N=1)
    agg = WeightedMean()
    acc = agg.prepare(values, weights, axis=0)
    # collapse: the accumulator holds NO fiber
    assert not hasattr(acc, "values") and not hasattr(acc, "weights")
    ref = (weights[..., None] * values).sum(0) / weights.sum(0)[:, None]  # (N,C)
    assert np.allclose(agg.present(acc), ref)
    assert np.allclose(Confidence().present(acc), weights.sum(0))


def test_weighted_mean_present_is_nan_where_confidence_is_zero():
    """`sum_w<=1e-9` (no evidence at all for that language) must read out NaN, not a
    divide-by-zero warning value or a silently wrong 0/0 -> nan-that-happens-to-work: this pins the
    guard explicitly, on a fixture where one language genuinely has zero weight."""
    # F=2, N=2, C=1: lang0 gets real weight both frames, lang1 gets 0 weight both frames.
    values = np.array([[[1.0], [5.0]], [[3.0], [9.0]]])  # (F=2, N=2, C=1)
    weights = np.array([[1.0, 0.0], [1.0, 0.0]])  # (F=2, N=2)
    acc = WeightedMean().prepare(values, weights, axis=0)
    out = WeightedMean().present(acc)
    assert np.allclose(out[0], [2.0])  # (1*1 + 1*3) / 2
    assert np.all(np.isnan(out[1]))
    conf = Confidence().present(acc)
    np.testing.assert_array_equal(conf, [2.0, 0.0])


def test_prepare_accepts_non_zero_frame_axis():
    """`axis` names WHICH axis of the input is the frame axis to collapse over -- prepare must
    move it to position 0 internally rather than assuming callers always pass frame-first arrays."""
    # frame axis = 1 this time: shape (N=1, F=2, C=2)
    values = np.array([[[2.0, 4.0], [6.0, 8.0]]])  # (N=1, F=2, C=2)
    weights = np.array([[1.0, 3.0]])  # (N=1, F=2)
    acc = WeightedMean().prepare(values, weights, axis=1)
    expected = WeightedMean().prepare(
        np.moveaxis(values, 1, 0), np.moveaxis(weights, 1, 0), axis=0
    )
    assert acc == expected


# -------------------------------------------------------------------------------------------
# 2. Monoid laws: associativity, identity, and split-vs-whole (vectorization) equivalence
# -------------------------------------------------------------------------------------------

# Dyadic (exactly float64-representable) fixtures, following opinion.py's own test convention --
# sidesteps float addition's non-exact associativity as a source of fixture-dependent flakiness.
_A_VALUES = np.array([[[1.0, 2.0], [3.0, 4.0]]])  # (F=1, N=2, C=2)
_A_WEIGHTS = np.array([[1.0, 0.5]])  # (F=1, N=2)

_B_VALUES = np.array([[[2.0, 1.0], [0.0, 4.0]], [[3.0, 3.0], [1.0, 1.0]]])  # (F=2, N=2, C=2)
_B_WEIGHTS = np.array([[0.25, 0.25], [0.5, 0.5]])  # (F=2, N=2)

_C_VALUES = np.array([[[9.0, 9.0], [9.0, 9.0]]])  # (F=1, N=2, C=2)
_C_WEIGHTS = np.array([[2.0, 2.0]])  # (F=1, N=2)


def _abc(agg):
    a = agg.prepare(_A_VALUES, _A_WEIGHTS, axis=0)
    b = agg.prepare(_B_VALUES, _B_WEIGHTS, axis=0)
    c = agg.prepare(_C_VALUES, _C_WEIGHTS, axis=0)
    return a, b, c


def test_moment_monoid_and_vectorization():
    agg = WeightedMean()
    a, b, c = _abc(agg)

    # Associativity of merge_moment directly.
    left = merge_moment(merge_moment(a, b), c)
    right = merge_moment(a, merge_moment(b, c))
    assert left == right

    # Associativity via the Aggregator's own combine() (same op, different entry point).
    left_via_agg = agg.combine(agg.combine(a, b), c)
    right_via_agg = agg.combine(a, agg.combine(b, c))
    assert left_via_agg == right_via_agg
    assert left_via_agg == left

    # EMPTY / identity() is a true monoid identity.
    assert merge_moment(a, EMPTY_MOMENT) == a
    assert merge_moment(EMPTY_MOMENT, a) == a
    assert agg.combine(a, agg.identity()) == a
    assert agg.combine(agg.identity(), a) == a
    assert agg.identity() == EMPTY_MOMENT

    # Split-vs-whole: preparing the concatenated (A;B;C) stack in one call must equal combining
    # the three separately-prepared accumulators -- this is the vectorization contract itself,
    # not just the monoid law: prepare() over the whole frame axis == fold of prepare() per split.
    whole_values = np.concatenate([_A_VALUES, _B_VALUES, _C_VALUES], axis=0)
    whole_weights = np.concatenate([_A_WEIGHTS, _B_WEIGHTS, _C_WEIGHTS], axis=0)
    whole = agg.prepare(whole_values, whole_weights, axis=0)
    assert whole == left
    assert whole.n == 4  # 1 + 2 + 1 frames


def test_merge_moment_empty_short_circuits_without_copying_semantics_change():
    """merge_moment(a, EMPTY) returns `a` itself (or an equal value) even when `a.n == 0` too --
    both-empty must stay EMPTY, mirroring opinion.merge's own short-circuit contract."""
    assert merge_moment(EMPTY_MOMENT, EMPTY_MOMENT) == EMPTY_MOMENT


def test_moment_acc_eq_detects_differences():
    agg = WeightedMean()
    a, b, _ = _abc(agg)
    assert a != b
    assert a != EMPTY_MOMENT
    assert (a == "not a moment") is False
    a_again = agg.prepare(_A_VALUES, _A_WEIGHTS, axis=0)
    assert a == a_again
    a_perturbed = MomentAcc(a.n, a.sum_w, a.sum_wx, a.sum_wx2 + 1.0)
    assert a != a_perturbed
