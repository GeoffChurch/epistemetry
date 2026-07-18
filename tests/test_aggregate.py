"""Tests for kernelcore.aggregate -- the Aggregator ABC + the moment (collapsing) family (Task 1) +
the fiber (retaining) family (Task 2) (design doc
docs/superpowers/specs/2026-07-18-aggregator-monoid-generalization-design.md, plan
docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md).

`Aggregator.prepare`/`combine`/`present` is a monoid over an accumulator type; the accumulator TYPE
an aggregator returns IS its retention policy. Section 1-2 below cover the moment family
(`WeightedMean`, `Confidence`), both of which return `MomentAcc` -- the COLLAPSING accumulator:
mean/variance/confidence are functions of a finite sufficient statistic (Σw, Σw·x, Σw·x²), so the
monoid combines in O(1) and never retains the per-frame fiber (`values`/`weights`). Section 3 covers
the fiber (RETAINING) family (`WeightedMedian`, `WeightedIQR`, `Consensus`), whose accumulator is
`kernelcore.opinion.Opinion` itself -- kept because the median/IQR order statistics are not exactly
mergeable in fixed dimension (`opinion.py`'s own docstring), unlike the moment family. `Consensus`
is the `ConsensusResult` triple (score=median, confidence=Σw, conflict=IQR) as ONE aggregator over
that shared fiber accumulator, and its `present` must reproduce `kernelcore.verdict.verdict`
bit-identically (atol=0) -- that reproduction is the hard gate this section pins. `prepare` is
called ONCE on the full (F,N,C) stack over the frame axis (bulk numpy, vectorized) -- never a scalar
prepare + Python fold over frames, for either family.
"""
from __future__ import annotations

import numpy as np

from kernelcore.aggregate import Confidence, Consensus, WeightedIQR, WeightedMean, WeightedMedian
from kernelcore.moments import frame_reliability
from kernelcore.opinion import EMPTY_MOMENT, MomentAcc, Opinion, merge_moment
from kernelcore.verdict import ConsensusResult, consensus_anomaly, verdict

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


# -------------------------------------------------------------------------------------------
# 3. The fiber (retaining) family -- WeightedMedian / WeightedIQR / Consensus. Accumulator is
#    kernelcore.opinion.Opinion (the exact per-frame fiber), because median/IQR are not exactly
#    mergeable in fixed dimension. `Consensus.present` must reproduce `kernelcore.verdict.verdict`
#    (equivalently `consensus_anomaly`) bit-identically (atol=0) -- the hard migration gate.
# -------------------------------------------------------------------------------------------

# Same frozen fixture kernelcore/tests/test_opinion.py and test_verdict.py use (captured there from
# consumer.scorer.consensus_anomaly, the source of truth): lang0 a genuine 2/2 split (nontrivial
# median+IQR), lang1 constant across frames (conflict==0), lang2 noise_floor=1.0 every frame
# (reliability 0 -> confidence 0, score/conflict NaN via the sum_w<=1e-9 degenerate mask).
_FIBER_SCORES = [
    np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
    np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
    np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
    np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
]
_FIBER_NOISE_FLOORS = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ]
)


def test_consensus_aggregator_matches_verdict_bit_identical():
    """The hard migration gate (plan Task 2, Step 1): Consensus().present over an Opinion built
    from a fiber must equal BOTH verdict(opinion) (same accumulator, different entry point) AND
    consensus_anomaly(scores, noise_floors) (the original transient-fiber computation) exactly --
    ConsensusResult.__eq__ is atol=0, not np.allclose."""
    rng = np.random.default_rng(0)
    scores = [rng.standard_normal((3, 5)) for _ in range(4)]  # F=4 frames, N=3, C=5
    nfs = rng.uniform(0, 1, size=(4, 3))  # (F, N)
    op = Opinion.from_fiber(scores, frame_reliability(nfs))
    result = Consensus().present(op)
    assert isinstance(result, ConsensusResult)
    assert result == verdict(op)
    assert result == consensus_anomaly(scores, nfs)


def test_weighted_median_matches_verdict_score():
    """Consensus.present computes score/conflict inline (mirroring verdict.py's own body) rather
    than delegating to WeightedMedian/WeightedIQR instances, so this is the only place
    WeightedMedian's own present() is pinned against the ground truth directly."""
    rng = np.random.default_rng(1)
    scores = [rng.standard_normal((3, 5)) for _ in range(4)]
    nfs = rng.uniform(0, 1, size=(4, 3))
    op = Opinion.from_fiber(scores, frame_reliability(nfs))
    np.testing.assert_array_equal(WeightedMedian().present(op), verdict(op).score)


def test_weighted_iqr_matches_verdict_conflict():
    rng = np.random.default_rng(2)
    scores = [rng.standard_normal((3, 5)) for _ in range(4)]
    nfs = rng.uniform(0, 1, size=(4, 3))
    op = Opinion.from_fiber(scores, frame_reliability(nfs))
    np.testing.assert_array_equal(WeightedIQR().present(op), verdict(op).conflict)


def test_weighted_median_and_iqr_nan_where_confidence_is_zero():
    """Degenerate-language guard (sum_w<=1e-9 -> NaN): lang2's noise_floor=1.0 every frame ->
    reliability 0 every frame -> confidence 0, and score/conflict must read NaN, not garbage from
    weighted_quantile on all-zero weights silently surviving the mask."""
    op = Opinion.from_fiber(_FIBER_SCORES, frame_reliability(_FIBER_NOISE_FLOORS))
    median = WeightedMedian().present(op)
    iqr = WeightedIQR().present(op)
    assert np.all(np.isnan(median[2])) and np.all(np.isnan(iqr[2]))
    np.testing.assert_array_equal(median[:2], np.array([[1.0, 10.0], [5.0, 50.0]]))
    np.testing.assert_array_equal(iqr[:2], np.array([[8.0, 80.0], [0.0, 0.0]]))


def test_fiber_prepare_matches_opinion_from_fiber():
    """prepare() must be the vectorized equivalent of Opinion.from_fiber(list-of-frames, weights)
    -- not merely something that happens to agree with it on present() output."""
    weights = frame_reliability(_FIBER_NOISE_FLOORS)
    expected = Opinion.from_fiber(_FIBER_SCORES, weights)
    values = np.stack(_FIBER_SCORES)  # (F,N,C), the array form of the same fiber
    for agg in (WeightedMedian(), WeightedIQR(), Consensus()):
        assert agg.prepare(values, weights, axis=0) == expected


def test_fiber_prepare_accepts_non_zero_frame_axis():
    """`axis` names WHICH axis of the input is the frame axis to collapse-into-the-fiber over --
    mirrors the moment family's own test_prepare_accepts_non_zero_frame_axis."""
    values = np.stack(_FIBER_SCORES)  # (F=4,N=3,C=2)
    weights = frame_reliability(_FIBER_NOISE_FLOORS)  # (F,N)
    moved_values = np.moveaxis(values, 0, 1)  # (N=3,F=4,C=2)
    moved_weights = np.moveaxis(weights, 0, 1)  # (N=3,F=4)
    acc = Consensus().prepare(moved_values, moved_weights, axis=1)
    expected = Consensus().prepare(values, weights, axis=0)
    assert acc == expected


def test_fiber_monoid_associativity_and_identity():
    """Same dyadic A/B/C fixtures section 2 uses (exactly float64-representable, so this is a
    genuine associativity check, not float-rounding luck) -- reused here rather than minting a
    parallel set, since both families share the same (F,N,C)/(F,N) input shape contract."""
    agg = Consensus()
    a = agg.prepare(_A_VALUES, _A_WEIGHTS, axis=0)
    b = agg.prepare(_B_VALUES, _B_WEIGHTS, axis=0)
    c = agg.prepare(_C_VALUES, _C_WEIGHTS, axis=0)

    left = agg.combine(agg.combine(a, b), c)
    right = agg.combine(a, agg.combine(b, c))
    assert left == right
    assert left.n == 4  # 1 + 2 + 1 frames
    np.testing.assert_array_equal(left.values, np.concatenate([a.values, b.values, c.values]))

    assert agg.combine(a, agg.identity()) == a
    assert agg.combine(agg.identity(), a) == a
    assert agg.identity() == Opinion.EMPTY

    # Split-vs-whole: same vectorization contract as the moment family's own test.
    whole_values = np.concatenate([_A_VALUES, _B_VALUES, _C_VALUES], axis=0)
    whole_weights = np.concatenate([_A_WEIGHTS, _B_WEIGHTS, _C_WEIGHTS], axis=0)
    whole = agg.prepare(whole_values, whole_weights, axis=0)
    assert whole == left


def test_consensus_retains_fiber_mean_collapses():
    """The "retention owned by the aggregation" assertion (plan Task 2, Step 5): Consensus's
    accumulator is an Opinion (has `.values`/`.weights`, the exact fiber); WeightedMean's
    accumulator is a MomentAcc (no `.values`/`.weights` at all) -- same input shape, structurally
    different retention, with no needs_fiber flag anywhere in the surface."""
    acc_consensus = Consensus().prepare(_A_VALUES, _A_WEIGHTS, axis=0)
    acc_mean = WeightedMean().prepare(_A_VALUES, _A_WEIGHTS, axis=0)
    assert hasattr(acc_consensus, "values") and hasattr(acc_consensus, "weights")
    assert not hasattr(acc_mean, "values") and not hasattr(acc_mean, "weights")
    assert isinstance(acc_consensus, Opinion)
    assert isinstance(acc_mean, MomentAcc)
