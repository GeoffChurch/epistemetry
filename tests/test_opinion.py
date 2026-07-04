"""Tests for kernelcore.opinion -- the mergeable Opinion object (BUILD-NEW: the per-cell
facet-fiber that consumer.scorer.consensus_anomaly builds transiently and discards becomes a
stored, mergeable Opinion). Design doc: docs/superpowers/specs/2026-07-04-kernelcore-refactor-
design.md §2 opinion.py / neural-free-mt.md §12.3 (both in the consumer repo).

Following Task 1.2's precedent, kernelcore is a STANDALONE repo: the reproduction test below does
NOT import `consumer` in its required path -- `expected_*` is a FROZEN literal captured from
`consumer.scorer.consensus_anomaly` (the SOURCE OF TRUTH) on the exact fixture used below, via a
throwaway (uncommitted) script:

    import numpy as np
    from consumer.relational import frame_reliability
    from consumer.scorer import consensus_anomaly

    scores = [
        np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
        np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
        np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
        np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
    ]
    noise_floors = np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 1.], [0., 0., 1.]])
    result = consensus_anomaly(scores, noise_floors)
    print(result.score.tolist(), result.confidence.tolist(), result.conflict.tolist())
    print(frame_reliability(noise_floors).tolist())    # == the `weights` from_fiber is fed

which printed (numpy 1.26.4):
    score      = [[1.0, 10.0], [5.0, 50.0], [nan, nan]]
    confidence = [4.0, 4.0, 0.0]
    conflict   = [[8.0, 80.0], [0.0, 0.0], [nan, nan]]
    W          = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]

The monoid-law and round-trip tests need no external ground truth -- they check the object against
ITSELF under different call sequences/paths -- so they use fixed dyadic literal fixtures (values
that are exactly representable in float64: 0.25/0.5/1/2/9/...). That sidesteps the one real
theoretical wart of an additive sufficient-stat monoid: IEEE754 float addition is not exactly
associative for arbitrary reals (only ~1e-16 relative, inconsequential for a confidence/mean
readout, but it WOULD make a bit-exact `==` test fixture-dependent flake-bait for arbitrary floats).
Concatenation of the exact fiber, by contrast, is exactly associative regardless of the fixture
(it is pure data movement, no arithmetic) -- both are exercised below.

An optional live cross-check against consumer.scorer/consumer.relational, importorskip-
guarded, is included as extra rigor (skips cleanly once the consumer isn't installed, e.g. after
Task 1.12 deletes the consumer's QC bodies).
"""
from __future__ import annotations

import numpy as np
import pytest

from kernelcore.moments import frame_reliability, weighted_quantile
from kernelcore.opinion import EMPTY, Opinion, merge

# -------------------------------------------------------------------------------------------
# 1. Reproduction -- the hard gate: Opinion's stored fiber must reproduce consensus_anomaly's
#    (score, confidence, conflict) exactly (atol=0), via kernelcore.moments primitives applied
#    inline (the verdict()-style reduction itself is Task 1.8's job, not opinion.py's).
# -------------------------------------------------------------------------------------------

# lang0: a genuine 2/2 split per concept (reuses test_moments.py's own verified [1,1,9,9] shape,
# scaled x10 in concept 1) -> nontrivial weighted-median + IQR.
# lang1: constant across all 4 frames -> conflict must be exactly 0.
# lang2: noise_floor=1.0 every frame -> reliability 0 every frame -> confidence 0, and
# consensus_anomaly's `w.sum() > 1e-9` guard leaves score/conflict at NaN.
_SCORES = [
    np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
    np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
    np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
    np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
]
_NOISE_FLOORS = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ]
)


def _reduce_like_consensus_anomaly(opinion: Opinion):
    """Re-derives consensus_anomaly's per-language reduction (weighted-median score / IQR
    conflict / Σw confidence) from a stored Opinion via kernelcore.moments. This inline
    reduction is what Task 1.8's verdict.py will own permanently; it is reproduced here only to
    prove Opinion's stored fiber is sufficient, not to pre-build verdict.py."""
    _, N, _ = opinion.values.shape
    score = np.full(opinion.sum_wx.shape, np.nan)
    conflict = np.full(opinion.sum_wx.shape, np.nan)
    for lang in range(N):
        w = opinion.weights[:, lang]
        if w.sum() > 1e-9:
            sl = opinion.values[:, lang, :]
            score[lang] = weighted_quantile(sl, w, 0.5)
            conflict[lang] = weighted_quantile(sl, w, 0.75) - weighted_quantile(sl, w, 0.25)
    confidence = opinion.sum_w
    return score, confidence, conflict


def test_opinion_from_fiber_reproduces_consensus_anomaly():
    expected_score = np.array([[1.0, 10.0], [5.0, 50.0], [np.nan, np.nan]])
    expected_confidence = np.array([4.0, 4.0, 0.0])
    expected_conflict = np.array([[8.0, 80.0], [0.0, 0.0], [np.nan, np.nan]])

    # kernelcore.moments.frame_reliability, NOT the consumer's -- Task 1.2 proved them byte-
    # identical, and this committed test must not import consumer.
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights)

    score, confidence, conflict = _reduce_like_consensus_anomaly(opinion)

    np.testing.assert_array_equal(score, expected_score)
    np.testing.assert_array_equal(confidence, expected_confidence)
    np.testing.assert_array_equal(conflict, expected_conflict)
    # confidence is ALSO available for free as the cached sufficient stat, without touching
    # kernelcore.moments at all -- this is the "cheap confidence" the design calls for.
    np.testing.assert_array_equal(opinion.sum_w, expected_confidence)


def test_opinion_from_fiber_stores_exact_fiber():
    """The stored fiber IS S/W, not a summary of them -- shape + value identity, direct."""
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights)
    assert opinion.values.shape == (4, 3, 2)
    assert opinion.weights.shape == (4, 3)
    assert opinion.n == 4
    np.testing.assert_array_equal(opinion.values, np.stack(_SCORES))
    np.testing.assert_array_equal(opinion.weights, weights)


def test_from_fiber_sufficient_stats_match_hand_computation():
    """Neither the reproduction test (checks score/conflict/confidence, i.e. sum_w only) nor the
    monoid-law tests (self-referential: both sides could be equally wrong) ever pin down
    sum_wx/sum_wx2 against an independently-computed number. This does, by hand, on 2 frames x 2
    languages x 2 concepts (F=2,N=2,C=2) -- small enough to verify Σw·x / Σw·x² per (lang,concept)
    by arithmetic, not by trusting the implementation under test:

    frame0 values=[[1,2],[3,4]] w=[1.0,0.5]; frame1 values=[[5,6],[7,8]] w=[0.5,1.0]
    (lang=row, concept=col). E.g. lang0,concept0: Σw·x = 1.0*1 + 0.5*5 = 3.5;
    Σw·x² = 1.0*1² + 0.5*5² = 13.5.
    """
    opinion = Opinion.from_fiber(_A_SCORES, _A_WEIGHTS)
    np.testing.assert_array_equal(opinion.sum_w, np.array([1.5, 1.5]))
    np.testing.assert_array_equal(opinion.sum_wx, np.array([[3.5, 5.0], [8.5, 10.0]]))
    np.testing.assert_array_equal(opinion.sum_wx2, np.array([[13.5, 22.0], [53.5, 72.0]]))


# -------------------------------------------------------------------------------------------
# 2. Monoid laws: associativity + identity
# -------------------------------------------------------------------------------------------

# Dyadic (exactly float64-representable) fixtures -- see module docstring for why.
_A_SCORES = [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]])]
_A_WEIGHTS = np.array([[1.0, 0.5], [0.5, 1.0]])

_B_SCORES = [
    np.array([[2.0, 1.0], [0.0, 4.0]]),
    np.array([[3.0, 3.0], [1.0, 1.0]]),
    np.array([[4.0, 0.0], [2.0, 2.0]]),
]
_B_WEIGHTS = np.array([[0.25, 0.25], [0.5, 0.5], [1.0, 1.0]])

_C_SCORES = [np.array([[9.0, 9.0], [9.0, 9.0]])]
_C_WEIGHTS = np.array([[2.0, 2.0]])


def _abc():
    a = Opinion.from_fiber(_A_SCORES, _A_WEIGHTS)
    b = Opinion.from_fiber(_B_SCORES, _B_WEIGHTS)
    c = Opinion.from_fiber(_C_SCORES, _C_WEIGHTS)
    return a, b, c


def test_merge_associative():
    a, b, c = _abc()
    left = merge(merge(a, b), c)
    right = merge(a, merge(b, c))
    assert left == right
    # Not just "the sufficient stats happen to agree": confirm the concatenation itself landed
    # in A-then-B-then-C order (2+3+1 = 6 frames) under BOTH association orders.
    assert left.n == 6
    np.testing.assert_array_equal(left.values, right.values)
    np.testing.assert_array_equal(left.weights, right.weights)
    np.testing.assert_array_equal(left.values, np.concatenate([a.values, b.values, c.values]))


def test_merge_identity():
    a, b, _ = _abc()
    ab = merge(a, b)
    assert merge(a, EMPTY) == a
    assert merge(EMPTY, a) == a
    assert merge(ab, EMPTY) == ab
    assert merge(EMPTY, a) == merge(a, EMPTY)
    assert merge(EMPTY, EMPTY) == EMPTY


def test_merge_is_not_idempotent():
    """merge is the free monoid's union (concatenate fibers + add sufficient stats), NOT an
    idempotent set-union: merging an Opinion with itself is well-defined but DOUBLES the counts
    rather than being a no-op -- see merge's docstring, which documents this as the
    independent-evidence assumption. This is a regression guard, not a fix: the behavior is
    already correct today; this pins it so a future change (e.g. de-duplicating identical
    fibers) can't silently make merge idempotent."""
    a, _, _ = _abc()
    aa = merge(a, a)
    assert aa.n == 2 * a.n
    np.testing.assert_array_equal(aa.sum_w, 2 * a.sum_w)
    np.testing.assert_array_equal(aa.sum_wx, 2 * a.sum_wx)
    np.testing.assert_array_equal(aa.sum_wx2, 2 * a.sum_wx2)
    np.testing.assert_array_equal(aa.values, np.concatenate([a.values, a.values]))


def test_merge_incompatible_shapes_raises():
    """Merging opinions over different language/concept grids must fail loud, not silently
    corrupt -- np.concatenate's own shape check is the enforcement; no bespoke check needed."""
    a, _, _ = _abc()  # N=2, C=2
    other = Opinion.from_fiber([np.array([[1.0, 2.0, 3.0]])], np.array([[1.0]]))  # N=1, C=3
    with pytest.raises(ValueError):
        merge(a, other)


def test_opinion_eq_detects_differences():
    """`==` must be a REAL comparison, not vacuously True -- every assertion elsewhere in this
    file that reads `x == y` relies on `__eq__` genuinely discriminating, including on fields
    that happen to agree in those specific fixtures. Isolates one field (sum_wx2) so a broken
    __eq__ that silently skips comparing it cannot pass unnoticed."""
    a, b, _ = _abc()
    assert a != b
    assert a != EMPTY
    assert (a == "not an opinion") is False
    assert a == Opinion.from_fiber(_A_SCORES, _A_WEIGHTS)  # same content, different object
    a_perturbed = Opinion(
        values=a.values,
        weights=a.weights,
        n=a.n,
        sum_w=a.sum_w,
        sum_wx=a.sum_wx,
        sum_wx2=a.sum_wx2 + 1.0,  # differs ONLY here
    )
    assert a != a_perturbed


# -------------------------------------------------------------------------------------------
# 3. Round-trip
# -------------------------------------------------------------------------------------------


def test_to_dict_from_dict_round_trip():
    a, b, c = _abc()
    for o in (a, b, c, merge(a, b), EMPTY):
        restored = Opinion.from_dict(o.to_dict())
        assert restored == o
        assert restored is not o  # to_dict/from_dict copies, never aliases


def test_to_dict_returns_plain_dict_with_expected_keys():
    o, _, _ = _abc()
    d = o.to_dict()
    assert set(d.keys()) == {"values", "weights", "n", "sum_w", "sum_wx", "sum_wx2"}
    np.testing.assert_array_equal(d["values"], o.values)
    assert d["values"] is not o.values  # asdict() copies -- no shared-buffer aliasing hazard


# -------------------------------------------------------------------------------------------
# 4. Immutability -- construction boundaries must not alias the caller's arrays. `frozen=True`
#    only blocks attribute REBINDING, not in-place mutation of an aliased ndarray's contents, so
#    a caller mutating an array it handed to `from_fiber` / `from_dict` in place could otherwise
#    silently corrupt an already-constructed "frozen" Opinion.
# -------------------------------------------------------------------------------------------


def test_from_fiber_copies_weights_defensively():
    weights = _A_WEIGHTS.copy()  # a private copy: about to mutate it in place
    opinion = Opinion.from_fiber(_A_SCORES, weights)
    before = opinion.weights.copy()
    weights[0, 0] = 999.0
    np.testing.assert_array_equal(opinion.weights, before)


def test_from_dict_copies_arrays_defensively():
    a, _, _ = _abc()
    d = a.to_dict()
    restored = Opinion.from_dict(d)
    before = restored.values.copy()
    d["values"][0, 0, 0] = 999.0
    np.testing.assert_array_equal(restored.values, before)


# -------------------------------------------------------------------------------------------
# 5. Direct-construction validation -- __post_init__'s shape checks are unreachable via
#    `from_fiber` (which only ever builds internally-consistent shapes from `scores`/`weights`);
#    exercise them directly against the raw constructor, which IS reachable from a hand-built
#    dict through `from_dict`, or any other future caller that bypasses `from_fiber`.
# -------------------------------------------------------------------------------------------

_VALID_SHAPE_KWARGS = dict(
    values=np.zeros((2, 2, 2)),
    weights=np.zeros((2, 2)),
    n=2,
    sum_w=np.zeros(2),
    sum_wx=np.zeros((2, 2)),
    sum_wx2=np.zeros((2, 2)),
)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("values", np.zeros((2, 2))),  # wrong ndim: must be 3-D (F,N,C)
        ("weights", np.zeros((3, 2))),  # shape must be (F,N)
        ("n", 3),  # must equal values.shape[0]
        ("sum_w", np.zeros(3)),  # shape must be (N,)
        ("sum_wx", np.zeros((3, 2))),  # shape must be (N,C)
        ("sum_wx2", np.zeros((2, 3))),  # shape must be (N,C)
    ],
)
def test_post_init_validates_shapes(field, bad_value):
    kwargs = dict(_VALID_SHAPE_KWARGS)
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        Opinion(**kwargs)


# -------------------------------------------------------------------------------------------
# Optional extra rigor (not the gate): live cross-check against consumer.scorer /
# consumer.relational, if `consumer` happens to be installed. Skips cleanly otherwise.
# -------------------------------------------------------------------------------------------


def test_live_cross_check_against_translation_scorer():
    translation_scorer = pytest.importorskip(
        "consumer.scorer",
        reason="consumer repo not installed here; the frozen-literal test above is the standalone gate",
    )
    translation_relational = pytest.importorskip("consumer.relational")
    live_result = translation_scorer.consensus_anomaly(_SCORES, _NOISE_FLOORS)
    live_weights = translation_relational.frame_reliability(_NOISE_FLOORS)

    opinion = Opinion.from_fiber(_SCORES, live_weights)
    score, confidence, conflict = _reduce_like_consensus_anomaly(opinion)

    np.testing.assert_array_equal(score, live_result.score)
    np.testing.assert_array_equal(confidence, live_result.confidence)
    np.testing.assert_array_equal(conflict, live_result.conflict)
