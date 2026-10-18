"""Tests for epistemetry.panel.aggregate -- the Aggregator ABC + the moment (collapsing) family (Task 1) +
the fiber (retaining) family (Task 2) (design doc
docs/superpowers/specs/2026-07-18-aggregator-monoid-generalization-design.md, plan
docs/superpowers/plans/2026-07-18-aggregator-monoid-generalization.md).

`Aggregator.prepare`/`combine`/`present` is a monoid over an accumulator type; the accumulator TYPE
an aggregator returns IS its retention policy. Section 1-2 below cover the moment family
(`WeightedMean`, `Confidence`), both of which return `MomentAcc` -- the COLLAPSING accumulator:
mean/variance/confidence are functions of a finite sufficient statistic (Σw, Σw·x, Σw·x²), so the
monoid combines in O(1) and never retains the per-frame fiber (`values`/`weights`). Section 3 covers
the fiber (RETAINING) family (`WeightedMedian`, `WeightedIQR`, `Consensus`), whose accumulator is
`epistemetry.panel.opinion.Opinion` itself -- kept because the median/IQR order statistics are not exactly
mergeable in fixed dimension (`opinion.py`'s own docstring), unlike the moment family. `Consensus`
is the `ConsensusResult` triple (score=median, confidence=Σw, conflict=IQR) as ONE aggregator over
that shared fiber accumulator, and its `present` must reproduce `epistemetry.panel.verdict.verdict`
bit-identically (atol=0) -- that reproduction is the hard gate this section pins. `prepare` is
called ONCE on the full (F,N,C) stack over the frame axis (bulk numpy, vectorized) -- never a scalar
prepare + Python fold over frames, for either family.
"""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.panel.aggregate import (Confidence, Consensus, ConsensusResult, WeightedIQR, WeightedMean,
                                       WeightedMedian, moment_prior)
from epistemetry.panel.moments import frame_reliability
from epistemetry.panel.opinion import EMPTY_MOMENT, MomentAcc, Opinion, merge_moment
from epistemetry.panel.redundancy import effective_weight
from epistemetry.panel.verdict import consensus_anomaly, verdict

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
    a_perturbed = MomentAcc(n=a.n, sum_w=a.sum_w, sum_wx=a.sum_wx, sum_wx2=a.sum_wx2 + 1.0)
    assert a != a_perturbed


# -------------------------------------------------------------------------------------------
# 3. The fiber (retaining) family -- WeightedMedian / WeightedIQR / Consensus. Accumulator is
#    epistemetry.panel.opinion.Opinion (the exact per-frame fiber), because median/IQR are not exactly
#    mergeable in fixed dimension. `Consensus.present` must reproduce `epistemetry.panel.verdict.verdict`
#    (equivalently `consensus_anomaly`) bit-identically (atol=0) -- the hard migration gate.
# -------------------------------------------------------------------------------------------

# Same frozen fixture epistemetry/tests/test_opinion.py and test_verdict.py use (captured there from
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


# -------------------------------------------------------------------------------------------
# 4. Migration gate (plan Task 3, Step 1): frozen literal reference captured from the
#    PRE-MIGRATION consensus_anomaly/verdict on a fixture not used elsewhere in this file, so this
#    comparison is against a hardcoded value, not a live re-call of the (post-migration) function
#    under test -- a live re-call would be tautological once verdict.py delegates to Consensus
#    (consensus_anomaly and verdict would both literally reduce to Consensus().present(...), so
#    comparing them against EACH OTHER post-migration proves nothing). Captured via a throwaway
#    (uncommitted) script run against base a29ad82 (pre-Task-3, verdict.py's own inline reduction):
#
#        rng = np.random.default_rng(20260718)
#        F, N, C = 3, 4, 3
#        scores = [rng.standard_normal((N, C)) for _ in range(F)]
#        noise_floors = rng.uniform(0.0, 0.8, size=(F, N)); noise_floors[:, 3] = 1.0
#        ca = consensus_anomaly(scores, noise_floors)
#        weights = frame_reliability(noise_floors)
#        v = verdict(Opinion.from_fiber(scores, weights))
#        print(ca.score.tolist(), ca.confidence.tolist(), ca.conflict.tolist())
#        print(v.score.tolist(), v.confidence.tolist(), v.conflict.tolist())
#
# which printed (numpy 2.x, this repo's env) -- ca and v agreed field-for-field (re-confirming
# Task 2's bit-identity gate one more time, on fresh data, before the migration that makes such
# agreement structural rather than coincidental). Language 3's noise_floor is fixed at 1.0 every
# frame (fully unreliable) -> reliability 0 -> confidence 0 -> score/conflict NaN via the
# sum_w<=1e-9 degenerate mask, so this fixture also exercises that guard on genuinely-random (not
# hand-picked 0/1) data.
# -------------------------------------------------------------------------------------------

_MIGRATION_SCORES = [
    np.array([[1.3018691205014803, 0.9725759772440161, -0.03871380512095362],
              [-0.6876492507542383, 1.212814356105692, -3.180693393427618],
              [0.6233296203543326, -1.8677571458610267, -0.6421155744267669],
              [0.5931196762049228, -2.056807067501596, -0.9638622818632393]]),
    np.array([[1.144722275869721, 0.3740397393694232, 0.4797343394761778],
              [-0.003225309309658699, -0.5945355205906132, 1.7219854093137636],
              [0.2436776052163348, 1.0047914434611582, -0.8323711736750761],
              [0.40950802366116335, -0.6729914774540666, 0.0614503626542449]]),
    np.array([[-0.09390834401934897, 2.378633435650083, 0.2963283477243544],
              [-0.11235436710480427, -0.6775891917327089, 1.5030582530461736],
              [0.23091902536514897, -0.6381992373390819, -0.6836627677038997],
              [2.147067660766278, 1.2419401051351815, -1.260064933715429]]),
]
_MIGRATION_NOISE_FLOORS = np.array([
    [0.7436736873142769, 0.2593165665669422, 0.31183341759650374, 1.0],
    [0.47610692667800847, 0.08683456629141784, 0.4757002486556512, 1.0],
    [0.7219978235984068, 0.050540239478097077, 0.6912687352579241, 1.0],
])

_MIGRATION_EXPECTED_SCORE = np.array([
    [1.144722275869721, 0.3740397393694232, 0.4797343394761778],
    [-0.11235436710480427, -0.5945355205906132, 1.5030582530461736],
    [0.6233296203543326, -1.8677571458610267, -0.6421155744267669],
    [np.nan, np.nan, np.nan],
])
_MIGRATION_EXPECTED_CONFIDENCE = np.array(
    [0.4174523409338433, 2.2839568947326754, 0.8437784682258959, 0.0]
)
_MIGRATION_EXPECTED_CONFLICT = np.array([
    [0.0, 0.5985362378745929, 0.18340599175182337],
    [0.10912905779514558, 0.08305367114209572, 0.21892715626759007],
    [0.3796520151379978, 2.872548589322185, 0.19025559924830915],
    [np.nan, np.nan, np.nan],
])


def test_migration_preserves_outputs():
    """The Task-3 migration gate: `consensus_anomaly`/`verdict` must reproduce these FROZEN
    LITERAL values -- captured from the PRE-migration implementation (base a29ad82; see this
    section's own header comment for the exact capture script) -- atol=0, both BEFORE this test is
    first run (pins the current behavior) and AFTER verdict.py is rewritten to delegate to
    `Consensus().present` (proves the migration changed nothing observable). Comparing against a
    hardcoded literal, not a second live call into consensus_anomaly/verdict, is deliberate: see
    the header comment above for why a mutual comparison would go tautological post-migration."""
    result = consensus_anomaly(_MIGRATION_SCORES, _MIGRATION_NOISE_FLOORS)
    np.testing.assert_array_equal(result.score, _MIGRATION_EXPECTED_SCORE)
    np.testing.assert_array_equal(result.conflict, _MIGRATION_EXPECTED_CONFLICT)
    weights = frame_reliability(_MIGRATION_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_MIGRATION_SCORES, weights)
    v = verdict(opinion)
    np.testing.assert_array_equal(v.score, _MIGRATION_EXPECTED_SCORE)
    np.testing.assert_array_equal(v.conflict, _MIGRATION_EXPECTED_CONFLICT)
    assert v.n_eff == result.n_eff

    # `confidence` is bit-identical to the frozen capture, and stays so: the redundancy correction
    # is opt-in via `Consensus(multiplicity=...)` because it cannot be estimated from what an
    # Opinion holds (see Consensus's docstring), and `consensus_anomaly`/`verdict` take the default.
    np.testing.assert_array_equal(result.confidence, _MIGRATION_EXPECTED_CONFIDENCE)
    np.testing.assert_array_equal(v.confidence, _MIGRATION_EXPECTED_CONFIDENCE)
    np.testing.assert_array_equal(opinion.sum_w, _MIGRATION_EXPECTED_CONFIDENCE)
    assert result.n_eff == float(len(_MIGRATION_SCORES))   # no discount applied at the default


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


# -------------------------------------------------------------------------------------------
# 5. Prior-as-mergeable-evidence (plan Task 4): `moment_prior` is a standalone constructor, NOT an
#    aggregator/`present` parameter -- a conjugate prior is ONE pseudo-observation of weight `tau`
#    at value `prior`, merged into real evidence via the same `merge_moment` any two MomentAccs
#    combine through. `WeightedMean` (and `Confidence`) take no prior argument anywhere in their
#    surface; the closed-form Dirichlet/NIG posterior mean falls out of `present(merge_moment(...))`
#    for free, because moment_prior's pseudo-evidence has the same shape as real evidence.
# -------------------------------------------------------------------------------------------


def test_prior_is_merged_pseudo_evidence():
    tau, prior = 2.0, np.array([[0.5, 0.5]])  # (N=1, C=2)
    src = WeightedMean().prepare(np.array([[[1.0, 3.0]]]), np.array([[4.0]]), axis=0)  # w=4
    post = WeightedMean().present(merge_moment(moment_prior(tau, prior, shape=(1, 2)), src))
    ref = (tau * prior + 4.0 * np.array([[1.0, 3.0]])) / (tau + 4.0)
    assert np.allclose(post, ref)


def test_moment_prior_is_one_pseudo_observation_broadcast_over_languages():
    """`moment_prior`'s own contract, independent of merging: `n=1` (one pseudo-observation, not
    one per language), `sum_w = tau` broadcast to every language, `sum_wx = tau*prior`, `sum_wx2 =
    tau*prior**2` -- and a scalar/1-row `prior` broadcasts across N languages via `shape`."""
    tau = 3.0
    prior = np.array([1.0, -2.0, 0.5])  # (C=3,), broadcasts to N=2 languages
    acc = moment_prior(tau, prior, shape=(2, 3))
    assert acc.n == 1
    np.testing.assert_array_equal(acc.sum_w, np.array([3.0, 3.0]))
    np.testing.assert_array_equal(acc.sum_wx, tau * np.broadcast_to(prior, (2, 3)))
    np.testing.assert_array_equal(acc.sum_wx2, tau * np.broadcast_to(prior, (2, 3)) ** 2)


def test_moment_prior_merge_is_associative_and_order_independent():
    """Merging the prior is just another `merge_moment` call, so it inherits the monoid's
    associativity/commutativity for free -- pins that `moment_prior`'s output really is a plain
    MomentAcc and not some special-cased half-evidence that only works pre-merged first."""
    tau, prior = 1.5, np.array([[2.0, 2.0]])
    p = moment_prior(tau, prior, shape=(1, 2))
    a = WeightedMean().prepare(np.array([[[1.0, 1.0]]]), np.array([[2.0]]), axis=0)
    b = WeightedMean().prepare(np.array([[[5.0, 5.0]]]), np.array([[1.0]]), axis=0)

    left = merge_moment(merge_moment(p, a), b)
    right = merge_moment(p, merge_moment(a, b))
    also = merge_moment(merge_moment(a, b), p)
    assert left == right == also


# -------------------------------------------------------------------------------------------
# 6. Direct-construction validation -- MomentAcc.__post_init__ shape checks (mirroring
#    Opinion.__post_init__ in epistemetry/panel/opinion.py). MomentAcc is publicly exported
#    (`from epistemetry import MomentAcc`) but until now did no shape checking of its own, unlike
#    Opinion; a bad direct construction (e.g. from a hand-built dict, or any future caller that
#    bypasses _moment_prepare/moment_prior) should fail loud, not silently corrupt.
# -------------------------------------------------------------------------------------------


def test_moment_acc_post_init_rejects_wrong_shape_sum_w():
    """sum_w must be 1-D (N,); a 2-D sum_w (here mirroring the shape of sum_wx/sum_wx2 by
    mistake) must raise ValueError, not silently construct a broken accumulator."""
    with pytest.raises(ValueError):
        MomentAcc(n=1, sum_w=np.zeros((2, 2)), sum_wx=np.zeros((2, 3)), sum_wx2=np.zeros((2, 3)))


def test_moment_acc_post_init_accepts_every_shape_the_code_builds():
    """The validator must accept every MomentAcc the code already constructs: EMPTY_MOMENT
    (N=0, C=0), a real _moment_prepare accumulator, and a moment_prior accumulator -- these three
    are the only direct-construction call sites in epistemetry today."""
    MomentAcc(n=0, sum_w=np.zeros(0), sum_wx=np.zeros((0, 0)), sum_wx2=np.zeros((0, 0)))  # EMPTY_MOMENT's own shape
    assert EMPTY_MOMENT  # constructs without raising (module import already proves this)
    WeightedMean().prepare(_A_VALUES, _A_WEIGHTS, axis=0)  # _moment_prepare
    moment_prior(2.0, np.array([0.5, 0.5]), shape=(3, 2))
