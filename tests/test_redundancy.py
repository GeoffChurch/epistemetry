"""The effective-frame count and the two fixes that produced it (epistemetry.panel.redundancy).

The properties pinned here are the ones the validity, duplication and calibration probes measured. Where a
property is an algebraic identity rather than an empirical result it is asserted exactly; where it is a measured
tendency it is asserted as an inequality, so a passing suite never overstates what is known.
"""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.panel import Consensus, Opinion, consensus_anomaly, consensus_readout, merge, verdict
from epistemetry.panel.redundancy import (
    MEMBER_SUM,
    LeaveOneOutMean,
    MultiplicityWeightedMean,
    MaxDiversityShare,
    PositivePart,
    Redundancy,
    RowSum,
    SharedVariance,
    DeclaredMultiplicity,
    EstimatedMultiplicity,
    IndependentFrames,
    debias_multiplicity,
    estimate_multiplicity,
    common_factor_residual,
    effective_frames,
    effective_weight,
    frame_gram,
    n_eff_members,
)
from epistemetry.stats.diversity import ConvexProgram, SubsetSearch
from tests.panel_readouts import R2_RAW_MEDIAN, RAW_MEDIAN


def _loo(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The plain leave-one-out residual, `LeaveOneOutMean`'s."""
    return common_factor_residual(values, weights, shares=np.ones(len(values)))


CLIPPED_DIVERSITY = Redundancy(common=LeaveOneOutMean(), reading=PositivePart(),
                               count=MaxDiversityShare(program=SubsetSearch()))
SHARED_DIVERSITY = Redundancy(common=LeaveOneOutMean(), reading=SharedVariance(),
                              count=MaxDiversityShare(program=ConvexProgram()))


def _indep(F, N, C, seed=0):
    return np.random.default_rng(seed).normal(size=(F, N, C))


def _w(F, N, seed=1):
    return np.abs(np.random.default_rng(seed).normal(size=(F, N))) + 0.5


# =================================================================================================
# n_eff_members -- the member count, asserted against the algebra it was derived from
# =================================================================================================


@pytest.mark.parametrize("F", [1, 2, 3, 7, 14])
def test_n_eff_of_identity_is_the_full_count(F):
    """Mutually uncorrelated frames: every r_i is its own self-similarity, so n_eff == F exactly."""
    assert n_eff_members(np.eye(F), redundancy=MEMBER_SUM) == pytest.approx(F)


@pytest.mark.parametrize("F", [2, 3, 7, 14])
def test_n_eff_of_all_ones_is_one(F):
    """F copies of one frame are one frame: each r_i is F, so n_eff == F * (1/F) == 1."""
    assert n_eff_members(np.ones((F, F)), redundancy=MEMBER_SUM) == pytest.approx(1.0)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5, 9])
def test_n_eff_counts_a_duplicated_block_once(k):
    """THE DERIVATION, as an exact identity. 13 independent frames plus one duplicated k+1 times is
    14 independent frames at EVERY k. This is the property `effrank` fails --
    (F+k)^2/((F-1)+(k+1)^2) reads 14.0 at k=0 and 7.37 at k=5 -- and it is why the discount uses
    sum_i 1/r_i instead."""
    F = 13 + (k + 1)
    K = np.eye(F)
    blk = list(range(13, F))                       # the duplicated cluster
    for a in blk:
        for b in blk:
            K[a, b] = 1.0
    assert n_eff_members(K, redundancy=MEMBER_SUM) == pytest.approx(14.0)


def test_n_eff_ignores_anticorrelation_rather_than_crediting_it():
    """Only the POSITIVE part of K counts as duplication -- an anti-correlated pair is diversity,
    and must not cut anyone's multiplicity below their own self-similarity."""
    K = np.array([[1.0, -0.9], [-0.9, 1.0]])
    assert n_eff_members(K, redundancy=MEMBER_SUM) == pytest.approx(2.0)


def test_n_eff_stays_within_one_and_F_on_a_degenerate_frame():
    """`r_i`'s floor at 1.0 is REACHABLE, not defensive: a zero-variance frame reads K[i,i] ~ 0
    through frame_gram's variance floor, and without the floor its 1/r_i term alone would push
    n_eff above F."""
    F, N, C = 4, 3, 20
    vals = _indep(F, N, C)
    vals[2] = 7.0                                   # a constant frame: zero weighted variance
    K = frame_gram(vals, _w(F, N))
    assert K[2, 2] < 0.5                            # the degenerate diagonal this guards
    n_eff = n_eff_members(K, redundancy=MEMBER_SUM)
    assert 1.0 <= n_eff <= F


# =================================================================================================
# common_factor_residual + frame_gram
# =================================================================================================


def test_residual_correlation_of_independent_frames_reads_near_zero():
    """The null calibration: after removing the common factor, independent frames must still look
    independent -- and specifically must NOT pick up the -1/(F-1) = -0.077 artifact that centering
    frames against each other would induce. This is what the leave-one-out regressor buys."""
    F, N, C = 14, 20, 60
    K = frame_gram(_loo(_indep(F, N, C), _w(F, N)), _w(F, N))
    off = (K.sum() - np.trace(K)) / (F * (F - 1))
    assert abs(off) < 0.02, f"residual off-diagonal {off:+.4f} should sit near 0, not -1/(F-1)"


@pytest.mark.parametrize("cells,floor", [(1000, 0.97), (10000, 0.98)])
def test_n_eff_of_independent_frames_approaches_F_as_cells_grow(cells, floor):
    """THE FINITE-SAMPLE BIAS, pinned rather than idealized away. `r_i` sums only the POSITIVE part
    of a noisy correlation, so independent frames' incidental correlations (order 1/sqrt(cells))
    survive one-sided and bias `r_i` up, `n_eff` down. The bias shrinks with cells and always errs
    toward UNDER-crediting evidence, which is the safe direction for a confidence readout. The
    measured table lives in `epistemetry/panel/redundancy.py`'s docstring and is NOT repeated here -- two
    copies of an empirical table drift, and this one did (it carried pre-2026-09-16 numbers from a
    different replication count while the module's were corrected). The floors below are what this
    test pins; the module says what was measured and at which cell counts.

    THE FLOORS ARE TIGHT (0.97/0.98) BECAUSE `effective_frames` DEBIASES. They were 0.85/0.93 when
    it did not, and leaving them loose would have let the correction silently regress: the
    uncorrected estimator clears 0.85 at 1000 cells comfortably."""
    F, N = 14, 10
    frac = effective_frames(_indep(F, N, cells // N), _w(F, N), redundancy=MEMBER_SUM) / F
    assert floor < frac <= 1.0, f"{cells} cells: n_eff/F = {frac:.3f}"


def test_inserting_a_duplicate_does_not_move_n_eff_on_average():
    """DUPLICATION-INSERTION IS UNBIASED ON INDEPENDENT FRAMES, which is the reference case and all
    this test claims.

    An exact duplicate adds no independent members, so `n_eff` must not move. But inserting a frame
    also changes every OTHER frame's leave-one-out regressor, so each individual delta is nonzero;
    what must hold here is that they average to ~0. On INDEPENDENT synthetic frames they do.

    SCOPE, and it is narrower than an earlier version of this docstring claimed: a real panel can
    carry a genuine panel-specific bias, because the duplication response depends on the
    correlation structure. Pinned-grid subsets read -0.077 to +0.029 across F=4..14, while
    a real 5-frame MT-quality panel reads +0.167 with an interval excluding
    zero. So this test pins the null behavior, NOT a universal property, and a consumer owes its
    own panel this measurement -- see `epistemetry/panel/redundancy.py`'s COMPOSITION PRECISION paragraph
    for the error budget that follows (+-0.5 spread, +-0.2 panel bias).

    Fixed seeds, and the bound is loose against the measured value (|mean| ~ 0.04 at these
    parameters) because this is a statistical property, not an identity."""
    F, N, C = 5, 1, 1000
    deltas = []
    for seed in range(6):
        vals = _indep(F, N, C, seed=seed)
        base = n_eff_members(frame_gram(_loo(vals, _w(F, N)), _w(F, N)), redundancy=MEMBER_SUM)
        for f in range(F):
            grown = np.concatenate([vals, vals[f : f + 1]], axis=0)
            wg = _w(F + 1, N)
            deltas.append(
                n_eff_members(frame_gram(_loo(grown, wg), wg), redundancy=MEMBER_SUM) - base
            )
    mean = float(np.mean(deltas))
    assert abs(mean) < 0.15, f"mean delta {mean:+.3f} -- duplication-insertion has become biased"


def test_the_positive_parts_null_excess_matches_its_closed_form_on_independent_frames():
    """`PositivePart.null_excess` is DERIVED, so this checks the derivation against the thing it models rather
    than against a recorded constant.

    Independent frames' sample correlations are ~N(0, 1/cells) and `PositivePart` keeps only
    the positive half, so each of the F-1 off-diagonal terms contributes E[max(X,0)] =
    sigma/sqrt(2*pi). The predicted n_eff is therefore F / (1 + (F-1) * null_excess(cells)), and the
    measured value should track it within a few percent."""
    for F, cells in ((5, 400), (14, 400), (14, 4000)):
        got = []
        for seed in range(8):
            vals = _indep(F, 1, cells, seed=seed)
            w = np.ones((F, 1))
            got.append(n_eff_members(frame_gram(_loo(vals, w), w), redundancy=MEMBER_SUM))
        predicted = F / (1.0 + (F - 1) * PositivePart().null_excess(cells))
        rel = abs(predicted - float(np.mean(got))) / float(np.mean(got))
        assert rel < 0.05, f"F={F} cells={cells}: predicted {predicted:.3f} vs {np.mean(got):.3f}"


def test_debias_can_only_reduce_a_discount_never_invent_one():
    """The floor is the safety property: `debias_multiplicity` subtracts a noise estimate, so it
    must never push `r` below 1 (which would read as super-independence and INFLATE confidence past
    Sigma w), and must never raise `r`."""
    r = np.array([1.0, 1.05, 2.0, 5.0])
    out = debias_multiplicity(r, 100, reading=PositivePart())
    assert (out >= 1.0).all(), "a multiplicity below 1 would invent independence"
    assert (out <= r + 1e-12).all(), "the debias must not raise a multiplicity"
    # The reduction is bounded by the noise estimate itself -- the exact property, rather than an
    # approximate identity at large `cells` (an earlier version asserted rtol=1e-6 at cells=1e12,
    # where the residual bias is 1.2e-6 and so just exceeded its own tolerance).
    for cells in (100, 10**4, 10**8):
        out = debias_multiplicity(r, cells, reading=PositivePart())
        assert ((r - out) <= 3 * PositivePart().null_excess(cells) + 1e-12).all()
    # and it vanishes as the cell count grows, which is what makes it a finite-sample correction
    assert PositivePart().null_excess(10**8) < PositivePart().null_excess(10**4) < PositivePart().null_excess(100)


def test_estimate_multiplicity_is_the_composed_production_path():
    """`estimate_multiplicity` must be exactly residual-K -> multiplicity -> debias, so a caller
    cannot get a different combination by assembling the chain themselves."""
    F, N, C = 6, 3, 40
    vals, w = _indep(F, N, C), _w(F, N)
    expected = debias_multiplicity(
        MEMBER_SUM.multiplicity_of(frame_gram(_loo(vals, w), w)), N * C, reading=PositivePart())
    np.testing.assert_allclose(estimate_multiplicity(vals, w, redundancy=MEMBER_SUM), expected, rtol=0, atol=0)


def test_residual_keeps_a_duplicate_pair_visible():
    """The teeth: the correction must not buy its gate pass by going blind. Exact duplicates have
    identical residuals, so their residual correlation stays ~1."""
    F, N, C = 8, 5, 40
    vals = _indep(F, N, C)
    vals[-1] = vals[0]                              # an exact duplicate of frame 0
    K = frame_gram(_loo(vals, _w(F, N)), _w(F, N))
    assert K[0, -1] > 0.95


def test_frame_gram_diagonal_is_unit_and_matrix_is_psd():
    F, N, C = 6, 4, 30
    K = frame_gram(_indep(F, N, C), _w(F, N))
    np.testing.assert_allclose(np.diag(K), np.ones(F), rtol=1e-9, atol=0)
    assert np.linalg.eigvalsh(K).min() > -1e-8, "frame_gram is PSD by construction"


@pytest.mark.parametrize("F", [1, 2])
def test_common_factor_residual_is_a_no_op_below_three_frames(F):
    """With two frames the "others" are one frame and the regression would remove their whole
    shared component; with one there is nothing to correlate. Documented as a pass-through, and
    pinned so it cannot become a silent reshape."""
    vals = _indep(F, 3, 10)
    np.testing.assert_array_equal(_loo(vals, _w(F, 3)), vals)


# =================================================================================================
# The property the correction exists for
# =================================================================================================


def test_injected_multiplicity_holds_confidence_flat_under_duplication():
    """THE DEFECT, as a unit test, and the reason the discount is PER FRAME. Appending exact copies
    adds no information, so the corrected confidence must stay flat while the uncorrected Σw grows
    by a whole weight row each time.

    The multiplicity is supplied EXACTLY here rather than estimated, so this tests the application
    (does dividing per frame cancel the growth?) independently of the estimation, which has its own
    validity gate. The panel-scalar form `Σw · n_eff/F` FAILS this: frame 0's weight is above
    average, so Σw grows ×1.686 while F grows only ×1.5 and a +13% rise survives. That is how the
    scalar form was caught before it shipped."""
    F, N, C = 6, 10, 50
    vals, w = list(_indep(F, N, C)), _w(F, N)
    first = float(np.mean(consensus_readout(Opinion.from_fiber(vals, w, multiplicity=np.ones(F)), readout=RAW_MEDIAN).confidence))
    for k in range(1, 4):
        vals = vals + [vals[0].copy()]
        w = np.concatenate([w, w[0:1]])
        r = np.ones(F + k)                      # frame 0 and its k copies are one block
        r[[0, *range(F, F + k)]] = k + 1
        op = Opinion.from_fiber(vals, w, multiplicity=r)
        corrected = float(np.mean(consensus_readout(op, readout=RAW_MEDIAN).confidence))
        np.testing.assert_allclose(corrected, first, rtol=1e-12, atol=0)
        assert float(np.mean(op.sum_w)) > first * 1.1, "the UNcorrected Σw grows -- the defect"


def test_independent_frames_leave_confidence_as_sigma_w():
    """Counting every frame once is exactly Σw, bit-for-bit: dividing by r = 1 is exact."""
    F, N, C = 5, 4, 30
    w = _w(F, N)
    op = Opinion.from_fiber(list(_indep(F, N, C)), w, multiplicity=IndependentFrames().multiplicity(w))
    got = consensus_readout(op, readout=RAW_MEDIAN)
    np.testing.assert_array_equal(got.confidence, op.sum_w)
    assert got.n_eff == float(op.n)


def test_multiplicity_is_validated_at_construction_not_trusted():
    """The Opinion validates what it CAN -- shape and the >=1 floor. It cannot validate provenance
    (was this r estimated from discrepancies or from scores?), which is the one thing the caller
    must get right; see epistemetry.panel.redundancy's docstring."""
    F, N, C = 4, 3, 20
    vals, w = list(_indep(F, N, C)), _w(F, N)
    with pytest.raises(ValueError, match=">= 1"):
        Opinion.from_fiber(vals, w, multiplicity=np.array([1.0, 0.5, 1.0, 1.0]))
    with pytest.raises(ValueError, match=r"\(F,\)"):
        Opinion.from_fiber(vals, w, multiplicity=np.ones(F + 1))


def test_injected_confidence_is_the_per_frame_discounted_weight():
    """The exact relationship when a multiplicity IS supplied: confidence == Σᵢ w[i]/rᵢ."""
    F, N, C = 5, 6, 60
    r = np.array([1.0, 2.0, 2.0, 1.0, 3.0])
    op = Opinion.from_fiber(list(_indep(F, N, C)), _w(F, N), multiplicity=r)
    got = consensus_readout(op, readout=RAW_MEDIAN)
    np.testing.assert_allclose(got.confidence, (op.weights / r[:, None]).sum(0), rtol=0, atol=0)
    assert got.n_eff == pytest.approx(float((1.0 / r).sum()))
    assert (got.confidence <= op.sum_w).all(), "a discount never adds evidence"


def test_the_member_sum_reads_a_duplicate_block_as_its_size():
    """`r_i` is the quantity the discount divides by, so its meaning is worth pinning directly."""
    F = 5
    K = np.eye(F)
    K[1, 3] = K[3, 1] = 1.0                        # frames 1 and 3 are copies
    np.testing.assert_allclose(MEMBER_SUM.multiplicity_of(K), [1.0, 2.0, 1.0, 2.0, 1.0])


def test_estimated_multiplicity_barely_discounts_independent_frames():
    """The ESTIMATOR must be near-inert when there is nothing to correct -- otherwise it is a tax
    on every panel rather than a redundancy discount. The residual gap from 1.0 is the documented
    finite-sample bias, not a structural discount."""
    F, N, C = 12, 10, 1000
    vals, w = _indep(F, N, C, seed=5), _w(F, N)
    r = MEMBER_SUM.multiplicity_of(frame_gram(_loo(vals, w), w))
    op = Opinion.from_fiber(list(vals), w, multiplicity=r)
    ratio = float(np.mean(consensus_readout(op, readout=RAW_MEDIAN).confidence) / np.mean(op.sum_w))
    assert ratio > 0.9, f"independent frames discounted to {ratio:.3f} of Σw"


def test_a_stored_opinion_is_read_back_corrected():
    """The reason `multiplicity` lives on the Opinion and not on the aggregator: `verdict` reads the
    Opinion alone, so a correction held by an aggregator could never reach the stored-readout path
    -- which is the path the persistence design exists for."""
    F, N, C = 5, 4, 40
    r = np.array([1.0, 2.0, 2.0, 1.0, 1.0])
    op = Opinion.from_fiber(list(_indep(F, N, C)), _w(F, N), multiplicity=r)
    v = verdict(op, readout=RAW_MEDIAN)
    np.testing.assert_allclose(v.confidence, (op.weights / r[:, None]).sum(0), rtol=0, atol=0)
    assert v.n_eff == pytest.approx(float((1.0 / r).sum()))
    # and it survives the wire boundary intact
    restored = Opinion.from_dict(op.to_dict())
    assert restored == op
    np.testing.assert_array_equal(verdict(restored, readout=RAW_MEDIAN).confidence, v.confidence)


def test_merge_concatenates_multiplicity_and_adds_corrected_confidence():
    """`merge` treats its two operands as independent evidence, so each frame keeps the
    multiplicity measured within its own panel and the corrected confidences add, exactly as Σw
    does."""
    F, N, C = 3, 4, 20
    ra, rb = np.full(F, 2.0), np.array([1.0, 3.0, 1.0])
    a = Opinion.from_fiber(list(_indep(F, N, C, seed=1)), _w(F, N), multiplicity=ra)
    b = Opinion.from_fiber(list(_indep(F, N, C, seed=2)), _w(F, N, seed=3), multiplicity=rb)
    m = merge(a, b)
    np.testing.assert_array_equal(m.multiplicity, np.concatenate([ra, rb]))
    np.testing.assert_allclose(consensus_readout(m, readout=RAW_MEDIAN).confidence,
                               consensus_readout(a, readout=RAW_MEDIAN).confidence + consensus_readout(b, readout=RAW_MEDIAN).confidence,
                               rtol=1e-14, atol=0)
    assert consensus_readout(m, readout=RAW_MEDIAN).n_eff == pytest.approx(consensus_readout(a, readout=RAW_MEDIAN).n_eff + consensus_readout(b, readout=RAW_MEDIAN).n_eff)


def test_merge_with_empty_preserves_the_operand_including_its_multiplicity():
    """The identity short-circuit returns the other operand unchanged, so a real merge against
    EMPTY must not silently lose a measured multiplicity."""
    F, N, C = 3, 2, 10
    r = np.full(F, 1.5)
    a = Opinion.from_fiber(list(_indep(F, N, C)), _w(F, N), multiplicity=r)
    assert merge(a, Opinion.EMPTY) is a
    assert merge(Opinion.EMPTY, a) is a
    np.testing.assert_array_equal(merge(a, Opinion.EMPTY).multiplicity, r)


def test_consensus_anomaly_counts_as_stated():
    """The counting is the caller's statement, and it touches only the coverage axis: `score` and
    `conflict` are the same under any counting. Estimating sees the duplicate; declaring it gives
    exactly the declared discount; counting every frame once claims none."""
    F, N, C = 6, 4, 200
    rng = np.random.default_rng(0)
    scores = [rng.normal(size=(N, C)) for _ in range(F)]
    scores.append(scores[0].copy())                       # a duplicated frame
    nf = np.abs(rng.normal(size=(F + 1, N))) * 0.2
    disc = np.stack([rng.normal(size=(N, C)) for _ in range(F)])
    disc = np.concatenate([disc, disc[0:1]])              # whose discrepancy duplicates too
    declared = np.ones(F + 1)
    declared[[0, F]] = 2.0

    plain = consensus_anomaly(scores, nf, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())
    estimated = consensus_anomaly(scores, nf, reduction=R2_RAW_MEDIAN, counting=EstimatedMultiplicity(discrepancy=disc, redundancy=MEMBER_SUM))
    stated = consensus_anomaly(scores, nf, reduction=R2_RAW_MEDIAN, counting=DeclaredMultiplicity(r=declared))

    assert plain.n_eff == float(F + 1)                    # no discount claimed
    assert estimated.n_eff < F + 1                        # the duplicate is seen
    assert stated.n_eff == float(F)                       # exactly the declared block
    assert (estimated.confidence < plain.confidence).all()
    for got in (estimated, stated):
        np.testing.assert_array_equal(got.score, plain.score)
        np.testing.assert_array_equal(got.conflict, plain.conflict)


def test_estimated_multiplicity_is_the_production_estimate():
    """The Strategy adds no arithmetic of its own: it is `estimate_multiplicity` on the panel's
    discrepancies and weights, bit for bit."""
    F, N, C = 5, 3, 40
    disc, w = _indep(F, N, C, seed=7), _w(F, N)
    np.testing.assert_array_equal(EstimatedMultiplicity(discrepancy=disc, redundancy=MEMBER_SUM).multiplicity(w), estimate_multiplicity(disc, w, redundancy=MEMBER_SUM))


def test_a_counting_rejects_a_panel_it_does_not_fit():
    """The shape guards: a stated count has to line up with the panel's (F,N) weights, or a caller
    passing the wrong array gets an error rather than a broadcast."""
    F, N, C = 4, 3, 20
    rng = np.random.default_rng(1)
    scores = [rng.normal(size=(N, C)) for _ in range(F)]
    nf = np.abs(rng.normal(size=(F, N))) * 0.2
    with pytest.raises(ValueError, match="must be .F,N,C."):
        consensus_anomaly(scores, nf, reduction=R2_RAW_MEDIAN, counting=EstimatedMultiplicity(discrepancy=rng.normal(size=(F - 1, N, C)), redundancy=MEMBER_SUM))
    with pytest.raises(ValueError, match=r"must be \(F,\)"):
        consensus_anomaly(scores, nf, reduction=R2_RAW_MEDIAN, counting=DeclaredMultiplicity(r=np.ones(F + 1)))


def test_the_consensus_aggregator_records_its_counting_on_the_opinion():
    """`Consensus.prepare` stacks frames on any axis and records the stated multiplicity on the
    Opinion it builds, so its `present` (and a later `verdict` on the stored Opinion) is corrected."""
    F, N, C = 4, 3, 10
    vals, w = _indep(F, N, C), _w(F, N)
    r = np.array([1.0, 2.0, 2.0, 1.0])
    agg = Consensus(counting=DeclaredMultiplicity(r=r), readout=RAW_MEDIAN)
    acc = agg.prepare(np.moveaxis(vals, 0, 1), np.moveaxis(w, 0, 1), axis=1)
    np.testing.assert_array_equal(acc.multiplicity, r)
    assert agg.present(acc) == verdict(acc, readout=RAW_MEDIAN)
    np.testing.assert_allclose(agg.present(acc).confidence, (w / r[:, None]).sum(0), rtol=0, atol=0)


# =================================================================================================
# The count and the reading as Strategies: maximum diversity, and the shared-variance reading
# =================================================================================================

THIRD_CORRELATED_WITH_TWO = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.5, 0.5, 1.0]])


def test_the_member_sum_falls_when_a_correlated_frame_joins_and_maximum_diversity_does_not():
    pair = np.eye(2)
    assert n_eff_members(pair, redundancy=MEMBER_SUM) == pytest.approx(2.0)
    assert n_eff_members(THIRD_CORRELATED_WITH_TWO, redundancy=MEMBER_SUM) == pytest.approx(11 / 6)
    assert n_eff_members(THIRD_CORRELATED_WITH_TWO, redundancy=CLIPPED_DIVERSITY) == pytest.approx(2.0)


def test_a_frame_the_others_account_for_has_infinite_multiplicity_and_adds_no_confidence():
    r = CLIPPED_DIVERSITY.multiplicity_of(THIRD_CORRELATED_WITH_TWO)
    np.testing.assert_allclose(r, [1.0, 1.0, np.inf])
    w = np.ones((3, 4))
    op = Opinion.from_fiber(list(np.zeros((3, 4, 2))), w, multiplicity=r)
    np.testing.assert_allclose(consensus_readout(op, readout=RAW_MEDIAN).confidence, 2.0)


@pytest.mark.parametrize("redundancy", [CLIPPED_DIVERSITY, SHARED_DIVERSITY])
def test_maximum_diversity_counts_identity_duplicates_and_equicorrelation_as_the_member_sum_does(redundancy):
    """Where the member sum is right -- independent frames, exact duplicate blocks, equicorrelated frames -- the
    maximum-diversity share agrees with it per frame, so the same null correction applies to both."""
    labels = np.array([0, 0, 0, 1, 2, 2])
    dup = (labels[:, None] == labels[None, :]).astype(float)
    assert n_eff_members(dup, redundancy=redundancy) == pytest.approx(3.0, rel=1e-6)
    equi = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
    np.testing.assert_allclose(redundancy.multiplicity_of(equi),
                               Redundancy(common=LeaveOneOutMean(), reading=redundancy.reading,
                                          count=RowSum()).multiplicity_of(equi), rtol=1e-6)
    np.testing.assert_allclose(redundancy.multiplicity_of(np.eye(4)), np.ones(4), rtol=1e-9)


def test_maximum_diversity_multiplicities_are_at_least_one_and_count_to_d():
    rng = np.random.default_rng(3)
    for _ in range(25):
        K = np.corrcoef(rng.normal(size=(6, 40)) + rng.normal(size=(1, 40)) * rng.uniform(0, 1.5))
        r = CLIPPED_DIVERSITY.multiplicity_of(K)
        assert (r >= 1.0).all()
        assert (1.0 / r).sum() == pytest.approx(SubsetSearch().maximize(PositivePart().similarity(K)).effective)


def test_the_shared_variance_reading_counts_an_anticorrelated_twin_as_a_duplicate():
    twin = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert n_eff_members(twin, redundancy=MEMBER_SUM) == pytest.approx(2.0)          # positive part: diversity
    assert n_eff_members(twin, redundancy=SHARED_DIVERSITY) == pytest.approx(1.0)    # shared variance: one frame


def test_the_shared_variance_null_excess_matches_independent_frames():
    """E[rho^2] = 1/cells for independent frames: the predicted n_eff F / (1 + (F-1)/cells) against measured."""
    F, N, C = 8, 10, 20
    got = []
    for seed in range(30):
        vals = _indep(F, N, C, seed=seed)
        w = _w(F, N, seed=seed + 100)
        got.append(n_eff_members(frame_gram(_loo(vals, w), w),
                                 redundancy=Redundancy(common=LeaveOneOutMean(), reading=SharedVariance(),
                                                       count=RowSum())))
    predicted = F / (1.0 + (F - 1) * SharedVariance().null_excess(N * C))
    assert np.mean(got) == pytest.approx(predicted, rel=0.01)


def test_the_convex_program_refuses_the_positive_part_where_it_is_not_psd():
    K = np.array([[1.0, 0.9, -0.2], [0.9, 1.0, 0.9], [-0.2, 0.9, 1.0]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        Redundancy(common=LeaveOneOutMean(), reading=PositivePart(),
                   count=MaxDiversityShare(program=ConvexProgram())).multiplicity_of(K)


# ---- the common component: what each frame is regressed on ---------------------------------------------------------

WEIGHTED_SHARED = Redundancy(common=MultiplicityWeightedMean(rounds=3), reading=SharedVariance(), count=RowSum())
LOO_SHARED = Redundancy(common=LeaveOneOutMean(), reading=SharedVariance(), count=RowSum())


def test_unit_shares_are_the_plain_leave_one_out_mean() -> None:
    """Shares scale together without changing any regressor."""
    rng = np.random.default_rng(30)
    vals, w = rng.normal(size=(5, 4, 6)), np.abs(rng.normal(size=(5, 4))) + 0.5
    np.testing.assert_allclose(common_factor_residual(vals, w, shares=np.full(5, 0.3)), _loo(vals, w), atol=1e-12)


def test_a_frame_with_share_zero_leaves_every_other_regressor() -> None:
    """Frame 4 at share 0 is in nobody's regressor: the others' residuals are those of the panel without it."""
    rng = np.random.default_rng(31)
    vals, w = rng.normal(size=(5, 4, 6)), np.abs(rng.normal(size=(5, 4))) + 0.5
    got = common_factor_residual(vals, w, shares=np.array([1.0, 1.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(got[:4], _loo(vals[:4], w), atol=1e-12)


def test_a_frame_whose_others_all_have_share_zero_keeps_its_centered_values() -> None:
    rng = np.random.default_rng(32)
    vals, w = rng.normal(size=(3, 4, 6)), np.abs(rng.normal(size=(3, 4))) + 0.5
    got = common_factor_residual(vals, w, shares=np.array([1.0, 0.0, 0.0]))
    cw = np.repeat(w.sum(0), 6)
    x = vals[0].reshape(-1)
    np.testing.assert_allclose(got[0].reshape(-1), x - (x * cw).sum() / (cw.sum() + 1e-12), atol=1e-12)


@pytest.mark.parametrize("bad", [np.ones(4), np.array([1.0, -1.0, 1.0, 1.0, 1.0]), np.array([1.0, np.inf, 1, 1, 1])])
def test_shares_are_one_finite_nonnegative_number_per_frame(bad: np.ndarray) -> None:
    rng = np.random.default_rng(33)
    with pytest.raises(ValueError, match="shares"):
        common_factor_residual(rng.normal(size=(5, 4, 6)), np.ones((5, 4)), shares=bad)


def test_weighting_the_regressor_by_multiplicity_keeps_copies_from_reading_as_redundancy() -> None:
    """Three copies of one of six independent frames: in the plain mean they dominate every other frame's regressor,
    the others' residuals anti-correlate with them, and the squared reading counts that as redundancy."""
    rng = np.random.default_rng(34)
    F, N, C = 6, 10, 10
    loo, weighted = [], []
    for _ in range(10):
        d, w = rng.normal(size=(F, N, C)), np.abs(rng.normal(size=(F, N))) + 0.5
        dk, wk = np.concatenate([d, np.repeat(d[:1], 3, 0)]), np.concatenate([w, np.repeat(w[:1], 3, 0)])
        for out, arm in ((loo, LOO_SHARED), (weighted, WEIGHTED_SHARED)):
            base = (w / estimate_multiplicity(d, w, redundancy=arm)[:, None]).sum(0).mean()
            out.append((wk / estimate_multiplicity(dk, wk, redundancy=arm)[:, None]).sum(0).mean() / base)
    assert np.mean(loo) < 0.8 and np.mean(weighted) > 0.9


def test_the_weighted_regressor_leaves_independent_frames_independent() -> None:
    rng = np.random.default_rng(35)
    F, N, C = 8, 10, 30
    d, w = rng.normal(size=(F, N, C)), np.abs(rng.normal(size=(F, N))) + 0.5
    r = estimate_multiplicity(d, w, redundancy=WEIGHTED_SHARED)
    assert (1.0 / r).sum() > 0.97 * F


def test_the_weighted_regressor_needs_a_round() -> None:
    with pytest.raises(ValueError, match="rounds"):
        MultiplicityWeightedMean(rounds=0)
