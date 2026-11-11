"""The reduction's Strategies and presets (`epistemetry.panel.reduction`): what its docstring claims, checked exactly on
constructed panels."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.panel import (
    BALANCED,
    LOADING,
    PRECISION,
    R_SQUARED,
    ROBUST,
    UNIFORM,
    FactorWeight,
    Flag,
    AboveScore,
    CoflaggedShare,
    IndependentFrames,
    InterquartileWidth,
    LowerMedian,
    Mean,
    Opinion,
    RawScores,
    Readout,
    Reduction,
    StatedShare,
    TopShare,
    VoteSplit,
    WithinFramePercentile,
    consensus_anomaly,
    frame_reliability,
    merge,
    verdict,
)

_N, _C = 3, 8


def test_r_squared_is_frame_reliability_bit_for_bit() -> None:
    nf = np.random.default_rng(0).uniform(-0.3, 1.3, size=(7, 5))     # past both clips
    np.testing.assert_array_equal(R_SQUARED.weights(nf), frame_reliability(nf))


def test_each_named_weight_is_its_formula() -> None:
    nf = np.random.default_rng(1).uniform(-0.3, 1.3, size=(7, 5))
    r = np.clip(1.0 - nf, 0.0, 1.0)
    np.testing.assert_array_equal(UNIFORM.weights(nf), np.ones_like(nf))
    np.testing.assert_array_equal(LOADING.weights(nf), r)
    np.testing.assert_allclose(PRECISION.weights(nf), r / np.maximum(1.0 - r ** 2, 0.02), rtol=1e-15)
    assert PRECISION.weights(np.zeros(1))[0] == pytest.approx(50.0), "a perfect frame weighs 1 / unique_floor"


def test_the_best_frame_s_share_of_the_weight_rises_through_the_named_weights() -> None:
    """The module docstring's dial: reliabilities 0.98, 0.80, 0.42 give the best frame 33%, 44.5%, 54% and 90%."""
    nf = 1.0 - np.array([0.98, 0.80, 0.42])
    shares = [float(w.weights(nf)[0] / w.weights(nf).sum()) for w in (UNIFORM, LOADING, R_SQUARED, PRECISION)]
    np.testing.assert_allclose(shares, [1 / 3, 0.445, 0.541, 0.901], atol=5e-4)


@pytest.mark.parametrize("kwargs, match", [
    ({"loading_power": -1.0, "unique_power": 0.0, "unique_floor": 0.0}, "loading_power"),
    ({"loading_power": 1.0, "unique_power": float("nan"), "unique_floor": 0.0}, "unique_power"),
    ({"loading_power": 1.0, "unique_power": 0.0, "unique_floor": 1.0}, "unique_floor"),
    ({"loading_power": 1.0, "unique_power": 1.0, "unique_floor": 0.0}, "unique_floor > 0"),
])
def test_a_weight_refuses_what_it_cannot_compute(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FactorWeight(**kwargs)


def test_within_frame_percentile_ranks_each_frame_s_cells_among_its_own() -> None:
    values = np.array([[[0.0, 0.0], [5.0, np.nan]],
                       [[3.0, 1.0], [2.0, 4.0]]])                      # (F=2, N=2, C=2)
    got = WithinFramePercentile().rescale(values)
    np.testing.assert_array_equal(got[0], [[1.5 / 3, 1.5 / 3], [3 / 3, np.nan]])   # ties at their average rank
    np.testing.assert_array_equal(got[1], [[3 / 4, 1 / 4], [2 / 4, 4 / 4]])


def test_within_frame_percentile_commutes_with_concatenating_frames() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(3, _N, _C)), rng.normal(size=(2, _N, _C))
    scale = WithinFramePercentile()
    np.testing.assert_array_equal(scale.rescale(np.concatenate([a, b])),
                                  np.concatenate([scale.rescale(a), scale.rescale(b)]))


def test_mean_is_the_weighted_mean_and_missing_where_nothing_weighs() -> None:
    rng = np.random.default_rng(3)
    values, w = rng.normal(size=(_N, _C, 4)), rng.uniform(size=(_N, 1, 4))
    w[1] = 0.0
    got = Mean().locate(values, w)
    np.testing.assert_allclose(got[[0, 2]], np.average(values[[0, 2]], axis=-1, weights=np.broadcast_to(
        w[[0, 2]], values[[0, 2]].shape)), rtol=1e-14)
    assert np.isnan(got[1]).all()


def _flat(F: int) -> list[np.ndarray]:
    base = np.arange(_N * _C, dtype=float).reshape(_N, _C) / 10.0
    return [base.copy() for _ in range(F)]


def test_on_percentiles_a_unanimous_error_of_unequal_size_is_not_conflict() -> None:
    """Every frame flags cell (1, 4) as its most anomalous, by a different amount. On raw scores the sizes' spread is
    conflict; on percentiles each frame ranks it top, and conflict there is 0."""
    F = 6
    scores = _flat(F)
    for f in range(F):
        scores[f][1, 4] += 10.0 * (f + 1)
    nf = np.zeros((F, _N))
    raw = consensus_anomaly(scores, nf, reduction=Reduction(weight=UNIFORM, readout=Readout(
        scale=RawScores(), location=LowerMedian(), conflict=InterquartileWidth(scale=RawScores()))),
        counting=IndependentFrames())
    pct = consensus_anomaly(scores, nf, reduction=Reduction(weight=UNIFORM, readout=Readout(
        scale=WithinFramePercentile(), location=LowerMedian(),
        conflict=InterquartileWidth(scale=WithinFramePercentile()))), counting=IndependentFrames())
    assert raw.conflict[1, 4] >= 30.0
    assert pct.conflict[1, 4] == 0.0
    assert pct.score[1, 4] == 1.0


def test_on_percentiles_a_split_is_still_conflict() -> None:
    F = 6
    scores = _flat(F)
    for f in range(F // 2):
        scores[f][0, 2] += 100.0
    v = consensus_anomaly(scores, np.zeros((F, _N)), reduction=Reduction(weight=UNIFORM, readout=Readout(
        scale=WithinFramePercentile(), location=LowerMedian(),
        conflict=InterquartileWidth(scale=WithinFramePercentile()))), counting=IndependentFrames())
    assert v.conflict[0, 2] > 0.5


@pytest.mark.parametrize("weight, moves", [(UNIFORM, False), (LOADING, False), (R_SQUARED, True), (PRECISION, True)])
def test_an_artifact_in_the_best_of_three_moves_the_median_only_past_half_the_weight(weight: FactorWeight,
                                                                                     moves: bool) -> None:
    """The dial, exactly: at reliabilities 0.98, 0.80, 0.42 the best frame holds under half the weight under `UNIFORM`
    and `LOADING`, so the other two outvote its artifact; over half under `R_SQUARED` and `PRECISION`, so it decides."""
    scores = _flat(3)
    scores[0][2, 5] += 100.0
    nf = np.repeat((1.0 - np.array([0.98, 0.80, 0.42]))[:, None], _N, axis=1)
    reduction = Reduction(weight=weight, readout=Readout(scale=RawScores(), location=LowerMedian(),
                                                         conflict=InterquartileWidth(scale=RawScores())))
    hit = consensus_anomaly(scores, nf, reduction=reduction, counting=IndependentFrames())
    clean = consensus_anomaly(_flat(3), nf, reduction=reduction, counting=IndependentFrames())
    assert bool(hit.score[2, 5] != clean.score[2, 5]) is moves


@pytest.mark.parametrize("reduction", [
    BALANCED, ROBUST,
    Reduction(weight=R_SQUARED, readout=Readout(scale=WithinFramePercentile(), location=Mean(),
                                                conflict=VoteSplit(flag=TopShare(share=StatedShare(tau=0.1))))),
    Reduction(weight=LOADING, readout=Readout(scale=RawScores(), location=LowerMedian(),
                                              conflict=VoteSplit(flag=TopShare(share=CoflaggedShare(power=1.0))))),
    Reduction(weight=LOADING, readout=Readout(scale=RawScores(), location=LowerMedian(),
                                              conflict=VoteSplit(flag=AboveScore(cut=1.0)))),
])
def test_a_stored_and_merged_opinion_reads_back_as_the_panel_would(reduction: Reduction) -> None:
    """`verdict` on two Opinions merged equals `consensus_anomaly` on all their frames at once, exactly, on every scale
    and location: a frame's percentiles are its own, so they survive the merge."""
    rng = np.random.default_rng(4)
    scores = [rng.normal(size=(_N, _C)) for _ in range(5)]
    nf = rng.uniform(0.0, 0.8, size=(5, _N))
    w = reduction.weight.weights(nf)
    a = Opinion.from_fiber(scores[:3], w[:3], multiplicity=np.ones(3))
    b = Opinion.from_fiber(scores[3:], w[3:], multiplicity=np.ones(2))
    assert verdict(merge(a, b), readout=reduction.readout) == consensus_anomaly(
        scores, nf, reduction=reduction, counting=IndependentFrames())


def _vote(tau: float) -> VoteSplit:
    return VoteSplit(flag=TopShare(share=StatedShare(tau=tau)))


@pytest.mark.parametrize("flag", [TopShare(share=StatedShare(tau=0.1)), AboveScore(cut=1.0)])
def test_a_vote_split_reads_a_unanimous_error_and_a_clean_blip_as_agreement_and_a_split_as_conflict(flag: Flag) -> None:
    """The three cells conflict must tell apart, on six frames whose clean scores are mostly exact zeros, as
    `two_way_spike`'s are: a unanimous error of unequal sizes, a clean cell one frame scores slightly above 0, and an
    even split. The vote reads 0, 0 and 1 under either flag; the percentiles' inter-quartile width reads the clean
    blip as conflict."""
    F = 6
    scores = [np.zeros((_N, _C)) for _ in range(F)]
    for f in range(F):
        scores[f][1, 4] = 10.0 * (f + 1)              # unanimous, unequal
        scores[f][2, 7] = 0.5                         # every frame's second cell, so the blip below is no frame's top
        if f < F // 2:
            scores[f][0, 2] = 50.0                    # split
    scores[0][2, 1] = 0.01                            # the clean blip, frame 0 only
    vote = consensus_anomaly(scores, np.zeros((F, _N)), reduction=Reduction(weight=UNIFORM, readout=Readout(
        scale=RawScores(), location=LowerMedian(), conflict=VoteSplit(flag=flag))), counting=IndependentFrames())
    pct = consensus_anomaly(scores, np.zeros((F, _N)), reduction=Reduction(weight=UNIFORM, readout=Readout(
        scale=RawScores(), location=LowerMedian(), conflict=InterquartileWidth(scale=WithinFramePercentile()))),
        counting=IndependentFrames())
    assert vote.conflict[1, 4] == 0.0 and vote.conflict[2, 1] == 0.0 and vote.conflict[0, 2] == 1.0
    assert pct.conflict[2, 1] > 0.0


def test_a_vote_split_weighs_each_vote_and_is_missing_where_nothing_weighs() -> None:
    """Two frames flag a cell and one does not: p is the flaggers' share of the weight, the conflict 4 p (1 - p)."""
    values = np.zeros((3, 2, 4))
    values[:2, 0, 0] = 1.0
    w = np.array([[1.0, 0.0], [2.0, 0.0], [5.0, 0.0]])
    got = _vote(0.2).conflict(values, w)
    p = 3.0 / 8.0
    assert got[0, 0] == pytest.approx(4 * p * (1 - p), rel=1e-15)
    assert np.isnan(got[1]).all()


def test_a_frame_s_flags_above_a_score_are_its_own_whatever_the_other_frames_score() -> None:
    """`AboveScore` flags a frame's cells from its own scores alone: the frames that carry an error flag it the same
    whether the rest carry it too (a unanimous panel) or not (a split one). Missing cells are never flagged."""
    rng = np.random.default_rng(13)
    F = 4
    clean = np.abs(rng.normal(size=(F, _N, _C))) * (rng.uniform(size=(F, _N, _C)) > 0.6)
    unanimous, split = clean.copy(), clean.copy()
    unanimous[:, 0, :3] += 5.0
    split[:2, 0, :3] += 5.0
    split[0, 2, 5] = np.nan
    w = rng.uniform(0.5, 1.0, size=(F, _N))
    flag = AboveScore(cut=1.0)
    np.testing.assert_array_equal(flag.flags(unanimous, w)[:2, :2], flag.flags(split, w)[:2, :2])
    np.testing.assert_array_equal(flag.flags(split, w), np.nan_to_num(split, nan=-np.inf) > 1.0)
    assert not flag.flags(split, w)[0, 2, 5]


def test_a_score_cut_refuses_what_is_not_a_score() -> None:
    for cut in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="cut"):
            AboveScore(cut=cut)


def test_a_stated_share_refuses_what_is_not_a_share() -> None:
    for tau in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError, match="tau"):
            StatedShare(tau=tau)


@pytest.mark.parametrize("shared", [5, 12, 30])
def test_the_coflagged_share_finds_the_share_the_frames_flag_together(shared: int) -> None:
    """Four frames rank the same `shared` of 400 cells on top, in their own orders, and the rest independently at
    random: the covariance of their top-τ flags peaks at τ = shared / 400."""
    rng = np.random.default_rng(shared)
    M, F = 400, 4
    U = np.empty((F, M))
    for f in range(F):
        U[f, :shared] = (M - shared + 1 + rng.permutation(shared)) / M
        U[f, shared:] = (1 + rng.permutation(M - shared)) / M
    assert CoflaggedShare(power=1.0).share(U, np.ones((F, 3))) == pytest.approx(shared / M, abs=2 / M)


def test_the_coflagged_share_needs_two_frames_that_weigh_together() -> None:
    with pytest.raises(ValueError, match="two frames"):
        CoflaggedShare(power=1.0).share(np.full((1, 10), 0.5), np.ones((1, 2)))
    with pytest.raises(ValueError, match="weigh together"):
        CoflaggedShare(power=1.0).share(np.full((2, 10), 0.5), np.array([[1.0, 0.0], [0.0, 1.0]]))


def test_a_vote_split_with_one_weighing_frame_per_cell_is_unanimous_without_asking_its_share() -> None:
    """A panel where no cell has two frames that weigh (a fit that leaves one instrument identified) has no conflict
    under any τ, so `CoflaggedShare`, which needs two frames weighing together, is never asked."""
    values = np.random.default_rng(5).normal(size=(3, _N, _C))
    w = np.zeros((3, _N))
    w[0] = 1.0
    w[1, 0] = 0.0
    got = VoteSplit(flag=TopShare(share=CoflaggedShare(power=1.0))).conflict(values, w)
    np.testing.assert_array_equal(got, np.zeros((_N, _C)))


def test_the_coflagged_share_is_free_of_the_weights_scale_however_small() -> None:
    """Weights of 1e-186 (a fit whose loadings collapsed) give the share that weights of 1 do: their products
    underflow, so the share reads them relative to the largest."""
    rng = np.random.default_rng(6)
    U = rng.uniform(size=(4, 200))
    U[:, :10] += 1.0
    U /= U.max(1, keepdims=True)
    w = rng.uniform(0.5, 1.0, size=(4, 5))
    assert CoflaggedShare(power=1.0).share(U, w * 1e-186) == CoflaggedShare(power=1.0).share(U, w)


def test_the_coflagged_share_s_power_raises_the_share_it_finds() -> None:
    rng = np.random.default_rng(12)
    M, F, shared = 400, 4, 16
    U = np.empty((F, M))
    for f in range(F):
        U[f, :shared] = (M - shared + 1 + rng.permutation(shared)) / M
        U[f, shared:] = (1 + rng.permutation(M - shared)) / M
    share = CoflaggedShare(power=1.0).share(U, np.ones((F, 2)))
    assert CoflaggedShare(power=0.5).share(U, np.ones((F, 2))) == pytest.approx(share ** 0.5, rel=1e-15)
    for power in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="power"):
            CoflaggedShare(power=power)
