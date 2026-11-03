"""Tests for epistemetry.panel.residual -- GENERATOR 1 (the residual field + its functionals), relocated
VERBATIM from two consumer repo sources (Task 1.4 of
a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo):
consumer/scorer.py (EmbedderScorer, AnomalyResult, stack_matrices, row_discrepancy,
fit_psd_lowrank, relational_anomaly, coembedding_em, anomaly_from_stack) and
consumer/relational.py (weighted_pearson_rows, two_way_spike -- now LOCAL to residual.py).

Following Task 1.2/1.3's precedent, epistemetry is a STANDALONE repo: this file deliberately does
NOT import `consumer` anywhere in its required (non-skippable) tests -- that would couple the
two repos and break at the Task-1.12 flip, when the consumer's own copies of these functions are
deleted. Instead every `expected` literal below is FROZEN, captured from consumer.scorer /
consumer.relational's real functions -- the SOURCE OF TRUTH -- on the exact fixed inputs given
in the same test, via a throwaway (uncommitted) script equivalent to:

    import numpy as np
    from consumer.relational import weighted_pearson_rows, two_way_spike
    from consumer.scorer import (
        EmbedderScorer, row_discrepancy, relational_anomaly, anomaly_from_stack, coembedding_em,
    )

    # -- weighted_pearson_rows --
    Dr = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.0, 2.0, 2.0], [1.0, 3.0, 2.0]])
    db = np.array([10.0, 20.0, 40.0]); w = np.array([1.0, 2.0, 1.0])
    print(weighted_pearson_rows(Dr, db, w).tolist())

    # -- two_way_spike --
    disc = np.array([[0.10, 0.12, 0.11, 0.13], [0.09, 0.11, 0.10, 0.12],
                      [0.11, 0.10, 0.12, 0.90], [0.12, 0.13, 0.11, 0.10]])
    print(two_way_spike(disc).tolist())

    # -- row_discrepancy --
    consensus = np.array([[1.0, 0.5, 0.2, 0.1], [0.5, 1.0, 0.3, 0.2],
                           [0.2, 0.3, 1.0, 0.4], [0.1, 0.2, 0.4, 1.0]])
    frame_bad = np.array([[1.0, -0.4, 0.9, 0.0], [-0.4, 1.0, 0.05, 0.6],
                           [0.9, 0.05, 1.0, -0.2], [0.0, 0.6, -0.2, 1.0]])
    matrices = np.stack([consensus.copy(), frame_bad])
    print(row_discrepancy(matrices, consensus).tolist())

    # -- end-to-end: relational_anomaly / anomaly_from_stack / coembedding_em --
    def _frame(C, d, seed):
        rng = np.random.default_rng(seed)
        V = rng.standard_normal((C, d))
        return V / np.linalg.norm(V, axis=1, keepdims=True)
    base = _frame(6, 5, seed=1)
    scorers = [EmbedderScorer(f"L{i}", base + 0.01 * _frame(6, 5, seed=i + 10)) for i in range(4)]
    bad = base.copy(); bad[0] = _frame(6, 5, seed=99)[0]
    scorers.append(EmbedderScorer("BAD", bad))
    r = relational_anomaly(scorers)
    print(r.score.tolist(), r.discrepancy.tolist(), r.noise_floor.tolist(), r.reliability.tolist(),
          r.consensus.tolist())
    G = np.stack([s.emb for s in scorers])
    print(anomaly_from_stack(G).score.tolist())
    print(coembedding_em(scorers, iters=0).score.tolist())               # the corner
    em2 = coembedding_em(scorers, rank=3, iters=2)                       # exercises fit_psd_lowrank
    print(em2.score.tolist(), em2.consensus.tolist())

which printed (numpy 1.26.4) the literals embedded in the tests below.

Comparisons are exact (np.testing.assert_array_equal, atol=0): identical numpy ops on identical
inputs are bit-reproducible on the same numpy version/hardware, so any drift from a byte-identical
copy shows up immediately -- this is the golden per-cell gate the injection AUCs depend on.
"""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.panel.residual import (
    loo_median,
    row_discrepancy_loo,
    AnomalyResult,
    EmbedderScorer,
    anomaly_from_stack,
    coembedding_em,
    fit_psd_lowrank,
    relational_anomaly,
    row_discrepancy,
    stack_matrices,
    two_way_spike,
    weighted_pearson_rows,
)
from epistemetry.panel.scope import AUDITING

from tests._frozen import assert_frozen_array

# ---------------------------------------------------------------------------------------------
# weighted_pearson_rows
# ---------------------------------------------------------------------------------------------

_WPR_DR = np.array(
    [
        [1.0, 2.0, 3.0],   # perfectly co-trending with db
        [3.0, 2.0, 1.0],   # perfectly counter-trending with db (reverse of row 0)
        [2.0, 2.0, 2.0],   # zero-variance row -> corr must be exactly 0 (the +1e-12 guard), not NaN
        [1.0, 3.0, 2.0],   # a partial / non-degenerate correlation
    ]
)
_WPR_DB = np.array([10.0, 20.0, 40.0])
_WPR_W = np.array([1.0, 2.0, 1.0])


def test_weighted_pearson_rows_matches_translation():
    # captured: consumer.relational.weighted_pearson_rows(_WPR_DR, _WPR_DB, _WPR_W)
    expected = np.array([0.973328526784567, -0.973328526784567, 0.0, 0.20751433915982112])
    np.testing.assert_array_equal(weighted_pearson_rows(_WPR_DR, _WPR_DB, _WPR_W), expected)
    # rows 0/1 are exact mirror images of each other (reversed order) -> exact-negation sanity check
    result = weighted_pearson_rows(_WPR_DR, _WPR_DB, _WPR_W)
    assert result[0] == -result[1]


# ---------------------------------------------------------------------------------------------
# two_way_spike
# ---------------------------------------------------------------------------------------------

_TWS_DISC = np.array(
    [
        [0.10, 0.12, 0.11, 0.13],
        [0.09, 0.11, 0.10, 0.12],
        [0.11, 0.10, 0.12, 0.90],   # (2,3) is an outlier on BOTH margins
        [0.12, 0.13, 0.11, 0.10],
    ]
)


def test_two_way_spike_matches_translation():
    # captured: consumer.relational.two_way_spike(_TWS_DISC)
    expected = np.array(
        [
            [0.0, 0.33724537973829805, 0.0, 0.4769369898735656],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.6744907594765956, 42.95523054823285],
            [0.5841261323245913, 1.0117361392148942, 0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(two_way_spike(_TWS_DISC), expected)
    # the conjunctive two-margin outlier dwarfs every other cell (the reliability score's whole point)
    assert np.unravel_index(np.argmax(two_way_spike(_TWS_DISC)), _TWS_DISC.shape) == (2, 3)


# -------------------------------------------------------------------------------------------
# Rank-polymorphism (batch over leading axes), P2.1-style: two_way_spike(disc) for disc:(...,F,C)
# must equal looping the un-batched function over each leading (panel) index, atol=0.
# -------------------------------------------------------------------------------------------


def _floor_triggering_panel(rng, scale, const, shape=(4, 6), deg_row=0, deg_col=3):
    """A (F,C) disc panel at a given overall SCALE, with one near-constant row and one
    near-constant column: tiny (scale*1e-6) jitter, not exactly constant, so that row's/column's
    own MAD is ~0 -- far below the panel's relative floor, so robust_z's `np.maximum(mad, floor)`
    picks `floor` there -- while the residuals themselves are still nonzero, so the OUTPUT is
    actually sensitive to which floor value (per-panel vs pooled-global) gets used."""
    p = const + scale * rng.standard_normal(shape)
    p[deg_row, :] = const + (scale * 1e-6) * rng.standard_normal(shape[1])
    p[:, deg_col] = const + (scale * 1e-6) * rng.standard_normal(shape[0])
    return p


def test_two_way_spike_batch_equals_loop():
    """Regression test for `floor_axis=(-2,-1)` (moments.py::robust_z / this repo's f32e809): the
    degenerate-cell floor must be computed PER PANEL, not pooled across the whole batch, or one
    panel's scale leaks into another's floor. A fixture of plain rng.standard_normal panels never
    drives any row/column MAD below the floor at all, so the floor branch never fires and this
    test can't tell floor_axis=(-2,-1) apart from the old buggy global flatten (floor_axis=None) --
    it would still pass even if that bug were reintroduced. This fixture instead builds panels
    that (a) actually trigger the floor branch (a near-constant row + column per panel) and (b)
    differ in overall SCALE across panels, so a globally-pooled floor lands somewhere between the
    panels' true per-panel floors -- different from either -- giving the assertion real teeth."""
    rng = np.random.default_rng(1)
    discs = [
        _floor_triggering_panel(rng, scale=0.01, const=0.1),
        _floor_triggering_panel(rng, scale=5.0, const=50.0),
        _floor_triggering_panel(rng, scale=0.2, const=-3.0),
    ]
    batched = two_way_spike(np.stack(discs))
    for b, disc in enumerate(discs):
        np.testing.assert_array_equal(batched[b], two_way_spike(disc))


# ---------------------------------------------------------------------------------------------
# row_discrepancy
# ---------------------------------------------------------------------------------------------

_RD_CONSENSUS = np.array(
    [
        [1.0, 0.5, 0.2, 0.1],
        [0.5, 1.0, 0.3, 0.2],
        [0.2, 0.3, 1.0, 0.4],
        [0.1, 0.2, 0.4, 1.0],
    ]
)
_RD_FRAME_BAD = np.array(
    [
        [1.0, -0.4, 0.9, 0.0],
        [-0.4, 1.0, 0.05, 0.6],
        [0.9, 0.05, 1.0, -0.2],
        [0.0, 0.6, -0.2, 1.0],
    ]
)
_RD_MATRICES = np.stack([_RD_CONSENSUS.copy(), _RD_FRAME_BAD])


def test_row_discrepancy_matches_translation():
    # captured: consumer.scorer.row_discrepancy(_RD_MATRICES, _RD_CONSENSUS)
    expected = np.array(
        [
            [6.922660222841159e-10, 2.054569181453303e-09, 1.3121999598020295e-08, 2.449999980669304e-09],
            [1.7840985483507907, 1.9722630325176902, 1.9458698782455188, 1.6831300497106438],
        ]
    )
    np.testing.assert_array_equal(row_discrepancy(_RD_MATRICES, _RD_CONSENSUS), expected)


# -------------------------------------------------------------------------------------------
# Rank-polymorphism (batch over leading axes), P2.1-style: row_discrepancy(matrices, consensus)
# for matrices:(...,F,C,C) consensus:(...,C,C) must equal looping the un-batched function over
# each leading (panel) index, atol=0.
# -------------------------------------------------------------------------------------------


def _rand_panel(rng, F=4, C=6, d=5):
    G = rng.standard_normal((F, C, d)).astype("float64")
    G /= np.linalg.norm(G, axis=-1, keepdims=True)          # L2-normalized rows
    return np.stack([g @ g.T for g in G])                    # (F,C,C) kernels


def test_row_discrepancy_batch_equals_loop_over_panels():
    rng = np.random.default_rng(0)
    panels = [_rand_panel(rng) for _ in range(3)]            # 3 panels, each (F,C,C)
    cons = [np.median(M, axis=0) for M in panels]
    batched = row_discrepancy(np.stack(panels), np.stack(cons))   # (3,F,C)
    for b, (M, c) in enumerate(zip(panels, cons)):
        np.testing.assert_array_equal(batched[b], row_discrepancy(M, c))   # atol=0


# ---------------------------------------------------------------------------------------------
# End-to-end: EmbedderScorer + relational_anomaly + anomaly_from_stack + coembedding_em
# (Fixture mirrors consumer/tests/test_scorer.py's own `_frame` RNG-fixture convention for
# EmbedderScorer inputs -- np.random.default_rng's PCG64 stream is a documented-stable bit
# sequence, so reconstructing it here at test time is exactly as reproducible as a literal array.)
# ---------------------------------------------------------------------------------------------


def _frame(C, d, seed):
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((C, d))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def _build_scorers():
    # 4 frames agreeing on a shared (noisy) geometry + 1 frame ("BAD") with concept 0 corrupted.
    base = _frame(6, 5, seed=1)
    scorers = [EmbedderScorer(frame=f"L{i}", emb=base + 0.01 * _frame(6, 5, seed=i + 10)) for i in range(4)]
    bad = base.copy()
    bad[0] = _frame(6, 5, seed=99)[0]
    scorers.append(EmbedderScorer(frame="BAD", emb=bad))
    return scorers


_EXPECTED_SCORE = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.9482971907613584],
        [0.0, 0.5286428224017454, 0.0, 0.0, 0.0, 0.0],
        [0.23170184576040942, 0.0, 0.0, 0.0, 0.0, 0.9666667369820429],
        [0.9820891474309484, 0.2105986143641446, 0.0, 74.9544565187512, 0.0, 0.0],
    ])
_EXPECTED_DISCREPANCY = np.array([
        [0.9950097047745923, 0.9892090951341912, 2.5453965191157835e-07, 0.0003063373348856091, 2.6614355697063274e-07, 0.9152875328452789],
        [0.9949246764069024, 0.9892172221222001, 2.4650519510616142e-05, 0.0001122405451320363, 2.34077258687293e-07, 0.9368429908807548],
        [0.9949577605589259, 0.9895640502298969, 2.5649569730945565e-05, 0.00017750134885929914, 3.3399930332578265e-07, 0.9085736703097712],
        [0.9950452474996901, 0.9893877992999751, 2.805335268052378e-05, 0.00023947242953992198, 1.93890848709799e-07, 0.9375825931981701],
        [1.0024198302223755, 0.9898479117633898, 2.819265771913937e-05, 1.999978486283867, 4.843509502361343e-06, 0.9180692483772744],
    ])
_EXPECTED_NOISE_FLOOR = np.array([0.45779693509008224, 0.46847761571294344, 0.45437558582931525, 0.468911032813855, 0.9539585800703321])
_EXPECTED_RELIABILITY = np.array([0.2939841635977085, 0.28251604499819744, 0.2977060013391029, 0.28205549106684613, 0.002119812349140023])
_EXPECTED_NOISE_FLOOR_INCL = np.array([0.467140593656351, 0.46725711231480554, 0.466123355112908, 0.46776072011454195, 0.964530941581052])
_EXPECTED_CONSENSUS = np.array(
    [
        [1.0000000000000002, -0.15873481809889523, -0.009580458060418429, 0.4700134006840445,
         -0.6076795574665168, -0.2785849361294093],
        [-0.15873481809889523, 0.9935815039003795, -0.8485206657456145, -0.2628005555815103,
         0.1489838583733409, -0.4241739586786595],
        [-0.009580458060418429, -0.8485206657456145, 1.0000000000000004, 0.4555898121448813,
         0.01473137990374264, 0.009941478920816989],
        [0.4700134006840445, -0.2628005555815103, 0.4555898121448813, 0.9999999999999999,
         -0.14410899990447928, -0.5936060692532577],
        [-0.6076795574665168, 0.1489838583733409, 0.01473137990374264, -0.14410899990447928,
         1.0057917946479797, -0.1418800879463696],
        [-0.2785849361294093, -0.4241739586786595, 0.009941478920816989, -0.5936060692532577,
         -0.1418800879463696, 1.0066111142211462],
    ]
)


def test_relational_anomaly_matches_frozen_end_to_end():
    # Frozen regression literals, REFRESHED when the leave-one-out consensus became the default:
    # `discrepancy`/`noise_floor`/`reliability`/`score` are now measured against each frame's
    # consensus of the OTHERS. `_EXPECTED_CONSENSUS` is unchanged -- it is still the self-inclusive
    # entrywise median, which is what `AnomalyResult.consensus` reports.
    r = relational_anomaly(_build_scorers(), scope=AUDITING)
    assert isinstance(r, AnomalyResult)
    np.testing.assert_array_equal(r.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(r.discrepancy, _EXPECTED_DISCREPANCY)
    np.testing.assert_array_equal(r.noise_floor, _EXPECTED_NOISE_FLOOR)
    np.testing.assert_array_equal(r.reliability, _EXPECTED_RELIABILITY)
    np.testing.assert_array_equal(r.consensus, _EXPECTED_CONSENSUS)
    np.testing.assert_array_equal(r.noise_floor_incl, _EXPECTED_NOISE_FLOOR_INCL)
    np.testing.assert_array_equal(r.identification_gap,
                                  _EXPECTED_NOISE_FLOOR - _EXPECTED_NOISE_FLOOR_INCL)


def test_anomaly_from_stack_matches_frozen():
    # Same frozen literals as relational_anomaly: anomaly_from_stack is the pre-stacked entry point.
    scorers = _build_scorers()
    G = np.stack([s.emb for s in scorers])
    r = anomaly_from_stack(G, scope=AUDITING)
    np.testing.assert_array_equal(r.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(r.discrepancy, _EXPECTED_DISCREPANCY)


def test_coembedding_em_iters0_matches_frozen_corner():
    # `iters=0` IS the corner and must stay bit-identical to relational_anomaly(scorers) --
    # including its LOO consensus, which is why coembedding_em delegates rather than recomputing.
    scorers = _build_scorers()
    em0 = coembedding_em(scorers, rank=40, iters=0, scope=AUDITING)
    np.testing.assert_array_equal(em0.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(em0.score, relational_anomaly(scorers, scope=AUDITING).score)   # the corner, live


def test_coembedding_em_iters_gt0_matches_frozen():
    # exercises fit_psd_lowrank (the M-step helper coembedding_em needs but the task brief doesn't
    # separately name -- pulled in because coembedding_em calls it directly; see residual.py's
    # module docstring + kc-task-1.4-report.md for the dependency-graph note).
    # captured: consumer.scorer.coembedding_em(scorers, rank=3, iters=2)
    scorers = _build_scorers()
    em2 = coembedding_em(scorers, rank=3, iters=2, scope=AUDITING)
    expected_score = np.array(
        [
            [0.0, 0.0, 0.0, 0.3834770923046202, 0.0, 0.0],
            [0.0, 0.0, 0.16001600311316658, 0.0, 0.0, 0.0],
            [0.0, 28.246757763885714, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 41.47359796579573],
            [2127.2593404048253, 0.041161702017626346, 0.0, 91.29565979278028, 0.0, 0.0],
        ]
    )
    expected_consensus = np.array(
        [
            [0.8601325729928497, -0.10453870461960633, 0.027866584660792296, 0.5240660011450012,
             -0.7400871849689353, -0.2918521581748321],
            [-0.10453870461960633, 0.973296344112349, -0.86647472466747, -0.2761730033660953,
             0.20143662374321258, -0.4125108703464782],
            [0.027866584660792296, -0.86647472466747, 0.9480558469262507, 0.5083582437542504,
             0.07172440215678844, 0.061174740661850135],
            [0.5240660011450012, -0.2761730033660953, 0.5083582437542504, 0.8921988645411898,
             -0.13275752552421086, -0.6596025531290499],
            [-0.7400871849689353, 0.20143662374321258, 0.07172440215678844, -0.13275752552421086,
             0.8732229235066004, -0.1795424315104465],
            [-0.2918521581748321, -0.4125108703464782, 0.061174740661850135, -0.6596025531290499,
             -0.1795424315104465, 0.9495506098299682],
        ]
    )
    assert_frozen_array(em2.score, expected_score)
    assert_frozen_array(em2.consensus, expected_consensus)


# -------------------------------------------------------------------------------------------
# Rank-polymorphism (batch over leading axes), P2.1-style: relational_anomaly gains an ndarray
# overload (a pre-stacked (...,F,C,C) of kernel matrices, batched or single-panel) alongside the
# original list[EmbedderScorer] path. Two properties: (a) the ndarray path batched == the ndarray
# path looped over panels, atol=0; (b) the ndarray overload must not perturb the pre-existing list
# path -- relational_anomaly(scorers) == relational_anomaly(stack_matrices(scorers)) atol=0, since
# stack_matrices(scorers) IS the ndarray the list path builds internally before this change.
# -------------------------------------------------------------------------------------------


def test_relational_anomaly_batch_equals_loop_and_matches_list_path():
    rng = np.random.default_rng(2)
    panels = [_rand_panel(rng) for _ in range(3)]
    r_batch = relational_anomaly(np.stack(panels), scope=AUDITING)          # ndarray path, batched
    for b, M in enumerate(panels):
        r_single = relational_anomaly(M, scope=AUDITING)                    # ndarray path, single
        np.testing.assert_array_equal(r_batch.score[b], r_single.score)
        np.testing.assert_array_equal(r_batch.discrepancy[b], r_single.discrepancy)
        np.testing.assert_array_equal(r_batch.noise_floor[b], r_single.noise_floor)
        np.testing.assert_array_equal(r_batch.reliability[b], r_single.reliability)
        np.testing.assert_array_equal(r_batch.consensus[b], r_single.consensus)
    # list path (current API) still byte-identical to the single-ndarray path: build real
    # EmbedderScorers from L2-normalized (C,d) embeddings (mirrors _build_scorers/_frame above)
    # and compare against feeding their pre-stacked matrix ndarray straight to the same function.
    scorers = [EmbedderScorer(frame=str(f), emb=_frame(6, 5, seed=f)) for f in range(4)]
    np.testing.assert_array_equal(
        relational_anomaly(scorers, scope=AUDITING).score,
        relational_anomaly(stack_matrices(scorers), scope=AUDITING).score)


# ---------------------------------------------------------------------------------------------
# EmbedderScorer / AnomalyResult / stack_matrices -- structural + validation behavior. These are
# NOT anti-tautology numeric captures (there is no "expected value" to freeze for "raises
# ValueError" / "is symmetric"); they exercise real control flow in the relocated code directly,
# mirroring consumer/tests/test_scorer.py's own coverage of these same classes.
# ---------------------------------------------------------------------------------------------


def test_embedder_scorer_matrix_is_symmetric_cosine_kernel():
    s = EmbedderScorer(frame="xho_Latn", emb=_frame(12, 8, seed=0))
    M = s.matrix()
    assert M.shape == (12, 12)
    assert np.allclose(M, M.T)
    assert np.allclose(np.diag(M), 1.0, atol=1e-6)


def test_embedder_scorer_rejects_unnormalized_rows():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        EmbedderScorer(frame="L", emb=rng.standard_normal((12, 8)) * 10)


def test_embedder_scorer_rejects_non_2d():
    with pytest.raises(ValueError):
        EmbedderScorer(frame="L", emb=np.ones(8))


# -------------------------------------------------------------------------------------------
# `==` must be content equality (P2.2 ndarray-dataclass eq footgun): the dataclass-DEFAULT
# field-tuple `==` raises on the ndarray `emb` field. Mirrors epistemetry.panel.opinion.Opinion.__eq__
# (isinstance guard + np.array_equal per ndarray field, plain `==` per scalar field). Compatible
# with EmbedderScorer's `slots=True` -- a custom __eq__ is just another class-body method.
# -------------------------------------------------------------------------------------------


def test_embedder_scorer_eq_equal_content_distinct_instances():
    def _make():
        return EmbedderScorer(frame="L0", emb=_frame(4, 3, seed=7), provenance="golden")
    a, b = _make(), _make()
    assert a is not b
    assert a == b


def test_embedder_scorer_eq_detects_differences():
    a = EmbedderScorer(frame="L0", emb=_frame(4, 3, seed=7))
    diff_emb = EmbedderScorer(frame="L0", emb=_frame(4, 3, seed=8))
    diff_frame = EmbedderScorer(frame="L1", emb=_frame(4, 3, seed=7))
    diff_provenance = EmbedderScorer(frame="L0", emb=_frame(4, 3, seed=7), provenance="forward:x")
    assert a != diff_emb
    assert a != diff_frame
    assert a != diff_provenance


def test_embedder_scorer_eq_against_non_embedder_scorer_is_false_not_raise():
    a = EmbedderScorer(frame="L0", emb=_frame(4, 3, seed=7))
    assert (a == "not a scorer") is False


def test_stack_matrices_shape_and_values():
    scorers = [EmbedderScorer(frame=str(i), emb=_frame(5, 4, seed=i)) for i in range(3)]
    stacked = stack_matrices(scorers)
    assert stacked.shape == (3, 5, 5)
    for i, s in enumerate(scorers):
        np.testing.assert_array_equal(stacked[i], s.matrix())


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("discrepancy", np.zeros((3, 5))),     # must match score's (F,C)
        ("noise_floor", np.zeros(3)),          # must be (F,)
        ("reliability", np.zeros(3)),          # must be (F,)
        ("consensus", np.zeros((5, 5))),       # must be (C,C)
        ("noise_floor_incl", np.zeros(3)),     # must be (F,)
    ],
)
def test_anomaly_result_post_init_validates_shapes(field, bad_value):
    F, C = 2, 4
    kwargs = dict(
        score=np.zeros((F, C)),
        discrepancy=np.zeros((F, C)),
        noise_floor=np.zeros(F),
        reliability=np.zeros(F),
        consensus=np.zeros((C, C)),
        noise_floor_incl=np.zeros(F),
    )
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        AnomalyResult(**kwargs)


# -------------------------------------------------------------------------------------------
# `==` must be content equality (P2.2 ndarray-dataclass eq footgun): the dataclass-DEFAULT
# field-tuple `==` raises on AnomalyResult's ndarray fields. Mirrors
# epistemetry.panel.opinion.Opinion.__eq__ (isinstance guard + np.array_equal per field).
# -------------------------------------------------------------------------------------------

_AR_KWARGS = dict(
    score=np.array([[1.0, 2.0], [3.0, 4.0]]),
    discrepancy=np.array([[0.1, 0.2], [0.3, 0.4]]),
    noise_floor=np.array([0.5, 0.6]),
    reliability=np.array([0.7, 0.8]),
    consensus=np.array([[1.0, 0.0], [0.0, 1.0]]),
    noise_floor_incl=np.array([0.45, 0.55]),
)


def test_anomaly_result_eq_equal_content_distinct_instances():
    def _make():
        return AnomalyResult(**{k: v.copy() for k, v in _AR_KWARGS.items()})
    a, b = _make(), _make()
    assert a is not b
    assert a == b


def test_anomaly_result_eq_detects_differences():
    a = AnomalyResult(**{k: v.copy() for k, v in _AR_KWARGS.items()})
    for field in _AR_KWARGS:                                      # per-field: a future __eq__ that
        perturbed = {k: v.copy() for k, v in _AR_KWARGS.items()}  # silently drops a field is caught
        perturbed[field] = perturbed[field] + 1.0
        assert a != AnomalyResult(**perturbed), f"eq must detect a difference in {field}"


def test_anomaly_result_eq_against_non_anomaly_result_is_false_not_raise():
    a = AnomalyResult(**{k: v.copy() for k, v in _AR_KWARGS.items()})
    assert (a == "not a result") is False


def test_fit_psd_lowrank_is_psd_and_matches_full_rank_reconstruction():
    """fit_psd_lowrank's contract (used internally by coembedding_em): a symmetric PSD matrix,
    reconstructed at full rank, must recover the (symmetrized) input exactly."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((5, 5))
    kernel = A @ A.T  # already PSD, symmetric
    out = fit_psd_lowrank(kernel, rank=5)
    np.testing.assert_allclose(out, kernel, atol=1e-10)
    eigvals = np.linalg.eigvalsh(out)
    assert (eigvals >= -1e-10).all()


# =================================================================================================
# The leave-one-out consensus (default since the LOO re-bless) and the identification gap
# =================================================================================================


@pytest.mark.parametrize("shape", [(5, 7, 7), (2, 5, 7, 7), (3, 2, 5, 6, 6)])
def test_loo_median_exact_against_brute_force(shape):
    """The O(1)-per-frame order-statistic trick must equal the O(F) `np.delete` recomputation
    EXACTLY -- it is an identity, not an approximation, so atol=0 is the right gate here."""
    rng = np.random.default_rng(0)
    for F in range(2, 16):
        dims = list(shape); dims[-3] = F
        M = rng.standard_normal(dims)
        brute = np.stack([np.median(np.delete(M, f, axis=-3), axis=-3) for f in range(F)], axis=-3)
        np.testing.assert_array_equal(loo_median(M), brute)


def test_loo_median_raises_below_two_frames():
    """Leaving one out of one frame leaves an empty median -- no default, raise."""
    with pytest.raises(ValueError, match="at least 2"):
        loo_median(np.zeros((1, 3, 3)))


def test_row_discrepancy_loo_equals_per_frame_shared_reference():
    """`row_discrepancy_loo` moves the frame axis into the batch position to give each frame its
    own reference. That reshaping must not change the arithmetic: scoring frames one at a time
    through the shared-reference `row_discrepancy` against the same LOO consensus agrees to
    float-reassociation only (the two paths sum in a different order, hence rtol not atol=0)."""
    rng = np.random.default_rng(1)
    E = rng.standard_normal((5, 9, 12))
    E /= np.linalg.norm(E, axis=-1, keepdims=True)
    M = E @ np.swapaxes(E, -1, -2)
    cons = loo_median(M, axis=-3)
    brute = np.stack([row_discrepancy(M[f:f + 1], cons[f])[0] for f in range(5)])
    np.testing.assert_allclose(row_discrepancy_loo(M), brute, rtol=1e-12, atol=0)


def test_noise_floor_is_the_median_of_its_own_discrepancy():
    """The invariant a reader assumes, and the reason LOO could not be applied to `noise_floor`
    alone: the reported floor must be the median of the reported discrepancy, both leave-one-out."""
    r = relational_anomaly(_build_scorers(), scope=AUDITING)
    np.testing.assert_array_equal(r.noise_floor, np.median(r.discrepancy, axis=-1))


def test_caller_supplied_consensus_has_no_frame_to_leave_out():
    """A caller-supplied reference is external to the panel by construction (a translator's forward
    kernels against the GOLDEN consensus), so no frame is in it and the LOO and self-inclusive
    paths must coincide -- `identification_gap` is exactly zero, not merely small."""
    scorers = _build_scorers()
    external = np.median(stack_matrices(_build_scorers()[:3]), axis=0)
    r = relational_anomaly(scorers, consensus=external, scope=AUDITING)
    np.testing.assert_array_equal(r.noise_floor, r.noise_floor_incl)
    np.testing.assert_array_equal(r.identification_gap, np.zeros_like(r.noise_floor))


def test_identification_gap_is_the_difference_of_the_two_bounds():
    r = relational_anomaly(_build_scorers(), scope=AUDITING)
    np.testing.assert_array_equal(r.identification_gap, r.noise_floor - r.noise_floor_incl)
