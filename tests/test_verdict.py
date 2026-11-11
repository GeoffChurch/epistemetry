"""Tests for epistemetry.panel.verdict -- the moment-triple readout. TWO pieces under one module,
mirroring verdict.py itself:

  (a) `ConsensusResult` / `consensus_anomaly` -- the last-axis reduction over frames. The
      `frame_reliability` / `weighted_quantile` imports resolve to `epistemetry.panel.moments`.
  (b) `verdict(opinion)` -- the Scorer-basis readout over a stored
      `epistemetry.panel.opinion.Opinion`, computing the SAME moment triple `consensus_anomaly`
      computes from a transient fiber, but from the stored one. `verdict` must reproduce
      `consensus_anomaly` byte-identically (atol=0) -- that reproduction is the entire reason
      `Opinion` stores the exact fiber instead of only the cheap moments (see opinion.py's module
      docstring, and `test_opinion.py`'s `_reduce_like_consensus_anomaly`).

`_SCORES`/`_NOISE_FLOORS` and their expected (score, confidence, conflict) triple are the SAME
FROZEN fixture `tests/test_opinion.py` uses, captured by:

    import numpy as np
    from epistemetry.panel.moments import frame_reliability
    from epistemetry.panel.redundancy import IndependentFrames
    from epistemetry.panel.verdict import consensus_anomaly

    scores = [
        np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
        np.array([[1.0, 10.0], [5.0, 50.0], [100.0, 200.0]]),
        np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
        np.array([[9.0, 90.0], [5.0, 50.0], [100.0, 200.0]]),
    ]
    noise_floors = np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 1.], [0., 0., 1.]])
    result = consensus_anomaly(scores, noise_floors, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())
    print(result.score.tolist(), result.confidence.tolist(), result.conflict.tolist())
    print(frame_reliability(noise_floors).tolist())    # == the `weights` from_fiber is fed

which printed (numpy 1.26.4, python 3.12.9):
    score      = [[1.0, 10.0], [5.0, 50.0], [nan, nan]]
    confidence = [4.0, 4.0, 0.0]
    conflict   = [[8.0, 80.0], [0.0, 0.0], [nan, nan]]
    W          = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]

Reusing the identical fixture (rather than minting a fresh one) is deliberate: it lets ONE frozen
capture anchor both "consensus_anomaly reproduces its frozen output" (this file) and "Opinion's
stored fiber is sufficient for the reduction" (test_opinion.py) claims. A SECOND,
independently-shaped fixture with genuinely fractional (not just 0/1) weights is added below for
`verdict` specifically, so the reproduction gate isn't resting on one hand-picked case.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from epistemetry.panel.aggregate import ConsensusResult
from epistemetry.panel.moments import frame_reliability, weighted_quantile
from epistemetry.panel.opinion import Opinion
from epistemetry.panel.redundancy import IndependentFrames
from epistemetry.panel.verdict import consensus_anomaly, verdict
from tests.panel_readouts import R2_RAW_MEDIAN, RAW_MEDIAN

# -------------------------------------------------------------------------------------------
# Shared fixture -- identical to epistemetry/tests/test_opinion.py's _SCORES/_NOISE_FLOORS.
# lang0: a genuine 2/2 split per concept -> nontrivial weighted-median + IQR.
# lang1: constant across all 4 frames -> conflict must be exactly 0.
# lang2: noise_floor=1.0 every frame -> reliability 0 every frame -> confidence 0, and the
# `w.sum() > 1e-9` guard leaves score/conflict at NaN.
# -------------------------------------------------------------------------------------------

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
_EXPECTED_SCORE = np.array([[1.0, 10.0], [5.0, 50.0], [np.nan, np.nan]])
_EXPECTED_CONFIDENCE = np.array([4.0, 4.0, 0.0])
_EXPECTED_CONFLICT = np.array([[8.0, 80.0], [0.0, 0.0], [np.nan, np.nan]])


# -------------------------------------------------------------------------------------------
# (a) ConsensusResult / consensus_anomaly.
# -------------------------------------------------------------------------------------------


def test_consensus_anomaly_matches_frozen():
    result = consensus_anomaly(_SCORES, _NOISE_FLOORS, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())
    assert isinstance(result, ConsensusResult)
    np.testing.assert_array_equal(result.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(result.confidence,
                                  _EXPECTED_CONFIDENCE * (result.n_eff / len(_SCORES)))
    np.testing.assert_array_equal(result.conflict, _EXPECTED_CONFLICT)


def test_consensus_result_valid_construction_exposes_fields():
    score = np.array([[1.0, 2.0], [3.0, 4.0]])
    confidence = np.array([5.0, 6.0])
    conflict = np.array([[0.1, 0.2], [0.3, 0.4]])
    result = ConsensusResult(score=score, confidence=confidence, conflict=conflict, n_eff=2.0)
    assert result.score is score
    assert result.confidence is confidence
    assert result.conflict is conflict


def test_consensus_result_is_frozen():
    result = ConsensusResult(score=np.zeros((2, 2)), confidence=np.zeros(2), conflict=np.zeros((2, 2)),
                             n_eff=2.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.score = np.ones((2, 2))


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("conflict", np.zeros((2, 3))),  # must match score's (N,C)
        ("confidence", np.zeros(3)),  # must be (N,)
    ],
)
def test_consensus_result_post_init_validates_shapes(field, bad_value):
    kwargs = dict(score=np.zeros((2, 2)), confidence=np.zeros(2), conflict=np.zeros((2, 2)), n_eff=2.0)
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        ConsensusResult(**kwargs)


# -------------------------------------------------------------------------------------------
# `==` must be content equality (the ndarray-dataclass eq footgun): the dataclass-DEFAULT
# field-tuple `==` raises on ndarray fields (comparing two unequal-identity ndarrays via `==`
# yields an array, and tuple equality then tries to `bool()` it, ambiguous for >1 element) --
# mirrors epistemetry.panel.opinion.Opinion's __eq__ (isinstance guard + np.array_equal per field).
# -------------------------------------------------------------------------------------------


def test_consensus_result_eq_equal_content_distinct_instances():
    def _make():
        return ConsensusResult(score=np.array([[1.0, 2.0], [3.0, 4.0]]),
                                confidence=np.array([5.0, 6.0]),
                                conflict=np.array([[0.1, 0.2], [0.3, 0.4]]), n_eff=2.0)
    a, b = _make(), _make()
    assert a is not b
    assert a == b


def test_consensus_result_eq_detects_differences():
    base = dict(score=np.array([[1.0, 2.0]]), confidence=np.array([5.0]),
                conflict=np.array([[0.1, 0.2]]))
    a = ConsensusResult(**{k: v.copy() for k, v in base.items()}, n_eff=2.0)
    for field in ("score", "confidence", "conflict"):        # per-field: a future __eq__ that
        perturbed = {k: v.copy() for k, v in base.items()}   # silently drops a field is caught
        perturbed[field] = perturbed[field] + 1.0
        assert a != ConsensusResult(**perturbed, n_eff=2.0), f"eq must detect a difference in {field}"
    assert a != ConsensusResult(**base, n_eff=1.0), "eq must detect a difference in n_eff"


def test_consensus_result_eq_against_non_consensus_result_is_false_not_raise():
    a = ConsensusResult(score=np.array([[1.0, 2.0]]), confidence=np.array([5.0]),
                        conflict=np.array([[0.1, 0.2]]), n_eff=1.0)
    assert (a == "not a result") is False


def test_consensus_anomaly_vectorized_matches_perlang_loop_atol0():
    """The vectorized (last-axis) reduction inside `consensus_anomaly` must match an independent
    per-language reference loop built directly from `epistemetry.panel.moments` primitives, atol=0 --
    including a degenerate all-zero-weight language (lang 3, noise_floor=1.0 -> reliability 0),
    whose `score`/`conflict` row must stay NaN and whose `confidence` must be ~0."""
    rng = np.random.default_rng(1)
    F, N, C = 5, 6, 4
    scores = [rng.standard_normal((N, C)) for _ in range(F)]
    nf = rng.uniform(0.0, 0.9, (F, N))
    nf[:, 3] = 1.0  # lang 3 -> reliability 0 -> NaN row
    res = consensus_anomaly(scores, nf, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())
    S = np.stack(scores)
    W = frame_reliability(nf)
    out = np.full((N, C), np.nan)
    conf = np.full((N, C), np.nan)
    for lang in range(N):
        w = W[:, lang]
        if w.sum() > 1e-9:
            sl = S[:, lang, :]
            out[lang] = weighted_quantile(sl.T, w, 0.5)  # new-convention reference
            conf[lang] = weighted_quantile(sl.T, w, 0.75) - weighted_quantile(sl.T, w, 0.25)
    np.testing.assert_array_equal(res.score, out)
    np.testing.assert_array_equal(res.conflict, conf)
    assert np.isnan(res.score[3]).all() and res.confidence[3] <= 1e-9


# -------------------------------------------------------------------------------------------
# (b) verdict(opinion) -- build-new readout; the reproduction gate.
# -------------------------------------------------------------------------------------------


def test_verdict_reproduces_consensus_anomaly_on_frozen_fixture():
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights, multiplicity=np.ones(len(_SCORES)))

    v = verdict(opinion, readout=RAW_MEDIAN)
    expected = consensus_anomaly(_SCORES, _NOISE_FLOORS, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())

    assert isinstance(v, ConsensusResult)
    np.testing.assert_array_equal(v.score, expected.score)
    np.testing.assert_array_equal(v.confidence, expected.confidence)
    np.testing.assert_array_equal(v.conflict, expected.conflict)

    # AND matches the frozen capture directly, not just self-consistently.
    np.testing.assert_array_equal(v.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(v.confidence,
                                  _EXPECTED_CONFIDENCE * (v.n_eff / len(_SCORES)))
    np.testing.assert_array_equal(v.conflict, _EXPECTED_CONFLICT)


def test_verdict_reproduces_consensus_anomaly_on_a_second_fixture_with_fractional_weights():
    """A second, independently-shaped (F,N,C)=(5,3,4) fixture with CONTINUOUS (not just 0/1)
    weights -- the frozen fixture's frame_reliability outputs happen to be exactly 0.0 or 1.0
    (noise_floor is 0 or 1 exactly), so this fixture exercises the genuinely-fractional weighting
    path the frozen fixture does not: a random noise_floor in (0,1) makes frame_reliability land
    strictly between 0 and 1, so weighted_quantile's cumulative-weight crossing depends on those
    fractional values rather than a clean binary split. Self-consistency only (both sides are
    epistemetry functions) -- proves going through Opinion.from_fiber and back through `verdict`
    doesn't lose or reorder anything, independent of the one hand-picked frozen case above."""
    rng = np.random.default_rng(20260704)
    F, N, C = 5, 3, 4
    scores = [rng.standard_normal((N, C)) * 10 for _ in range(F)]
    noise_floors = rng.uniform(0.0, 1.0, size=(F, N))

    weights = frame_reliability(noise_floors)
    opinion = Opinion.from_fiber(scores, weights, multiplicity=np.ones(len(scores)))

    v = verdict(opinion, readout=RAW_MEDIAN)
    expected = consensus_anomaly(scores, noise_floors, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())

    np.testing.assert_array_equal(v.score, expected.score)
    np.testing.assert_array_equal(v.confidence, expected.confidence)
    np.testing.assert_array_equal(v.conflict, expected.conflict)
    # sanity: this fixture has no all-zero-reliability language, so nothing should be NaN here
    # (distinguishing this fixture's coverage from the frozen one's deliberate lang2 abstention).
    assert not np.isnan(v.score).any()
    assert not np.isnan(v.conflict).any()


def test_verdict_returns_consensus_result_not_a_new_type():
    """verdict() must reuse ConsensusResult -- a bespoke `Verdict` dataclass duplicating the same
    (score, confidence, conflict) triple would be two types for one bilattice shape."""
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights, multiplicity=np.ones(len(_SCORES)))
    assert type(verdict(opinion, readout=RAW_MEDIAN)) is ConsensusResult
