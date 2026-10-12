"""Tests for epistemetry.panel.verdict -- the moment-triple readout (Task 1.8 of
a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). TWO
pieces under one module, mirroring verdict.py itself:

  (a) `ConsensusResult` / `consensus_anomaly` -- `ConsensusResult` relocated VERBATIM from the
      former consumer/scorer.py (~121-161): dataclass copied byte-for-byte. `consensus_anomaly`
      was relocated then VECTORIZED in P2.1 (last-axis reduction, per-language loop removed);
      external contract unchanged. The `frame_reliability` / `weighted_quantile` imports resolve to
      `epistemetry.panel.moments` (Task 1.2).
  (b) `verdict(opinion)` -- BUILD-NEW: the Scorer-basis readout over a stored
      `epistemetry.panel.opinion.Opinion` (Task 1.3), computing the SAME moment triple `consensus_anomaly`
      computes from a transient fiber, but from the stored one. `verdict` must reproduce
      `consensus_anomaly` byte-identically (atol=0) -- that reproduction is the entire reason
      `Opinion` stores the exact fiber instead of only the cheap moments (see opinion.py's module
      docstring, and `test_opinion.py`'s `_reduce_like_consensus_anomaly`, explicitly flagged there
      as "what Task 1.8's verdict.py will own permanently").

Following Task 1.2/1.3/1.4/1.7's precedent, epistemetry is a STANDALONE repo: every required
(non-skippable) test below is self-contained -- no import of `consumer` on the required path.
`_SCORES`/`_NOISE_FLOORS` and their expected (score, confidence, conflict) triple are the SAME
fixture `epistemetry/tests/test_opinion.py` uses, captured there from `consumer.scorer.
consensus_anomaly` -- the SOURCE OF TRUTH -- via a throwaway (uncommitted) script:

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

which printed (numpy 1.26.4, python 3.12.9):
    score      = [[1.0, 10.0], [5.0, 50.0], [nan, nan]]
    confidence = [4.0, 4.0, 0.0]
    conflict   = [[8.0, 80.0], [0.0, 0.0], [nan, nan]]
    W          = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]

(Re-run by hand this session -- Bash tool call, `consumer` editable-installed here -- and
confirmed byte-identical to the numbers above before embedding them; not a recollection.)

Reusing the identical fixture (rather than minting a fresh one) is deliberate: it lets ONE external
ground-truth capture anchor both "relocated consensus_anomaly reproduces the consumer's" (this file)
and "Opinion's stored fiber is sufficient for the reduction" (test_opinion.py) claims. A SECOND,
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
from epistemetry.panel.verdict import consensus_anomaly, verdict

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
# (a) ConsensusResult / consensus_anomaly -- verbatim relocation.
# -------------------------------------------------------------------------------------------


def test_consensus_anomaly_matches_frozen_translation_capture():
    result = consensus_anomaly(_SCORES, _NOISE_FLOORS)
    assert isinstance(result, ConsensusResult)
    np.testing.assert_array_equal(result.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(result.confidence,
                                  _EXPECTED_CONFIDENCE * (result.n_eff / len(_SCORES)))
    np.testing.assert_array_equal(result.conflict, _EXPECTED_CONFLICT)


def test_consensus_result_valid_construction_exposes_fields():
    score = np.array([[1.0, 2.0], [3.0, 4.0]])
    confidence = np.array([5.0, 6.0])
    conflict = np.array([[0.1, 0.2], [0.3, 0.4]])
    result = ConsensusResult(score=score, confidence=confidence, conflict=conflict)
    assert result.score is score
    assert result.confidence is confidence
    assert result.conflict is conflict


def test_consensus_result_is_frozen():
    result = ConsensusResult(score=np.zeros((2, 2)), confidence=np.zeros(2), conflict=np.zeros((2, 2)))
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
    kwargs = dict(score=np.zeros((2, 2)), confidence=np.zeros(2), conflict=np.zeros((2, 2)))
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        ConsensusResult(**kwargs)


# -------------------------------------------------------------------------------------------
# `==` must be content equality (P2.2 ndarray-dataclass eq footgun): the dataclass-DEFAULT
# field-tuple `==` raises on ndarray fields (comparing two unequal-identity ndarrays via `==`
# yields an array, and tuple equality then tries to `bool()` it, ambiguous for >1 element) --
# mirrors epistemetry.panel.opinion.Opinion's __eq__ (isinstance guard + np.array_equal per field).
# -------------------------------------------------------------------------------------------


def test_consensus_result_eq_equal_content_distinct_instances():
    def _make():
        return ConsensusResult(score=np.array([[1.0, 2.0], [3.0, 4.0]]),
                                confidence=np.array([5.0, 6.0]),
                                conflict=np.array([[0.1, 0.2], [0.3, 0.4]]))
    a, b = _make(), _make()
    assert a is not b
    assert a == b


def test_consensus_result_eq_detects_differences():
    base = dict(score=np.array([[1.0, 2.0]]), confidence=np.array([5.0]),
                conflict=np.array([[0.1, 0.2]]))
    a = ConsensusResult(**{k: v.copy() for k, v in base.items()})
    for field in ("score", "confidence", "conflict"):        # per-field: a future __eq__ that
        perturbed = {k: v.copy() for k, v in base.items()}   # silently drops a field is caught
        perturbed[field] = perturbed[field] + 1.0
        assert a != ConsensusResult(**perturbed), f"eq must detect a difference in {field}"


def test_consensus_result_eq_against_non_consensus_result_is_false_not_raise():
    a = ConsensusResult(score=np.array([[1.0, 2.0]]), confidence=np.array([5.0]),
                        conflict=np.array([[0.1, 0.2]]))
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
    res = consensus_anomaly(scores, nf)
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
    opinion = Opinion.from_fiber(_SCORES, weights)

    v = verdict(opinion)
    expected = consensus_anomaly(_SCORES, _NOISE_FLOORS)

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
    opinion = Opinion.from_fiber(scores, weights)

    v = verdict(opinion)
    expected = consensus_anomaly(scores, noise_floors)

    np.testing.assert_array_equal(v.score, expected.score)
    np.testing.assert_array_equal(v.confidence, expected.confidence)
    np.testing.assert_array_equal(v.conflict, expected.conflict)
    # sanity: this fixture has no all-zero-reliability language, so nothing should be NaN here
    # (distinguishing this fixture's coverage from the frozen one's deliberate lang2 abstention).
    assert not np.isnan(v.score).any()
    assert not np.isnan(v.conflict).any()


def test_verdict_returns_consensus_result_not_a_new_type():
    """verdict() must reuse ConsensusResult -- a bespoke `Verdict` dataclass duplicating the same
    (score, confidence, conflict) triple would violate migrate-never-accommodate (two types for one
    bilattice shape)."""
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights)
    assert type(verdict(opinion)) is ConsensusResult
