"""Tests for kernelcore.store -- persistence for the Opinion object (Task 1.10 of
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo).
BUILD-NEW, scoped to the bit-identical-SAFE core: `write_opinion`/`read_opinion` serialize an
`Opinion` (Task 1.3's `to_dict`/`from_dict`) to/from a brand-new `<out_dir>/opinions/<cell_id>.npz`
path that no existing the consumer code has ever touched. Re-pointing the consumer's existing
score-cache producers at this storage is explicitly OUT of scope here (deferred to Task 1.12's
flip) -- this file only proves the storage MECHANISM is a sufficient, safe, reversible
replacement for the transient fiber.

Following Task 1.2/1.3/1.4/1.7/1.8's precedent, kernelcore is a STANDALONE repo: every required
(non-skippable) test below is self-contained -- no import of `consumer` on the required path.
`_SCORES`/`_NOISE_FLOORS` and their expected (score, confidence, conflict) triple are the SAME
fixture `kernelcore/tests/test_opinion.py` and `test_verdict.py` use, captured there (and
re-verified fresh in this session -- Bash tool call, `consumer` editable-installed here,
python 3.12.9 / numpy 1.26.4, byte-identical to the numbers below) from `consumer.scorer.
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

Reusing the identical fixture (rather than minting a fresh one) is deliberate: it lets ONE
external ground-truth capture anchor "Opinion's stored fiber is sufficient" (test_opinion.py),
"verdict reproduces consensus_anomaly" (test_verdict.py), and now "persist->reload->verdict
reproduces consensus_anomaly" (here) -- three independent proofs of the same chain, converging on
the same frozen numbers.

Sections below:
  1. Round-trip -- write_opinion/read_opinion is lossless (several opinions, incl. EMPTY).
  2. Golden -- the hard gate: verdict(read_opinion(write_opinion("c", Opinion.from_fiber(S, W),
     tmp))) reproduces consumer.scorer.consensus_anomaly(scores, noise_floors)'s
     (score, confidence, conflict) triple byte-identically (atol=0).
  3. Safety/reversibility -- write_opinion/read_opinion never open/load/savez a path containing
     'emb/', 'collection_emb/', or 'ArtifactStore' (patched trip-wire, plus a self-check that the
     trip-wire itself actually fires -- otherwise the safety test would pass vacuously); and
     removing `<out_dir>/opinions/` leaves nothing behind in `out_dir`.

An optional live cross-check against consumer.scorer/consumer.relational, importorskip-
guarded, is included as extra rigor (skips cleanly once the consumer isn't installed, e.g. after
Task 1.12 deletes the consumer's QC bodies) -- matching test_opinion.py/test_verdict.py's pattern.
"""
from __future__ import annotations

import builtins
import os
from pathlib import Path

import numpy as np
import pytest

from kernelcore.moments import frame_reliability
from kernelcore.opinion import EMPTY, Opinion
from kernelcore.verdict import consensus_anomaly, verdict
from kernelcore.store import read_opinion, write_opinion

# -------------------------------------------------------------------------------------------
# Shared fixture -- identical to test_opinion.py's / test_verdict.py's _SCORES/_NOISE_FLOORS.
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

# A second, smaller, dyadic (exactly float64-representable) fixture for round-trip variety --
# distinct shape (F=2,N=2,C=2) from the anchor fixture above, so round-trip coverage isn't
# resting on one shape.
_SMALL_SCORES = [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]])]
_SMALL_WEIGHTS = np.array([[1.0, 0.5], [0.5, 1.0]])


# -------------------------------------------------------------------------------------------
# 1. Round-trip -- lossless.
# -------------------------------------------------------------------------------------------


def test_write_then_read_round_trips_losslessly(tmp_path):
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights)

    write_opinion("cell-a", opinion, str(tmp_path))
    restored = read_opinion("cell-a", str(tmp_path))

    assert restored == opinion
    assert restored is not opinion  # read_opinion must not alias the in-memory object
    np.testing.assert_array_equal(restored.values, opinion.values)
    np.testing.assert_array_equal(restored.weights, opinion.weights)
    assert restored.n == opinion.n
    np.testing.assert_array_equal(restored.sum_w, opinion.sum_w)
    np.testing.assert_array_equal(restored.sum_wx, opinion.sum_wx)
    np.testing.assert_array_equal(restored.sum_wx2, opinion.sum_wx2)


@pytest.mark.parametrize(
    "opinion",
    [
        Opinion.from_fiber(_SCORES, frame_reliability(_NOISE_FLOORS)),
        Opinion.from_fiber(_SMALL_SCORES, _SMALL_WEIGHTS),
        EMPTY,
    ],
    ids=["anchor-fixture", "small-fixture", "EMPTY"],
)
def test_round_trip_holds_across_several_opinions(tmp_path, opinion):
    """Lossless round-trip isn't special-cased to one shape -- includes the degenerate
    zero-frame/zero-language/zero-concept EMPTY opinion (mirrors test_opinion.py's own
    to_dict/from_dict round-trip loop, which always includes EMPTY)."""
    write_opinion("cell", opinion, str(tmp_path))
    restored = read_opinion("cell", str(tmp_path))
    assert restored == opinion


def test_write_opinion_creates_new_path_under_opinions_subdir_and_creates_dir_if_needed(tmp_path):
    """write_opinion writes to <out_dir>/opinions/<cell_id>.npz and creates the `opinions/`
    (and, if needed, `out_dir` itself) directory -- neither exists yet here."""
    out_dir = tmp_path / "fresh_out"  # does not exist yet
    assert not out_dir.exists()
    opinion = Opinion.from_fiber(_SCORES, frame_reliability(_NOISE_FLOORS))

    path = write_opinion("mycell", opinion, str(out_dir))

    assert Path(path) == out_dir / "opinions" / "mycell.npz"
    assert Path(path).is_file()
    assert isinstance(path, str)


def test_write_opinion_returns_a_path_read_opinion_can_read_back(tmp_path):
    opinion = Opinion.from_fiber(_SMALL_SCORES, _SMALL_WEIGHTS)
    path = write_opinion("roundtrip-path", opinion, str(tmp_path))
    assert os.path.isfile(path)
    assert read_opinion("roundtrip-path", str(tmp_path)) == opinion


# -------------------------------------------------------------------------------------------
# 2. Golden -- the hard gate: persist -> reload -> verdict reproduces consensus_anomaly.
# -------------------------------------------------------------------------------------------


def test_persist_reload_verdict_matches_consensus_anomaly_golden(tmp_path):
    """THE golden: verdict(read_opinion(write_opinion("c", Opinion.from_fiber(S, W), tmp)))
    reproduces consumer.scorer.consensus_anomaly(scores, noise_floors)'s
    (score, confidence, conflict) triple byte-identically (atol=0), proving persisted storage
    loses nothing verdict's reduction needs. Checked against the frozen literal captured from
    the SOURCE (see module docstring) -- and, independently, against a same-session transient
    consensus_anomaly call on the identical inputs, so the proof isn't resting only on a
    hand-copied literal.
    """
    weights = frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, weights)

    write_opinion("c", opinion, str(tmp_path))
    restored = read_opinion("c", str(tmp_path))
    result = verdict(restored)

    # vs the frozen literal captured from consumer.scorer.consensus_anomaly (the SOURCE).
    np.testing.assert_array_equal(result.score, _EXPECTED_SCORE)
    np.testing.assert_array_equal(result.confidence, _EXPECTED_CONFIDENCE)
    np.testing.assert_array_equal(result.conflict, _EXPECTED_CONFLICT)

    # vs a same-session transient consensus_anomaly call on the identical (scores, noise_floors).
    transient = consensus_anomaly(_SCORES, _NOISE_FLOORS)
    np.testing.assert_array_equal(result.score, transient.score)
    np.testing.assert_array_equal(result.confidence, transient.confidence)
    np.testing.assert_array_equal(result.conflict, transient.conflict)


# -------------------------------------------------------------------------------------------
# 3. Safety / reversibility.
# -------------------------------------------------------------------------------------------

_FORBIDDEN_SUBSTRINGS = ("emb/", "collection_emb/", "ArtifactStore")


class ForbiddenPathTouched(RuntimeError):
    """Raised by the patched open/np.load/np.savez trip-wire below when a path looks like it is
    reaching into raw-embedding / ArtifactStore territory -- store.py must never go there."""


def _assert_path_allowed(path_like) -> None:
    path = os.fspath(path_like) if hasattr(path_like, "__fspath__") else str(path_like)
    hit = next((bad for bad in _FORBIDDEN_SUBSTRINGS if bad in path), None)
    if hit is not None:
        raise ForbiddenPathTouched(f"path {path!r} contains forbidden substring {hit!r}")


@pytest.fixture
def guard_raw_paths(monkeypatch):
    """Trip-wire: patches builtins.open / numpy.load / numpy.savez so any call whose path
    contains 'emb/', 'collection_emb/', or 'ArtifactStore' raises `ForbiddenPathTouched` instead
    of touching the filesystem. write_opinion/read_opinion must complete normally under this
    patch (see test_write_and_read_never_touch_raw_paths) -- if either ever opened/loaded/saved
    such a path, the patched function raises and the exception propagates straight out (neither
    function catches exceptions), failing that test loudly.
    """
    real_open = builtins.open
    real_load = np.load
    real_savez = np.savez

    def guarded_open(file, *args, **kwargs):
        _assert_path_allowed(file)
        return real_open(file, *args, **kwargs)

    def guarded_load(file, *args, **kwargs):
        _assert_path_allowed(file)
        return real_load(file, *args, **kwargs)

    def guarded_savez(file, *args, **kwargs):
        _assert_path_allowed(file)
        return real_savez(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(np, "load", guarded_load)
    monkeypatch.setattr(np, "savez", guarded_savez)


def test_guard_fixture_actually_fires(tmp_path, guard_raw_paths):
    """Self-check that the trip-wire is live, not a vacuous no-op: each patched function must
    still raise on an actually-forbidden path. Without this, test_write_and_read_never_touch_
    raw_paths below could pass for the wrong reason (a broken/no-op guard rather than a genuinely
    safe write_opinion/read_opinion)."""
    with pytest.raises(ForbiddenPathTouched):
        open(str(tmp_path / "emb" / "x.npz"))
    with pytest.raises(ForbiddenPathTouched):
        np.load(str(tmp_path / "outputs" / "collection_emb" / "x.npz"))
    with pytest.raises(ForbiddenPathTouched):
        np.savez(str(tmp_path / "ArtifactStore" / "x.npz"), a=np.zeros(1))


def test_write_and_read_never_touch_raw_paths(tmp_path, guard_raw_paths):
    """write_opinion/read_opinion, run under the live trip-wire, complete normally and correctly
    -- proving neither ever opens/loads/saves a path containing 'emb/', 'collection_emb/', or
    'ArtifactStore'. They only ever touch `<out_dir>/opinions/<cell_id>.npz`."""
    out_dir = str(tmp_path)
    opinion = Opinion.from_fiber(_SCORES, frame_reliability(_NOISE_FLOORS))

    path = write_opinion("c", opinion, out_dir)
    restored = read_opinion("c", out_dir)

    assert restored == opinion
    assert "opinions" in Path(path).parts


def test_removing_opinions_dir_is_a_clean_revert(tmp_path):
    """Deleting `<out_dir>/opinions/` must be a clean, complete revert with no side effects
    elsewhere: write_opinion must never create any file/dir outside `opinions/` in `out_dir`."""
    out_dir = tmp_path
    opinion = Opinion.from_fiber(_SCORES, frame_reliability(_NOISE_FLOORS))
    write_opinion("c1", opinion, str(out_dir))
    write_opinion("c2", opinion, str(out_dir))

    opinions_dir = out_dir / "opinions"
    assert opinions_dir.is_dir()
    assert {p.name for p in opinions_dir.iterdir()} == {"c1.npz", "c2.npz"}

    import shutil

    shutil.rmtree(opinions_dir)

    # nothing left behind in out_dir -- no sibling files/dirs, no manifest, nothing.
    assert list(out_dir.iterdir()) == []


# -------------------------------------------------------------------------------------------
# Optional extra rigor (not the gate): live cross-check against consumer.scorer /
# consumer.relational, if `consumer` happens to be installed. Skips cleanly otherwise --
# including after Task 1.12 deletes the consumer's QC bodies.
# -------------------------------------------------------------------------------------------


def test_live_cross_check_against_translation_scorer(tmp_path):
    translation_scorer = pytest.importorskip(
        "consumer.scorer",
        reason="consumer repo not installed here; the frozen-literal golden above is the standalone gate",
    )
    translation_relational = pytest.importorskip("consumer.relational")

    live_weights = translation_relational.frame_reliability(_NOISE_FLOORS)
    opinion = Opinion.from_fiber(_SCORES, live_weights)

    write_opinion("live-cell", opinion, str(tmp_path))
    restored = read_opinion("live-cell", str(tmp_path))
    result = verdict(restored)

    live_expected = translation_scorer.consensus_anomaly(_SCORES, _NOISE_FLOORS)
    np.testing.assert_array_equal(result.score, live_expected.score)
    np.testing.assert_array_equal(result.confidence, live_expected.confidence)
    np.testing.assert_array_equal(result.conflict, live_expected.conflict)
