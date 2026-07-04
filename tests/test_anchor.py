"""Tests for kernelcore.anchor -- THE ANCHOR AXIS, BUILD-NEW (docs/superpowers/specs/
2026-07-04-kernelcore-refactor-design.md, in the consumer repo, §2 anchor.py + §1 red-team
Option-B correction; Task 1.7). Unlike residual.py/spectral.py/coherence.py (verbatim relocations
of already-named functions), `forward_accuracy` and `anchored_confirm` do not exist as named,
importable functions anywhere in `consumer` today -- their logic lives inline in two scripts:

  - `scripts/concept_space.py:21`      fwd_acc = np.sum(fwd * gold, axis=2)
  - `scripts/badref_translator_confirm.py:37`
        confirm = two_way_spike(dg) * (dg - df > 0.2) * frame_reliability(np.median(dg, 1))[:, None]

This module promotes both to first-class functionals, kept DISTINCT per the design spec (do NOT
fold them -- they are different functionals over different inputs: forward_accuracy is a one-way
distance-to-anchor over raw embeddings; anchored_confirm is a cycle-against-anchor anomaly over
discrepancy fields).

kernelcore is a STANDALONE repo: the required (non-skippable) tests below do NOT import
`consumer` -- every frozen `expected` literal was captured from the real source formula/
functions on the exact fixture given in the same test, via a throwaway (uncommitted) script.

For `anchored_confirm`, the "source formula" calls two already-relocated, byte-verified primitives
(`two_way_spike` -- Task 1.4 -- and `frame_reliability` -- Task 1.2), so the frozen literal below
was captured by actually running `consumer.relational`'s real functions (not kernelcore's own
copies) through badref_translator_confirm.py:37's exact expression:

    import numpy as np
    from consumer.relational import frame_reliability, two_way_spike

    DG = np.array([
        [0.10, 0.11, 0.12, 0.13],
        [0.09, 0.10, 0.11, 0.12],
        [0.11, 0.12, 0.10, 0.13],
        [0.12, 0.13, 0.11, 0.90],   # (3,3): planted two-margin outlier
    ])
    DF = DG.copy(); DF[3, 3] = 0.5   # only (3,3) opens a dg-df > 0.2 gap
    confirm = two_way_spike(DG) * (DG - DF > 0.2) * frame_reliability(np.median(DG, 1))[:, None]
    print(confirm.tolist())

which printed (numpy 1.26.4, python 3.12.9):
    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
     [0.0, 0.0, 0.0, 56.41613397018931]]

For `forward_accuracy`, the "source" IS the bare numpy expression itself (concept_space.py has no
named function to import -- it is a top-level script variable assignment) -- so its frozen literal
was captured by running that exact expression, `np.sum(fwd * gold, axis=2)`, on a fixed
(L,C,d)=(3,4,768) fixture (matching concept_space.py's real (L,C,768) shape convention; d=768 has
no bearing on correctness of a last-axis reduction, but is used here to mirror the production
shape exactly per the task brief). Because there is no named consumer repo symbol to
live-cross-check `forward_accuracy` against (concept_space.py is a run-and-plot script, not an
importable library -- executing it requires on-disk embeddings and writes figures), this file adds
a *general-formula* test instead (a second, unfrozen fixture compared against the same raw
expression computed inline) to pin the identity beyond one frozen snapshot, plus a 2-D-input test
proving the implementation reduces `axis=-1` generally rather than a hardcoded `axis=2` (they are
equal only because concept_space.py's array happens to be 3-D).

An optional live cross-check against `consumer.relational` (importorskip-guarded) is included
for `anchored_confirm` as extra rigor; it actually runs (not skips) in this environment, since
`consumer` is editable-installed here.
"""
from __future__ import annotations

import numpy as np
import pytest

from kernelcore.anchor import anchored_confirm, forward_accuracy
from kernelcore.moments import frame_reliability
from kernelcore.residual import two_way_spike

# ---------------------------------------------------------------------------------------------
# forward_accuracy -- the ABS location (concept_space.py:21)
# ---------------------------------------------------------------------------------------------


def _frame(C, d, seed):
    """L2-normalized (C,d) rows, matching the LaBSE-embedding row convention (and
    test_residual.py's own `_frame` RNG-fixture convention: PCG64's bit-stream is
    documented-stable, so this is exactly as reproducible as a literal array)."""
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((C, d))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def test_forward_accuracy_matches_concept_space_frozen_fixture():
    # captured by running `np.sum(fwd * gold, axis=2)` -- concept_space.py:21's exact expression
    # -- on this (L,C,d)=(3,4,768) fixture (fwd = stack of _frame(4,768,seed) for seed in 0..2;
    # gold = the same for seed in 50..52, a disjoint seed block).
    fwd = np.stack([_frame(4, 768, seed=i) for i in range(3)])
    gold = np.stack([_frame(4, 768, seed=i + 50) for i in range(3)])
    expected = np.array(
        [
            [-0.02127255515909973, -0.014693376235707357, -0.0157115568465132, -0.012147293772557353],
            [-0.00942109588188086, 0.011788878458674747, 0.017046872662789436, -0.07407751788836296],
            [0.03514206721911916, 0.04208647151699784, -0.010202600081249385, 0.005205714109112709],
        ]
    )
    np.testing.assert_array_equal(forward_accuracy(fwd, gold), expected)


def test_forward_accuracy_matches_raw_formula_on_second_fixture():
    """A second, independently-shaped/seeded (L,C,d) fixture: forward_accuracy must equal
    `np.sum(hyp * gold, axis=-1)` computed fresh right here (not a frozen literal) -- pins the
    FORMULA identity generally, not just one snapshot."""
    hyp = np.stack([_frame(5, 16, seed=s) for s in (7, 8)])
    gold = np.stack([_frame(5, 16, seed=s) for s in (70, 80)])
    np.testing.assert_array_equal(forward_accuracy(hyp, gold), np.sum(hyp * gold, axis=-1))


def test_forward_accuracy_reduces_last_axis_not_hardcoded_to_2():
    """concept_space.py's own array happens to be 3-D (L,C,768), where axis=2 == axis=-1. Use a
    2-D (C,d) fixture (no leading language axis) to prove the implementation reduces whichever
    axis is LAST, not a hardcoded `axis=2` (which would IndexError on a 2-D input)."""
    hyp = _frame(6, 10, seed=1)
    gold = _frame(6, 10, seed=2)
    assert hyp.ndim == 2
    result = forward_accuracy(hyp, gold)
    assert result.shape == (6,)
    np.testing.assert_array_equal(result, np.sum(hyp * gold, axis=-1))


def test_forward_accuracy_identical_rows_is_exactly_one():
    """cos(x, x) == 1.0 exactly for a unit vector -- a zero-floating-point-risk sanity anchor
    (rows are exact canonical basis vectors, so the sum-of-squares is exactly representable)."""
    e = np.eye(4)[None, :, :]  # (1, 4, 4): one "language" of 4 orthonormal concept vectors
    np.testing.assert_array_equal(forward_accuracy(e, e), np.ones((1, 4)))


# ---------------------------------------------------------------------------------------------
# anchored_confirm -- the round-trip gauge-repair anomaly (badref_translator_confirm.py:37)
# ---------------------------------------------------------------------------------------------

_DG = np.array(
    [
        [0.10, 0.11, 0.12, 0.13],
        [0.09, 0.10, 0.11, 0.12],
        [0.11, 0.12, 0.10, 0.13],
        [0.12, 0.13, 0.11, 0.90],   # (3,3): planted two-margin outlier
    ]
)
_DF = _DG.copy()
_DF[3, 3] = 0.5   # only (3,3) opens a dg - df > 0.2 gap; every other cell's gate stays shut


def test_anchored_confirm_matches_badref_translator_confirm_frozen_fixture():
    # captured from consumer.relational's real two_way_spike/frame_reliability -- see module
    # docstring for the exact capture script and printed output.
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 56.41613397018931],
        ]
    )
    np.testing.assert_array_equal(anchored_confirm(_DG, _DF), expected)
    # the gate is the ONLY nonzero-producing mechanism in this fixture (dg-df is 0 everywhere
    # except (3,3)) -- confirms the flagged cell is exactly where the gap was opened, not a
    # coincidence of the frozen numbers.
    assert np.argwhere(expected != 0).tolist() == [[3, 3]]


def test_anchored_confirm_matches_live_formula_recomposition():
    """Independently re-derives badref_translator_confirm.py:37's formula on a DIFFERENT fixture
    using kernelcore's own (already byte-verified against the consumer, Task 1.2/1.4)
    two_way_spike/frame_reliability -- pins anchor.py's composition (operator precedence, the 0.2
    literal, the dg-vs-df order, the trailing `[:, None]` broadcast) independently of the frozen
    literal above."""
    rng = np.random.default_rng(3)
    dg = np.abs(rng.standard_normal((5, 6))) * 0.05 + 0.1
    dg[2, 4] = 3.0   # plant an outlier so two_way_spike(dg) is nonzero somewhere
    df = dg - 0.5    # dg - df == 0.5 > 0.2 everywhere -> gate is open wherever the spike is
    expected = two_way_spike(dg) * (dg - df > 0.2) * frame_reliability(np.median(dg, 1))[:, None]
    np.testing.assert_array_equal(anchored_confirm(dg, df), expected)


def test_anchored_confirm_gate_excludes_small_gaps():
    """dg - df <= 0.2 anywhere must NOT be flagged, even where two_way_spike(dg) is large --
    the 0.2 literal is a real threshold, not a no-op comparison."""
    dg = _DG.copy()
    df = _DG.copy()
    df[3, 3] = 0.71   # dg-df == 0.19 < 0.2 -> gate stays shut despite the same planted outlier
    result = anchored_confirm(dg, df)
    np.testing.assert_array_equal(result, np.zeros_like(dg))


# ---------------------------------------------------------------------------------------------
# Distinctness -- the plan's key test: forward_accuracy and anchored_confirm must flag DIFFERENT
# cells on a shared (L,C) coordinate scheme, proving ABS is a genuinely separate signal from the
# anchored-confirm anomaly, not a re-encoding of it.
# ---------------------------------------------------------------------------------------------


def _embed_fixture_aligned_to_DG():
    """(hyp, gold), shape (4,4,8), on the SAME (L,C)=(4,4) coordinate scheme as _DG/_DF: every
    cell is hyp==gold==e_0 (cos==1.0, exact) EXCEPT (0,0), where gold is swapped to the orthogonal
    e_1 (cos==0.0, exact) -- both values exact because e_0/e_1 are canonical basis vectors."""
    eye8 = np.eye(8)
    hyp = np.tile(eye8[0], (4, 4, 1))
    gold = np.tile(eye8[0], (4, 4, 1))
    gold[0, 0] = eye8[1]
    return hyp, gold


def test_forward_accuracy_and_anchored_confirm_flag_different_cells():
    hyp, gold = _embed_fixture_aligned_to_DG()
    fa = forward_accuracy(hyp, gold)
    ac = anchored_confirm(_DG, _DF)

    assert fa.shape == ac.shape == (4, 4)

    # cell (0,0): ABS flags a bad match (cos == 0.0, the planted orthogonal pair); the
    # anchored_confirm fixture has no two-way spike there, so it stays silent. ABS catches
    # something anchored_confirm misses.
    assert fa[0, 0] == 0.0
    assert ac[0, 0] == 0.0

    # cell (3,3): anchored_confirm fires (the planted, gate-opened two-margin spike); the
    # embedding fixture is a perfect match there (cos == 1.0, hyp == gold). anchored_confirm
    # catches something ABS misses.
    assert fa[3, 3] == 1.0
    assert ac[3, 3] > 0.0

    # the two outputs are not the same signal re-encoded: they disagree at both cells above, and
    # their derived "flag" masks (thresholded per each function's own scale/semantics) differ.
    assert not np.array_equal(fa, ac)
    abs_flags = fa < 0.5        # "ABS says this cell is a bad match"
    confirm_flags = ac > 0.0    # "anchored_confirm says this cell is a confirmed bad golden"
    assert not np.array_equal(abs_flags, confirm_flags)
    assert abs_flags[0, 0] and not confirm_flags[0, 0]
    assert confirm_flags[3, 3] and not abs_flags[3, 3]


# ---------------------------------------------------------------------------------------------
# Optional extra rigor (not the gate): live cross-check against consumer.relational, if
# `consumer` happens to be installed. Skips cleanly otherwise -- including after Task 1.12
# deletes the consumer's originals. (No equivalent exists for forward_accuracy: concept_space.py
# is a run-and-plot script with no importable symbol to check against -- see module docstring.)
# ---------------------------------------------------------------------------------------------


def test_live_cross_check_anchored_confirm_against_translation_relational():
    translation_relational = pytest.importorskip(
        "consumer.relational",
        reason="consumer repo not installed here; the frozen-literal test above is the standalone gate",
    )
    live_confirm = (
        translation_relational.two_way_spike(_DG)
        * (_DG - _DF > 0.2)
        * translation_relational.frame_reliability(np.median(_DG, 1))[:, None]
    )
    np.testing.assert_array_equal(anchored_confirm(_DG, _DF), live_confirm)
