"""Tests for kernelcore.moments -- shared numeric primitives relocated VERBATIM from
consumer/relational.py (consumer repo, lines ~23-70; Task 1.2 of
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo).

kernelcore is now a STANDALONE repo, so this file deliberately does NOT import `consumer`
anywhere in its required (non-skippable) tests -- that would couple the two repos and break at the
Task-1.12 flip, when the consumer's own copies of these functions are deleted. Instead every
`expected` array below is a FROZEN literal captured from consumer.relational's real functions --
the SOURCE OF TRUTH -- on the exact fixed inputs given in the same test, e.g.:

    python -c "
    import numpy as np
    from consumer.relational import weighted_quantile
    vals = np.array([[1.0], [1.0], [9.0], [9.0]])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    print(weighted_quantile(vals, w, 0.25).tolist())
    "

Every other fixture/expected pair below was produced the same way (see the per-test comment). This
makes the test prove the copy in kernelcore.moments is faithful to consumer.relational, without
the test itself ever depending on `consumer` being installed. Comparisons are exact
(np.testing.assert_array_equal, atol=0): identical numpy ops on identical inputs are bit-reproducible
on the same numpy version/hardware, so any drift from a byte-identical copy shows up immediately.

The final block below is optional extra rigor: a live cross-check against consumer.relational
that skips cleanly (pytest.importorskip) when the consumer isn't installed -- e.g. after Task 1.12
deletes the consumer's originals. It is not the gate; the frozen-literal tests above are.
"""
from __future__ import annotations

import numpy as np
import pytest

from kernelcore.moments import (
    frame_reliability,
    robust_z,
    weighted_median,
    weighted_quantile,
)

# ---------------------------------------------------------------------------------------------
# robust_z
# ---------------------------------------------------------------------------------------------

_RZ_X2D = np.array(
    [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 5.0, 5.0, 5.0],
        [2.0, 4.0, 6.0, 100.0],
    ]
)


def test_robust_z_axis0():
    # captured: consumer.relational.robust_z(_RZ_X2D, axis=0)
    expected = np.array(
        [
            [-0.6744907594765952, -1.3489815189531904, -1.3489815189531904, -0.6744907594765952],
            [2.023472278429786, 0.6744907594765952, 0.0, 0.0],
            [0.0, 0.0, 0.6744907594765952, 64.07662215027655],
        ]
    )
    np.testing.assert_array_equal(robust_z(_RZ_X2D, axis=0), expected)


def test_robust_z_axis1():
    # captured: consumer.relational.robust_z(_RZ_X2D, axis=1)
    expected = np.array(
        [
            [-1.011736139214893, -0.3372453797382976, 0.3372453797382976, 1.011736139214893],
            [0.0, 0.0, 0.0, 0.0],
            [-1.011736139214893, -0.3372453797382976, 0.3372453797382976, 32.038311075138274],
        ]
    )
    np.testing.assert_array_equal(robust_z(_RZ_X2D, axis=1), expected)


def test_robust_z_1d_degenerate_mad_and_floor():
    """A 1D vector where 3 of 5 values equal the median: BOTH the axis MAD and the global-scale
    floor collapse to 0 (the flattened-array median of |x - median(x)| is also 0 here), so the two
    off-median points blow up to roughly +-1e12/1e13 instead of being capped. This is a distinctive,
    exact behavior of the relative floor (it is a GLOBAL flatten-median floor, not axis-restricted)
    that a close-but-not-exact reimplementation would likely get wrong."""
    x = np.array([1.0, 2.0, 2.0, 2.0, 100.0])
    # captured: consumer.relational.robust_z(x, axis=0)
    expected = np.array([-1000000000000.0, 0.0, 0.0, 0.0, 98000000000000.0])
    np.testing.assert_array_equal(robust_z(x, axis=0), expected)


# ---------------------------------------------------------------------------------------------
# frame_reliability
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "noise_floor, expected",
    [
        # captured: consumer.relational.frame_reliability(np.array([0.0, 0.5, 1.0, 1.5]))
        pytest.param(
            np.array([0.0, 0.5, 1.0, 1.5]), np.array([1.0, 0.25, 0.0, 0.0]), id="floor_0_to_1.5"
        ),
        # all-zero vector (every frame perfectly reliable) -- the zero-vector edge case
        # captured: consumer.relational.frame_reliability(np.zeros(5))
        pytest.param(np.zeros(5), np.array([1.0, 1.0, 1.0, 1.0, 1.0]), id="all_zeros"),
        # out-of-[0,1] noise floors exercise both clip boundaries
        # captured: consumer.relational.frame_reliability(np.array([2.0, -0.5, 0.3]))
        pytest.param(
            np.array([2.0, -0.5, 0.3]),
            np.array([0.0, 1.0, 0.48999999999999994]),
            id="clip_both_ends",
        ),
    ],
)
def test_frame_reliability(noise_floor, expected):
    np.testing.assert_array_equal(frame_reliability(noise_floor), expected)


# ---------------------------------------------------------------------------------------------
# weighted_quantile / weighted_median
# ---------------------------------------------------------------------------------------------


def test_weighted_quantile_equal_weights_brackets_split():
    """4 rows, single column, a clean 2/2 split at equal weight: the lower quartile sits on the low
    camp, the upper quartile on the high camp, and q=0.5 (the median) takes the lower tie-break."""
    vals = np.array([[1.0], [1.0], [9.0], [9.0]])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    # captured: consumer.relational.weighted_quantile(vals, w, {0.25, 0.5, 0.75})
    np.testing.assert_array_equal(weighted_quantile(vals, w, 0.25), np.array([1.0]))
    np.testing.assert_array_equal(weighted_quantile(vals, w, 0.5), np.array([1.0]))
    np.testing.assert_array_equal(weighted_quantile(vals, w, 0.75), np.array([9.0]))


def test_weighted_median_matches_quantile_point5():
    vals = np.array([[1.0], [1.0], [9.0], [9.0]])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    # captured: consumer.relational.weighted_median(vals, w)
    np.testing.assert_array_equal(weighted_median(vals, w), np.array([1.0]))


def test_weighted_median_resists_downweighted_outlier():
    """3 frames agree on 1.0, one outlier at 9.0 carries 1/10 the weight -> the median stays at the
    majority value (a weighted MEAN would leak the outlier; this must not)."""
    vals = np.array([[1.0], [1.0], [1.0], [9.0]])
    w = np.array([1.0, 1.0, 1.0, 0.1])
    # captured: consumer.relational.weighted_median(vals, w)
    np.testing.assert_array_equal(weighted_median(vals, w), np.array([1.0]))


def test_weighted_median_moves_with_highweight_majority():
    """Flip of the above: when the 9.0s carry the weight, the median moves to 9.0 -- confirms this
    is the true weighted majority value, not a min-of-many veto."""
    vals = np.array([[1.0], [9.0], [9.0]])
    w = np.array([0.1, 1.0, 1.0])
    # captured: consumer.relational.weighted_median(vals, w)
    np.testing.assert_array_equal(weighted_median(vals, w), np.array([9.0]))


def test_weighted_median_and_quantile_multicolumn_divergent_order():
    """Two columns whose per-row value order is REVERSED relative to each other, under skewed
    weights, so each column's argsort + weight-gather must be computed independently -- a
    same-order-assumed or scalar-only reimplementation would get one column right and the other
    wrong."""
    vals = np.array(
        [
            [1.0, 40.0],
            [2.0, 30.0],
            [3.0, 20.0],
            [4.0, 10.0],
        ]
    )
    w = np.array([1.0, 2.0, 3.0, 4.0])
    # captured: consumer.relational.weighted_median / weighted_quantile(vals, w, {0.3, 0.7})
    np.testing.assert_array_equal(weighted_median(vals, w), np.array([3.0, 20.0]))
    np.testing.assert_array_equal(weighted_quantile(vals, w, 0.3), np.array([2.0, 10.0]))
    np.testing.assert_array_equal(weighted_quantile(vals, w, 0.7), np.array([4.0, 20.0]))


# ---------------------------------------------------------------------------------------------
# Optional extra rigor (not the gate): live cross-check against consumer.relational, if
# `consumer` happens to be installed in this environment. Skips cleanly otherwise -- including
# after Task 1.12 deletes the consumer's originals, or in any clone that never had `consumer`.
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn, args",
    [
        pytest.param(robust_z, (_RZ_X2D, 0), id="robust_z_axis0"),
        pytest.param(robust_z, (_RZ_X2D, 1), id="robust_z_axis1"),
        pytest.param(frame_reliability, (np.array([0.0, 0.5, 1.0, 1.5]),), id="frame_reliability"),
        pytest.param(
            weighted_quantile,
            (np.array([[1.0], [1.0], [9.0], [9.0]]), np.array([1.0, 1.0, 1.0, 1.0]), 0.5),
            id="weighted_quantile",
        ),
        pytest.param(
            weighted_median,
            (np.array([[1.0], [1.0], [1.0], [9.0]]), np.array([1.0, 1.0, 1.0, 0.1])),
            id="weighted_median",
        ),
    ],
)
def test_live_cross_check_against_translation_relational(fn, args):
    translation_relational = pytest.importorskip(
        "consumer.relational",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    live_fn = getattr(translation_relational, fn.__name__)
    np.testing.assert_array_equal(fn(*args), live_fn(*args))
