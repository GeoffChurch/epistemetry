"""Comparison helper for this suite's FROZEN REGRESSION LITERALS.

WHAT THESE LITERALS ARE. They were captured from the consumer repo implementations during
the Phase-1 relocation, but those sources no longer exist -- `bd39181` deleted the
cross-check tests when the flip removed the modules they compared against. So a
literal here is a regression gate on THIS code's own past output, not a live cross-check
against a second implementation. Tests moved onto this helper are renamed `matches_frozen`;
`matches_translation` describes a comparison that has not been possible since bd39181.

WHY NOT atol=0. Two distinct problems, and only the first is the famous one.

  1. LAST-BIT DRIFT. These quantities go through `svd` / `eigh` / `lstsq`, whose final bits move
     with the BLAS build, the numpy version and summation order -- e.g. `nuclear_ratio`
     1.1038913607671161 against 1.103891360767116, ~1e-16 relative. `FROZEN_RTOL` is four
     orders of magnitude looser than that and still far tighter than any change to the
     mathematics could hide under.

  2. LITERALS THAT PIN NUMERICAL NOISE. `test_spectral.py`'s `_EXPECTED_E["spectrum_ratio"]` is
     `[1.1534, 1.62e-16, 2.67e-17, 7.45e-33, 2.33e-34, 4.58e-50]`. Only the leading entry is a
     singular-value ratio; the rest are the decomposition's own noise floor, 16 to 50 orders
     below it. `4.583657701281343e-50` is not a value any implementation can reproduce, and the
     observed drift there is 1.2% RELATIVE -- no rtol fixes it, because the quantity has no
     significant digits to agree on.

     So a SEQUENCE is compared with an absolute floor scaled to its OWN leading magnitude:
     `atol = FROZEN_RTOL * max|expected|`. Entries that far below their siblings are
     indistinguishable from zero at the precision the leading entry carries, and pinning them
     was always a mistake. Scalars keep `atol=0` -- a lone small number (`resid_mean` at 5e-16)
     is the whole quantity, not a tail entry, and there is nothing to scale it against.

WHERE BIT-IDENTITY IS STILL THE CONTRACT, and stays:
  - `epistemetry_cert/` in a consumer -- the cross-repo certifier, atol=0 against
    the recorded injection/golden baseline. Untouched by this module.
  - Same-arithmetic migration gates in this suite (`Consensus.present` reproducing `verdict`,
    `store`->`read`->`verdict` reproducing `consensus_anomaly`, batched-vs-single parity), and
    everything not routed through a LAPACK decomposition -- `frame_reliability`,
    `weighted_median`, `merge`, `row_discrepancy`. Both sides run the same operations in the
    same order there, so a difference is a defect, not drift. Those keep
    `np.testing.assert_array_equal` and must not be moved onto this helper.
"""
from __future__ import annotations

import numpy as np

FROZEN_RTOL = 1e-12


def _scaled_atol(expected: np.ndarray) -> float:
    """`FROZEN_RTOL * max|expected|` -- the absolute floor below which an entry is noise
    relative to its own siblings. 0.0 for an all-zero expectation, which then compares
    exactly, as it should: a structural zero is structural."""
    finite = expected[np.isfinite(expected)]
    return FROZEN_RTOL * float(np.max(np.abs(finite))) if finite.size else 0.0


def _allclose(actual, expected, where: str) -> None:
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    assert act.shape == exp.shape, f"{where}: shape {act.shape} != expected {exp.shape}"
    atol = _scaled_atol(exp) if exp.ndim else 0.0      # scalars get no sibling scale
    np.testing.assert_allclose(act, exp, rtol=FROZEN_RTOL, atol=atol, err_msg=f"at {where}")


def assert_frozen(actual, expected, *, path: str = "") -> None:
    """Recursively compare `actual` against a frozen literal `expected`.

    dicts recurse per key (key sets checked first, so a missing field fails as a missing
    field). `None`, strings, bools and integers compare EXACTLY -- they are absent-values,
    labels, counts and indices, where there is no drift to absorb and an off-by-one is a real
    defect. Numeric sequences and scalars go to `_allclose` above.
    """
    where = path or "<root>"

    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: expected dict, got {type(actual).__name__}"
        assert actual.keys() == expected.keys(), (
            f"{where}: key mismatch -- only in actual {sorted(actual.keys() - expected.keys())}, "
            f"only in expected {sorted(expected.keys() - actual.keys())}"
        )
        for k in expected:
            assert_frozen(actual[k], expected[k], path=f"{where}.{k}")
        return

    # Before the numeric paths. `bool` is named ahead of `int` for the reader: in Python a bool
    # IS an int, and both want exact equality here anyway.
    if expected is None or isinstance(expected, (bool, str, int, np.integer)):
        assert actual == expected or (actual is None and expected is None), (
            f"{where}: {actual!r} != expected {expected!r}"
        )
        return

    _allclose(actual, expected, where)


def assert_frozen_array(actual, expected) -> None:
    """Frozen-literal comparison for a whole ndarray. Shape is checked first, so a shape change
    fails as one rather than as a value mismatch."""
    _allclose(actual, expected, "<array>")
