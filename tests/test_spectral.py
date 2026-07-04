"""Tests for kernelcore.spectral -- GENERATOR 2 (the difference-spectrum affine-fit + SVD read),
relocated 1:1 VERBATIM from consumer/geometry.py (Task 1.5 of
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). Unlike
residual.py (Task 1.4, which combined two source files and so earned a new provenance docstring),
spectral.py is a byte-for-byte copy of the WHOLE of geometry.py -- every top-level def/class,
including the original module docstring, unchanged. Naturalization (the difference_spectrum
rename/API cleanup floated in the design spec's Sec 7) is explicitly DEFERRED here; this task moves
the code, nothing else.

geometry.py's only public callable is `difference_spectrum`, which returns a single
`DifferenceSpectrum` dataclass whose FIELDS are the "spectrum-ratio/block functionals" the task
brief names by example (nuclear_ratio, thickness_pr_ratio, radial_r2, attractor_offcentroid,
offset_norm, ...) -- there are no separate top-level functions by those names. So the gate below is
fixture coverage of `difference_spectrum` broad enough that every one of those fields is exercised
in a non-trivial regime at least once, including three edge branches (exact hyp==gold degeneracy,
zero-difference-energy, and a gross-outlier residual case), plus a direct capture of the private
`_participation_ratio` helper for extra rigor (it directly feeds thickness_pr_ratio; not part of
the "public function" gate itself, but copied byte-for-byte too and worth pinning independently --
mirrors Task 1.4's precedent of separately pinning fit_psd_lowrank alongside coembedding_em).

Following Task 1.2-1.4's precedent, kernelcore is a STANDALONE repo: this file deliberately does
NOT import `consumer` anywhere in its required (non-skippable) tests -- that would couple the
two repos and break at the Task-1.12 flip, when the consumer's own copies of these functions are
deleted. Instead every `expected` literal below is FROZEN, captured from consumer.geometry's
real `difference_spectrum` / `_participation_ratio` -- the SOURCE OF TRUTH -- on the exact fixed
inputs given in the same test, via a throwaway (uncommitted) script equivalent to:

    import dataclasses
    import numpy as np
    from consumer.geometry import difference_spectrum, _participation_ratio

    def _mat(n, d, seed):
        rng = np.random.default_rng(seed)
        V = rng.standard_normal((n, d))
        return V / np.linalg.norm(V, axis=1, keepdims=True)

    # Fixture A: hyp == gold exactly.
    G_A = _mat(5, 6, seed=1); H_A = G_A.copy()
    print(repr(dataclasses.asdict(difference_spectrum(H_A, G_A))))

    # Fixture B: pure centroid mean-reversion.
    G_B = _mat(6, 8, seed=2); mu_B = G_B.mean(0); eps_B = 0.3
    H_B = mu_B + (1 - eps_B) * (G_B - mu_B)
    print(repr(dataclasses.asdict(difference_spectrum(H_B, G_B))))

    # Fixture C: off-center attractor.
    G_C = _mat(6, 8, seed=3); mu_C = G_C.mean(0)
    a_C = mu_C + 3.0 * np.ones_like(mu_C); eps_C = 0.4
    H_C = a_C + (1 - eps_C) * (G_C - a_C)
    print(repr(dataclasses.asdict(difference_spectrum(H_C, G_C))))

    # Fixture D: isotropic per-sentence noise, no collapse.
    G_D = _mat(7, 9, seed=4)
    H_D = G_D + 0.15 * np.random.default_rng(90).standard_normal(G_D.shape)
    print(repr(dataclasses.asdict(difference_spectrum(H_D, G_D))))

    # Fixture E: single gross-error row.
    G_E = _mat(8, 6, seed=5); H_E = G_E.copy(); H_E[3] = -G_E[3]
    print(repr(dataclasses.asdict(difference_spectrum(H_E, G_E))))

    # _participation_ratio direct capture.
    print(repr(_participation_ratio(np.array([5.0, 3.0, 1.0, 0.5]))))
    print(repr(_participation_ratio(np.zeros(3))))

which printed (numpy 1.26.4) the literals embedded in the tests below.

Comparisons are exact equality on `dataclasses.asdict(result)` dicts (atol=0): identical numpy ops
on identical inputs are bit-reproducible on the same numpy version/hardware (already validated
in-repo by Task 1.4's coembedding_em test, which pins raw np.linalg.eigh output the same way), so
any drift from a byte-identical copy shows up immediately. NOTE: comparing DATACLASS INSTANCES
directly across the two modules (kernelcore.spectral.DifferenceSpectrum vs
consumer.geometry.DifferenceSpectrum) would NOT work even for identical field values -- the
generated `__eq__` short-circuits on `other.__class__ is self.__class__`, which is False for two
independently-defined dataclasses of the same shape -- so every comparison below goes through
`dataclasses.asdict()` first (plain dicts compare by value, not identity).

The final block below is optional extra rigor: a live cross-check against consumer.geometry that
skips cleanly (pytest.importorskip) when the consumer isn't installed -- e.g. after Task 1.12
deletes the consumer's originals. It is not the gate; the frozen-literal tests above are.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kernelcore.spectral import DifferenceSpectrum, _participation_ratio, difference_spectrum


def _mat(n, d, seed):
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((n, d))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------------
# Fixture A -- hyp == gold exactly: alpha=1.0, eps=0.0 exactly -> attractor_offcentroid is None
# (the `abs(eps) > 1e-12` guard's False branch) AND d_energy == 0 -> radial_r2/aligned_energy take
# their zero-energy `else` branches, while spectrum_ratio (gated on rank alone, not d_energy) still
# populates with exact zeros. One fixture, three distinct edge branches.
# ---------------------------------------------------------------------------------------------

_FIX_A_G = _mat(5, 6, seed=1)
_FIX_A_H = _FIX_A_G.copy()

_EXPECTED_A = {
    "n": 5, "alpha": 1.0, "eps": 0.0, "r2": 1.0, "offset_norm": 0.0,
    "attractor_offcentroid": None, "radial_r2": 0.0, "aligned_energy": 0.0,
    "thickness_pr_ratio": 1.0, "nuclear_ratio": 1.0,
    "spectrum_ratio": [0.0, 0.0, 0.0, 0.0], "spectrum_ratio_mean": 0.0,
    "resid_mean": 0.0, "resid_p95": 0.0, "resid_max_id": 0,
}


def test_difference_spectrum_exact_match_hits_none_and_zero_energy_branches():
    # captured: consumer.geometry.difference_spectrum(_FIX_A_H, _FIX_A_G)
    result = difference_spectrum(_FIX_A_H, _FIX_A_G)
    assert isinstance(result, DifferenceSpectrum)
    assert dataclasses.asdict(result) == _EXPECTED_A


# ---------------------------------------------------------------------------------------------
# Fixture B -- pure centroid mean-reversion (consumer/tests/test_geometry.py's
# test_mean_reversion_recovered scenario): radial_r2/aligned_energy ~1, attractor == centroid,
# nuclear_ratio == 1-eps (scale shrinks by exactly the contraction).
# ---------------------------------------------------------------------------------------------

_FIX_B_G = _mat(6, 8, seed=2)
_FIX_B_MU = _FIX_B_G.mean(0)
_FIX_B_EPS = 0.3
_FIX_B_H = _FIX_B_MU + (1 - _FIX_B_EPS) * (_FIX_B_G - _FIX_B_MU)

_EXPECTED_B = {
    "n": 6, "alpha": 0.7000000000000001, "eps": 0.29999999999999993, "r2": 1.0,
    "offset_norm": 2.5468881107744468e-17, "attractor_offcentroid": 5.753590332141917e-17,
    "radial_r2": 1.0000000000000002, "aligned_energy": 0.9999999999999997,
    "thickness_pr_ratio": 1.0000000000000002, "nuclear_ratio": 0.6999999999999998,
    "spectrum_ratio": [0.3, 0.29999999999999993, 0.3, 0.3, 0.2999999999999999],
    "spectrum_ratio_mean": 0.29999999999999993,
    "resid_mean": 1.2369580720513324e-16, "resid_p95": 1.7592062364506276e-16, "resid_max_id": 3,
}


def test_difference_spectrum_pure_mean_reversion_matches_translation():
    # captured: consumer.geometry.difference_spectrum(_FIX_B_H, _FIX_B_G)
    result = difference_spectrum(_FIX_B_H, _FIX_B_G)
    assert dataclasses.asdict(result) == _EXPECTED_B


# ---------------------------------------------------------------------------------------------
# Fixture C -- off-center attractor (consumer/tests/test_geometry.py's
# test_offcenter_attractor_located scenario): nonzero offset_norm, attractor_offcentroid large
# (the constant-offset component the module docstring says centering would destroy).
# ---------------------------------------------------------------------------------------------

_FIX_C_G = _mat(6, 8, seed=3)
_FIX_C_MU = _FIX_C_G.mean(0)
_FIX_C_A = _FIX_C_MU + 3.0 * np.ones_like(_FIX_C_MU)
_FIX_C_EPS = 0.4
_FIX_C_H = _FIX_C_A + (1 - _FIX_C_EPS) * (_FIX_C_G - _FIX_C_A)

_EXPECTED_C = {
    "n": 6, "alpha": 0.5999999999999999, "eps": 0.40000000000000013, "r2": 1.0,
    "offset_norm": 3.394112549695428, "attractor_offcentroid": 8.485281374238568,
    "radial_r2": 0.9999999999999998, "aligned_energy": 0.9999999999999991,
    "thickness_pr_ratio": 0.9999999999999999, "nuclear_ratio": 0.5999999999999999,
    "spectrum_ratio": [0.3999999999999998, 0.40000000000000024, 0.4000000000000001,
                        0.40000000000000013, 0.3999999999999999],
    "spectrum_ratio_mean": 0.4,
    "resid_mean": 5.020938112997437e-16, "resid_p95": 5.765800989974673e-16, "resid_max_id": 1,
}


def test_difference_spectrum_offcenter_attractor_matches_translation():
    # captured: consumer.geometry.difference_spectrum(_FIX_C_H, _FIX_C_G)
    result = difference_spectrum(_FIX_C_H, _FIX_C_G)
    assert dataclasses.asdict(result) == _EXPECTED_C


# ---------------------------------------------------------------------------------------------
# Fixture D -- isotropic per-sentence noise, no systematic collapse (consumer/tests/
# test_geometry.py's test_honest_noise_is_not_collapse scenario): low radial_r2 (errors aren't
# radial), r2/nuclear_ratio/thickness_pr_ratio all land near-but-not-exactly 1 -- a qualitatively
# different numeric regime from the exact-affine fixtures above.
# ---------------------------------------------------------------------------------------------

_FIX_D_G = _mat(7, 9, seed=4)
_FIX_D_H = _FIX_D_G + 0.15 * np.random.default_rng(90).standard_normal(_FIX_D_G.shape)

_EXPECTED_D = {
    "n": 7, "alpha": 0.9450067330251352, "eps": 0.05499326697486484, "r2": 0.8058074645507362,
    "offset_norm": 0.2209520364521507, "attractor_offcentroid": 4.017801607479308,
    "radial_r2": 0.01385758742118418, "aligned_energy": 0.5665544125583923,
    "thickness_pr_ratio": 1.051117820562695, "nuclear_ratio": 1.0735101048070246,
    "spectrum_ratio": [0.4884710367630953, 0.4281676356861109, 0.4475493193479774,
                        0.4967332182277925, 0.48377171728837043, 0.5900505302067237],
    "spectrum_ratio_mean": 0.48912390958667834,
    "resid_mean": 0.42824645669867056, "resid_p95": 0.48048277677146967, "resid_max_id": 3,
}


def test_difference_spectrum_isotropic_noise_matches_translation():
    # captured: consumer.geometry.difference_spectrum(_FIX_D_H, _FIX_D_G)
    result = difference_spectrum(_FIX_D_H, _FIX_D_G)
    assert dataclasses.asdict(result) == _EXPECTED_D


# ---------------------------------------------------------------------------------------------
# Fixture E -- a single gross-error row (consumer/tests/test_geometry.py's
# test_residual_flags_outlier scenario): exercises resid_p95 >> resid_mean and resid_max_id
# correctly locating the corrupted row (index 3).
# ---------------------------------------------------------------------------------------------

_FIX_E_G = _mat(8, 6, seed=5)
_FIX_E_H = _FIX_E_G.copy()
_FIX_E_H[3] = -_FIX_E_G[3]

_EXPECTED_E = {
    "n": 8, "alpha": 0.8049802113479434, "eps": 0.1950197886520566, "r2": 0.5429849079493063,
    "offset_norm": 0.25, "attractor_offcentroid": 1.281921192346465,
    "radial_r2": 0.0651881112317238, "aligned_energy": 0.9999999999999998,
    "thickness_pr_ratio": 1.0799058010667046, "nuclear_ratio": 1.103891360767116,
    "spectrum_ratio": [1.1534087420375532, 1.6213519622156098e-16, 2.6686033673939977e-17,
                        7.44829892725074e-33, 2.3252168986572025e-34, 4.583657701281343e-50],
    "spectrum_ratio_mean": 0.19223479033959223,
    "resid_mean": 0.4563010652761932, "resid_p95": 1.179759640653362, "resid_max_id": 3,
}


def test_difference_spectrum_gross_outlier_matches_translation():
    # captured: consumer.geometry.difference_spectrum(_FIX_E_H, _FIX_E_G)
    result = difference_spectrum(_FIX_E_H, _FIX_E_G)
    assert dataclasses.asdict(result) == _EXPECTED_E
    # sanity-anchor beyond the frozen literal: the corrupted row really is the flagged one
    assert result.resid_max_id == 3
    assert result.resid_p95 > 2 * result.resid_mean


# ---------------------------------------------------------------------------------------------
# DifferenceSpectrum -- structural check that the class itself (not just the function) was copied
# verbatim: it must stay a FROZEN dataclass (mutating a field must raise), matching geometry.py's
# `@dataclass(frozen=True)` decorator.
# ---------------------------------------------------------------------------------------------


def test_difference_spectrum_is_frozen_dataclass():
    result = difference_spectrum(_FIX_A_H, _FIX_A_G)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.n = 999


# ---------------------------------------------------------------------------------------------
# _participation_ratio -- internal helper (leading underscore -> not part of the "public function"
# gate above), pinned directly anyway for extra rigor since it directly feeds thickness_pr_ratio
# and is otherwise only exercised indirectly. Bonus coverage, not the gate.
# ---------------------------------------------------------------------------------------------


def test_participation_ratio_matches_translation():
    # captured: consumer.geometry._participation_ratio(np.array([5.0, 3.0, 1.0, 0.5]))
    assert _participation_ratio(np.array([5.0, 3.0, 1.0, 0.5])) == 1.7573587907716786


def test_participation_ratio_zero_singular_values_matches_translation():
    # captured: consumer.geometry._participation_ratio(np.zeros(3))  -- the denom<=0 guard
    assert _participation_ratio(np.zeros(3)) == 0.0


# ---------------------------------------------------------------------------------------------
# Optional extra rigor (not the gate): live cross-check against consumer.geometry, if
# `consumer` happens to be installed in this environment. Skips cleanly otherwise -- including
# after Task 1.12 deletes the consumer's originals, or in any clone that never had `consumer`.
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "H, G",
    [
        pytest.param(_FIX_A_H, _FIX_A_G, id="exact_match"),
        pytest.param(_FIX_B_H, _FIX_B_G, id="mean_reversion"),
        pytest.param(_FIX_C_H, _FIX_C_G, id="offcenter_attractor"),
        pytest.param(_FIX_D_H, _FIX_D_G, id="isotropic_noise"),
        pytest.param(_FIX_E_H, _FIX_E_G, id="gross_outlier"),
    ],
)
def test_live_cross_check_difference_spectrum_against_translation_geometry(H, G):
    translation_geometry = pytest.importorskip(
        "consumer.geometry",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    local = dataclasses.asdict(difference_spectrum(H, G))
    live = dataclasses.asdict(translation_geometry.difference_spectrum(H, G))
    assert local == live  # asdict() first: cross-module dataclass __eq__ is class-identity-gated (see module docstring)


def test_live_cross_check_participation_ratio_against_translation_geometry():
    translation_geometry = pytest.importorskip(
        "consumer.geometry",
        reason="consumer repo not installed here; the frozen-literal tests above are the standalone gate",
    )
    sv = np.array([5.0, 3.0, 1.0, 0.5])
    assert _participation_ratio(sv) == translation_geometry._participation_ratio(sv)
