"""The Gaussian core of the decision layer (docs/superpowers/specs/2026-10-11-decision-layer-design.md §1): a
linear-Gaussian belief over latent units read through POTENTIAL measurements, every one declared up front with one
joint noise covariance, and actions that make more of them present. Checked against dense joint-Gaussian
conditioning and against simulation of the measurement process."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.design.belief import LinearGaussian, posterior, revise

N_UNITS = 4
# Potential measurements: 0-3 each unit's forecast now; 4, 5 refined forecasts of units 0 and 1 (nested: the
# forecast now is the refined one plus independent extra error); 6 an exact reading of unit 2; 7 a contrast.
ROWS = np.vstack([np.eye(4), np.eye(4)[:2], np.eye(4)[2:3], [[0.5, 0.5, -0.5, -0.5]]])
NOW = np.array([True, True, True, True, False, False, False, False])


def _noise_map(seed: int) -> np.ndarray:
    """A linear map from independent standard draws to the 8 measurement errors, so the joint noise covariance is
    consistent by construction: errors share an arm component (units 0, 1 and units 2, 3) and a group component;
    the refined forecasts carry a quarter of the variance; the exact reading carries none."""
    rng = np.random.default_rng(seed)
    sd = np.array([0.8, 1.1, 0.6, 0.9])
    A = np.zeros((8, 12))
    for u in range(4):
        A[u, 0] = 0.3 * sd[u]                          # group
        A[u, 1 + u // 2] = 0.6 * sd[u]                 # arm
        A[u, 3 + u] = 0.5 * sd[u]                      # the part a refinement keeps
        A[u, 7 + u] = 0.55 * sd[u]                     # the part a refinement removes
    for j, u in ((4, 0), (5, 1)):                      # refined = now minus its removable part
        A[j] = A[u]
        A[j, 7 + u] = 0.0
    A[7, 11] = 0.7 + 0.1 * rng.random()                # the contrast reading's own error
    return A


def _belief(values: np.ndarray, present: np.ndarray, A: np.ndarray) -> LinearGaussian:
    same_arm = np.kron(np.eye(2), np.ones((2, 2)))
    same_seed = np.kron(np.ones((2, 2)), np.eye(2))
    prior_cov = 4.0 * same_arm + 0.5 * same_seed + 0.3 * np.eye(4)
    return LinearGaussian(prior_mean=np.array([1.0, 1.0, -1.0, -1.0]), prior_cov=prior_cov, rows=ROWS,
                          values=np.where(present, values, np.nan), noise_cov=A @ A.T, present=present)


def _dense(b: LinearGaussian) -> tuple[np.ndarray, np.ndarray]:
    """Posterior by the joint Gaussian of (units, present measurements) and its Schur complement."""
    p = b.present
    H, R = b.rows[p], b.noise_cov[np.ix_(p, p)]
    n = len(b.prior_mean)
    joint = np.block([[b.prior_cov, b.prior_cov @ H.T], [H @ b.prior_cov, H @ b.prior_cov @ H.T + R]])
    sxx, sxy, syy = joint[:n, :n], joint[:n, n:], joint[n:, n:]
    return (b.prior_mean + sxy @ np.linalg.solve(syy, b.values[p] - H @ b.prior_mean),
            sxx - sxy @ np.linalg.solve(syy, sxy.T))


def test_posterior_is_dense_gaussian_conditioning() -> None:
    A = _noise_map(0)
    b = _belief(np.random.default_rng(0).normal(size=8), NOW, A)
    s = posterior(b)
    mean, cov = _dense(b)
    np.testing.assert_allclose(s.mean, mean, atol=1e-10)
    np.testing.assert_allclose(s.cov, cov, atol=1e-10)


def test_absent_measurements_are_as_if_their_rows_were_not_there() -> None:
    A = _noise_map(1)
    b = _belief(np.random.default_rng(1).normal(size=8), NOW, A)
    keep = np.flatnonzero(NOW)
    without = LinearGaussian(prior_mean=b.prior_mean, prior_cov=b.prior_cov, rows=b.rows[keep],
                             values=b.values[keep], noise_cov=b.noise_cov[np.ix_(keep, keep)],
                             present=np.ones(len(keep), dtype=bool))
    np.testing.assert_allclose(posterior(b).mean, posterior(without).mean, atol=1e-12)
    np.testing.assert_allclose(posterior(b).cov, posterior(without).cov, atol=1e-12)


def test_with_nothing_present_the_posterior_is_the_prior() -> None:
    A = _noise_map(2)
    b = _belief(np.zeros(8), np.zeros(8, dtype=bool), A)
    np.testing.assert_allclose(posterior(b).mean, b.prior_mean)
    np.testing.assert_allclose(posterior(b).cov, b.prior_cov)


def test_revision_shift_is_the_law_of_total_covariance() -> None:
    """Simulate the world (units from the prior, every potential measurement from the noise map) and compare the
    posterior mean's change, now to after, with the revision's shift covariance on two functionals."""
    A = _noise_map(3)
    rng = np.random.default_rng(3)
    after = NOW | np.array([False, False, False, False, True, True, False, True])   # refine 0 and 1, read the contrast
    F = np.array([[0.5, 0.5, -0.5, -0.5], [1.0, 0.0, 0.0, 0.0]])
    rv = revise(_belief(np.zeros(8), NOW, A), after, F)
    lc = np.linalg.cholesky(_belief(np.zeros(8), NOW, A).prior_cov)
    shifts = []
    for _ in range(20000):
        theta = np.array([1.0, 1.0, -1.0, -1.0]) + lc @ rng.standard_normal(4)
        y = ROWS @ theta + A @ rng.standard_normal(A.shape[1])
        shifts.append(F @ (posterior(_belief(y, after, A)).mean - posterior(_belief(y, NOW, A)).mean))
    np.testing.assert_allclose(np.cov(np.array(shifts).T), rv.shift_cov, rtol=0.05, atol=0.01)
    np.testing.assert_allclose(rv.cov_now - rv.cov_after, rv.shift_cov, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(rv.shift_cov) > -1e-12)


def test_an_exact_reading_pins_its_unit_and_moves_its_correlated_sibling() -> None:
    A = _noise_map(4)
    after = NOW.copy()
    after[6] = True
    rv = revise(_belief(np.zeros(8), NOW, A), after, np.eye(4))
    assert rv.cov_after[2, 2] == pytest.approx(0.0, abs=1e-10)
    assert rv.shift_cov[3, 3] > 0                       # unit 3 shares unit 2's arm error, so it learns too


def test_a_measurement_cannot_be_withdrawn() -> None:
    A = _noise_map(5)
    gone = NOW.copy()
    gone[0] = False
    with pytest.raises(ValueError, match="withdraws"):
        revise(_belief(np.zeros(8), NOW, A), gone, np.eye(4))


def test_a_present_measurement_needs_a_finite_value() -> None:
    A = _noise_map(6)
    v = np.zeros(8)
    v[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        LinearGaussian(prior_mean=np.zeros(4), prior_cov=np.eye(4), rows=ROWS, values=v, noise_cov=A @ A.T,
                       present=NOW)


def test_covariances_must_be_positive_semidefinite() -> None:
    A = _noise_map(7)
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearGaussian(prior_mean=np.zeros(4), prior_cov=-np.eye(4), rows=ROWS, values=np.zeros(8),
                       noise_cov=A @ A.T, present=NOW)
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearGaussian(prior_mean=np.zeros(4), prior_cov=np.eye(4), rows=ROWS, values=np.zeros(8),
                       noise_cov=-(A @ A.T), present=NOW)
