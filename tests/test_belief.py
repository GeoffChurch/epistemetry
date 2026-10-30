"""The Gaussian core (`epistemetry.stats.belief`, the decision layer's reference `Belief`): a linear-Gaussian belief
over latent units read through POTENTIAL measurements, every one declared up front with its predecessor and one
joint noise covariance, and actions that take more of them. Checked against dense joint-Gaussian conditioning and
against simulation of the measurement process."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.stats.belief import LinearGaussian

N_UNITS = 4
# Potential measurements: 0-3 each unit's forecast now; 4, 5 refined forecasts of units 0 and 1 (nested: the
# forecast now is the refined one plus independent extra error); 6 an exact reading of unit 2; 7 a contrast.
ROWS = np.vstack([np.eye(4), np.eye(4)[:2], np.eye(4)[2:3], [[0.5, 0.5, -0.5, -0.5]]])
NOW = np.array([True, True, True, True, False, False, False, False])
#: The refined forecasts of units 0 and 1 follow their forecasts now.
PREDECESSOR = np.array([-1, -1, -1, -1, 0, 1, -1, -1])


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
                          values=np.where(present, values, np.nan), noise_cov=A @ A.T, present=present,
                          predecessor=PREDECESSOR)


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
    s = b.posterior()
    mean, cov = _dense(b)
    np.testing.assert_allclose(s.mean, mean, atol=1e-10)
    np.testing.assert_allclose(s.cov, cov, atol=1e-10)


def test_absent_measurements_are_as_if_their_rows_were_not_there() -> None:
    A = _noise_map(1)
    b = _belief(np.random.default_rng(1).normal(size=8), NOW, A)
    keep = np.flatnonzero(NOW)
    without = LinearGaussian(prior_mean=b.prior_mean, prior_cov=b.prior_cov, rows=b.rows[keep],
                             values=b.values[keep], noise_cov=b.noise_cov[np.ix_(keep, keep)],
                             present=np.ones(len(keep), dtype=bool), predecessor=np.full(len(keep), -1))
    np.testing.assert_allclose(b.posterior().mean, without.posterior().mean, atol=1e-12)
    np.testing.assert_allclose(b.posterior().cov, without.posterior().cov, atol=1e-12)


def test_with_nothing_present_the_posterior_is_the_prior() -> None:
    A = _noise_map(2)
    b = _belief(np.zeros(8), np.zeros(8, dtype=bool), A)
    np.testing.assert_allclose(b.posterior().mean, b.prior_mean)
    np.testing.assert_allclose(b.posterior().cov, b.prior_cov)


def test_revision_shift_is_the_law_of_total_covariance() -> None:
    """Simulate the world (units from the prior, every potential measurement from the noise map) and compare the
    posterior mean's change, now to after, with the revision's shift covariance on two functionals."""
    A = _noise_map(3)
    rng = np.random.default_rng(3)
    after = NOW | np.array([False, False, False, False, True, True, False, True])   # refine 0 and 1, read the contrast
    F = np.array([[0.5, 0.5, -0.5, -0.5], [1.0, 0.0, 0.0, 0.0]])
    rv = _belief(np.zeros(8), NOW, A).revise(after, F)
    lc = np.linalg.cholesky(_belief(np.zeros(8), NOW, A).prior_cov)
    shifts = []
    for _ in range(20000):
        theta = np.array([1.0, 1.0, -1.0, -1.0]) + lc @ rng.standard_normal(4)
        y = ROWS @ theta + A @ rng.standard_normal(A.shape[1])
        shifts.append(F @ (_belief(y, after, A).posterior().mean - _belief(y, NOW, A).posterior().mean))
    np.testing.assert_allclose(np.cov(np.array(shifts).T), rv.shift_cov, rtol=0.05, atol=0.01)
    np.testing.assert_allclose(rv.cov_now - rv.cov_after, rv.shift_cov, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(rv.shift_cov) > -1e-12)


def test_an_exact_reading_pins_its_unit_and_moves_its_correlated_sibling() -> None:
    A = _noise_map(4)
    after = NOW.copy()
    after[6] = True
    rv = _belief(np.zeros(8), NOW, A).revise(after, np.eye(4))
    assert rv.cov_after[2, 2] == pytest.approx(0.0, abs=1e-10)
    assert rv.shift_cov[3, 3] > 0                       # unit 3 shares unit 2's arm error, so it learns too


def test_an_action_is_only_what_it_adds() -> None:
    """Information only accumulates: an action is the measurements to take, so a mask that leaves out the present
    measurements revises exactly as one that repeats them."""
    A = _noise_map(5)
    b = _belief(np.zeros(8), NOW, A)
    contrast = np.zeros(8, dtype=bool)
    contrast[7] = True
    np.testing.assert_array_equal(b.revise(contrast, np.eye(4)).cov_after,
                                  b.revise(NOW | contrast, np.eye(4)).cov_after)
    assert b.adds(contrast) and not b.adds(NOW)


def test_a_measurement_waits_for_its_predecessor() -> None:
    A = _noise_map(8)
    b = _belief(np.zeros(8), np.zeros(8, dtype=bool), A)
    refine = np.zeros(8, dtype=bool)
    refine[4] = True
    with pytest.raises(ValueError, match="predecessor 0"):
        b.revise(refine, np.eye(4))
    with pytest.raises(ValueError, match="predecessor 0"):
        b.believe(refine)
    together = refine.copy()
    together[0] = True                                  # taken with its predecessor: allowed
    assert b.revise(together, np.eye(4)).cov_after[0, 0] < b.prior_cov[0, 0]


def test_a_predecessor_names_another_measurement() -> None:
    A = _noise_map(9)
    for bad in (np.array([-1, -1, -1, -1, 4, 1, -1, -1]), np.array([-1, -1, -1, -1, 8, 1, -1, -1]),
                np.array([-2, -1, -1, -1, 0, 1, -1, -1]), PREDECESSOR.astype(float)):
        with pytest.raises(ValueError, match="predecessor"):
            LinearGaussian(prior_mean=np.zeros(4), prior_cov=np.eye(4), rows=ROWS, values=np.zeros(8),
                           noise_cov=A @ A.T, present=NOW, predecessor=bad)


def test_believing_a_measurement_keeps_the_mean_and_shrinks_the_covariance_as_taking_it_would() -> None:
    A = _noise_map(10)
    b = _belief(np.random.default_rng(10).normal(size=8), NOW, A)
    refine = np.zeros(8, dtype=bool)
    refine[4] = True
    believed = b.believe(refine)
    np.testing.assert_allclose(believed.posterior().mean, b.posterior().mean, atol=1e-10)
    np.testing.assert_allclose(believed.posterior().cov, b.revise(refine, np.eye(4)).cov_after, atol=1e-10)
    assert believed.present[4] and not b.present[4]


def test_a_present_measurement_needs_a_finite_value() -> None:
    A = _noise_map(6)
    v = np.zeros(8)
    v[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        LinearGaussian(prior_mean=np.zeros(4), prior_cov=np.eye(4), rows=ROWS, values=v, noise_cov=A @ A.T,
                       present=NOW, predecessor=PREDECESSOR)


def test_covariances_must_be_positive_semidefinite() -> None:
    A = _noise_map(7)
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearGaussian(prior_mean=np.zeros(4), prior_cov=-np.eye(4), rows=ROWS, values=np.zeros(8),
                       noise_cov=A @ A.T, present=NOW, predecessor=PREDECESSOR)
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearGaussian(prior_mean=np.zeros(4), prior_cov=np.eye(4), rows=ROWS, values=np.zeros(8),
                       noise_cov=-(A @ A.T), present=NOW, predecessor=PREDECESSOR)


def test_the_predictive_of_new_measurements_is_their_joint_gaussian_conditional() -> None:
    """What a measurement not yet taken is expected to read, given those taken: the conditional of the joint
    Gaussian of every measurement (y = H x + e), against which an escalation rule standardizes the result."""
    A = _noise_map(11)
    b = _belief(np.random.default_rng(11).normal(size=8), NOW, A)
    take = np.zeros(8, dtype=bool)
    take[[4, 6, 7]] = True
    mean, cov = b.predictive(take)
    full = b.rows @ b.prior_cov @ b.rows.T + b.noise_cov
    mu = b.rows @ b.prior_mean
    p, t = b.present, take & ~b.present
    s_tp, s_pp = full[np.ix_(t, p)], full[np.ix_(p, p)]
    np.testing.assert_allclose(mean, mu[t] + s_tp @ np.linalg.solve(s_pp, b.values[p] - mu[p]), atol=1e-10)
    np.testing.assert_allclose(cov, full[np.ix_(t, t)] - s_tp @ np.linalg.solve(s_pp, s_tp.T), atol=1e-10)


def test_with_nothing_taken_the_predictive_is_the_prior_predictive() -> None:
    A = _noise_map(12)
    b = _belief(np.zeros(8), np.zeros(8, dtype=bool), A)
    take = np.zeros(8, dtype=bool)
    take[[0, 7]] = True
    mean, cov = b.predictive(take)
    np.testing.assert_allclose(mean, (b.rows @ b.prior_mean)[take], atol=1e-12)
    full = b.rows @ b.prior_cov @ b.rows.T + b.noise_cov
    np.testing.assert_allclose(cov, full[np.ix_(take, take)], atol=1e-12)


def test_the_predictive_refuses_a_measurement_before_its_predecessor() -> None:
    A = _noise_map(13)
    b = _belief(np.zeros(8), np.zeros(8, dtype=bool), A)
    take = np.zeros(8, dtype=bool)
    take[4] = True
    with pytest.raises(ValueError, match="predecessor"):
        b.predictive(take)


def test_the_psd_root_does_not_depend_on_the_eigenvectors_signs() -> None:
    """Each eigenvector's sign is fixed (its largest entry positive), so a draw does not depend on which signs the
    eigensolver returns (they vary with the BLAS's thread count), and the columns stay in the eigenvalues' order, so
    every action's largest shift reads the same random numbers."""
    from unittest import mock

    from epistemetry.stats.belief import psd_root
    rng = np.random.default_rng(3)
    a = rng.normal(size=(5, 3))
    cov = a @ a.T                                       # rank 3: a shift covariance is often low-rank
    root = psd_root(cov)
    np.testing.assert_allclose(root @ root.T, cov, atol=1e-10)
    w, v = np.linalg.eigh(cov)
    np.testing.assert_allclose(np.abs(root), np.abs(v) * np.sqrt(np.clip(w, 0.0, None)), atol=1e-12)
    with mock.patch("numpy.linalg.eigh", return_value=(w, -v)):
        flipped = psd_root(cov)
    np.testing.assert_array_equal(flipped, root)
