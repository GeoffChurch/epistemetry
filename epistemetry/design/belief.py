"""The Gaussian core of the decision layer (docs/superpowers/specs/2026-10-11-decision-layer-design.md §1).

A belief over n latent units (a run's final value, an item's quality) read through m POTENTIAL measurements, every
one declared up front: its row (the linear functional of the units it reads), its value once taken, and one joint
noise covariance over all of them. An action makes more measurements present; it never withdraws one and never
edits a declared noise. So information only accumulates, the posterior after an action is exact Gaussian
conditioning, and a refinement is a measurement like any other: a later forecast of the same unit, its error
nested in the earlier one's through the joint covariance. Correlated errors are why this framing is needed: when
one unit's error is revealed, the units whose errors it shares learn too, and only a joint covariance says how
much.

`revise` is the preposterior: with the measurements an action would add, the posterior covariance after is
deterministic, and the posterior mean of any functional moves by a Gaussian with covariance
cov_now - cov_after (the law of total covariance). Targets value an action by their expected risk after.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from epistemetry._shape import Float

#: Relative eigenvalue tolerance of the positive-semidefiniteness checks. Validation only: it never changes a
#: result, so it is not a parameter.
_PSD_TOL = 1e-9


def _psd(name: str, m: np.ndarray) -> None:
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"{name} must be square, got shape {m.shape}")
    if not np.allclose(m, m.T, rtol=0.0, atol=_PSD_TOL * max(1.0, float(np.abs(m).max(initial=0.0)))):
        raise ValueError(f"{name} must be symmetric")
    w = np.linalg.eigvalsh((m + m.T) / 2) if len(m) else np.zeros(0)
    if len(w) and w.min() < -_PSD_TOL * max(1.0, float(np.abs(w).max())):
        raise ValueError(f"{name} must be positive semidefinite (smallest eigenvalue {w.min():.3g})")


@dataclass(frozen=True)
class LinearGaussian:
    """Units with a Gaussian prior, read through potential measurements `rows @ units + noise`."""

    prior_mean: Float[np.ndarray, "n"]
    prior_cov: Float[np.ndarray, "n n"]
    rows: Float[np.ndarray, "m n"]
    #: The measurements' values where present (finite); anything, NaN by convention, where absent.
    values: Float[np.ndarray, "m"]
    #: The joint noise covariance of every potential measurement, present or not.
    noise_cov: Float[np.ndarray, "m m"]
    #: Which measurements have been taken, (m,) bool.
    present: np.ndarray

    def __post_init__(self) -> None:
        n, m = len(self.prior_mean), len(self.values)
        if self.prior_cov.shape != (n, n) or self.rows.shape != (m, n) or self.noise_cov.shape != (m, m) \
                or self.present.shape != (m,):
            raise ValueError(f"shapes disagree: prior {self.prior_mean.shape} / {self.prior_cov.shape}, rows "
                             f"{self.rows.shape}, values {self.values.shape}, noise {self.noise_cov.shape}, "
                             f"present {self.present.shape}")
        if self.present.dtype != np.bool_:
            raise ValueError(f"present must be a boolean mask, got {self.present.dtype}")
        _psd("prior_cov", self.prior_cov)
        _psd("noise_cov", self.noise_cov)
        if not np.all(np.isfinite(self.values[self.present])):
            raise ValueError("every present measurement needs a finite value")


@dataclass(frozen=True)
class GaussianState:
    """The posterior over the units."""

    mean: Float[np.ndarray, "n"]
    cov: Float[np.ndarray, "n n"]


def _posterior_cov(b: LinearGaussian, present: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """The posterior covariance with `present` measurements, and the gain K H^T S^-1 (None when nothing is)."""
    if not present.any():
        return b.prior_cov.copy(), None
    H = b.rows[present]
    S = H @ b.prior_cov @ H.T + b.noise_cov[np.ix_(present, present)]
    gain = np.linalg.solve(S, H @ b.prior_cov).T          # K H^T S^-1; S symmetric
    cov = b.prior_cov - gain @ H @ b.prior_cov
    return (cov + cov.T) / 2, gain


def posterior(b: LinearGaussian) -> GaussianState:
    """Exact Gaussian conditioning on the present measurements."""
    cov, gain = _posterior_cov(b, b.present)
    if gain is None:
        return GaussianState(mean=b.prior_mean.copy(), cov=cov)
    p = b.present
    return GaussianState(mean=b.prior_mean + gain @ (b.values[p] - b.rows[p] @ b.prior_mean), cov=cov)


@dataclass(frozen=True)
class GaussianRevision:
    """What an action does to functionals F of the units: their posterior mean now (`centre`), their covariance now
    and after, and the covariance of the mean's move (cov_now - cov_after)."""

    centre: Float[np.ndarray, "p"]
    cov_now: Float[np.ndarray, "p p"]
    cov_after: Float[np.ndarray, "p p"]
    shift_cov: Float[np.ndarray, "p p"]


def revise(b: LinearGaussian, present_after: np.ndarray, functionals: Float[np.ndarray, "p n"]) -> GaussianRevision:
    """The preposterior of taking every measurement in `present_after` (a superset of `b.present`)."""
    if present_after.shape != b.present.shape or present_after.dtype != np.bool_:
        raise ValueError("present_after must be a boolean mask over the same potential measurements")
    if np.any(b.present & ~present_after):
        raise ValueError("an action withdraws a measurement already taken: information only accumulates")
    now = posterior(b)
    after, _ = _posterior_cov(b, present_after)
    F = functionals
    cov_now = F @ now.cov @ F.T
    cov_after = F @ after @ F.T
    shift = cov_now - cov_after
    return GaussianRevision(centre=F @ now.mean, cov_now=(cov_now + cov_now.T) / 2,
                            cov_after=(cov_after + cov_after.T) / 2, shift_cov=(shift + shift.T) / 2)
