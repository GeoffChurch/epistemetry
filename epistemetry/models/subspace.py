"""Which directions of the hyperparameters a decision reads (`DecisionSubspace`), on a
`hyperposterior.LaplaceHyperposterior`'s expansion: a diagnostic of which hyperparameters the decision depends on, in
nats per posterior sd.

A decision reads the targets through a linear map W (its functionals: contrasts, every target, a value-of-information
gradient). Given the live mode and the results T (each read at its responsibility under the posterior's seed tail:
its noise inflated as the mode's update read it), the targets' posterior given H and T at x is the expansion's model
conditioned on T, and the Fisher information of z = W x in the hyperparameters is
    F_ij = dmu_i^T C_z^-1 dmu_j + tr(C_z^-1 dC_i C_z^-1 dC_j) / 2,
exactly (A = I - G R the conditioning's: dmu_T = A (dm + dC R^T alpha), dC_T = A dC A^T, so no difference is taken).
Whitened by the hyperparameters' posterior covariance L L^T, its eigenvectors L q are directions one posterior sd long,
independent under it, each scored sqrt(lambda) / 2: by Pinsker's inequality, the most any event's probability under
the decision's functionals moves per sd along it. `select` keeps the top ones over a threshold within a budget of
dimensions; `captured` is the share of the decision's KL a given subspace carries against the best of a stated
dimension, the test of whether directions chosen earlier still serve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from epistemetry._shape import Float
from epistemetry.models.hyperposterior import Expansion, LaplaceHyperposterior, Mode
from epistemetry.models.seed_tail import inflated

_LOG_2PI = math.log(2 * math.pi)

#: A functional whose posterior variance is below this share of the largest carries no information about the
#: hyperparameters (the results pin it): its direction is left out of C_z^-1. Rounding-level, as
#: `hyperposterior.NOT_PD`.
PINNED = 1e-9


class Results(NamedTuple):
    """Linear measurements of the targets: their rows, joint noise, and values."""

    rows: Float[np.ndarray, "r t"]
    noise: Float[np.ndarray, "r r"]
    values: Float[np.ndarray, "r"]


def _given(mean: np.ndarray, cov: np.ndarray, results: Results) -> tuple[float, np.ndarray, np.ndarray]:
    """The results' log density under N(mean, cov) over the targets, and the targets' posterior given them."""
    if not len(results.values):
        return 0.0, mean, cov
    rc = results.rows @ cov
    s = rc @ results.rows.T + results.noise
    root = np.linalg.cholesky((s + s.T) / 2)
    alpha = np.linalg.solve(root, results.values - results.rows @ mean)
    g = np.linalg.solve(root, rc)
    log_density = -0.5 * (float(alpha @ alpha) + 2.0 * float(np.log(np.diag(root)).sum()) + len(alpha) * _LOG_2PI)
    post = cov - g.T @ g
    return log_density, mean + g.T @ alpha, (post + post.T) / 2


@dataclass(frozen=True, kw_only=True)
class DecisionSubspace:
    """The decision's Fisher information in the hyperparameters at the live mode (`fisher`), whitened by the
    posterior covariance there (`covariance`): its directions (`directions`' columns, each one posterior sd long),
    in descending `scores`. See the module docstring."""

    x: Float[np.ndarray, "p"]
    covariance: Float[np.ndarray, "p p"]
    fisher: Float[np.ndarray, "p p"]
    scores: Float[np.ndarray, "p"]
    directions: Float[np.ndarray, "p p"]

    @classmethod
    def of(cls, posterior: LaplaceHyperposterior, mode: Mode, *, results: Results,
           functionals: Float[np.ndarray, "f t"]) -> DecisionSubspace:
        """The subspace of the decision whose functionals are `functionals` @ targets, at `mode` (`posterior`'s last)
        given `results` (the ones its update read), each result's noise inflated at its responsibility there."""
        rho = np.asarray(mode.responsibilities, dtype=np.float64)
        if rho.shape != (len(results.values),):
            raise ValueError(f"the mode holds {rho.shape[0]} responsibilities, one per result its update read, and "
                             f"{len(results.values)} results were given")
        read = results._replace(noise=inflated(np.asarray(results.noise, dtype=np.float64),
                                               posterior.tail.inflation(rho)))
        mu, dmu, dc = conditioned_tangents(posterior.expansion, mode.x, results=read,
                                           linearized=posterior.coordinates.linearized)
        w = np.asarray(functionals, dtype=np.float64)
        _, cov = conditioned(posterior.expansion, mode.x, results=read)
        cz = w @ cov @ w.T
        lz, uz = np.linalg.eigh((cz + cz.T) / 2)
        keep = lz > PINNED * max(float(lz.max()), 1e-300)
        white = uz[:, keep] / np.sqrt(lz[keep])
        a = white.T @ (w @ dmu)
        b = np.einsum("fg,gt,itu,hu,hk->ifk", white.T, w, dc, w, white, optimize=True)
        fisher = a.T @ a + 0.5 * np.einsum("ikl,jkl->ij", b, b)
        fisher = (fisher + fisher.T) / 2
        root = np.linalg.cholesky(mode.covariance)
        lam, q = np.linalg.eigh(root.T @ fisher @ root)
        order = np.argsort(lam)[::-1]
        lam, q = lam[order], q[:, order]
        return cls(x=mode.x.copy(), covariance=mode.covariance, fisher=fisher,
                   scores=np.sqrt(np.clip(lam, 0.0, None)) / 2, directions=root @ q)

    def select(self, *, threshold: float, max_dims: int) -> Float[np.ndarray, "p d"]:
        """The directions scoring over `threshold`, at most `max_dims` of them, the top first."""
        if max_dims < 0:
            raise ValueError(f"max_dims must be at least 0, got {max_dims}")
        return self.directions[:, :min(max_dims, int((self.scores > threshold).sum()))]

    def captured(self, directions: Float[np.ndarray, "p d"], *, dims: int) -> float:
        """The share of the decision's KL the span of `directions` carries, against the best subspace of `dims`
        dimensions (the sum of the top `dims` eigenvalues of the whitened Fisher information L^T F L): tr(Q^T L^T F L Q)
        over an orthonormal basis Q of the directions whitened (L L^T the covariance). A subspace the chosen
        directions only rotate within keeps all of it."""
        if dims < 0:
            raise ValueError(f"dims must be at least 0, got {dims}")
        if dims == 0:
            return 1.0
        if not directions.shape[1]:
            return 0.0
        root = np.linalg.cholesky(self.covariance)
        m = root.T @ self.fisher @ root
        q, _ = np.linalg.qr(np.linalg.solve(root, directions))
        best = float(np.sort(np.linalg.eigvalsh((m + m.T) / 2))[::-1][:dims].sum())
        return float(np.trace(q.T @ m @ q)) / best if best > 0 else 1.0


def conditioned(e: Expansion, x: Float[np.ndarray, "p"], *,
                results: Results) -> tuple[Float[np.ndarray, "t"], Float[np.ndarray, "t t"]]:
    """The targets' posterior given H and T at `x`, on the expansion's model."""
    mean, cov = e.targets(x)
    _, mean, cov = _given(mean, cov, results)
    return mean, cov


def conditioned_tangents(e: Expansion, x: Float[np.ndarray, "p"], *, results: Results,
                         linearized: int) -> tuple[np.ndarray, Float[np.ndarray, "t p"], Float[np.ndarray, "p t t"]]:
    """`conditioned`'s mean and its exact derivatives in x: with m, C the model's given H at x (dm the expansion's
    Jacobian, zero in an additive spread; dC its Jacobian, 2 exp(2 x_a) K_a in one), S = R C R^T + N, alpha =
    S^-1 (y - R m) and A = I - C R^T S^-1 R, the mean's is A (dm + dC R^T alpha) and the covariance's A dC A^T."""
    mean, cov = e.targets(x)
    t, p = len(mean), len(x)
    dm = np.zeros((t, p))
    dm[:, :linearized] = e.mean_jacobian
    dc = np.concatenate([e.cov_jacobian, 2.0 * np.exp(2.0 * np.asarray(x[linearized:]))[:, None, None] * e.additive])
    if not len(results.values):
        return mean, dm, dc
    r = results.rows
    s = r @ cov @ r.T + results.noise
    s = (s + s.T) / 2
    alpha = np.linalg.solve(s, results.values - r @ mean)
    a = np.eye(t) - cov @ r.T @ np.linalg.solve(s, r)
    dm_t = a @ (dm + np.einsum("itu,ru,r->ti", dc, r, alpha))
    dc_t = np.einsum("tu,iuv,wv->itw", a, dc, a, optimize=True)
    return mean, dm_t, (dc_t + dc_t.transpose(0, 2, 1)) / 2
