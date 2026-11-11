"""Which directions of the hyperparameters a decision reads (`DecisionSubspace`), and the targets' posterior with those
directions integrated and the rest plugged in at the live mode (`SubspaceIntegral`), both on a
`hyperposterior.LaplaceHyperposterior`'s expansion.

THE SUBSPACE. A decision reads the targets through a linear map W (its functionals: contrasts, every target, a
value-of-information gradient). Given the live mode and the results T, the targets' posterior given H and T at x is
the expansion's model conditioned on T, and the Fisher information of z = W x in the hyperparameters is
    F_ij = dmu_i^T C_z^-1 dmu_j + tr(C_z^-1 dC_i C_z^-1 dC_j) / 2,
exactly (A = I - G R the conditioning's: dmu_T = A (dm + dC R^T alpha), dC_T = A dC A^T, so no difference is taken).
Whitened by the hyperparameters' posterior covariance L L^T, its eigenvectors L q are directions one posterior sd long,
independent under it, each scored sqrt(lambda) / 2: by Pinsker's inequality, the most any event's probability under
the decision's functionals moves per sd along it. `select` keeps the top ones over a threshold within a budget of
dimensions; `captured` is the share of the decision's KL a given subspace carries against the best of a stated
dimension, the test of whether nodes made earlier still serve; `split` rotates a subspace, keeping the rule's
standard normal, into directions that move a coordinate the observations read (outer: each node one factorization)
and directions that move only additive spreads (inner: each node a conditioning).

THE INTEGRAL. A product Gauss-Hermite rule on the live Laplace over the subspace: outer nodes one factorization each
(the restricted log-likelihood and the targets' posterior: `ExactGaussian.posterior_tangents`), inner
nodes conditionings batched as matrix products over C + sum_a c_a K_a, every node
weighted by its exact log p(x | H) and log p(T | H, x) over the rule's standard normal (importance weights). The box
is the support: a node outside it weighs nothing and is not computed. The nodes are kept across updates: reweighted
for new results, the live mode's move off the subspace since they were made carried to first order, each node's
targets' posterior by Jacobians a `NodeCarry` Strategy chooses (the node's own, `OwnTangents`, or the expansion's,
`ExpansionTangents`, at a third of a node's cost; the covariance clipped to the nearest positive semidefinite matrix)
and log p(x | H) by the expansion's quadratic. `serves` says when to make them again:
the subspace has lost its KL share, the importance efficiency (node ESS over the rule's) has fallen under a floor, or
the expansion has changed. The result is a moment-matched Gaussian over the targets (`Integrated`), with its
diagnostics; `stats.belief.LinearGaussian.absorbed` makes it a belief over the measurements it has not absorbed.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry.models.hyperposterior import Expansion, LaplaceHyperposterior, Mode
from epistemetry.models.lgm import PosteriorTangents
from epistemetry.stats.records import Recordable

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


def _psd(cov: np.ndarray) -> np.ndarray:
    """`cov` symmetrized, its negative eigenvalues set to 0: the nearest positive semidefinite matrix. A carried
    covariance of targets the history nearly determines can lose definiteness at a node far out."""
    sym = (cov + cov.T) / 2
    lam, v = np.linalg.eigh(sym)
    if lam.min() >= 0:
        return sym
    out = (v * np.clip(lam, 0.0, None)) @ v.T
    return (out + out.T) / 2


class Split(NamedTuple):
    """A subspace's directions rotated (orthogonally) into those that move a linearized coordinate (`outer`) and those
    that move only additive spreads (`inner`, exactly zero over the linearized coordinates)."""

    outer: Float[np.ndarray, "p r"]
    inner: Float[np.ndarray, "p u"]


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
    linearized: int

    @classmethod
    def of(cls, posterior: LaplaceHyperposterior, mode: Mode, *, results: Results,
           functionals: Float[np.ndarray, "f t"]) -> DecisionSubspace:
        """The subspace of the decision whose functionals are `functionals` @ targets, at `mode` given `results`."""
        mu, dmu, dc = conditioned_tangents(posterior.expansion, mode.x, results=results,
                                           linearized=posterior.coordinates.linearized)
        w = np.asarray(functionals, dtype=np.float64)
        _, cov = conditioned(posterior.expansion, mode.x, results=results)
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
                   scores=np.sqrt(np.clip(lam, 0.0, None)) / 2, directions=root @ q,
                   linearized=posterior.coordinates.linearized)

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

    def split(self, directions: Float[np.ndarray, "p d"], *, outer_share: float) -> Split:
        """`directions` rotated within their span, orthogonally (so the rule's standard normal is kept), into outer
        and inner ones: by the singular vectors of their linearized part, each coordinate in its posterior sd (a
        correlation), a rotated direction whose singular value is at most `outer_share` taken as inner, its
        linearized part plugged in at the mode, so an exact posterior per node is spent only where the history's
        coordinates move."""
        if not 0 <= outer_share < 1:
            raise ValueError(f"outer_share must be in [0, 1), got {outer_share}")
        d, n = directions.shape[1], self.linearized
        if not d:
            return Split(outer=directions[:, :0], inner=directions[:, :0])
        sd = np.sqrt(np.diag(self.covariance)[:n])
        _, s, vt = np.linalg.svd(directions[:n] / sd[:, None], full_matrices=True)
        s = np.concatenate([s, np.zeros(d - len(s))])
        r = int((s > outer_share).sum())
        rotated = directions @ vt.T
        inner = rotated[:, r:].copy()
        inner[:n] = 0.0
        return Split(outer=rotated[:, :r], inner=inner)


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


def hermite(points: int, dims: int) -> tuple[Float[np.ndarray, "n d"], Float[np.ndarray, "n"]]:
    """The product Gauss-Hermite rule for a standard normal in `dims` dimensions, `points` per dimension: nodes and
    weights summing to 1. Exact for polynomials of degree 2 points - 1 in each coordinate."""
    if points < 1:
        raise ValueError(f"a rule needs at least one point per dimension, got {points}")
    if dims == 0:
        return np.zeros((1, 0)), np.ones(1)
    x, w = np.polynomial.hermite_e.hermegauss(points)
    w = w / w.sum()
    nodes = np.array(list(itertools.product(x, repeat=dims)))
    weights = np.array([math.prod(c) for c in itertools.product(w, repeat=dims)])
    return nodes, weights


@runtime_checkable
class NodeCarry(Protocol):
    """How an outer node carries the targets' posterior when the mode drifts off its subspace: what Jacobians in the
    linearized coordinates the node holds (`at`, made with the node), each node then moved by them to first order.
    A Strategy: chosen where the integral is configured and passed to `SubspaceIntegral.made`.

    Measured on `tests.test_models_subspace`'s history, a move of 0.1 sd off a one-direction subspace: the share of
    the move fresh nodes give that kept nodes give, along the leading direction off the subspace and the 3rd and 5th.

        carry                mean: 1st   3rd   5th     covariance: 1st   3rd   5th    a node (3029 obs., 43 coords)
        OwnTangents                0.98  0.99  0.95                0.96  0.74  0.87   1.43 s
        ExpansionTangents          0.91  0.81  0.40                0.97  0.02  0.08   0.48 s

    A kept round costs the same under either (7 ms there); a node's own Jacobians need no solve beyond its posterior's
    two, only the tangents' products."""

    def at(self, posterior: LaplaceHyperposterior, theta: Mapping[str, float]) -> PosteriorTangents:
        """The node at `theta` (every additive spread at 0): its restricted value, the targets' posterior given H, and
        the Jacobians that carry it, in the linearized coordinates."""
        ...


@dataclass(frozen=True, kw_only=True)
class OwnTangents(Recordable, namespace="epistemetry"):
    """Each node carried by its own posterior's Jacobians (`ExactGaussian.posterior_tangents` at the node, from its
    one factorization): first order at the node itself. The more accurate carry, at about 2.9 times a node's cost
    (`NodeCarry`'s table)."""

    def at(self, posterior: LaplaceHyperposterior, theta: Mapping[str, float]) -> PosteriorTangents:
        c = posterior.coordinates
        linear = c.names[:c.linearized]
        return posterior.model.posterior_tangents(theta, beta=posterior.expansion.beta, targets=posterior.targets,
                                                  names=linear, log_scale=c.log_scale & frozenset(linear))


@dataclass(frozen=True, kw_only=True)
class ExpansionTangents(Recordable, namespace="epistemetry"):
    """Every node carried by the expansion's Jacobians, exact at the expansion's point only: a node computes its value
    and posterior alone (`posterior_tangents` over no name), at about a third of `OwnTangents`' cost, and carries less
    of the drift, the less the farther the node is from the expansion (`NodeCarry`'s table). For when making the nodes
    is what a round cannot afford."""

    def at(self, posterior: LaplaceHyperposterior, theta: Mapping[str, float]) -> PosteriorTangents:
        c, e = posterior.coordinates, posterior.expansion
        node = posterior.model.posterior_tangents(theta, beta=e.beta, targets=posterior.targets, names=(),
                                                  log_scale=frozenset())
        return node._replace(names=c.names[:c.linearized], mean_jacobian=e.mean_jacobian,
                             cov_jacobian=e.cov_jacobian)


class _Outer(NamedTuple):
    """An outer node: its standard coordinates and rule weight, its point, its exact log p(x | H), and the targets'
    exact posterior given H there with every additive spread at 0, with the Jacobians in the linearized coordinates
    that carry it when the mode drifts (its `NodeCarry`'s)."""

    t: np.ndarray
    weight: float
    x: np.ndarray
    log_history: float
    mean: np.ndarray
    cov: np.ndarray
    mean_jacobian: np.ndarray
    cov_jacobian: np.ndarray

    def carried(self, d: Float[np.ndarray, "n"]) -> tuple[Float[np.ndarray, "t"], Float[np.ndarray, "t t"]]:
        """The targets' posterior given H at this node moved by `d` in the linearized coordinates, to first order by
        its Jacobians, the covariance clipped to the nearest positive semidefinite matrix."""
        if not d.any():
            return self.mean, self.cov
        return self.mean + self.mean_jacobian @ d, _psd(self.cov + np.tensordot(d, self.cov_jacobian, axes=1))


class _Sums(NamedTuple):
    """Weighted sums over a block of nodes, each weight exp(log weight - `top`): the weights and their squares, the
    targets' first and second moments, and the coordinates' first and second moments."""

    top: float
    w: float
    w2: float
    m1: np.ndarray
    m2: np.ndarray
    x1: np.ndarray
    x2: np.ndarray

    def at(self, top: float) -> _Sums:
        c = math.exp(self.top - top)
        return _Sums(top=top, w=c * self.w, w2=c * c * self.w2, m1=c * self.m1, m2=c * self.m2, x1=c * self.x1,
                     x2=c * self.x2)


class Integrated(NamedTuple):
    """The targets' posterior given H and T, moment-matched over the nodes (`mean`, `cov`), and its diagnostics: the
    nodes' effective sample size and the rule's (`node_ess`, `rule_ess`: their ratio is the importance efficiency),
    the nodes it weighed, and the hyperparameters' posterior means and sds over them in the search's coordinates."""

    mean: Float[np.ndarray, "t"]
    cov: Float[np.ndarray, "t t"]
    node_ess: float
    rule_ess: float
    nodes: int
    names: tuple[str, ...]
    hyperparameter_mean: Float[np.ndarray, "p"]
    hyperparameter_sd: Float[np.ndarray, "p"]


@dataclass(frozen=True, kw_only=True)
class SubspaceIntegral:
    """Nodes over a split subspace at a mode (the module docstring): the outer nodes inside the box, made once, and
    the inner rule's standard points and weights; the point and precision they were made at, and the expansion whose
    Jacobian carries their drift."""

    x: Float[np.ndarray, "p"]
    precision: Float[np.ndarray, "p p"]
    split: Split
    outer: tuple[_Outer, ...]
    inner_points: Float[np.ndarray, "j u"]
    inner_weights: Float[np.ndarray, "j"]
    rule_ess: float
    expansion: Expansion
    carry: NodeCarry

    @classmethod
    def made(cls, posterior: LaplaceHyperposterior, mode: Mode, *, split: Split, outer_points: int,
             inner_points: int, carry: NodeCarry) -> SubspaceIntegral:
        """Nodes over `split` at `mode`: `outer_points` per outer direction (each node inside the box one
        factorization: its restricted log-likelihood, the targets' posterior, and the Jacobians `carry` holds),
        `inner_points` per inner one."""
        c, e = posterior.coordinates, posterior.expansion
        t_out, w_out = hermite(outer_points, split.outer.shape[1])
        t_in, w_in = hermite(inner_points, split.inner.shape[1])
        outer = []
        for t, w in zip(t_out, w_out, strict=True):
            x = mode.x + split.outer @ t
            if not c.inside(x):
                continue
            node = carry.at(posterior, c.theta(x, additive_zero=True))
            outer.append(_Outer(t=t, weight=float(w), x=x, log_history=node.value + posterior.log_prior(x),
                                mean=node.mean, cov=_psd(node.cov), mean_jacobian=node.mean_jacobian,
                                cov_jacobian=node.cov_jacobian))
        weights = np.outer(w_out, w_in).ravel()
        return cls(x=mode.x.copy(), precision=np.linalg.inv(mode.covariance), split=split, outer=tuple(outer),
                   inner_points=t_in, inner_weights=w_in, rule_ess=float(weights.sum() ** 2 / (weights ** 2).sum()),
                   expansion=e, carry=carry)

    @property
    def directions(self) -> Float[np.ndarray, "p d"]:
        return np.concatenate([self.split.outer, self.split.inner], axis=1)

    def integrate(self, posterior: LaplaceHyperposterior, mode: Mode, *, results: Results) -> Integrated:
        """The targets' posterior given H and `results` at `mode`, moment-matched over the nodes: each node's point
        its own plus the plugged complement's drift since they were made (the mode's move off their subspace, in their
        precision's metric), carried to first order: the targets' posterior by the node's `NodeCarry` Jacobians (its
        covariance clipped to the nearest positive semidefinite matrix), log p(x | H) by the expansion's quadratic,
        exact in the additive spreads, whose log p(x | H) is the prior's alone; weighted by its rule weight,
        log p(x | H) and the results' density there, over the rule's standard normal."""
        c, e = posterior.coordinates, self.expansion
        n = c.linearized
        dirs = self.directions
        delta = mode.x - self.x
        drift = delta - dirs @ (dirs.T @ self.precision @ delta) if dirs.shape[1] else delta
        moves = self.inner_points @ self.split.inner.T
        parts = []
        for o in self.outer:
            xo = o.x + drift
            mean, cov = o.carried(drift[:n])
            keep = c.inside(xo + moves)
            if not keep.any():
                continue
            xs = xo + moves[keep]
            base = o.log_history + float(e.quadratic(xo)) - float(e.quadratic(o.x))
            prior_o = posterior.log_prior(xo)
            log_w = np.array([base + posterior.log_prior(x) - prior_o for x in xs])
            log_w += (math.log(o.weight) + np.log(self.inner_weights[keep]) + 0.5 * float(o.t @ o.t)
                      + 0.5 * (self.inner_points[keep] ** 2).sum(axis=1))
            parts.append(_block(mean, cov, e.additive, xs, log_w, results, linearized=n))
        if not parts:
            raise ValueError("no node is inside the box")
        top = max(p.top for p in parts)
        at = [p.at(top) for p in parts]
        w = math.fsum(p.w for p in at)
        w2 = math.fsum(p.w2 for p in at)
        mean = np.sum([p.m1 for p in at], axis=0) / w
        cov = np.sum([p.m2 for p in at], axis=0) / w - np.outer(mean, mean)
        xm = np.sum([p.x1 for p in at], axis=0) / w
        x2 = np.sum([p.x2 for p in at], axis=0) / w
        return Integrated(mean=mean, cov=(cov + cov.T) / 2, node_ess=w ** 2 / w2, rule_ess=self.rule_ess,
                          nodes=len(self.outer) * len(self.inner_points), names=c.names, hyperparameter_mean=xm,
                          hyperparameter_sd=np.sqrt(np.clip(x2 - xm ** 2, 0.0, None)))

    def serves(self, subspace: DecisionSubspace, *, integrated: Integrated, expansion: Expansion, dims: int,
               containment: float, efficiency_floor: float) -> bool:
        """Whether these nodes still serve: made on `expansion`, their subspace carrying at least `containment` of
        the decision's KL against the best of `dims` dimensions (`DecisionSubspace.captured`), and the importance
        efficiency of `integrated` (node ESS over the rule's) at least `efficiency_floor`."""
        return (expansion is self.expansion and subspace.captured(self.directions, dims=dims) >= containment
                and integrated.node_ess / integrated.rule_ess >= efficiency_floor)


def _block(mean: np.ndarray, cov: np.ndarray, additive: np.ndarray, xs: np.ndarray, log_w: np.ndarray,
           results: Results, *, linearized: int) -> _Sums:
    """The weighted sums over one outer node's inner nodes `xs` (J, p), each node's log weight before the results
    `log_w`, the results conditioned on at every node at once. With c_j = (1, e^{2 x_ja}) and X the stack
    (R C, R K_1, ...), node j's R C_j is c_j X, its posterior mean m + (c_j X)^T S_j^-1 r and covariance
    C_j - (c_j X)^T S_j^-1 (c_j X); the weighted sum of the last is sum_ab X_a^T (sum_j w_j c_ja c_jb S_j^-1) X_b, so
    no node's targets-square covariance is formed."""
    j, t = len(xs), len(mean)
    scale = np.exp(2.0 * xs[:, linearized:])                         # (J, a-1)
    c = np.concatenate([np.ones((j, 1)), scale], axis=1)             # (J, a)
    a = c.shape[1]
    k = len(results.values)
    if k:
        x = np.stack([results.rows @ cov, *(results.rows @ kp for kp in additive)])     # (a, k, t)
        b = x @ results.rows.T                                                           # (a, k, k)
        s = (c @ b.reshape(a, k * k)).reshape(j, k, k) + results.noise
        s = (s + s.transpose(0, 2, 1)) / 2
        root = np.linalg.cholesky(s)
        s_inv = np.linalg.inv(s)
        resid = results.values - results.rows @ mean
        alpha = s_inv @ resid
        log_density = -0.5 * (alpha @ resid + 2.0 * np.log(np.diagonal(root, axis1=1, axis2=2)).sum(axis=1)
                              + k * _LOG_2PI)
        means = mean + (c[:, :, None] * alpha[:, None, :]).reshape(j, a * k) @ x.reshape(a * k, t)
    else:
        log_density = np.zeros(j)
        means = np.broadcast_to(mean, (j, t))
    lw = log_w + log_density
    top = float(lw.max())
    w = np.exp(lw - top)
    second = w.sum() * cov + sum((float(w @ scale[:, p]) * kp for p, kp in enumerate(additive)),
                                 np.zeros((t, t)))
    if k:
        wc = (w[:, None] * c)[:, :, None] * c[:, None, :]
        m = (wc.reshape(j, a * a).T @ s_inv.reshape(j, k * k)).reshape(a, a, k, k)
        big = m.transpose(0, 2, 1, 3).reshape(a * k, a * k)
        stack = x.reshape(a * k, t)
        second = second - stack.T @ big @ stack
    return _Sums(top=top, w=float(w.sum()), w2=float(w @ w), m1=w @ means,
                 m2=second + (w[:, None] * means).T @ means, x1=w @ xs, x2=w @ xs ** 2)
