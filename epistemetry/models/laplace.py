"""Mode plus Laplace (the latent-model spec, §5, §10 step 3; step 3's plan, D4): the latent field's mode at given
spreads by Newton, and the spreads by maximizing the Laplace evidence plus the spread treatments' log priors, with its
exact gradient.

**The latent field is non-centered.** Each factor's effects are unit-scale, f_F ~ N(0, I), and the spreads sit in the
design: eta = J(sigma) x, J's column for a level scaled by the spread its rows read. The fixed effects' columns carry
their normal priors, N(0, sd^2). Given the spreads the transformation to the centered effects (sigma f) is linear, so
the mode and the Laplace evidence are the centered model's exactly (the evidence is invariant under a linear
reparameterization), and the centered fit this one replaced is the reference it is checked against
(`tests/data/pairwise_reference`, recorded at that fit's last revision).

**The evidence**, with Q the prior precision and H = J^T W J + Q the negative Hessian at the mode x (W = -l''):
    log Z = sum_i l(eta_i) - x^T Q x / 2 + log|Q| / 2 - log|H| / 2,
normalized (no constant left out). Its gradient in the log of a spread s, P_s selecting the columns read at s:
    x^T Q P_s x - |s| + sum_{c in s} (H^-1 Q)_cc + 1/2 sum_i l'''_i h_i (J H^-1 (P_s Q x + Q P_s x))_i,
the last term the weights' dependence on the mode, h_i = J_i H^-1 J_i^T the leverages.

**Block elimination is a Strategy** (`Elimination`): columns that group into small blocks no two of which share an
observation are eliminated by Schur complement (`EliminateSmallBlocks`: Bradley-Terry's pair effects, each pair's
two), and the rest is factorized densely; `Dense` eliminates
nothing. Neither changes a number beyond rounding.

**Orthogonal factors** (E10) keep one non-centered column per level: the design's block is J_F M_F, M_F = sqrt(gain) Pi
(`declarations.Projection.root`), and the centered effects M D x (`Centering`), so nothing above changes but `unit`,
J M at every spread 1. A null direction of Pi is a column the likelihood never reads, left at its N(0, 1) prior.

**Built for what step 3's consumer reads**: factors with identity kernels, each level read at one spread, no scale, no
shift, no loading, and fixed effects under normal priors. Anything else is refused by name: kernel lengths as
hyperparameters (∂K/∂l) wait for a consumer whose model needs them outside the exact path.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from epistemetry._shape import Float, Int
from epistemetry.models._threads import one_blas_thread
from epistemetry.models.declarations import Normal
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import Design, Unscaled, Unshifted
from epistemetry.models.likelihoods import Likelihood
from epistemetry.models.spread_priors import Treatment, Treatments, mode_log_prior
from epistemetry.stats.records import Recordable


# -- elimination ------------------------------------------------------------------------------------------------------

class Blocks(NamedTuple):
    """Which columns are eliminated, block by block, and which are kept."""

    reduced: Int[np.ndarray, "r"]
    eliminated: tuple[Int[np.ndarray, "k"], ...]


@runtime_checkable
class Elimination(Protocol):
    def blocks(self, pattern: sp.csc_matrix) -> Blocks:
        """The blocks to eliminate, from the observations-by-columns pattern of the design (a diagonal prior
        precision couples no two columns)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Dense(Recordable, namespace="epistemetry"):
    """Eliminate nothing: the whole Hessian factorized densely."""

    def blocks(self, pattern: sp.csc_matrix) -> Blocks:
        return Blocks(reduced=np.arange(pattern.shape[1], dtype=np.int64), eliminated=())


@dataclass(frozen=True, kw_only=True)
class EliminateSmallBlocks(Recordable, namespace="epistemetry"):
    """Columns read by exactly the same observations form a block (a pair's intransitivity and order effects); blocks
    of at most `max_block` columns are taken, fewest observations first and larger blocks first among equals, each
    when it shares no observation with a block already taken, so the taken blocks are uncoupled and their part of the
    Hessian is block-diagonal. A column no observation reads is a block of its own. The cost, not the result, depends
    on `max_block`."""

    max_block: int

    def __post_init__(self) -> None:
        if self.max_block < 1:
            raise ValueError(f"a block holds at least one column, got max_block {self.max_block}")

    def blocks(self, pattern: sp.csc_matrix) -> Blocks:
        pattern = sp.csc_matrix(pattern)
        pattern.sort_indices()
        n = pattern.shape[1]
        by_rows: dict[tuple[int, ...], list[int]] = {}
        empty: list[int] = []
        for c in range(n):
            rows = tuple(pattern.indices[pattern.indptr[c]:pattern.indptr[c + 1]].tolist())
            if rows:
                by_rows.setdefault(rows, []).append(c)
            else:
                empty.append(c)
        candidates = sorted(((len(rows), -len(cols), cols[0], rows, cols) for rows, cols in by_rows.items()
                             if len(cols) <= self.max_block))
        taken: list[np.ndarray] = [np.array([c], dtype=np.int64) for c in empty]
        claimed: set[int] = set()
        for _, _, _, rows, cols in candidates:
            if claimed.isdisjoint(rows):
                claimed.update(rows)
                taken.append(np.array(cols, dtype=np.int64))
        out = np.zeros(n, dtype=bool)
        for b in taken:
            out[b] = True
        return Blocks(reduced=np.flatnonzero(~out).astype(np.int64), eliminated=tuple(taken))


def _block_inverse(h: sp.csr_matrix, blocks: Sequence[np.ndarray],
                   local: Int[np.ndarray, "n"]) -> tuple[sp.csr_matrix, float]:
    """The eliminated part's inverse (in the eliminated columns' own order) and its log determinant, blocks of one size
    at a time."""
    e = int(sum(len(b) for b in blocks))
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    logdet = 0.0
    by_size: dict[int, list[np.ndarray]] = {}
    for b in blocks:
        by_size.setdefault(len(b), []).append(b)
    for k, group in by_size.items():
        c = np.stack(group)                                         # (nb, k)
        r_idx = np.repeat(c, k, axis=1).ravel()
        c_idx = np.tile(c, (1, k)).ravel()
        d = np.asarray(h[r_idx, c_idx]).reshape(len(group), k, k)
        sign, ld = np.linalg.slogdet(d)
        if np.any(sign <= 0):
            raise ValueError("an eliminated block of the Hessian is not positive definite")
        logdet += float(np.sum(ld))
        inv = np.linalg.inv(d)
        lc = local[c]
        rows.append(np.repeat(lc, k, axis=1).ravel())
        cols.append(np.tile(lc, (1, k)).ravel())
        vals.append(inv.ravel())
    if not vals:
        return sp.csr_matrix((0, 0)), 0.0
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(e, e)), logdet


@dataclass(frozen=True, eq=False, kw_only=True)
class Curvature:
    """The negative Hessian H at a mode, factorized: the eliminated blocks inverted, the rest's Schur complement
    S = A - B D^-1 B^T by Cholesky. Columns in the design's order throughout. Not comparable with `==`."""

    n: int
    reduced: Int[np.ndarray, "r"]
    eliminated: Int[np.ndarray, "e"]
    d_inv: sp.csr_matrix                          #: the eliminated part's inverse
    b: sp.csr_matrix                              #: the reduced-by-eliminated coupling
    cho: tuple[np.ndarray, Any]                   #: cho_factor's (factor, lower), handed back to cho_solve as is
    logdet: float

    @classmethod
    def of(cls, h: sp.csr_matrix, blocks: Blocks) -> Curvature:
        n = h.shape[0]
        h = sp.csr_matrix(h)
        eliminated = (np.concatenate(blocks.eliminated) if blocks.eliminated else np.empty(0, dtype=np.int64))
        local = np.full(n, -1, dtype=np.int64)
        local[eliminated] = np.arange(len(eliminated))
        d_inv, d_logdet = _block_inverse(h, blocks.eliminated, local)
        r = blocks.reduced
        a = h[r][:, r].toarray()
        b = h[r][:, eliminated].tocsr()
        s = a - (b @ d_inv @ b.T).toarray() if len(eliminated) else a
        cho = cho_factor(s, lower=True)
        logdet = float(2.0 * np.sum(np.log(np.diag(cho[0])))) + d_logdet
        return cls(n=n, reduced=r, eliminated=eliminated, d_inv=d_inv, b=b, cho=cho, logdet=logdet)

    def solve(self, rhs: Float[np.ndarray, "n *k"]) -> Float[np.ndarray, "n *k"]:
        """H^-1 rhs."""
        r = np.asarray(rhs, dtype=np.float64).reshape(self.n, -1)
        r_red, r_el = r[self.reduced], r[self.eliminated]
        out = np.empty_like(r)
        if len(self.eliminated):
            x_red = cho_solve(self.cho, r_red - self.b @ (self.d_inv @ r_el))
            out[self.eliminated] = self.d_inv @ (r_el - self.b.T @ x_red)
        else:
            x_red = cho_solve(self.cho, r_red)
        out[self.reduced] = x_red
        return np.asarray(out.reshape(np.shape(rhs)))

    @cached_property
    def s_inverse(self) -> Float[np.ndarray, "r r"]:
        return cho_solve(self.cho, np.eye(len(self.reduced)))

    @cached_property
    def _coupling(self) -> sp.csr_matrix:
        """D^-1 B^T: how each eliminated column's posterior leans on the reduced ones."""
        return sp.csr_matrix(self.d_inv @ self.b.T)

    @cached_property
    def inverse_diagonal(self) -> Float[np.ndarray, "n"]:
        out = np.empty(self.n)
        out[self.reduced] = np.diag(self.s_inverse)
        if len(self.eliminated):
            m = self._coupling
            out[self.eliminated] = (self.d_inv.diagonal()
                                    + np.asarray(m.multiply(m @ self.s_inverse).sum(axis=1)).ravel())
        return out

    def leverages(self, rows: sp.csr_matrix) -> Float[np.ndarray, "m"]:
        """x H^-1 x^T for each row x, from the blocks: with x = (r, p) split into reduced and eliminated columns, it
        is m S^-1 m^T + p D^-1 p^T, m = r - p D^-1 B^T."""
        rows = sp.csr_matrix(rows)
        red = rows[:, self.reduced]
        if not len(self.eliminated):
            return np.asarray(red.multiply(sp.csr_matrix(red @ self.s_inverse)).sum(axis=1)).ravel()
        el = rows[:, self.eliminated]
        m = sp.csr_matrix(red - el @ self._coupling)
        quad = np.asarray(m.multiply(m @ self.s_inverse).sum(axis=1)).ravel()
        own = np.asarray(el.multiply(el @ self.d_inv).sum(axis=1)).ravel()
        return quad + own


#: A change in the inner objective within this many ulps of its size is rounding (`LatentModel.mode`'s line search).
_ROUNDING = 64 * float(np.finfo(np.float64).eps)


# -- the model --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False, kw_only=True)
class Centering:
    """The centering map M over the latent columns: block-diagonal, an orthogonal factor's sqrt(gain) Pi on its columns
    (`declarations.Projection.root`, M M^T its correlation) and the identity elsewhere, so the centered effects are M D x. Not comparable with
    `==`: it holds arrays."""

    matrix: sp.csr_matrix                          #: M
    blocks: tuple[Int[np.ndarray, "L"], ...]       #: each orthogonal factor's columns, where M is not the identity

    def apply(self, x: Float[np.ndarray, "*b n"]) -> Float[np.ndarray, "*b n"]:
        """M x over the last axis: exactly x on an identity block."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return np.asarray(self.matrix @ x)
        return np.asarray((self.matrix @ x.reshape(-1, x.shape[-1]).T).T.reshape(x.shape))

    def times(self, rhs: Float[np.ndarray, "n *k"]) -> Float[np.ndarray, "n *k"]:
        """M rhs over the first axis."""
        rhs = np.asarray(rhs, dtype=np.float64)
        return np.asarray((self.matrix @ rhs.reshape(rhs.shape[0], -1)).reshape(rhs.shape))

    def transpose(self, rhs: Float[np.ndarray, "n *k"]) -> Float[np.ndarray, "n *k"]:
        """M^T rhs over the first axis."""
        rhs = np.asarray(rhs, dtype=np.float64)
        return np.asarray((self.matrix.T @ rhs.reshape(rhs.shape[0], -1)).reshape(rhs.shape))


@dataclass(frozen=True, kw_only=True)
class Newton(Recordable, namespace="epistemetry"):
    """The inner fit: Newton with backtracking, stopped when half the squared Newton decrement (the objective's
    distance to its minimum, to second order, and invariant to a linear reparameterization) is below `tolerance`;
    `max_iterations` without that is refused."""

    tolerance: float
    max_iterations: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tolerance) and self.tolerance > 0):
            raise ValueError(f"the tolerance must be positive and finite, got {self.tolerance}")
        if self.max_iterations < 1:
            raise ValueError(f"at least one iteration, got {self.max_iterations}")


@dataclass(frozen=True, kw_only=True)
class Optimizer(Recordable, namespace="epistemetry"):
    """The outer fit: L-BFGS-B over the treatments' coordinates, scipy's `maxiter`, `ftol` and `gtol`."""

    max_iterations: int
    ftol: float
    gtol: float


@dataclass(frozen=True, kw_only=True)
class Fitting(Recordable, namespace="epistemetry"):
    """How the fit at the mode is found: Newton's tolerance for the latent mode, L-BFGS-B's for the spreads, and what
    the curvature eliminates. Each but the elimination moves a fit within its tolerance, so the caller states them; the
    elimination changes it only by rounding. Recordable, since a sampler that reads the mode
    (`models.posterior.PartiallyCentered`) carries it in its `Sampling`, and so in a fit's digest."""

    newton: Newton
    optimizer: Optimizer
    elimination: Elimination


class Mode(NamedTuple):
    """The latent field's mode at given spreads and its curvature there."""

    latent: Float[np.ndarray, "n"]
    eta: Float[np.ndarray, "m"]
    curvature: Curvature
    iterations: int


@dataclass(frozen=True, eq=False, kw_only=True)
class LatentModel:
    """A compiled design, a likelihood over its observations, and the spread treatments restricted to the spreads the
    design reads. Its latent columns are the fixed effects' (`design.fixed.labels`), then each factor's levels in
    order. Build it with `LatentModel.of`. Not comparable with `==`: it holds arrays."""

    design: Design
    likelihood: Likelihood
    treatments: Treatment
    spreads: tuple[str, ...]                       #: the treatments' spreads, in their order
    unit: sp.csr_matrix                            #: J M at every spread 1 (`Centering`)
    centering: Centering
    spread_of: Int[np.ndarray, "n"]                #: each column's spread in `spreads`, -1 for a fixed column
    precision: Float[np.ndarray, "n"]              #: Q's diagonal
    offsets: tuple[int, ...]                       #: where each factor's columns start

    @classmethod
    def of(cls, *, design: Design, likelihood: Likelihood, treatments: Treatments) -> LatentModel:
        if likelihood.size != design.units:
            raise ValueError(f"the likelihood covers {likelihood.size} observations, the design {design.units}")
        if likelihood.hyperparameters:
            raise ValueError(f"a link's own parameters {likelihood.hyperparameters} are step 4's")
        for f in design.factors:
            unsupported = [what for what, bad in (
                ("a kernel other than Identity", any(not isinstance(k, Identity) for k in f.kernels)),
                ("a scaled spread", not isinstance(f.scale, Unscaled)),
                ("a shifted part", any(not isinstance(s, Unshifted) for s in f.shifts)),
                ("a loading", f.signed)) if bad]
            if unsupported:
                raise ValueError(f"factor {f.name!r} has {', '.join(unsupported)}, which the Laplace fit does not read "
                                 "yet")
        flat = [label for label, p in zip(design.fixed.labels, design.fixed.priors, strict=True)
                if not isinstance(p, Normal)]
        if flat:
            raise ValueError(f"fixed columns {flat} have a flat prior, which the Laplace fit does not restrict out")
        used = {s for f in design.factors for s in f.spreads}
        foreign = sorted(set(treatments.spreads) - set(design.hyperparameters))
        if foreign:
            raise ValueError(f"the treatments claim {foreign}, which the design does not declare")
        t = treatments.over(used)
        unclaimed = sorted(used - set(t.spreads))
        if unclaimed:
            raise ValueError(f"spreads {unclaimed} are read by the design and claimed by no treatment")
        spreads = t.spreads
        index = {s: k for k, s in enumerate(spreads)}
        ones = {h: 1.0 for h in design.hyperparameters}
        p = design.fixed.x.shape[1]
        blocks_j = [sp.csr_matrix(design.fixed.x)]
        blocks_m = [sp.identity(p, format="csr", dtype=np.float64)]
        projected: list[np.ndarray] = []
        spread_of = [np.full(p, -1, dtype=np.int64)]
        offsets = []
        at = p
        for f in design.factors:
            offsets.append(at)
            per_level = np.full(len(f.levels), -1, dtype=np.int64)
            on = f.level_of >= 0
            for lv, s in zip(f.level_of[on].tolist(), f.spread_of[on].tolist(), strict=True):
                if per_level[lv] not in (-1, s):
                    raise ValueError(f"factor {f.name!r} reads level {f.label(lv)!r} at two spreads, which the Laplace "
                                     "fit does not read yet")
                per_level[lv] = s
            spread_of.append(np.array([index[f.spreads[s]] for s in per_level.tolist()], dtype=np.int64))
            observed = f.observed(ones)
            if f.projection is None:
                blocks_m.append(sp.identity(len(f.levels), format="csr", dtype=np.float64))
            else:                                  # J_F M_F: a raw factor's block is left as it was, bit for bit
                observed = sp.csr_matrix(observed @ f.projection.root)
                blocks_m.append(sp.csr_matrix(f.projection.root))
                projected.append(np.arange(at, at + len(f.levels), dtype=np.int64))
            blocks_j.append(observed)
            at += len(f.levels)
        unit = sp.csr_matrix(sp.hstack(blocks_j, format="csr"))
        centering = Centering(matrix=sp.csr_matrix(sp.block_diag(blocks_m, format="csr")), blocks=tuple(projected))
        sd = np.array([p_.sd for p_ in design.fixed.priors if isinstance(p_, Normal)], dtype=np.float64)
        precision = np.concatenate([1.0 / sd ** 2, np.ones(at - p)])
        return cls(design=design, likelihood=likelihood, treatments=t, spreads=spreads, unit=unit, centering=centering,
                   spread_of=np.concatenate(spread_of), precision=precision, offsets=tuple(offsets))

    @property
    def n(self) -> int:
        return self.unit.shape[1]

    def blocks(self, elimination: Elimination) -> Blocks:
        """What `elimination` eliminates in this model's Hessian, read off the design's pattern."""
        return elimination.blocks(sp.csc_matrix(self.unit))

    def zeros(self) -> Float[np.ndarray, "n"]:
        """A latent start at the prior's mean."""
        return np.zeros(self.n)

    def scale(self, sigma: Float[np.ndarray, "s"]) -> Float[np.ndarray, "n"]:
        """Each column's spread (1 for a fixed column), D: the centered effects are M D x (`effects`)."""
        return np.where(self.spread_of >= 0, sigma[np.maximum(self.spread_of, 0)], 1.0)

    def effects(self, sigma: Float[np.ndarray, "s"], latent: Float[np.ndarray, "n"]) -> Float[np.ndarray, "n"]:
        """The centered effects of `latent` at spreads `sigma`, M D x."""
        return self.centering.apply(self.scale(sigma) * latent)

    def named(self, spreads: Mapping[str, float]) -> Float[np.ndarray, "s"]:
        """`spreads` in this model's order; it must name exactly the spreads the design reads."""
        if set(spreads) != set(self.spreads):
            raise ValueError(f"the spreads must be exactly {sorted(self.spreads)}, got {sorted(spreads)}")
        return np.array([spreads[s] for s in self.spreads], dtype=np.float64)

    def _objective(self, j: sp.csr_matrix, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        eta = j @ x
        q = self.precision
        f = -float(np.sum(self.likelihood.log_density(eta, theta={}))) + 0.5 * float(np.sum(q * x * x))
        return f, np.asarray(-(j.T @ self.likelihood.derivatives(eta, theta={}).first) + q * x), eta

    def _hessian(self, j: sp.csr_matrix, eta: np.ndarray) -> sp.csr_matrix:
        w = -self.likelihood.derivatives(eta, theta={}).second
        return sp.csr_matrix(j.T @ sp.diags(w) @ j + sp.diags(self.precision))

    def mode(self, sigma: Float[np.ndarray, "s"], *, start: Float[np.ndarray, "n"], newton: Newton,
             blocks: Blocks) -> Mode:
        """The latent field's mode at spreads `sigma` (this model's order), by Newton from `start`, its Hessian
        factorized with `blocks` eliminated (`blocks`)."""
        j = sp.csr_matrix(self.unit @ sp.diags(self.scale(sigma)))
        x = np.array(start, dtype=np.float64)
        f, g, eta = self._objective(j, x)
        for it in range(1, newton.max_iterations + 1):
            curv = Curvature.of(self._hessian(j, eta), blocks)
            step = curv.solve(g)
            decrement = float(g @ step)
            if decrement / 2.0 < newton.tolerance:
                x = x - step
                f, g, eta = self._objective(j, x)
                return Mode(latent=x, eta=eta, curvature=Curvature.of(self._hessian(j, eta), blocks),
                            iterations=it)
            t = 1.0
            while True:
                cand = x - t * step
                fc, gc, ec = self._objective(j, cand)
                # Armijo, or a change the objective's rounding cannot tell from none: near the mode a full step's
                # decrease is below the rounding of a sum over thousands of observations.
                if fc <= f - 1e-4 * t * decrement or fc - f <= _ROUNDING * max(abs(f), 1.0) or t < 1e-12:
                    break
                t *= 0.5
            x, f, g, eta = cand, fc, gc, ec
        raise ValueError(f"Newton did not reach a decrement of {newton.tolerance} in {newton.max_iterations} "
                         "iterations")

    def evidence(self, sigma: Float[np.ndarray, "s"], m: Mode) -> tuple[float, Float[np.ndarray, "s"]]:
        """The Laplace log evidence at spreads `sigma` and its mode `m`, and its gradient in each log spread."""
        x, curv, q = m.latent, m.curvature, self.precision
        lik = self.likelihood
        d = lik.derivatives(m.eta, theta={})
        value = (float(np.sum(lik.log_density(m.eta, theta={}))) - 0.5 * float(np.sum(q * x * x))
                 + 0.5 * float(np.sum(np.log(q))) - 0.5 * curv.logdet)
        j = sp.csr_matrix(self.unit @ sp.diags(self.scale(sigma)))
        s = len(self.spreads)
        on = self.spread_of >= 0
        cols = self.spread_of[on]
        diag = curv.inverse_diagonal
        qx2 = np.bincount(cols, weights=(q * x * x)[on], minlength=s)
        count = np.bincount(cols, minlength=s).astype(np.float64)
        trace = np.bincount(cols, weights=(q * diag)[on], minlength=s)
        rhs = np.zeros((self.n, s))
        rhs[np.flatnonzero(on), cols] = 2.0 * (q * x)[on]
        deta = j @ curv.solve(rhs)
        weights = 0.5 * d.third * curv.leverages(j)
        grad = qx2 - count + trace + weights @ deta
        return value, np.asarray(grad)


@dataclass(frozen=True, eq=False, kw_only=True)
class LaplaceFit:
    """The fit at the spreads that maximize the Laplace evidence plus the treatments' mode prior: the spreads, the
    treatments' coordinates there, the latent mode and its curvature, the log evidence (not including the prior), and
    how many evaluations the outer fit took."""

    model: LatentModel
    coordinates: Float[np.ndarray, "c"]
    spreads: Mapping[str, float]
    mode: Mode
    log_evidence: float
    evaluations: int

    @property
    def sigma(self) -> Float[np.ndarray, "s"]:
        return self.model.named(self.spreads)

    def effects(self) -> Float[np.ndarray, "n"]:
        """The centered effects: each factor level's spread times its latent value, centered (`Centering`), and the
        fixed effects."""
        return self.model.effects(self.sigma, self.mode.latent)


@one_blas_thread
def fit(model: LatentModel, *, newton: Newton, optimizer: Optimizer, elimination: Elimination,
        start: Float[np.ndarray, "n"]) -> LaplaceFit:
    """The spreads maximizing the Laplace evidence plus the treatments' mode prior (`mode_log_prior`), by L-BFGS-B
    from the treatments' start within their bounds, each evaluation's mode found from the last one's (from `start` at
    the first). Deterministic: a function of the model, the settings and `start`."""
    t = model.treatments
    blocks = model.blocks(elimination)
    latent = np.array(start, dtype=np.float64)
    evaluations = 0

    def neg(c: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal latent, evaluations
        sigma = np.exp(t.log_spreads(c))
        m = model.mode(sigma, start=latent, newton=newton, blocks=blocks)
        latent = m.latent
        evaluations += 1
        value, g_log = model.evidence(sigma, m)
        lp, grad = mode_log_prior(t, c, g_log)
        return -(value + lp), -grad

    out = minimize(neg, t.start(), jac=True, method="L-BFGS-B", bounds=list(t.bounds()),
                   options={"maxiter": optimizer.max_iterations, "ftol": optimizer.ftol, "gtol": optimizer.gtol})
    sigma = np.exp(t.log_spreads(out.x))
    m = model.mode(sigma, start=latent, newton=newton, blocks=blocks)
    value, _ = model.evidence(sigma, m)
    return LaplaceFit(model=model, coordinates=np.asarray(out.x), spreads=dict(zip(model.spreads, sigma.tolist(),
                                                                                    strict=True)),
                      mode=m, log_evidence=value, evaluations=evaluations)
