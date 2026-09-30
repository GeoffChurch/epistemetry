"""The joint pairwise model: one fit over every comparison a panel of instruments made.

docs/superpowers/specs/2026-09-25-pairwise-priors-checks-design.md §1. Ported from the prototype
a consumer wrote for its joint rating model (that repo's
`docs/superpowers/plans/2026-09-25-benchmark-5-joint-model.md`, Tasks 2 and 3), with its
items renamed items and its own-family bonus renamed affinity. consumer keeps its match-log adapter
and what an instrument is; a consumer will use the same model with questions as the items.

For a comparison by instrument s with item a shown first against item b, the log-odds that a
wins is

    eta = (q_a + u_as) - (q_b + u_bs)          quality, and this instrument's offset from it
        + alpha_s + v_as                        its order advantage, and a's own sensitivity
        + o_ab * w_abs + z_abs                  this pair's intransitivity and order effect
        + gamma_s * (aff_as - aff_bs)           the affinity bonus

where o_ab = +1 when a sorts before b, and -1 otherwise, so w is one number per unordered
pair. q ~ N(0, quality_spread^2); alpha, gamma ~ N(0, BIAS_SD^2); each random effect ~
N(0, spread^2), one spread per term per instrument.

**Affinity** is whatever relation the consumer declares between an instrument and an item that
might bias its verdict: consumer's "the judge's own model family wrote this item", a consumer's "this
grader wrote this question". The model does not know which.

**Decisiveness is not a term.** It multiplies quality, its scale is not identified across
items no two instruments share, and on consumer's stored judgments it made the fit non-convex
(deferred 2026-09-25). Without it, eta is LINEAR in the parameters: the objective is convex,
and Newton's Hessian J^T W J + P is exact.

**Spreads** maximize the Laplace approximation to the marginal likelihood. Each random
effect's spread carries a penalized-complexity prior, exponential at rate
`kernelcore.priors.PC_RATE` (P(spread > 1) = 0.05), which shrinks the term to zero -- plain
Bradley-Terry -- unless the data demand it. On consumer's store a pair is judged about once, the
pair-level likelihood is nearly flat, and without the prior the estimates sat wherever the
optimizer started (prototype, 2026-09-25). The outer optimization is L-BFGS-B over the log
spreads with the EXACT gradient, including the term from the weights' dependence on the optimum
(`_penalized_ml`); without it the line search failed on the real store.

**The quality spread's prior avoids zero instead.** A PC prior's mode is the term absent, but
items differing is what the model measures, not a term to switch off. With no prior, sparse
data sent the spread's estimate toward zero, and every interval, which is conditional on it,
went with it: one judgment is equally likely under any spread by symmetry, and gave 0.500 in
(0.497, 0.503). The prior is Gamma(2, rate 1 / QUALITY_SPREAD_MODE) on the spread (Chung et
al., 2013, "A nondegenerate penalized likelihood estimator for variance parameters in multilevel
models"). Its density vanishes at zero, so a mode-based estimate never lands there. It adds
log(spread) - spread / QUALITY_SPREAD_MODE to the objective, whose pull on the log spread is at
most one pseudo-observation, so any store that determines the spread overrules it.

**This fit ranks and chooses; it states no interval.** Its spreads are plugged in at their mode,
which where the data are thin is the floor, and its curvature intervals covered x of true
percentiles where the posterior's covered y (a consumer's benchmark spec §5,
decision 40). Intervals are the posterior's (`kernelcore.posterior`). The grid over the quality
spread that once widened them is gone with them.

**Computation.** Each pair's two effects (w, z) touch only that pair's comparisons, so the
Hessian's pair block is 2x2 block-diagonal and is eliminated exactly (`Curvature`); what
remains is a dense system over the qualities, the instrument terms and u, v. On consumer's store
of 2026-09-25 (4,096 judgments, 22 instruments, 136 items, 758 reduced parameters), at a load of
~15, a fit took 78 s, and 83% of that was the per-comparison leverages the exact outer gradient
needs. They now come from the reduced inverse, once per curvature (`Curvature.leverages`), and a
fit takes 14.5 s. It runs on one BLAS thread (`one_blas_thread`). The reduced system grows with
items x instruments, so a store an order of magnitude larger will want the leverages sampled
(Hutchinson) rather than exact.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Generic, NamedTuple, ParamSpec, TypeVar

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from kernelcore._shape import Float, Int
from kernelcore.priors import PC_RATE

#: Prior sd of an instrument's order advantage and affinity bonus, on the logit scale.
BIAS_SD = 2.0
#: Every spread lies in [SPREAD_FLOOR, SPREAD_CAP]; at the floor its term has vanished.
SPREAD_FLOOR = 1e-3
SPREAD_CAP = 10.0
SPREAD_START = 0.1
QUALITY_SPREAD_START = 1.0
#: The quality spread's prior is Gamma(2, rate 1 / QUALITY_SPREAD_MODE): this is its mode, on the
#: logit scale.
QUALITY_SPREAD_MODE = 1.0
Z95 = 1.959963984540054

_P = ParamSpec("_P")
_R = TypeVar("_R")


def one_blas_thread(f: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run `f` with BLAS limited to one thread. The fit's matrices are hundreds of rows, so
    more threads buy nothing on a quiet machine (78 s against 83 s on consumer's store of
    2026-09-25) and cost 3x on a loaded one; and the thread count changed a result's last
    digits (97 against 108 outer evaluations), which a consumer that addresses results by
    their content cannot allow."""
    @functools.wraps(f)
    def on_one_thread(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with threadpool_limits(limits=1):
            return f(*args, **kwargs)
    return on_one_thread


#: An item's label and an instrument's: whatever hashable the caller chose, handed back as given.
#: Old-style TypeVars, not PEP 695's `class C[T]`: under `from __future__ import annotations`,
#: beartype 0.22 silently skips checking a parameter annotated with a PEP 695 generic, and
#: checks one annotated with these (measured 2026-09-25: `fit("nope")` passed under the new
#: syntax and raised under this one). `ComparisonData` only holds its labels, so it is covariant
#: in them; `PairwiseFit` also takes them as arguments, so it is invariant.
Item = TypeVar("Item", bound=Hashable)
Instrument = TypeVar("Instrument", bound=Hashable)
Item_co = TypeVar("Item_co", bound=Hashable, covariant=True)
Instrument_co = TypeVar("Instrument_co", bound=Hashable, covariant=True)


class Comparison(NamedTuple):
    """One decided comparison, in indices: `first` was shown first."""

    instrument: int
    first: int
    second: int
    first_won: float
    first_affine: float     #: 1.0 when `first` is affine to the instrument
    second_affine: float


@dataclass(frozen=True)
class ComparisonData(Generic[Item_co, Instrument_co]):
    """Items and instruments are opaque labels the caller chooses; a comparison refers to them
    by index."""

    items: tuple[Item_co, ...]
    instruments: tuple[Instrument_co, ...]
    comparisons: tuple[Comparison, ...]            #: sorted

    @classmethod
    def of(cls, items: Sequence[Item_co], instruments: Sequence[Instrument_co],
           comparisons: Iterable[Comparison]) -> ComparisonData[Item_co, Instrument_co]:
        """The comparisons sorted, so a fit is a function of the set, not the order."""
        return cls(tuple(items), tuple(instruments), tuple(sorted(comparisons)))


@dataclass(frozen=True)
class Design:
    """The parameter layout and the linear predictor's design matrix: eta = J @ theta.
    Blocks, in order: q (per item), alpha, gamma (per instrument), u, v (per rated
    item x instrument), w, z (per compared unordered pair x instrument)."""

    n_item: int
    n_inst: int
    ts: Mapping[tuple[int, int], int]              #: (item, instrument) -> index in the u/v blocks
    pairs: Mapping[tuple[int, int, int], int]      #: (lo, hi, instrument) -> index in the w/z blocks
    ts_inst: Int[np.ndarray, "rated"]
    pair_inst: Int[np.ndarray, "paired"]
    J: sp.csr_matrix
    y: Float[np.ndarray, "comparisons"]
    instrument: Int[np.ndarray, "comparisons"]     #: each comparison's instrument
    affinity: Float[np.ndarray, "comparisons"]     #: each comparison's first_affine - second_affine

    @property
    def o_a(self) -> int:
        return self.n_item

    @property
    def o_g(self) -> int:
        return self.n_item + self.n_inst

    @property
    def o_u(self) -> int:
        return self.n_item + 2 * self.n_inst

    @property
    def o_v(self) -> int:
        return self.o_u + len(self.ts)

    @property
    def o_w(self) -> int:
        return self.o_v + len(self.ts)

    @property
    def o_z(self) -> int:
        return self.o_w + len(self.pairs)

    @property
    def n(self) -> int:
        return self.o_z + len(self.pairs)

    def blocks(self) -> tuple[tuple[int, int, np.ndarray], ...]:
        """(start, stop, owning instrument per entry) for the four random-effect blocks, in
        the order of `TERMS`."""
        return ((self.o_u, self.o_v, self.ts_inst), (self.o_v, self.o_w, self.ts_inst),
                (self.o_w, self.o_z, self.pair_inst), (self.o_z, self.n, self.pair_inst))

    @classmethod
    def of(cls, data: ComparisonData[Hashable, Hashable]) -> Design:
        cs = data.comparisons
        n_item, n_inst = len(data.items), len(data.instruments)
        ts = {k: i for i, k in enumerate(sorted({(t, c.instrument) for c in cs
                                                 for t in (c.first, c.second)}))}
        pairs = {k: i for i, k in enumerate(sorted({(min(c.first, c.second), max(c.first, c.second),
                                                     c.instrument) for c in cs}))}
        o_u = n_item + 2 * n_inst
        o_v = o_u + len(ts)
        o_w = o_v + len(ts)
        o_z = o_w + len(pairs)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for k, c in enumerate(cs):
            s = c.instrument
            lo, hi = min(c.first, c.second), max(c.first, c.second)
            p = pairs[(lo, hi, s)]
            for col, v in ((c.first, 1.0), (c.second, -1.0),
                           (o_u + ts[(c.first, s)], 1.0), (o_u + ts[(c.second, s)], -1.0),
                           (n_item + s, 1.0), (o_v + ts[(c.first, s)], 1.0),
                           (o_w + p, 1.0 if c.first == lo else -1.0), (o_z + p, 1.0),
                           (n_item + n_inst + s, c.first_affine - c.second_affine)):
                rows.append(k)
                cols.append(col)
                vals.append(v)
        n = o_z + len(pairs)
        J = sp.csr_matrix((vals, (rows, cols)), shape=(len(cs), n))
        return cls(n_item, n_inst, ts, pairs,
                   np.array([k[1] for k in ts], dtype=np.int64),
                   np.array([k[2] for k in pairs], dtype=np.int64),
                   J, np.array([c.first_won for c in cs], dtype=np.float64),
                   np.array([c.instrument for c in cs], dtype=np.int64),
                   np.array([c.first_affine - c.second_affine for c in cs], dtype=np.float64))

    def precision(self, quality_spread: float,
                  spreads: Float[np.ndarray, "4 S"]) -> Float[np.ndarray, "n"]:
        p = np.empty(self.n)
        p[: self.n_item] = 1.0 / quality_spread ** 2
        p[self.o_a:self.o_u] = 1.0 / BIAS_SD ** 2
        for g, (a, b, owner) in enumerate(self.blocks()):
            p[a:b] = 1.0 / spreads[g, owner] ** 2
        return p

    def objective(self, th: Float[np.ndarray, "n"],
                  prec: Float[np.ndarray, "n"]) -> tuple[float, Float[np.ndarray, "n"]]:
        """The negative log posterior (up to a constant) and its gradient."""
        eta = self.J @ th
        nll = float(np.sum(np.logaddexp(0.0, eta) - self.y * eta))
        grad = self.J.T @ (expit(eta) - self.y) + prec * th
        return nll + 0.5 * float(np.sum(prec * th * th)), np.asarray(grad)

    def hessian(self, th: Float[np.ndarray, "n"], prec: Float[np.ndarray, "n"]) -> sp.csr_matrix:
        """Exact: eta is linear in theta."""
        p = expit(self.J @ th)
        return (self.J.T @ sp.diags(p * (1 - p)) @ self.J + sp.diags(prec)).tocsr()


@dataclass(frozen=True)
class Curvature:
    """The Hessian with its 2x2-per-pair block eliminated by Schur complement. `s_inverse` is
    computed once, and the leverages and the inverse diagonal read it."""

    n: int
    n_reduced: int
    d_inv: sp.csr_matrix              #: the pair block's inverse
    b: sp.csr_matrix                  #: the reduced-by-pair coupling
    cho: tuple[np.ndarray, Any]       #: cho_factor's (factor, lower), handed back to cho_solve as is;
                                      #: the flag's type varies by scipy (a bool, a 0-d array)
    logdet: float

    @classmethod
    def of(cls, d: Design, H: sp.csr_matrix) -> Curvature:
        nr, k = d.o_w, len(d.pairs)
        A = H[:nr, :nr].toarray()
        B = H[:nr, nr:].tocsr()
        P = H[nr:, nr:].tocsr()
        a, c = P.diagonal()[:k], P.diagonal()[k:]
        off = np.asarray(P[np.arange(k), k + np.arange(k)]).ravel()
        det = a * c - off * off
        idx = np.arange(k)
        d_inv = sp.csr_matrix((np.concatenate([c / det, -off / det, -off / det, a / det]),
                               (np.concatenate([idx, idx, k + idx, k + idx]),
                                np.concatenate([idx, k + idx, idx, k + idx]))), shape=(2 * k, 2 * k))
        cho = cho_factor(A - (B @ d_inv @ B.T).toarray(), lower=True)
        logdet = float(2 * np.sum(np.log(np.diag(cho[0]))) + np.sum(np.log(det)))
        return cls(d.n, nr, d_inv, B, cho, logdet)

    def solve(self, rhs: Float[np.ndarray, "n *k"]) -> Float[np.ndarray, "n *k"]:
        r = rhs.reshape(self.n, -1)
        r_red, r_pair = r[: self.n_reduced], r[self.n_reduced:]
        x_red = cho_solve(self.cho, r_red - self.b @ (self.d_inv @ r_pair))
        x_pair = self.d_inv @ (r_pair - self.b.T @ x_red)
        return np.asarray(np.vstack([x_red, x_pair]).reshape(rhs.shape))

    @cached_property
    def s_inverse(self) -> Float[np.ndarray, "r r"]:
        """The reduced system's inverse, S^-1."""
        return cho_solve(self.cho, np.eye(self.n_reduced))

    @cached_property
    def _pair_coupling(self) -> sp.csr_matrix:
        """D^-1 B^T: how each pair effect's posterior leans on the reduced parameters."""
        return (self.d_inv @ self.b.T).tocsr()

    @cached_property
    def inverse_diagonal(self) -> Float[np.ndarray, "n"]:
        m = self._pair_coupling
        pair = self.d_inv.diagonal() + np.asarray(m.multiply(m @ self.s_inverse).sum(axis=1)).ravel()
        return np.concatenate([np.diag(self.s_inverse), pair])

    def leverages(self, rows: sp.csr_matrix) -> Float[np.ndarray, "m"]:
        """x H^-1 x^T for each row x, exactly, from the Schur blocks. With x = (r, p), split at
        the pair block, it is m S^-1 m^T + p D^-1 p^T, where m = r - p D^-1 B^T. A row of the
        design has nine entries, so this is a sparse product against S^-1 rather than a solve
        per row: 13x on consumer's store, where the leverages were 83% of a fit."""
        rows = sp.csr_matrix(rows)
        nr = self.n_reduced
        red, pair = rows[:, :nr], rows[:, nr:]
        m = (red - pair @ self._pair_coupling).tocsr()
        quad = np.asarray(m.multiply(m @ self.s_inverse).sum(axis=1)).ravel()
        own = np.asarray(pair.multiply(pair @ self.d_inv).sum(axis=1)).ravel()
        return quad + own


def _start_theta(d: Design, data: ComparisonData[Item, Instrument],
                 start: PairwiseFit[Item, Instrument] | None) -> Float[np.ndarray, "n"]:
    """The parameters' start: `start`'s value for every parameter both fits have, looked up by
    label, and zero elsewhere. A pair's w is oriented by its items' index order, so it changes
    sign when that order changed between the two fits; z has no orientation."""
    th = np.zeros(d.n)
    if start is None:
        return th
    sd = start.design
    item = {t: i for i, t in enumerate(start.data.items)}
    inst = {s: i for i, s in enumerate(start.data.instruments)}
    old_item = [item.get(t) for t in data.items]
    old_inst = [inst.get(s) for s in data.instruments]
    for t, j in enumerate(old_item):
        if j is not None:
            th[t] = start.theta[j]
    for s, j in enumerate(old_inst):
        if j is not None:
            th[d.o_a + s] = start.theta[sd.o_a + j]
            th[d.o_g + s] = start.theta[sd.o_g + j]
    for (t, s), k in d.ts.items():
        jt, js = old_item[t], old_inst[s]
        kk = None if jt is None or js is None else sd.ts.get((jt, js))
        if kk is not None:
            th[d.o_u + k] = start.theta[sd.o_u + kk]
            th[d.o_v + k] = start.theta[sd.o_v + kk]
    for (lo, hi, s), k in d.pairs.items():
        jl, jh, js = old_item[lo], old_item[hi], old_inst[s]
        if jl is None or jh is None or js is None:
            continue
        kk = sd.pairs.get((min(jl, jh), max(jl, jh), js))
        if kk is not None:
            th[d.o_w + k] = (1.0 if jl < jh else -1.0) * start.theta[sd.o_w + kk]
            th[d.o_z + k] = start.theta[sd.o_z + kk]
    return th


def fit_map(d: Design, prec: Float[np.ndarray, "n"],
            th0: Float[np.ndarray, "n"]) -> Float[np.ndarray, "n"]:
    """Newton with backtracking on a convex objective."""
    th = th0.copy()
    f, g = d.objective(th, prec)
    for _ in range(100):
        step = Curvature.of(d, d.hessian(th, prec)).solve(g)
        t = 1.0
        while True:
            cand = th - t * step
            fc, gc = d.objective(cand, prec)
            if fc <= f - 1e-4 * t * float(g @ step) or t < 1e-12:
                break
            t *= 0.5
        th, f, g = cand, fc, gc
        if float(np.max(np.abs(g))) < 1e-8:
            break
    return th


class _Hyper(NamedTuple):
    counts: np.ndarray          #: (4, S) random effects per term per instrument
    free: np.ndarray            #: (4, S) the spreads with anything to estimate


def _unpack(d: Design, h: _Hyper, x: np.ndarray) -> tuple[float, np.ndarray]:
    spreads = np.full((4, d.n_inst), SPREAD_FLOOR)
    spreads[h.free] = np.exp(x[1:])
    return float(np.exp(x[0])), spreads


def _evidence(d: Design, free: np.ndarray, th: np.ndarray, quality_spread: float,
              spreads: np.ndarray, prec: np.ndarray, curv: Curvature) -> float:
    """The Laplace log marginal likelihood at the optimum `th`, plus the log priors on the
    spreads, up to a constant."""
    f, _ = d.objective(th, prec)
    ml = (-f + 0.5 * float(np.sum(np.log(prec[: d.n_item])))
          + 0.5 * float(np.sum(np.log(prec[d.o_u:]))) - 0.5 * curv.logdet)
    return (ml - PC_RATE * float(np.sum(spreads[free]))
            + math.log(quality_spread) - quality_spread / QUALITY_SPREAD_MODE)


def _penalized_ml(d: Design, h: _Hyper, th: np.ndarray, quality_spread: float,
                  spreads: np.ndarray) -> tuple[float, np.ndarray]:
    """Minus `_evidence`, and its exact gradient in [log quality_spread, the free log spreads].
    The gradient includes the term from the weights' dependence on the optimum:
    -1/2 sum_k w'_k h_k (J dtheta/dlog sigma)_k."""
    prec = d.precision(quality_spread, spreads)
    curv = Curvature.of(d, d.hessian(th, prec))
    value = _evidence(d, h.free, th, quality_spread, spreads, prec, curv)
    diag = curv.inverse_diagonal
    p = expit(d.J @ th)
    third = p * (1 - p) * (1 - 2 * p) * curv.leverages(d.J)
    groups = [np.arange(d.n_item)]
    for g, (a, b, owner) in enumerate(d.blocks()):
        for s in range(d.n_inst):
            if h.free[g, s]:
                groups.append(a + np.flatnonzero(owner == s))
    rhs = np.zeros((d.n, len(groups)))
    for j, idx in enumerate(groups):
        rhs[idx, j] = 2.0 * prec[idx] * th[idx]
    extra = -0.5 * (third[:, None] * (d.J @ curv.solve(rhs))).sum(axis=0)
    grad = np.array([(float(np.sum(th[idx] ** 2)) + float(np.sum(diag[idx]))) * prec[idx[0]]
                     - len(idx) + extra[j] for j, idx in enumerate(groups)])
    grad[0] += 1.0 - quality_spread / QUALITY_SPREAD_MODE
    grad[1:] -= PC_RATE * spreads[h.free]
    return -value, -grad


class Estimate(NamedTuple):
    """A value and its 95% interval."""

    value: float
    lo: float
    hi: float


class Spread(NamedTuple):
    """A spread and its 95% interval. `lo` and `hi` are None where an interval is not defined;
    `Posterior` always defines them."""

    value: float
    lo: float | None
    hi: float | None


class Spreads(NamedTuple):
    quality_offset: Spread
    order_sensitivity: Spread
    intransitivity: Spread
    pair_order: Spread


#: The random-effect terms, in the order of `PairwiseFit.spreads`' rows and of `Spreads`' fields.
TERMS: tuple[str, ...] = Spreads._fields


class InstrumentTerms(NamedTuple):
    order_advantage: Estimate
    affinity_bonus: Estimate | None    #: None: it never compared an affine item with a non-affine one
    spreads: Spreads


class _PairTerms(NamedTuple):
    """One item against another under one instrument, the affinity bonus removed."""

    delta: float              #: the quality difference, offsets included
    first: float              #: the log-odds the item wins when shown first
    second: float             #: the log-odds the other wins when it is shown first
    orientation: float        #: +1 when the item sorts before the other, else -1
    pair: int | None          #: the pair's index; None for a pair the instrument never compared


@dataclass(frozen=True)
class PairwiseFit(Generic[Item, Instrument]):
    """The fit at the most plausible spreads (`theta`, `quality_spread`, `curvature`)."""

    data: ComparisonData[Item, Instrument]
    design: Design
    theta: Float[np.ndarray, "n"]
    quality_spread: float
    spreads: Float[np.ndarray, "4 S"]          #: (len(TERMS), instruments)
    curvature: Curvature
    evaluations: int                           #: of the marginal likelihood, by L-BFGS-B

    def index(self, instrument: Instrument) -> int:
        return self.data.instruments.index(instrument)

    def count(self, i: int) -> int:
        """How many comparisons instrument i made."""
        return int(np.count_nonzero(self.design.instrument == i))

    def rated(self, i: int) -> tuple[Item, ...]:
        """Every item instrument i rated: its reference set."""
        return tuple(self.data.items[t] for (t, s) in sorted(self.design.ts) if s == i)

    def _pair_terms(self, th: np.ndarray, i: int, t: int, r: int) -> _PairTerms:
        """t against r under i at the parameters `th`, bonus removed."""
        d = self.design
        ut, vt = d.o_u + d.ts[(t, i)], d.o_v + d.ts[(t, i)]
        ur, vr = d.o_u + d.ts[(r, i)], d.o_v + d.ts[(r, i)]
        lo, hi = min(t, r), max(t, r)
        o = 1.0 if t == lo else -1.0
        k = d.pairs.get((lo, hi, i))            # an open set: a pair i never compared has none
        w = 0.0 if k is None else th[d.o_w + k]
        z = 0.0 if k is None else th[d.o_z + k]
        delta = th[t] + th[ut] - th[r] - th[ur]
        alpha = th[d.o_a + i]
        return _PairTerms(delta, delta + alpha + th[vt] + o * w + z,
                          -delta + alpha + th[vr] - o * w + z, o, k)

    @one_blas_thread
    def win_probability(self, i: int, a: Item, b: Item) -> float:
        """P(a beats b) under instrument i: both presentation orders averaged, the affinity
        bonus removed."""
        t, r = self.data.items.index(a), self.data.items.index(b)
        pt = self._pair_terms(self.theta, i, t, r)
        return 0.5 * (float(expit(pt.first)) + 1.0 - float(expit(pt.second)))


@one_blas_thread
def fit(data: ComparisonData[Item, Instrument],
        start: PairwiseFit[Item, Instrument] | None = None) -> PairwiseFit[Item, Instrument]:
    """The MAP estimate at the spreads that maximize the penalized Laplace marginal likelihood.
    Deterministic: a function of `data`, whose comparisons `ComparisonData.of` sorts.

    `start`, a previous fit of overlapping data, seeds the parameters and nothing else: the
    spreads' outer optimization starts cold, at QUALITY_SPREAD_START and SPREAD_START, whatever
    `start` holds. A spread at SPREAD_FLOOR is a local optimum of the penalized evidence -- near
    zero the likelihood gains in proportion to the spread squared while the PC prior costs
    PC_RATE times the spread -- so a start from a previous fit's floored spreads stays there: on
    consumer's store a warm chain kept a u spread at 0.001 that a cold fit put at 2.06, 15 nats
    of evidence worse. A warm start's result therefore equals a cold fit's to the optimizer's
    tolerance, and a consumer that stores results by content still fits cold, since the last
    digits can differ. Between cold fits, `refit_parameters` holds the spreads."""
    d = Design.of(data)
    counts = np.array([np.bincount(owner, minlength=d.n_inst) for (_, _, owner) in d.blocks()])
    h = _Hyper(counts, counts > 0)
    theta = _start_theta(d, data, start)   # the warm start, carried between evaluations of this one fit
    evaluations = 0

    def neg(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal theta, evaluations
        quality_spread, spreads = _unpack(d, h, x)
        theta = fit_map(d, d.precision(quality_spread, spreads), theta)
        evaluations += 1
        return _penalized_ml(d, h, theta, quality_spread, spreads)

    x0 = np.concatenate([[math.log(QUALITY_SPREAD_START)],
                         np.full(int(h.free.sum()), math.log(SPREAD_START))])
    bounds = [(math.log(SPREAD_FLOOR), math.log(SPREAD_CAP))] * len(x0)
    out = minimize(neg, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-6})
    quality_spread, spreads = _unpack(d, h, out.x)
    prec = d.precision(quality_spread, spreads)
    th = fit_map(d, prec, theta)
    curv = Curvature.of(d, d.hessian(th, prec))
    return PairwiseFit(data, d, th, quality_spread, spreads, curv, evaluations)


@one_blas_thread
def refit_parameters(data: ComparisonData[Item, Instrument],
                     held: PairwiseFit[Item, Instrument]) -> PairwiseFit[Item, Instrument]:
    """The MAP estimate and its curvature on `data` at `held`'s quality spread and spreads, for
    choosing comparisons between cold fits: exact given those spreads, which it does not
    re-estimate. Each instrument's spreads are its own in `held`, looked up by label; an
    instrument `held` never saw compare anything begins at SPREAD_START, as a cold fit does. The
    parameters start from `held`'s (`_start_theta`). No outer evaluations."""
    d = Design.of(data)
    spreads = np.full((4, d.n_inst), SPREAD_START)
    old = {s: j for j, s in enumerate(held.data.instruments)}
    for s, label in enumerate(data.instruments):
        j = old.get(label)          # an open set: a new instrument has no spreads in `held`
        if j is not None and held.count(j) > 0:
            spreads[:, s] = held.spreads[:, j]
    prec = d.precision(held.quality_spread, spreads)
    th = fit_map(d, prec, _start_theta(d, data, held))
    curv = Curvature.of(d, d.hessian(th, prec))
    return PairwiseFit(data, d, th, held.quality_spread, spreads, curv, 0)
