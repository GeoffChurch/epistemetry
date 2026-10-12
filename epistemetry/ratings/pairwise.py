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

    where q_t = sum_f beta_f[level_f(t)] + epsilon_t

where o_ab = +1 when a sorts before b, and -1 otherwise, so w is one number per unordered
pair. An item's quality is its factors' level effects (`FactorDesign`) plus its own residual:
epsilon ~ N(0, sigma_epsilon^2) and each factor's beta_f ~ N(0, sigma_f^2); alpha, gamma ~
N(0, BIAS_SD^2); each random effect ~ N(0, spread^2), one spread per term per instrument.

**Affinity** is whatever relation the consumer declares between an instrument and an item that
might bias its verdict: consumer's "the judge's own model family wrote this item", a consumer's "this
grader wrote this question". The model does not know which.

**Decisiveness is not a term.** It multiplies quality, its scale is not identified across
items no two instruments share, and on consumer's stored judgments it made the fit non-convex
(deferred 2026-09-25). Without it, eta is LINEAR in the parameters: the objective is convex,
and Newton's Hessian J^T W J + P is exact.

**Spreads** maximize the Laplace approximation to the marginal likelihood. Each random
effect's spread carries a penalized-complexity prior, exponential at rate
`epistemetry.stats.priors.PC_RATE` (P(spread > 1) = 0.05), which shrinks the term to zero -- plain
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

**The quality's spreads share one prior** (`epistemetry.stats.shares`, decision 36 of the consumer
spec): the total W has the quality spread's Gamma(2) prior, and it divides among the residual
and the factors. The fit at the mode maximizes the Laplace evidence over W, the division's
coordinates and the random-effect spreads together. Without factors the coordinates, the
objective and the fit are exactly the ones before.

**This fit ranks and chooses; it states no interval.** Its spreads are plugged in at their mode,
which where the data are thin is the floor, and its curvature intervals covered x of true
percentiles where the posterior's covered y (a consumer's benchmark spec §5,
decision 40). Intervals are the posterior's (`epistemetry.ratings.posterior`). The grid over the quality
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

from epistemetry._shape import Float, Int
from epistemetry.stats import shares
from epistemetry.stats.priors import PC_RATE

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
class FactorDesign:
    """Each item's level of each factor: what its quality decomposes over (a consumer's
    benchmark spec §5), q_t = sum over factors f of beta_f[level_f(t)] + epsilon_t.
    A factor is anything the caller groups items by -- consumer's topic, its recorded attributes,
    its tuples -- and the model does not know which. `levels[f]` are factor f's level labels and
    `level_of[t][f]` is item t's level of it. With no factors `names` is empty and each item's
    row is ()."""

    names: tuple[str, ...]
    levels: tuple[tuple[str, ...], ...]
    level_of: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"factor names repeat: {self.names}")
        if len(self.levels) != len(self.names):
            raise ValueError(f"{len(self.names)} factors but {len(self.levels)} level lists")
        for name, labels in zip(self.names, self.levels, strict=True):
            if len(labels) < 1 or len(set(labels)) != len(labels):
                raise ValueError(f"factor {name!r} needs distinct level labels, got {labels}")
        held: list[set[int]] = [set() for _ in self.names]
        for t, row in enumerate(self.level_of):
            if len(row) != len(self.names):
                raise ValueError(f"item {t} has {len(row)} levels for {len(self.names)} factors")
            for f, k in enumerate(row):
                if not 0 <= k < len(self.levels[f]):
                    raise ValueError(f"item {t}'s level {k} of factor {self.names[f]!r} is "
                                     f"not one of its {len(self.levels[f])}")
                held[f].add(k)
        for f, name in enumerate(self.names):
            unused = [self.levels[f][k] for k in range(len(self.levels[f])) if k not in held[f]]
            if unused and self.level_of:
                raise ValueError(f"factor {name!r} has levels held by no item: {unused}")

    @classmethod
    def none(cls, n_items: int) -> FactorDesign:
        return cls((), (), ((),) * n_items)

    @property
    def n_levels(self) -> int:
        return sum(len(labels) for labels in self.levels)

    def offsets(self) -> tuple[int, ...]:
        """Where each factor's levels start among all the levels."""
        return tuple(int(x) for x in np.cumsum([0, *(len(lv) for lv in self.levels)])[:-1])

    def index(self, name: str) -> int:
        if name not in self.names:
            raise ValueError(f"no factor {name!r} among {self.names}")
        return self.names.index(name)

    def indicator(self) -> sp.csr_matrix:
        """(items, levels): 1 where an item holds a level."""
        n, k = len(self.level_of), len(self.names)
        off = self.offsets()
        cols = np.array([off[f] + row[f] for row in self.level_of for f in range(k)],
                        dtype=np.int64)
        return sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), cols)),
                             shape=(n, self.n_levels))


@dataclass(frozen=True)
class ComparisonData(Generic[Item_co, Instrument_co]):
    """Items and instruments are opaque labels the caller chooses; a comparison refers to them
    by index. `factors` gives each item's level of each factor its quality decomposes over;
    with none, an item's quality is its own."""

    items: tuple[Item_co, ...]
    instruments: tuple[Instrument_co, ...]
    comparisons: tuple[Comparison, ...]            #: sorted
    factors: FactorDesign

    def __post_init__(self) -> None:
        if len(self.factors.level_of) != len(self.items):
            raise ValueError(f"the factor design has levels for {len(self.factors.level_of)} "
                             f"items, not the {len(self.items)} items")

    @classmethod
    def of(cls, items: Sequence[Item_co], instruments: Sequence[Instrument_co],
           comparisons: Iterable[Comparison], factors: FactorDesign | None = None
           ) -> ComparisonData[Item_co, Instrument_co]:
        """The comparisons sorted, so a fit is a function of the set, not the order. Without
        `factors` the model is the no-factor case of the same model, a configuration and not a
        separate path."""
        return cls(tuple(items), tuple(instruments), tuple(sorted(comparisons)),
                   FactorDesign.none(len(items)) if factors is None else factors)


@dataclass(frozen=True)
class Design:
    """The parameter layout and the linear predictor's design matrix: eta = J @ theta.
    Blocks, in order: q (per item: the residual epsilon), alpha, gamma (per instrument), u, v
    (per rated item x instrument), beta (per factor level), w, z (per compared unordered pair x
    instrument). The pair block stays last, so `Curvature` eliminates it as before; beta lies in
    the dense reduced block."""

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
    factors: FactorDesign
    indicator: sp.csr_matrix                       #: (items, levels): `FactorDesign.indicator`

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
    def o_b(self) -> int:
        return self.o_v + len(self.ts)

    @property
    def o_w(self) -> int:
        return self.o_b + self.factors.n_levels

    @property
    def o_z(self) -> int:
        return self.o_w + len(self.pairs)

    @property
    def n(self) -> int:
        return self.o_z + len(self.pairs)

    def blocks(self) -> tuple[tuple[int, int, np.ndarray], ...]:
        """(start, stop, owning instrument per entry) for the four random-effect blocks, in
        the order of `TERMS`."""
        return ((self.o_u, self.o_v, self.ts_inst), (self.o_v, self.o_b, self.ts_inst),
                (self.o_w, self.o_z, self.pair_inst), (self.o_z, self.n, self.pair_inst))

    def factor_blocks(self) -> tuple[tuple[int, int], ...]:
        """(start, stop) of each factor's level effects, in the order of `factors.names`."""
        return tuple((self.o_b + off, self.o_b + off + len(lv))
                     for off, lv in zip(self.factors.offsets(), self.factors.levels, strict=True))

    def quality(self, th: Float[np.ndarray, "n"]) -> Float[np.ndarray, "items"]:
        """Each item's quality at the parameters `th`: its residual plus its levels' effects."""
        return np.asarray(th[: self.n_item] + self.indicator @ th[self.o_b:self.o_w])

    @classmethod
    def of(cls, data: ComparisonData[Hashable, Hashable]) -> Design:
        cs = data.comparisons
        n_item, n_inst = len(data.items), len(data.instruments)
        ts = {k: i for i, k in enumerate(sorted({(t, c.instrument) for c in cs
                                                 for t in (c.first, c.second)}))}
        pairs = {k: i for i, k in enumerate(sorted({(min(c.first, c.second), max(c.first, c.second),
                                                     c.instrument) for c in cs}))}
        factors = data.factors
        off, level_of = factors.offsets(), factors.level_of
        o_u = n_item + 2 * n_inst
        o_v = o_u + len(ts)
        o_b = o_v + len(ts)
        o_w = o_b + factors.n_levels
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
            for f in range(len(factors.names)):
                for col, v in ((o_b + off[f] + level_of[c.first][f], 1.0),
                               (o_b + off[f] + level_of[c.second][f], -1.0)):
                    rows.append(k)
                    cols.append(col)
                    vals.append(v)
        n = o_z + len(pairs)
        J = sp.csr_matrix((vals, (rows, cols)), shape=(len(cs), n))
        J.eliminate_zeros()           # the duplicates summed: a level both items hold cancels
        return cls(n_item, n_inst, ts, pairs,
                   np.array([k[1] for k in ts], dtype=np.int64),
                   np.array([k[2] for k in pairs], dtype=np.int64),
                   J, np.array([c.first_won for c in cs], dtype=np.float64),
                   np.array([c.instrument for c in cs], dtype=np.int64),
                   np.array([c.first_affine - c.second_affine for c in cs], dtype=np.float64),
                   factors, factors.indicator())

    def precision(self, scales: QualityScales,
                  spreads: Float[np.ndarray, "4 S"]) -> Float[np.ndarray, "n"]:
        p = np.empty(self.n)
        p[: self.n_item] = 1.0 / scales.residual ** 2
        for f, (a, b) in enumerate(self.factor_blocks()):
            p[a:b] = 1.0 / scales.factors[f] ** 2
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


class QualityScales(NamedTuple):
    """The quality's spreads: the total W, the residual's, and each factor's (`epistemetry.stats.shares`).
    Without factors the residual is the total."""

    total: float
    residual: float
    factors: np.ndarray            #: (k,), in the design's factor order


def _scales(log_total: float, coords: np.ndarray, k: int) -> QualityScales:
    res, fac = shares.spreads(log_total, shares.divide(coords, k))
    # W from the same numpy exp `shares.spreads` uses, so with no factors sigma_epsilon == W
    # exactly rather than to within the ulp by which math.exp and np.exp may differ.
    total = float(np.exp(np.float64(log_total)))
    return QualityScales(total, float(res), np.asarray(fac, dtype=np.float64))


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
    label (a level's effect by its factor's name and its own label), and zero elsewhere. A
    pair's w is oriented by its items' index order, so it changes sign when that order changed
    between the two fits; z has no orientation."""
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
    old_level = {(name, label): sd.o_b + off + j
                 for name, off, labels in zip(start.data.factors.names,
                                              start.data.factors.offsets(),
                                              start.data.factors.levels, strict=True)
                 for j, label in enumerate(labels)}
    for name, off, labels in zip(data.factors.names, data.factors.offsets(),
                                 data.factors.levels, strict=True):
        for j, label in enumerate(labels):
            col = old_level.get((name, label))    # an open set: a new level has no old effect
            if col is not None:
                th[d.o_b + off + j] = start.theta[col]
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
    k: int                      #: the number of factors


def _unpack(d: Design, h: _Hyper, x: np.ndarray) -> tuple[QualityScales, np.ndarray]:
    spreads = np.full((4, d.n_inst), SPREAD_FLOOR)
    spreads[h.free] = np.exp(x[1 + h.k:])
    return _scales(float(x[0]), x[1:1 + h.k], h.k), spreads


def _evidence(d: Design, h: _Hyper, th: np.ndarray, x: np.ndarray, scales: QualityScales,
              spreads: np.ndarray, prec: np.ndarray, curv: Curvature) -> float:
    """The Laplace log marginal likelihood at the optimum `th`, plus the log priors on the
    spreads, up to a constant. W's own prior term is the quality spread's as it was, with no
    Jacobian, which keeps the no-factor fit exact; the shares' prior includes its Jacobians."""
    f, _ = d.objective(th, prec)
    ml = (-f + 0.5 * float(np.sum(np.log(prec[: d.n_item])))
          + 0.5 * float(np.sum(np.log(prec[d.o_u:]))) - 0.5 * curv.logdet)
    return (ml - PC_RATE * float(np.sum(spreads[h.free])) + math.log(scales.total)
            - scales.total / QUALITY_SPREAD_MODE + shares.log_prior(x[1:1 + h.k], h.k))


def _penalized_ml(d: Design, h: _Hyper, th: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Minus `_evidence`, and its exact gradient in x = [log W, the shares' coordinates, the free
    log spreads]. Each group's gradient in its own log spread is as before; W and the shares
    take theirs through `epistemetry.stats.shares`. The gradient includes the term from the weights'
    dependence on the optimum: -1/2 sum_k w'_k h_k (J dtheta/dlog sigma)_k."""
    scales, spreads = _unpack(d, h, x)
    prec = d.precision(scales, spreads)
    curv = Curvature.of(d, d.hessian(th, prec))
    value = _evidence(d, h, th, x, scales, spreads, prec, curv)
    diag = curv.inverse_diagonal
    p = expit(d.J @ th)
    third = p * (1 - p) * (1 - 2 * p) * curv.leverages(d.J)
    groups = [np.arange(d.n_item), *(np.arange(a, b) for a, b in d.factor_blocks())]
    for g, (a, b, owner) in enumerate(d.blocks()):
        for s in range(d.n_inst):
            if h.free[g, s]:
                groups.append(a + np.flatnonzero(owner == s))
    rhs = np.zeros((d.n, len(groups)))
    for j, idx in enumerate(groups):
        rhs[idx, j] = 2.0 * prec[idx] * th[idx]
    extra = -0.5 * (third[:, None] * (d.J @ curv.solve(rhs))).sum(axis=0)
    per_group = np.array([(float(np.sum(th[idx] ** 2)) + float(np.sum(diag[idx]))) * prec[idx[0]]
                          - len(idx) + extra[j] for j, idx in enumerate(groups)])
    g_res, g_fac, g_re = per_group[0], per_group[1:1 + h.k], per_group[1 + h.k:]
    grad = np.empty(len(x))
    grad[0] = g_res + float(np.sum(g_fac)) + 1.0 - scales.total / QUALITY_SPREAD_MODE
    grad[1:1 + h.k] = shares.gradient(x[1:1 + h.k], h.k, float(g_res), g_fac)
    grad[1 + h.k:] = g_re - PC_RATE * spreads[h.free]
    return -value, -grad


class Estimate(NamedTuple):
    """A value and its 95% interval."""

    value: float
    lo: float
    hi: float


class Spread(NamedTuple):
    """A spread and its 95% interval."""

    value: float
    lo: float
    hi: float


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
    """The fit at the most plausible spreads (`theta`, `quality`, `curvature`)."""

    data: ComparisonData[Item, Instrument]
    design: Design
    theta: Float[np.ndarray, "n"]
    quality: QualityScales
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

    def _pair_terms(self, i: int, t: int, r: int) -> _PairTerms:
        """t against r under i at the fit, bonus removed. A quality includes its levels'
        effects."""
        d, th = self.design, self.theta
        q = d.quality(th)
        ut, vt = d.o_u + d.ts[(t, i)], d.o_v + d.ts[(t, i)]
        ur, vr = d.o_u + d.ts[(r, i)], d.o_v + d.ts[(r, i)]
        lo, hi = min(t, r), max(t, r)
        o = 1.0 if t == lo else -1.0
        k = d.pairs.get((lo, hi, i))            # an open set: a pair i never compared has none
        w = 0.0 if k is None else th[d.o_w + k]
        z = 0.0 if k is None else th[d.o_z + k]
        delta = q[t] + th[ut] - q[r] - th[ur]
        alpha = th[d.o_a + i]
        return _PairTerms(delta, delta + alpha + th[vt] + o * w + z,
                          -delta + alpha + th[vr] - o * w + z, o, k)

    @one_blas_thread
    def win_probability(self, i: int, a: Item, b: Item) -> float:
        """P(a beats b) under instrument i: both presentation orders averaged, the affinity
        bonus removed."""
        t, r = self.data.items.index(a), self.data.items.index(b)
        pt = self._pair_terms(i, t, r)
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
    k = len(data.factors.names)
    counts = np.array([np.bincount(owner, minlength=d.n_inst) for (_, _, owner) in d.blocks()])
    h = _Hyper(counts, counts > 0, k)
    theta = _start_theta(d, data, start)   # the warm start, carried between evaluations of this one fit
    evaluations = 0

    def neg(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal theta, evaluations
        scales, spreads = _unpack(d, h, x)
        theta = fit_map(d, d.precision(scales, spreads), theta)
        evaluations += 1
        return _penalized_ml(d, h, theta, x)

    free = int(h.free.sum())
    x0 = np.concatenate([[math.log(QUALITY_SPREAD_START)], np.zeros(k),
                         np.full(free, math.log(SPREAD_START))])
    log_bound = (math.log(SPREAD_FLOOR), math.log(SPREAD_CAP))
    bounds = [log_bound] + [(None, None)] * k + [log_bound] * free
    out = minimize(neg, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-6})
    scales, spreads = _unpack(d, h, out.x)
    prec = d.precision(scales, spreads)
    th = fit_map(d, prec, theta)
    return PairwiseFit(data, d, th, scales, spreads, Curvature.of(d, d.hessian(th, prec)),
                       evaluations)


@one_blas_thread
def refit_parameters(data: ComparisonData[Item, Instrument],
                     held: PairwiseFit[Item, Instrument]) -> PairwiseFit[Item, Instrument]:
    """The MAP estimate and its curvature on `data` at `held`'s quality spreads and spreads, for
    choosing comparisons between cold fits: exact given those spreads, which it does not
    re-estimate. The quality's spreads are held whole, so `data` must have `held`'s factors.
    Each instrument's spreads are its own in `held`, looked up by label; an instrument `held`
    never saw compare anything begins at SPREAD_START, as a cold fit does. The parameters start
    from `held`'s (`_start_theta`). No outer evaluations."""
    if data.factors.names != held.data.factors.names:
        raise ValueError(f"refit_parameters holds the factors' spreads, so the factors must be "
                         f"the held fit's {held.data.factors.names}, not {data.factors.names}")
    d = Design.of(data)
    spreads = np.full((4, d.n_inst), SPREAD_START)
    old = {s: j for j, s in enumerate(held.data.instruments)}
    for s, label in enumerate(data.instruments):
        j = old.get(label)          # an open set: a new instrument has no spreads in `held`
        if j is not None and held.count(j) > 0:
            spreads[:, s] = held.spreads[:, j]
    prec = d.precision(held.quality, spreads)
    th = fit_map(d, prec, _start_theta(d, data, held))
    curv = Curvature.of(d, d.hessian(th, prec))
    return PairwiseFit(data, d, th, held.quality, spreads, curv, 0)
