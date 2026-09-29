"""Choosing comparisons: the ones that would most reduce a target's posterior uncertainty.

a consumer's docs/specs/2026-09-22-benchmark-design.md §3 (amended
2026-09-26) is the account; this is its model side, shared with a consumer.

Adding one comparison x at the Fisher weight w = p(1 - p) of the current fit changes the
posterior covariance by a rank-one term (Sherman-Morrison),

    Sigma' = Sigma - w Sigma x x^T Sigma / (1 + w x^T Sigma x),

so how much it would shrink the variance of a linear functional r of the parameters is
w (r Sigma x)^2 / (1 + w x Sigma x): a closed form, needing no refit, and independent of the
comparison's outcome. A whole batch is therefore chosen before any verdict arrives, greedily,
with each pick's rank-one update applied before the next is scored.

Everything is read at the fit's most plausible quality spread (`theta`, `curvature`), not
mixed over the grid.

**New parameters.** A candidate may compare a pair its instrument never compared, an item it
never rated, an item never seen, or come from an instrument the fit never saw. Its new
parameters enter at their prior: mean zero, independent of everything else, with variance
- the quality spread squared for q;
- BIAS_SD squared for the order advantage and the affinity bonus;
- the instrument's own spread squared for each random effect;
- SPREAD_START squared where the instrument has no spreads yet.

A comparison that links an isolated item therefore removes the most variance, and is chosen
first.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.special import expit, ndtr

from kernelcore.candidate import Candidate as Candidate
from kernelcore.diagnostics import Diagnostics, diagnose
from kernelcore.pairwise import BIAS_SD, SPREAD_START, Z95, PairwiseFit, one_blas_thread
from kernelcore.posterior import Posterior

Item = TypeVar("Item", bound=Hashable)
Instrument = TypeVar("Instrument", bound=Hashable)

#: The least variance a misorder probability divides by: a difference the fit is certain of has
#: none, and Phi(-delta / 0) is 0 or 1/2, not a division error.
_TINY = 1e-300


class Space(Generic[Item, Instrument]):
    """The fit's parameters, and the new ones a candidate or a target names. Columns below
    `n_fit` are the fit's own; a new parameter is given the next column the first time
    something names it, at its prior (the module docstring)."""

    def __init__(self, f: PairwiseFit[Item, Instrument]) -> None:
        self.fit = f
        self._item = {t: i for i, t in enumerate(f.data.items)}
        self._inst = {s: i for i, s in enumerate(f.data.instruments)}
        #: the order pairs are oriented by: the fit's items by index, then new items as named
        self._order = dict(self._item)
        self._new: dict[tuple[object, ...], int] = {}
        self._variance: list[float] = []

    @property
    def n_fit(self) -> int:
        return self.fit.design.n

    @property
    def n(self) -> int:
        return self.n_fit + len(self._variance)

    def prior_variances(self) -> np.ndarray:
        """The new parameters' prior variances, in column order from `n_fit`."""
        return np.array(self._variance, dtype=np.float64)

    def mean(self, col: int) -> float:
        """A parameter's value at the fit; a new one's prior mean, zero."""
        return float(self.fit.theta[col]) if col < self.n_fit else 0.0

    def _allocate(self, key: tuple[object, ...], variance: float) -> int:
        col = self._new.get(key)
        if col is None:
            col = self.n
            self._new[key] = col
            self._variance.append(variance)
        return col

    def _spread(self, term: int, instrument: Instrument) -> float:
        s = self._inst.get(instrument)
        return SPREAD_START if s is None else float(self.fit.spreads[term, s])

    def q(self, item: Item) -> int:
        t = self._item.get(item)
        if t is not None:
            return t
        self._order.setdefault(item, len(self._order))
        return self._allocate(("q", item), self.fit.quality_spread ** 2)

    def alpha(self, instrument: Instrument) -> int:
        s = self._inst.get(instrument)
        return (self.fit.design.o_a + s if s is not None
                else self._allocate(("alpha", instrument), BIAS_SD ** 2))

    def gamma(self, instrument: Instrument) -> int:
        s = self._inst.get(instrument)
        return (self.fit.design.o_g + s if s is not None
                else self._allocate(("gamma", instrument), BIAS_SD ** 2))

    def _rated(self, item: Item, instrument: Instrument) -> int | None:
        t, s = self._item.get(item), self._inst.get(instrument)
        return None if t is None or s is None else self.fit.design.ts.get((t, s))

    def u(self, item: Item, instrument: Instrument) -> int:
        k = self._rated(item, instrument)
        return (self.fit.design.o_u + k if k is not None
                else self._allocate(("u", item, instrument), self._spread(0, instrument) ** 2))

    def v(self, item: Item, instrument: Instrument) -> int:
        k = self._rated(item, instrument)
        return (self.fit.design.o_v + k if k is not None
                else self._allocate(("v", item, instrument), self._spread(1, instrument) ** 2))

    def _oriented(self, a: Item, b: Item) -> tuple[Item, Item, float]:
        self.q(a)
        self.q(b)
        return (a, b, 1.0) if self._order[a] < self._order[b] else (b, a, -1.0)

    def compared(self, a: Item, b: Item, instrument: Instrument) -> tuple[int, int, float] | None:
        """(w's column, z's column, a's orientation) for a pair the fit has, else None. The
        orientation is +1 when `a` sorts before `b`, as `Design` orients w."""
        lo, hi, o = self._oriented(a, b)
        tl, th, s = self._item.get(lo), self._item.get(hi), self._inst.get(instrument)
        if tl is None or th is None or s is None:
            return None
        k = self.fit.design.pairs.get((tl, th, s))
        return None if k is None else (self.fit.design.o_w + k, self.fit.design.o_z + k, o)

    def pair(self, a: Item, b: Item, instrument: Instrument) -> tuple[int, int, float]:
        """As `compared`, with new columns for a pair the fit never compared."""
        known = self.compared(a, b, instrument)
        if known is not None:
            return known
        lo, hi, o = self._oriented(a, b)
        return (self._allocate(("w", lo, hi, instrument), self._spread(2, instrument) ** 2),
                self._allocate(("z", lo, hi, instrument), self._spread(3, instrument) ** 2), o)


class Functionals(NamedTuple):
    """What a target measures: linear functionals of the parameters, one sparse row each over a
    `Space`'s columns, and their values at the fit."""

    rows: tuple[dict[int, float], ...]
    means: np.ndarray


class Unrated(ValueError):
    """A target's item the instrument has not rated: the target has no draws to read."""


class Reading(NamedTuple):
    """A posterior quantity and its Monte Carlo standard error."""

    value: float
    se: float


def _blocks(n: int, blocks: int) -> list[slice]:
    """`blocks` consecutive slices of `range(n)`, the last taking the remainder."""
    if n < 2 * blocks:
        raise ValueError(f"{n} draws cannot make {blocks} blocks of two or more")
    size = n // blocks
    return [slice(b * size, n if b == blocks - 1 else (b + 1) * size) for b in range(blocks)]


@runtime_checkable
class Target(Protocol[Item, Instrument]):
    """What `choose` lowers. `score` maps the functionals' means and variances -- (p,) or
    (p, candidates) -- to one number per column; `level` is the same state in the units a
    stopping rule declares."""

    @property
    def instrument(self) -> Instrument: ...

    @property
    def items(self) -> tuple[Item, ...]: ...

    def functionals(self, f: PairwiseFit[Item, Instrument],
                    space: Space[Item, Instrument]) -> Functionals: ...

    def score(self, means: np.ndarray, variances: np.ndarray) -> np.ndarray: ...

    def level(self, means: np.ndarray, variances: np.ndarray) -> float: ...

    def posterior_level(self, post: Posterior[Item, Instrument]) -> float: ...

    def loss_draws(self, post: Posterior[Item, Instrument]) -> np.ndarray:
        """What the target's loss reads, per draw: (n_draws, m). Raises `Unrated`."""
        ...

    def losses(self, draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The target's expected loss under each row of `weights` (K, n_draws), each summing
        to 1: (K,)."""
        ...

    def level_of(self, draws: np.ndarray) -> float:
        """The target's level, in its stopping units, from `loss_draws`' output."""
        ...


def _rated_by(post: Posterior[Item, Instrument], instrument: Instrument,
              items: Sequence[Item]) -> int | None:
    """The instrument's index in `post` when it rated every one of `items`, else None: a level
    is only defined over items the instrument has a rating for."""
    if instrument not in post.data.instruments:
        return None
    i = post.index(instrument)
    held = set(post.rated(i))
    return i if all(t in held for t in items) else None


def _index_rating(post: Posterior[Item, Instrument], instrument: Instrument,
                  items: Sequence[Item]) -> int:
    i = _rated_by(post, instrument, items)
    if i is None:
        missing = ([t for t in items if instrument not in post.data.instruments
                    or t not in set(post.rated(post.index(instrument)))])
        raise Unrated(f"instrument {instrument!r} has not rated {', '.join(map(repr, missing))}")
    return i


def _distinct(items: tuple[Hashable, ...], least: int, what: str) -> None:
    if len(set(items)) != len(items) or len(items) < least:
        raise ValueError(f"{what} needs at least {least} distinct items, got {len(items)}")


@dataclass(frozen=True)
class PercentileVariance(Generic[Item, Instrument]):
    """The mean posterior variance of `instrument`'s percentiles over `items`, its reference
    set, with the affinity bonus removed -- as `PairwiseFit.percentiles` defines them, where a
    pair never compared contributes no pair effects. Its level is their mean 95% half-width,
    on the percentile scale (the delta method; the stored intervals are on the logit scale)."""

    instrument: Instrument
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        _distinct(self.items, 2, "a percentile")

    def functionals(self, f: PairwiseFit[Item, Instrument],
                    space: Space[Item, Instrument]) -> Functionals:
        s, m = self.instrument, space.mean
        a = space.alpha(s)
        n = len(self.items) - 1
        rows: list[dict[int, float]] = []
        means: list[float] = []
        for t in self.items:
            row: dict[int, float] = {}
            acc = 0.0

            def add(col: int, value: float) -> None:
                row[col] = row.get(col, 0.0) + value / n

            for r in self.items:
                if r == t:
                    continue
                qt, qr, ut, ur = space.q(t), space.q(r), space.u(t, s), space.u(r, s)
                vt, vr = space.v(t, s), space.v(r, s)
                pair = space.compared(t, r, s)
                w, z, o = (0.0, 0.0, 0.0) if pair is None else (m(pair[0]), m(pair[1]), pair[2])
                delta = m(qt) + m(ut) - m(qr) - m(ur)
                p1 = float(expit(delta + m(a) + m(vt) + o * w + z))
                p2 = float(expit(-delta + m(a) + m(vr) - o * w + z))
                acc += 0.5 * (p1 + 1.0 - p2)
                c1, c2 = 0.5 * p1 * (1 - p1), -0.5 * p2 * (1 - p2)
                dd = c1 - c2
                for col, value in ((qt, dd), (qr, -dd), (ut, dd), (ur, -dd), (a, c1 + c2),
                                   (vt, c1), (vr, c2)):
                    add(col, value)
                if pair is not None:
                    add(pair[0], o * dd)
                    add(pair[1], c1 + c2)
            rows.append(row)
            means.append(acc / n)
        return Functionals(tuple(rows), np.array(means))

    def score(self, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
        return np.asarray(np.mean(variances, axis=0))

    def level(self, means: np.ndarray, variances: np.ndarray) -> float:
        return float(np.mean(Z95 * np.sqrt(np.maximum(variances, 0.0))))

    def loss_draws(self, post: Posterior[Item, Instrument]) -> np.ndarray:
        return post.percentile_draws(_index_rating(post, self.instrument, self.items),
                                     self.items)[1]

    def losses(self, draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The mean over items of each weighting's posterior variance of the percentile."""
        mean = weights @ draws
        return np.asarray(np.mean(np.maximum(weights @ (draws * draws) - mean * mean, 0.0),
                                  axis=1))

    def level_of(self, draws: np.ndarray) -> float:
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        return float(np.mean((hi - lo) / 2.0))

    def posterior_level(self, post: Posterior[Item, Instrument]) -> float:
        """The mean half-width of the 95% credible intervals of the percentiles among `items`,
        read from the draws. `inf` while any item is unrated."""
        if not covers(post, self):
            return math.inf
        return self.level_of(self.loss_draws(post))


@dataclass(frozen=True)
class TopKMisorder(Generic[Item, Instrument]):
    """The expected number of pairs across the top-k cut in the wrong order: over i in the
    current top k of `items` by the instrument's quality (q + u) and j outside it, the sum of
    P(j's quality exceeds i's), from their difference and its variance. Zero when the top set
    is certain. Ties in the ranking go to `items`' own order. Its level is itself."""

    instrument: Instrument
    items: tuple[Item, ...]
    k: int

    def __post_init__(self) -> None:
        _distinct(self.items, 2, "a top-k target")
        if not 1 <= self.k < len(self.items):
            raise ValueError(f"k must be between 1 and {len(self.items) - 1}, got {self.k}")

    def functionals(self, f: PairwiseFit[Item, Instrument],
                    space: Space[Item, Instrument]) -> Functionals:
        s = self.instrument
        quality = {t: space.mean(space.q(t)) + space.mean(space.u(t, s)) for t in self.items}
        ranked = sorted(self.items, key=lambda t: -quality[t])
        top, rest = ranked[: self.k], ranked[self.k:]
        rows = tuple({space.q(a): 1.0, space.u(a, s): 1.0, space.q(b): -1.0, space.u(b, s): -1.0}
                     for a in top for b in rest)
        return Functionals(rows, np.array([quality[a] - quality[b] for a in top for b in rest]))

    def score(self, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
        m = means if variances.ndim == 1 else means[:, None]
        return np.asarray(np.sum(ndtr(-m / np.sqrt(np.maximum(variances, _TINY))), axis=0))

    def level(self, means: np.ndarray, variances: np.ndarray) -> float:
        return float(self.score(means, variances))

    def loss_draws(self, post: Posterior[Item, Instrument]) -> np.ndarray:
        return post.quality_draws(_index_rating(post, self.instrument, self.items), self.items)

    def losses(self, draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Each weighting's expected number of pairs across its top-k cut in the wrong order:
        the top k by the weighted mean quality (ties to `items`' order), and over each (i in it,
        j outside) the weighted share of draws in which j's quality exceeds i's."""
        a, b = np.triu_indices(draws.shape[1], 1)
        a_over_b = weights @ (draws[:, a] > draws[:, b]).astype(np.float64)
        b_over_a = weights @ (draws[:, b] > draws[:, a]).astype(np.float64)
        order = np.argsort(-(weights @ draws), axis=1, kind="stable")
        top = np.zeros((weights.shape[0], draws.shape[1]), dtype=bool)
        np.put_along_axis(top, order[:, : self.k], True, axis=1)
        ta, tb = top[:, a], top[:, b]
        return np.asarray(np.sum(np.where(ta & ~tb, b_over_a, 0.0)
                                 + np.where(tb & ~ta, a_over_b, 0.0), axis=1))

    def level_of(self, draws: np.ndarray) -> float:
        return float(self.losses(draws, np.full((1, draws.shape[0]), 1.0 / draws.shape[0]))[0])

    def posterior_level(self, post: Posterior[Item, Instrument]) -> float:
        """The expected number of pairs across the cut in the wrong order, from the draws (see
        `losses`). `inf` while any item is unrated."""
        if not covers(post, self):
            return math.inf
        return self.level_of(self.loss_draws(post))


def covers(post: Posterior[Item, Instrument], target: Target[Item, Instrument]) -> bool:
    """Whether the target's instrument has rated every one of its items in `post`."""
    return _rated_by(post, target.instrument, target.items) is not None


def level_reading(post: Posterior[Item, Instrument], target: Target[Item, Instrument],
                  blocks: int = 10) -> Reading:
    """The target's posterior level and its Monte Carlo standard error, by batch means over
    `blocks` consecutive blocks of draws. `Reading(inf, 0.0)` while any item is unrated."""
    if not covers(post, target):
        return Reading(math.inf, 0.0)
    x = target.loss_draws(post)
    each = np.array([target.level_of(x[b]) for b in _blocks(x.shape[0], blocks)])
    return Reading(target.level_of(x), float(each.std(ddof=1) / math.sqrt(len(each))))


def target_diagnostics(post: Posterior[Item, Instrument],
                       target: Target[Item, Instrument]) -> Diagnostics:
    """R-hat and effective sample size over the draws the target reads, and the divergences:
    what a posterior used for one decision is checked for (spec §5, amended 2026-09-29)."""
    x = target.loss_draws(post)
    return diagnose({"target": x.reshape(post.sampling.chains, -1, x.shape[1])},
                    post.divergences)


#: A value's weights have collapsed when their mean effective size is under this share of the
#: draws (spec §3): its standard error is then infinite, so no stop is read from it.
COLLAPSE = 0.1


class Horizon(NamedTuple):
    """One look-ahead horizon's value per call."""

    requested: int            #: how many calls the horizon looks ahead
    calls: int                #: how many it picked: fewer when the candidates ran out
    value_per_call: float     #: the expected reduction of the target's loss, per call
    se: float                 #: its Monte Carlo standard error; inf when the weights collapsed


@dataclass(frozen=True)
class Lookahead(Generic[Item, Instrument]):
    """The calls a posterior would judge next, in greedy order, and what each horizon of them
    is worth. A frozen dataclass rather than a generic NamedTuple: beartype (the shapecheck
    hook) rejects a generic NamedTuple as a return annotation."""

    picks: tuple[Candidate[Item, Instrument], ...]
    loss_now: float
    horizons: tuple[Horizon, ...]


def _normalised(logw: np.ndarray) -> np.ndarray:
    """Weights from log weights along the last axis, each row summing to 1."""
    w = np.exp(logw - logw.max(axis=-1, keepdims=True))
    return np.asarray(w / w.sum(axis=-1, keepdims=True))


def _effective_share(logw: np.ndarray) -> np.ndarray:
    """Kish's effective sample size of each row of weights, as a share of the row's length."""
    w = _normalised(logw)
    return np.asarray(1.0 / (np.sum(w * w, axis=-1) * w.shape[-1]))


@one_blas_thread
def value_of_calls(post: Posterior[Item, Instrument], target: Target[Item, Instrument],
                   candidates: Sequence[Candidate[Item, Instrument]],
                   horizons: Sequence[int] = (4, 8, 16), *, patterns: int = 32,
                   shortlist: int = 64, blocks: int = 10,
                   seed: int | None = None) -> Lookahead[Item, Instrument]:
    """What judging more of `candidates` is expected to be worth, per call, for each horizon,
    and the calls in the order the posterior would judge them (spec §3, amended 2026-09-29).

    One new verdict multiplies the posterior by its likelihood, so the posterior after a
    hypothetical verdict is the draws reweighted by the probability each gave it; an effect the
    data never touched is drawn from its prior (`Posterior.win_draws`). Exact up to Monte Carlo
    error, which the standard error reports. Raises `Unrated` while any of the target's items is
    unrated. Seeded from the posterior's digest unless `seed` is given."""
    if not horizons or min(horizons) < 1:
        raise ValueError(f"horizons must be positive, got {tuple(horizons)}")
    x = target.loss_draws(post)
    D = x.shape[0]
    cuts = _blocks(D, blocks)
    loss_now = float(target.losses(x, np.full((1, D), 1.0 / D))[0])
    if not candidates:
        return Lookahead((), loss_now, tuple(Horizon(h, 0, 0.0, math.inf) for h in horizons))
    rng = np.random.default_rng(int(post.digest[16:32], 16) if seed is None else seed)
    p = np.clip(post.win_draws(candidates, rng), 1e-12, 1.0 - 1e-12)          # (D, C)
    c = p.shape[1]
    # each call alone, exactly: its two verdicts
    alone = np.concatenate([p.T, 1.0 - p.T])                                  # (2C, D)
    alone_loss = target.losses(x, alone / alone.sum(axis=1, keepdims=True))
    win = p.mean(axis=0)
    short = np.argsort(win * alone_loss[:c] + (1.0 - win) * alone_loss[c:],
                       kind="stable")[: min(shortlist, c)]
    ps = p[:, short]                                                          # (D, S)
    # verdict patterns from the posterior predictive: a draw, then every call's verdict under it
    truth = rng.integers(0, D, size=patterns)
    verdicts = rng.random((patterns, ps.shape[1])) < ps[truth]                # (M, S)
    loglik = np.where(verdicts[:, None, :], np.log(ps)[None], np.log1p(-ps)[None])  # (M, D, S)
    # greedy: each next call the one whose verdicts leave the least expected loss
    logw = np.zeros((patterns, D))
    chosen: list[int] = []
    after: list[np.ndarray] = []                                              # logw after each pick
    for _ in range(min(max(horizons), ps.shape[1])):
        rest = [j for j in range(ps.shape[1]) if j not in chosen]
        trial = logw[:, :, None] + loglik[:, :, rest]                         # (M, D, R)
        w = _normalised(np.moveaxis(trial, 1, 2)).reshape(-1, D)              # (M*R, D)
        expected = target.losses(x, w).reshape(patterns, len(rest)).mean(axis=0)
        best = int(np.argmin(expected))
        chosen.append(rest[best])
        logw = trial[:, :, best]
        after.append(logw)
    out: list[Horizon] = []
    for h in horizons:
        k = min(h, len(chosen))
        lw = after[k - 1]
        per_pattern = target.losses(x, _normalised(lw))                       # (M,)
        value = (loss_now - float(per_pattern.mean())) / k
        by_block = [(float(target.losses(x[b], np.full((1, b.stop - b.start),
                                                        1.0 / (b.stop - b.start)))[0])
                     - float(target.losses(x[b], _normalised(lw[:, b])).mean())) / k
                    for b in cuts]
        se = math.sqrt(float(np.var(by_block, ddof=1)) / len(cuts)
                       + float(np.var(per_pattern, ddof=1)) / patterns / k ** 2)
        if float(_effective_share(lw).mean()) < COLLAPSE:
            se = math.inf
        out.append(Horizon(h, k, value, se))
    return Lookahead(tuple(candidates[int(short[j])] for j in chosen), loss_now, tuple(out))


def _row(space: Space[Item, Instrument], c: Candidate[Item, Instrument]) -> dict[int, float]:
    """`Design.of`'s row for the candidate, over `space`'s columns."""
    row: dict[int, float] = {}
    s = c.instrument
    w, z, o = space.pair(c.first, c.second, s)
    for col, value in ((space.q(c.first), 1.0), (space.q(c.second), -1.0),
                       (space.u(c.first, s), 1.0), (space.u(c.second, s), -1.0),
                       (space.alpha(s), 1.0), (space.v(c.first, s), 1.0), (w, o), (z, 1.0)):
        row[col] = row.get(col, 0.0) + value
    affinity = c.first_affine - c.second_affine
    if affinity:
        g = space.gamma(s)
        row[g] = row.get(g, 0.0) + affinity
    return row


def _matrix(rows: Sequence[dict[int, float]], n: int) -> sp.csr_matrix:
    indptr = np.cumsum([0, *(len(r) for r in rows)])
    cols = np.fromiter((c for r in rows for c in r), dtype=np.int64, count=int(indptr[-1]))
    vals = np.fromiter((v for r in rows for v in r.values()), dtype=np.float64,
                       count=int(indptr[-1]))
    return sp.csr_matrix((vals, cols, indptr), shape=(len(rows), n))


class _Posterior:
    """Sigma over a `Space`'s columns: the fit's H^-1, then the new parameters' prior variances
    on the diagonal. Built after every column is allocated."""

    def __init__(self, space: Space[Item, Instrument]) -> None:
        self.curvature = space.fit.curvature
        self.n_fit = space.n_fit
        self.prior = space.prior_variances()

    def times(self, rows: sp.csr_matrix) -> np.ndarray:
        """Sigma @ rows^T, dense: (columns, rows)."""
        t = rows.T.tocsr()
        return np.vstack([self.curvature.solve(t[: self.n_fit].toarray()),
                          self.prior[:, None] * t[self.n_fit:].toarray()])

    def leverages(self, rows: sp.csr_matrix) -> np.ndarray:
        """x Sigma x^T for each row."""
        new = rows[:, self.n_fit:]
        return (self.curvature.leverages(rows[:, : self.n_fit])
                + np.asarray(new.multiply(new) @ self.prior).ravel())


class _State(NamedTuple):
    means: np.ndarray            #: the target's functionals at the fit
    variances: np.ndarray        #: and their posterior variances
    rx: np.ndarray               #: R Sigma X^T, (functionals, candidates)
    leverage: np.ndarray         #: x Sigma x^T per candidate
    weight: np.ndarray           #: p (1 - p) per candidate
    x: sp.csr_matrix
    posterior: _Posterior


def _state(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument],
           candidates: Sequence[Candidate[Item, Instrument]]) -> _State:
    space = Space(f)
    fun = target.functionals(f, space)
    rows = [_row(space, c) for c in candidates]
    r, x = _matrix(fun.rows, space.n), _matrix(rows, space.n)
    post = _Posterior(space)
    a = post.times(r)
    theta = np.concatenate([f.theta, np.zeros(space.n - space.n_fit)])
    p = expit(x @ theta)
    return _State(fun.means, np.asarray(r.multiply(a.T).sum(axis=1)).ravel(),
                  np.asarray(x @ a).T, post.leverages(x), p * (1 - p), x, post)


@one_blas_thread
def level(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument]) -> float:
    """The target now, in its own units: what a stopping rule compares with its level."""
    s = _state(f, target, ())
    return target.level(s.means, s.variances)


@one_blas_thread
def score_after(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument],
                candidates: Sequence[Candidate[Item, Instrument]]) -> np.ndarray:
    """The target's score after each candidate alone."""
    if not candidates:
        return np.empty(0)
    s = _state(f, target, candidates)
    drop = s.weight * s.rx ** 2 / (1.0 + s.weight * s.leverage)
    return target.score(s.means, s.variances[:, None] - drop)


@one_blas_thread
def choose(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument],
           candidates: Sequence[Candidate[Item, Instrument]],
           k: int) -> tuple[Candidate[Item, Instrument], ...]:
    """Up to `k` candidates, greedily: each the one that lowers the target's score most given
    the picks before it. Ties go to the earlier candidate, so the result is a function of the
    candidates' order."""
    if k < 1:
        raise ValueError(f"choose needs k >= 1, got {k}")
    if not candidates:
        return ()
    s = _state(f, target, candidates)
    rx, lev, var = s.rx.copy(), s.leverage.copy(), s.variances.copy()
    ux = np.zeros((len(candidates), 0))          # X u for each downdate u so far
    chosen: list[int] = []
    for _ in range(min(k, len(candidates))):
        drop = s.weight * rx ** 2 / (1.0 + s.weight * lev)
        after = target.score(s.means, var[:, None] - drop)
        after[chosen] = np.inf
        j = int(np.argmin(after))
        chosen.append(j)
        # the pick's rank-one update: Sigma <- Sigma - u u^T, u = c Sigma x_j
        c = float(np.sqrt(s.weight[j] / (1.0 + s.weight[j] * lev[j])))
        xs = np.asarray(s.x @ s.posterior.times(s.x[j])).ravel() - ux @ ux[j]
        ru, xu = c * rx[:, j], c * xs
        var = var - ru ** 2
        rx = rx - np.outer(ru, xu)
        lev = lev - xu ** 2
        ux = np.column_stack([ux, xu])
    return tuple(candidates[j] for j in chosen)


@one_blas_thread
def predict(f: PairwiseFit[Item, Instrument],
            candidates: Sequence[Candidate[Item, Instrument]]) -> np.ndarray:
    """P(`first` wins) for each candidate at the fit, new parameters at their prior mean."""
    space = Space(f)
    x = _matrix([_row(space, c) for c in candidates], space.n)
    return np.asarray(expit(x @ np.concatenate([f.theta, np.zeros(space.n - space.n_fit)])))
