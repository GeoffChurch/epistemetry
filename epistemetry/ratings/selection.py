"""Choosing comparisons: the ones that would most reduce a target's posterior uncertainty.

Adding one comparison x at the Fisher weight w = p(1 - p) of the current fit changes the
posterior covariance by a rank-one term (Sherman-Morrison),

    Sigma' = Sigma - w Sigma x x^T Sigma / (1 + w x^T Sigma x),

so how much it would shrink the variance of a linear functional r of the parameters is
w (r Sigma x)^2 / (1 + w x Sigma x): a closed form, needing no refit, and independent of the
comparison's outcome. A whole batch is therefore chosen before any verdict arrives, greedily,
with each pick's rank-one update applied before the next is scored.

`PairwiseBelief` holds that model as an `epistemetry.stats.belief.Belief`, so the decision
layer (`epistemetry.design.decide`: `kg_star`, `greedy_batch`, the stopping rules) reads it as
it reads any belief; `level`, `score_after` and `choose` are its variance-reduction policy.

Everything is read at the fit's most plausible spreads (`theta`, `curvature`): the centered effects at the mode
and their curvature, read by label through the model's columns (`pairwise.BradleyTerry`).

**New parameters.** A candidate may compare a pair its instrument never compared, an item it
never rated, an item never seen, or come from an instrument the fit never saw. Its new
parameters enter at their prior: mean zero, independent of everything else, with variance
- the total spread squared for an item the fit has not seen (its levels are not in the fit);
- a factor's spread squared for a level the fit has not seen;
- the total spread squared for a level of a factor the fit lacks;
- for the order advantage and the affinity bonus of an instrument the fit never saw, the sum of its terms' prior
  variances (`pairwise.InstrumentDecomposition`): a fixed term's stated sd squared, a learned term's spread squared,
  each term at a level of its own, since nothing here is told the instrument's levels;
- the instrument's own spread squared for each random effect, including an item's order sensitivity under an
  instrument that never showed it first;
- the instrument spreads' stated start squared where the instrument has no spreads yet.

A comparison that links an isolated item therefore removes the most variance, and is chosen
first.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from typing import Generic, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from scipy.special import expit, ndtr

from epistemetry._shape import Float
from epistemetry.models._threads import one_blas_thread
from epistemetry.ratings.candidate import Candidate as Candidate
from epistemetry.ratings.pairwise import Z95, KeptTerm, PairwiseFit
from epistemetry.ratings.posterior import Posterior
from epistemetry.stats.belief import GaussianRevision, gaussian_draw
from epistemetry.stats.diagnostics import Diagnostics, diagnose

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
        return self.fit.model.latent.n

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
        return self.fit.model.priors.spreads.start_spread if s is None else float(self.fit.spreads[term, s])

    def quality(self, item: Item) -> dict[int, float]:
        """The columns an item's quality is the sum of: for an item the fit has, its residual and
        each level it holds; for one it has not, one new column at the total spread's prior,
        since its levels are not in the fit."""
        t = self._item.get(item)
        if t is not None:
            return {col: 1.0 for col in self.fit.model.quality_columns(t)}
        self._order.setdefault(item, len(self._order))
        return {self._allocate(("q", item), self.fit.total ** 2): 1.0}

    def level(self, factor: str, label: str) -> int:
        """A factor level's column: the fit's, or a new one at the factor's prior -- its spread
        squared, or the total's for a factor the fit does not have."""
        levels = self.fit.model.levels
        if factor in levels:
            col = levels[factor].get(label)     # an open set: a level the fit has not seen is new
            if col is not None:
                return col
            return self._allocate(("level", factor, label), self.fit.factor(factor) ** 2)
        return self._allocate(("level", factor, label), self.fit.total ** 2)

    def value(self, row: Mapping[int, float]) -> float:
        """A linear combination of columns at the fit."""
        return sum(c * self.mean(col) for col, c in row.items())

    def _bias(self, name: str, instrument: Instrument, cols: tuple[tuple[int, ...], ...],
              terms: tuple[KeptTerm, ...]) -> dict[int, float]:
        s = self._inst.get(instrument)
        if s is not None:
            return {col: 1.0 for col in cols[s]}
        variance = sum(self.fit.new_level_sd(k) ** 2 for k in terms)
        return {self._allocate((name, instrument), variance): 1.0}

    def alpha(self, instrument: Instrument) -> dict[int, float]:
        """The columns an instrument's order advantage is the sum of: its terms' for an instrument the fit has, one new
        column at its terms' prior variances' sum for one it has not."""
        return self._bias("alpha", instrument, self.fit.model.alpha, self.fit.model.order_terms)

    def gamma(self, instrument: Instrument) -> dict[int, float]:
        """The columns an instrument's affinity bonus is the sum of, as `alpha`."""
        return self._bias("gamma", instrument, self.fit.model.gamma, self.fit.model.affinity_terms)

    def _held(self, effects: Mapping[tuple[int, int], int], item: Item, instrument: Instrument) -> int | None:
        t, s = self._item.get(item), self._inst.get(instrument)
        return None if t is None or s is None else effects.get((t, s))

    def u(self, item: Item, instrument: Instrument) -> int:
        """u's column; a new one at the instrument's u spread squared for a pair the fit lacks, which is zero where
        the design left u out (`pairwise.BradleyTerry.left_out`)."""
        k = self._held(self.fit.model.u, item, instrument)
        return k if k is not None else self._allocate(("u", item, instrument), self._spread(0, instrument) ** 2)

    def v(self, item: Item, instrument: Instrument) -> int:
        k = self._held(self.fit.model.v, item, instrument)
        return k if k is not None else self._allocate(("v", item, instrument), self._spread(1, instrument) ** 2)

    def _oriented(self, a: Item, b: Item) -> tuple[Item, Item, float]:
        self.quality(a)
        self.quality(b)
        return (a, b, 1.0) if self._order[a] < self._order[b] else (b, a, -1.0)

    def compared(self, a: Item, b: Item, instrument: Instrument) -> tuple[int, int, float] | None:
        """(w's column, z's column, a's orientation) for a pair the fit has, else None. The
        orientation is +1 when `a` sorts before `b`, as the model orients w."""
        lo, hi, o = self._oriented(a, b)
        tl, th, s = self._item.get(lo), self._item.get(hi), self._inst.get(instrument)
        if tl is None or th is None or s is None:
            return None
        m = self.fit.model
        w, z = m.w.get((tl, th, s)), m.z.get((tl, th, s))
        return None if w is None or z is None else (w, z, o)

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


def _add(row: dict[int, float], col: int, value: float) -> None:
    """Accumulate `value` on a sparse row's column: two items' shared levels cancel."""
    row[col] = row.get(col, 0.0) + value


def _distinct(items: tuple[Hashable, ...], least: int, what: str) -> None:
    if len(set(items)) != len(items) or len(items) < least:
        raise ValueError(f"{what} needs at least {least} distinct items, got {len(items)}")


@dataclass(frozen=True, kw_only=True)
class PercentileVariance(Generic[Item, Instrument]):
    """The mean posterior variance of `instrument`'s percentiles over `items`, its reference
    set, with the affinity bonus removed -- as `Posterior.percentiles` defines them, where a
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
            for r in self.items:
                if r == t:
                    continue
                qt, qr = space.quality(t), space.quality(r)
                ut, ur = space.u(t, s), space.u(r, s)
                vt, vr = space.v(t, s), space.v(r, s)
                pair = space.compared(t, r, s)
                w, z, o = (0.0, 0.0, 0.0) if pair is None else (m(pair[0]), m(pair[1]), pair[2])
                delta = space.value(qt) + m(ut) - space.value(qr) - m(ur)
                p1 = float(expit(delta + space.value(a) + m(vt) + o * w + z))
                p2 = float(expit(-delta + space.value(a) + m(vr) - o * w + z))
                acc += 0.5 * (p1 + 1.0 - p2)
                c1, c2 = 0.5 * p1 * (1 - p1), -0.5 * p2 * (1 - p2)
                dd = c1 - c2
                for col, c in qt.items():
                    _add(row, col, dd * c / n)
                for col, c in qr.items():
                    _add(row, col, -dd * c / n)
                for col, value in ((ut, dd), (ur, -dd), (vt, c1), (vr, c2)):
                    _add(row, col, value / n)
                for col, c in a.items():
                    _add(row, col, (c1 + c2) * c / n)
                if pair is not None:
                    _add(row, pair[0], o * dd / n)
                    _add(row, pair[1], (c1 + c2) / n)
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


@dataclass(frozen=True, kw_only=True)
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
        quality = {t: space.value(space.quality(t)) + space.mean(space.u(t, s))
                   for t in self.items}
        ranked = sorted(self.items, key=lambda t: -quality[t])
        top, rest = ranked[: self.k], ranked[self.k:]
        rows: list[dict[int, float]] = []
        for a in top:
            for b in rest:
                row: dict[int, float] = {}
                for col, c in space.quality(a).items():
                    _add(row, col, c)
                _add(row, space.u(a, s), 1.0)
                for col, c in space.quality(b).items():
                    _add(row, col, -c)
                _add(row, space.u(b, s), -1.0)
                rows.append(row)
        return Functionals(tuple(rows),
                           np.array([quality[a] - quality[b] for a in top for b in rest]))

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


class Contrast(NamedTuple):
    """One within-factor contrast: P(an otherwise identical item at level a beats one at b)."""

    factor: str
    a: str
    b: str


@dataclass(frozen=True, kw_only=True)
class ContrastVariance(Generic[Item, Instrument]):
    """The mean posterior variance of within-factor contrasts: for each
    `Contrast(factor, a, b)` of `contrasts`, P(an otherwise identical item at level a beats one
    at b) = expit(beta_a - beta_b), averaged per factor and then across factors, so a factor with
    many levels counts as much as one with two. Its level is the same average of the contrasts'
    95% half-widths. The caller names the contrasts (e.g. every pair of levels its eligible
    items hold, per recorded factor), each pair once in one order; `instrument` and `items` are
    what a run judges, and a level is read only once every item is rated, as for the other
    targets."""

    instrument: Instrument
    items: tuple[Item, ...]
    contrasts: tuple[Contrast, ...]

    def __post_init__(self) -> None:
        _distinct(self.items, 2, "a contrast target")
        if not self.contrasts:
            raise ValueError("a contrast target needs at least one contrast")
        seen: dict[tuple[str, frozenset[str]], Contrast] = {}
        for c in self.contrasts:
            if c.a == c.b:
                raise ValueError(f"contrast {c} compares level {c.a!r} of factor {c.factor!r} "
                                 "with itself")
            key = (c.factor, frozenset((c.a, c.b)))
            if key in seen:
                raise ValueError(f"{seen[key]} and {c} are the same pair of levels of factor "
                                 f"{c.factor!r}: it would count twice in its factor's average")
            seen[key] = c

    def _weights(self) -> np.ndarray:
        per: dict[str, int] = {}
        for c in self.contrasts:
            per[c.factor] = per.get(c.factor, 0) + 1
        return np.array([1.0 / (len(per) * per[c.factor]) for c in self.contrasts])

    def functionals(self, f: PairwiseFit[Item, Instrument],
                    space: Space[Item, Instrument]) -> Functionals:
        rows: list[dict[int, float]] = []
        means: list[float] = []
        for c in self.contrasts:
            ca, cb = space.level(c.factor, c.a), space.level(c.factor, c.b)
            p = float(expit(space.mean(ca) - space.mean(cb)))
            rows.append({ca: p * (1 - p), cb: -p * (1 - p)})
            means.append(p)
        return Functionals(tuple(rows), np.array(means))

    def score(self, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
        return np.asarray(np.tensordot(self._weights(), variances, axes=1))

    def level(self, means: np.ndarray, variances: np.ndarray) -> float:
        return float(self._weights() @ (Z95 * np.sqrt(np.maximum(variances, 0.0))))

    def loss_draws(self, post: Posterior[Item, Instrument]) -> np.ndarray:
        _index_rating(post, self.instrument, self.items)
        cols = []
        for c in self.contrasts:
            labels, e = post.effect_draws(c.factor)
            for label in (c.a, c.b):
                if label not in labels:
                    raise ValueError(f"level {label!r} of factor {c.factor!r} is held by no item "
                                     "in the data")
            cols.append(expit(e[:, labels.index(c.a)] - e[:, labels.index(c.b)]))
        return np.column_stack(cols)

    def losses(self, draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
        mean = weights @ draws
        variances = np.maximum(weights @ (draws * draws) - mean * mean, 0.0)
        return np.asarray(variances @ self._weights())

    def level_of(self, draws: np.ndarray) -> float:
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        return float(((hi - lo) / 2.0) @ self._weights())

    def posterior_level(self, post: Posterior[Item, Instrument]) -> float:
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
    what a posterior used for one decision is checked for."""
    x = target.loss_draws(post)
    return diagnose({"target": x.reshape(post.sampling.chains, -1, x.shape[1])},
                    post.divergences)


#: A value's weights have collapsed when their mean effective size is under this share of the
#: draws: its standard error is then infinite, so no stop is read from it.
COLLAPSE = 0.1


class Horizon(NamedTuple):
    """One look-ahead horizon's value per call."""

    requested: int            #: how many calls the horizon looks ahead
    calls: int                #: how many it picked: fewer when the candidates ran out
    value_per_call: float     #: the expected reduction of the target's loss, per call
    se: float                 #: its Monte Carlo standard error; inf when the weights collapsed


@dataclass(frozen=True, kw_only=True)
class Lookahead(Generic[Item, Instrument]):
    """The calls a posterior would judge next, in greedy order, and what each horizon of them
    is worth. A frozen dataclass rather than a generic NamedTuple: beartype (the shapecheck
    hook) rejects a generic NamedTuple as a return annotation."""

    picks: tuple[Candidate[Item, Instrument], ...]
    loss_now: float
    horizons: tuple[Horizon, ...]


def _normalized(logw: np.ndarray) -> np.ndarray:
    """Weights from log weights along the last axis, each row summing to 1."""
    w = np.exp(logw - logw.max(axis=-1, keepdims=True))
    return np.asarray(w / w.sum(axis=-1, keepdims=True))


def _effective_share(logw: np.ndarray) -> np.ndarray:
    """Kish's effective sample size of each row of weights, as a share of the row's length."""
    w = _normalized(logw)
    return np.asarray(1.0 / (np.sum(w * w, axis=-1) * w.shape[-1]))


#: A horizon of at most this many calls is valued on EVERY verdict pattern of its picks (2^4 =
#: 16), each weighted by its predictive probability, rather than on a sample of them.
ENUMERATE = 4


def _uniform_loss(target: Target[Item, Instrument], x: np.ndarray) -> float:
    return float(target.losses(x, np.full((1, x.shape[0]), 1.0 / x.shape[0]))[0])


def _loss_after(target: Target[Item, Instrument], x: np.ndarray, logw: np.ndarray,
                exact: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """The expected loss after a batch's verdicts, from each verdict pattern's log likelihood
    under each draw, `logw` (Q, D); also each pattern's loss and its probability. `exact`: the
    patterns are ALL of them, each weighted by its predictive probability (the mean over the
    draws of its likelihood). Otherwise they were sampled from the predictive and count
    equally."""
    losses = target.losses(x, _normalized(logw))
    prob = (np.exp(logw).mean(axis=1) if exact
            else np.full(logw.shape[0], 1.0 / logw.shape[0]))
    return float(prob @ losses), losses, prob


@one_blas_thread
def value_of_calls(post: Posterior[Item, Instrument], target: Target[Item, Instrument],
                   candidates: Sequence[Candidate[Item, Instrument]],
                   horizons: Sequence[int] = (4, 8, 16), *, new: Mapping[Instrument, Mapping[str, str]],
                   covariates: Mapping[Item, Mapping[str, float]], patterns: int = 32, evaluate_patterns: int = 512, shortlist: int = 64, blocks: int = 10,
                   seed: int | None = None) -> Lookahead[Item, Instrument]:
    """What judging more of `candidates` is expected to be worth, per call, for each horizon,
    and the calls in the order the posterior would judge them.

    One new verdict multiplies the posterior by its likelihood, so the posterior after a
    hypothetical verdict is the draws reweighted by the probability each gave it; an effect the
    data never touched is drawn from its prior (`Posterior.win_draws`), a candidate's instrument the data never saw
    among them where `new` declares its levels, an item it never saw carrying its covariates' values from
    `covariates` (`Posterior.win_draws`). Exact up to Monte Carlo
    error, which the standard error reports. Raises `Unrated` while any of the target's items is
    unrated. Seeded from the posterior's digest unless `seed` is given.

    The picks are CHOSEN greedily on `patterns` verdict patterns and VALUED on patterns they
    never saw: a horizon of at most `ENUMERATE` calls on every pattern of its picks, exactly,
    a longer one on `evaluate_patterns` fresh ones from a separate stream. Valuing the picks on
    the patterns that chose them is the winner's curse: measured on a top-3 target, it
    overstated horizons 4-16 by 39-58%, two to three reported standard errors. Valuing costs
    about two loss evaluations per fresh pattern and sampled horizon (the whole, then its
    blocks) against the choice's ~`patterns` x `shortlist` per pick: measured with 30
    candidates, the default 512 fresh patterns spend 15-50% of the choice's loss time, and cut
    the patterns' share of a horizon-8 standard error to about that of the draws'."""
    if not horizons or min(horizons) < 1:
        raise ValueError(f"horizons must be positive, got {tuple(horizons)}")
    x = target.loss_draws(post)
    D = x.shape[0]
    cuts = _blocks(D, blocks)
    loss_now = _uniform_loss(target, x)
    if not candidates:
        return Lookahead(picks=(), loss_now=loss_now, horizons=tuple(Horizon(h, 0, 0.0, math.inf) for h in horizons))
    root = np.random.SeedSequence(int(post.digest[16:32], 16) if seed is None else seed)
    rng, value_rng = (np.random.default_rng(s) for s in root.spawn(2))
    p = np.clip(post.win_draws(candidates, rng, new=new, covariates=covariates), 1e-12, 1.0 - 1e-12)  # (D, C)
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
    for _ in range(min(max(horizons), ps.shape[1])):
        rest = [j for j in range(ps.shape[1]) if j not in chosen]
        trial = logw[:, :, None] + loglik[:, :, rest]                         # (M, D, R)
        w = _normalized(np.moveaxis(trial, 1, 2)).reshape(-1, D)              # (M*R, D)
        expected = target.losses(x, w).reshape(patterns, len(rest)).mean(axis=0)
        best = int(np.argmin(expected))
        chosen.append(rest[best])
        logw = trial[:, :, best]
    # value the picks on patterns that did not choose them
    pk = ps[:, chosen]                                                        # (D, K)
    lp, lq = np.log(pk), np.log1p(-pk)
    calls = {h: min(h, len(chosen)) for h in horizons}
    wanted = {k for k in calls.values() if k > ENUMERATE}
    sampled: dict[int, np.ndarray] = {}                                       # k -> (Q, D)
    if wanted:
        truth = value_rng.integers(0, D, size=evaluate_patterns)
        fresh = value_rng.random((evaluate_patterns, max(wanted))) < pk[truth, :max(wanted)]
        acc = np.zeros((evaluate_patterns, D))
        for j in range(max(wanted)):
            acc = acc + np.where(fresh[:, j:j + 1], lp[None, :, j], lq[None, :, j])
            if j + 1 in wanted:
                sampled[j + 1] = acc
    block_now = [_uniform_loss(target, x[b]) for b in cuts]
    out: list[Horizon] = []
    for h in horizons:
        k = calls[h]
        exact = k <= ENUMERATE
        if exact:
            ys = np.array(list(itertools.product((0.0, 1.0), repeat=k)))       # (2^k, k)
            lw = ys @ lp[:, :k].T + (1.0 - ys) @ lq[:, :k].T                   # (2^k, D)
        else:
            lw = sampled[k]
        after, losses, prob = _loss_after(target, x, lw, exact)
        value = (loss_now - after) / k
        by_block = [(now_b - _loss_after(target, x[b], lw[:, b], exact)[0]) / k
                    for now_b, b in zip(block_now, cuts, strict=True)]
        pattern_var = 0.0 if exact else float(np.var(losses, ddof=1)) / len(losses) / k ** 2
        se = math.sqrt(float(np.var(by_block, ddof=1)) / len(cuts) + pattern_var)
        if float(prob @ _effective_share(lw)) < COLLAPSE:
            se = math.inf
        out.append(Horizon(h, k, value, se))
    return Lookahead(picks=tuple(candidates[int(short[j])] for j in chosen), loss_now=loss_now, horizons=tuple(out))


def _row(space: Space[Item, Instrument], c: Candidate[Item, Instrument]) -> dict[int, float]:
    """`Design.of`'s row for the candidate, over `space`'s columns. A model with a covariate's slope is refused: its
    row would need each candidate's covariate difference, which choosing comparisons does not read yet, and a row
    without it would score the candidate against a model that is not the fit's."""
    if space.fit.model.slopes:
        raise ValueError("choosing comparisons under an item covariate's slope is not supported: the candidate's row "
                         "would omit the slope")
    row: dict[int, float] = {}
    s = c.instrument
    w, z, o = space.pair(c.first, c.second, s)
    for col, value in space.quality(c.first).items():
        _add(row, col, value)
    for col, value in space.quality(c.second).items():
        _add(row, col, -value)
    for col, value in ((space.u(c.first, s), 1.0), (space.u(c.second, s), -1.0),
                       (space.v(c.first, s), 1.0), (w, o), (z, 1.0)):
        _add(row, col, value)
    for col, value in space.alpha(s).items():
        _add(row, col, value)
    affinity = c.first_affine - c.second_affine
    if affinity:
        for col, value in space.gamma(s).items():
            _add(row, col, affinity * value)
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


@dataclass(frozen=True, eq=False, kw_only=True)
class PairwiseBelief(Generic[Item, Instrument]):
    """The pairwise model as an `epistemetry.stats.belief.Belief`: the Laplace belief at a fit (its
    mode and curvature, each new parameter at its prior; the module docstring) over a `Space` that
    already holds a target's functionals and a pool of candidate comparisons, so its parameters are
    fixed. An action is a boolean mask over the pool; a candidate is a measurement of its row x at
    its Fisher weight w = p(1 - p) at the fit, read as sqrt(w) x with unit noise, so a candidate the
    fit is certain of is a zero row rather than an infinite variance.

    Its covariance is the fit's less a low-rank downdate U U^T for the candidates it has believed
    taken, and it never forms a candidates-by-candidates matrix: the pool can hold every ordered pair
    of a hundred items. For its own target it keeps the target-by-candidate products, so a pick costs
    one solve, as `choose` always did. Not comparable with `==`: it holds arrays."""

    space: Space[Item, Instrument]
    #: The target's functionals: rows over the space's columns, and their values at the fit.
    target: Functionals
    candidates: tuple[Candidate[Item, Instrument], ...]
    #: The fit's mode over the space's columns, each new parameter at its prior mean, zero.
    theta: np.ndarray
    #: Which candidates are believed taken, (m,) bool.
    present: np.ndarray
    _base: _Posterior
    _r: sp.csr_matrix                 #: the target's rows, (p, n)
    _x: sp.csr_matrix                 #: the candidates' rows scaled by sqrt(w), (m, n)
    _r_base: np.ndarray               #: diag(R Sigma0 R^T), (p,)
    _xr_base: np.ndarray              #: X Sigma0 R^T, (m, p)
    _lev_base: np.ndarray             #: diag(X Sigma0 X^T), (m,)
    _u: np.ndarray                    #: the downdate U, (n, r)
    _xu: np.ndarray                   #: X U, (m, r)
    _ru: np.ndarray                   #: R U, (p, r)

    @staticmethod
    def of(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument],
           candidates: Sequence[Candidate[Item, Instrument]]) -> PairwiseBelief[Item, Instrument]:
        """The belief at `f`, with `target`'s functionals and `candidates`' parameters in its space."""
        space = Space(f)
        fun = target.functionals(f, space)
        rows = [_row(space, c) for c in candidates]
        r, x = _matrix(fun.rows, space.n), _matrix(rows, space.n)
        base = _Posterior(space)
        theta = np.concatenate([f.theta, np.zeros(space.n - space.n_fit)])
        p = expit(x @ theta)
        xs = sp.csr_matrix(x.multiply(np.sqrt(p * (1 - p))[:, None]))
        a = base.times(r)
        m, k, n = len(rows), r.shape[0], space.n
        return PairwiseBelief(space=space, target=fun, candidates=tuple(candidates), theta=theta,
                              present=np.zeros(m, dtype=bool), _base=base, _r=r, _x=xs,
                              _r_base=np.asarray(r.multiply(a.T).sum(axis=1)).ravel(), _xr_base=np.asarray(xs @ a),
                              _lev_base=base.leverages(xs), _u=np.zeros((n, 0)), _xu=np.zeros((m, 0)),
                              _ru=np.zeros((k, 0)))

    def _times(self, rows: sp.csr_matrix) -> np.ndarray:
        """Sigma @ rows^T, (n, k): the fit's covariance less the downdate."""
        out = self._base.times(rows)
        if self._u.shape[1]:
            out = out - self._u @ np.asarray(rows @ self._u).T
        return out

    def _check(self, action: np.ndarray) -> None:
        if action.shape != self.present.shape or action.dtype != np.bool_:
            raise ValueError("an action must be a boolean mask over the belief's candidates")

    def moments(self, functionals: Float[np.ndarray, "p n"]) -> tuple[Float[np.ndarray, "p"],
                                                                    Float[np.ndarray, "p p"]]:
        F = sp.csr_matrix(functionals)
        cov = np.asarray(F @ self._times(F))
        return np.asarray(F @ self.theta), (cov + cov.T) / 2

    def draw(self, functionals: Float[np.ndarray, "p n"], rng: np.random.Generator, *,
             draws: int) -> Float[np.ndarray, "d p"]:
        center, cov = self.moments(functionals)
        return gaussian_draw(center, cov, rng, draws=draws)

    def adds(self, action: np.ndarray) -> bool:
        self._check(action)
        return bool(np.any(action & ~self.present))

    def revise(self, action: np.ndarray, functionals: Float[np.ndarray, "p n"]) -> GaussianRevision:
        self._check(action)
        F = sp.csr_matrix(functionals)
        cov_now = np.asarray(F @ self._times(F))
        cov_after = cov_now
        new = np.flatnonzero(action & ~self.present)
        if len(new):
            xn = self._x[new]
            a = self._times(xn)
            c = np.asarray(F @ a)
            cov_after = cov_now - c @ np.linalg.solve(np.asarray(xn @ a) + np.eye(len(new)), c.T)
        cov_now, cov_after = (cov_now + cov_now.T) / 2, (cov_after + cov_after.T) / 2
        return GaussianRevision(center=np.asarray(F @ self.theta), cov_now=cov_now, cov_after=cov_after,
                                shift_cov=cov_now - cov_after)

    def believe(self, action: np.ndarray) -> PairwiseBelief[Item, Instrument]:
        self._check(action)
        new = np.flatnonzero(action & ~self.present)
        if not len(new):
            return self
        xn = self._x[new]
        a = self._times(xn)                                   # (n, k)
        lower = np.linalg.cholesky(np.asarray(xn @ a) + np.eye(len(new)))
        u = solve_triangular(lower, a.T, lower=True).T        # A L^-T: Sigma less u u^T is Sigma after
        return dataclasses.replace(self, present=action | self.present, _u=np.hstack([self._u, u]),
                                   _xu=np.hstack([self._xu, np.asarray(self._x @ u)]),
                                   _ru=np.hstack([self._ru, np.asarray(self._r @ u)]))

    def target_rows(self) -> np.ndarray:
        """The target's functionals' rows, dense (p, n): what `moments` and `revise` take for them."""
        return np.asarray(self._r.toarray())

    def variances(self) -> np.ndarray:
        """The target's functionals' variances now, (p,)."""
        return np.asarray(self._r_base - np.sum(self._ru ** 2, axis=1))

    def variance_drops(self) -> np.ndarray:
        """How much each candidate alone would lower each of the target's functionals' variances,
        (p, m): (r Sigma x)^2 / (1 + x Sigma x) on the scaled rows, which is
        w (r Sigma x)^2 / (1 + w x Sigma x) on the fit's (Sherman-Morrison)."""
        rx = (self._xr_base - self._xu @ self._ru.T).T
        lev = self._lev_base - np.sum(self._xu ** 2, axis=1)
        return np.asarray(rx ** 2 / (1.0 + lev))


@one_blas_thread
def level(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument]) -> float:
    """The target now, in its own units: what a stopping rule compares with its level."""
    b = PairwiseBelief.of(f, target, ())
    return target.level(b.target.means, b.variances())


@one_blas_thread
def score_after(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument],
                candidates: Sequence[Candidate[Item, Instrument]]) -> np.ndarray:
    """The target's score after each candidate alone."""
    if not candidates:
        return np.empty(0)
    b = PairwiseBelief.of(f, target, candidates)
    return target.score(b.target.means, b.variances()[:, None] - b.variance_drops())


@one_blas_thread
def choose(f: PairwiseFit[Item, Instrument], target: Target[Item, Instrument],
           candidates: Sequence[Candidate[Item, Instrument]],
           k: int) -> tuple[Candidate[Item, Instrument], ...]:
    """Up to `k` candidates, greedily: each the one that lowers the target's score most given
    the picks before it, each pick believed taken before the next is scored. Ties go to the
    earlier candidate, so the result is a function of the candidates' order."""
    if k < 1:
        raise ValueError(f"choose needs k >= 1, got {k}")
    if not candidates:
        return ()
    b = PairwiseBelief.of(f, target, candidates)
    chosen: list[int] = []
    for _ in range(min(k, len(candidates))):
        after = target.score(b.target.means, b.variances()[:, None] - b.variance_drops())
        after[chosen] = np.inf
        j = int(np.argmin(after))
        chosen.append(j)
        b = b.believe(np.arange(len(candidates)) == j)
    return tuple(candidates[j] for j in chosen)


@one_blas_thread
def predict(f: PairwiseFit[Item, Instrument],
            candidates: Sequence[Candidate[Item, Instrument]]) -> np.ndarray:
    """P(`first` wins) for each candidate at the fit, new parameters at their prior mean."""
    space = Space(f)
    x = _matrix([_row(space, c) for c in candidates], space.n)
    return np.asarray(expit(x @ np.concatenate([f.theta, np.zeros(space.n - space.n_fit)])))
