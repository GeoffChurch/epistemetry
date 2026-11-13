"""The posterior of `epistemetry.ratings.pairwise`'s model, sampled.

Why: `PairwiseFit` plugs the spreads in at their mode, and where the data are thin that mode is the floor, where a term
adds no uncertainty, and its intervals cover the truth well below their nominal rate. Here every effect and every spread
is sampled together, so an interval carries the uncertainty about the spreads too.

The model is `pairwise.BradleyTerry`'s latent model, exactly, sampled by `epistemetry.models.posterior`: NUTS over
the treatments' coordinates and the latent field in the coordinates `Sampling.parametrization` states: at unit scale
(`NonCentered`, the right geometry where the data are weak: there a centered effect and its spread form a funnel), or each
effect partially centered by how much the data determine it (`PartiallyCentered`, the right geometry where they pin
it). The draws of the effects and the spreads do not depend on
which. `Posterior` reads every estimand off those draws by label, through the model's columns. The Stan reference
fixture (`tests/data/stan_bradley_terry/`) and simulation-based calibration check the sampler.

An effect the posterior holds no column for is read at its prior, drawn once per effect from a stream seeded by the
digest: an item's order sensitivity under an instrument that never showed it first, and in `win_draws` every effect a
candidate names that the data never touched, a declared new instrument's terms and spreads among them.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

from epistemetry.models.posterior import Sampling
from epistemetry.models.posterior import sample as sample_latent
from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings import main_effects
from epistemetry.ratings.main_effects import Weighting
from epistemetry.ratings.pairwise import (
    RESIDUAL,
    TERMS,
    BradleyTerry,
    ComparisonData,
    Coordinates,
    Estimate,
    Instrument,
    InstrumentTerms,
    Item,
    KeptTerm,
    Priors,
    Spread,
    Spreads,
    check_candidates,
    declared_new,
    difference,
    factor_spread,
    instrument_spread,
)
from epistemetry.stats.diagnostics import Diagnostics, Gate, diagnose
from epistemetry.stats.retention import Sample

#: Bumped whenever the sampler or the model changes what a seed produces, so a stored fit under
#: an older sampler is not mistaken for current (`input_digest`). 3: the general model's
#: position.
SAMPLER_VERSION = 3
#: Draws of the prior, for `Posterior.spread_prior_mass`.
_PRIOR_DRAWS = 20000
#: A percentile block is computed in chunks of draws so that no array holds more than this many
#: cells: (draws in the chunk) x (ordered pairs of the reference set). At 136 items that is 216
#: draws per chunk and 32 MB per array; at 8 items the whole sample is one chunk.
_CELLS = 4_000_000


def input_digest(data: ComparisonData[Item, Instrument], sampling: Sampling, priors: Priors) -> str:
    """A digest of everything a fit is a function of: the comparisons and their labels, the
    items' and the instruments' decompositions, the sampler's settings (its record, so the parametrization's type and
    fields), the priors, and `SAMPLER_VERSION`. Its first 16
    hex digits seed the chains, so one machine reproduces a fit; another agrees statistically,
    not to the last digit (a vectorized `exp` can differ by CPU)."""
    text = repr((SAMPLER_VERSION, data.items, data.instruments, data.comparisons, data.decomposition.canonical(),
                 data.instrument_decomposition.canonical(), sampling.record(), priors.record()))
    return hashlib.sha256(text.encode()).hexdigest()


def sample(data: ComparisonData[Item, Instrument], *, sampling: Sampling, priors: Priors, seed: int | None,
           parallel: bool = True) -> Posterior[Item, Instrument]:
    """Sample the posterior. `seed=None` derives the seed from `input_digest`, so one machine reproduces a fit from
    its inputs (a stored rating's choice); an int seeds it directly. Chains run in forked processes when `parallel` and
    there is more than one; a caller that is itself a worker process passes `parallel=False`. `parallel` keeps a
    default because it cannot change a result: each chain's seed is fixed whichever process runs it."""
    digest = input_digest(data, sampling, priors)
    root = np.random.SeedSequence(int(digest[:16], 16) if seed is None else seed)
    model = BradleyTerry.of(data, priors)
    draws = sample_latent(model.latent, sampling=sampling, seed=root, parallel=parallel)
    return Posterior(data=data, model=model, sampling=sampling, digest=digest, chains=draws.chains,
                     spreads=draws.spreads(), effects=draws.effects(), coordinates=draws.coordinates(),
                     divergences=draws.divergences)


@dataclass(frozen=True, kw_only=True)
class PosteriorDraws:
    """A posterior's chains as sampled, and how they were: what `rebuilt` makes the posterior again from, without
    sampling. Kept whole (`stats.retention.Sample`), since every readout of the posterior reads them."""

    sampling: Sampling
    spreads: Sample          #: the model's spreads, by name (`LatentModel.spreads`)
    effects: Sample          #: the latent effects, centered, by column index
    coordinates: Sample      #: the spread treatments' coordinates, by name (`Treatment.coordinates`)
    divergences: int


def rebuilt(data: ComparisonData[Item, Instrument], *, priors: Priors,
            draws: PosteriorDraws) -> Posterior[Item, Instrument]:
    """The posterior `draws` were sampled as, from `data` and `priors`, without sampling. The model is rebuilt, and must
    be the one the draws are of: its spreads and its treatments' coordinates by name, its effects by number."""
    model = BradleyTerry.of(data, priors)
    columns = tuple(str(j) for j in range(len(model.latent.spread_of)))
    coordinates = model.latent.treatments.coordinates
    if (draws.spreads.names != model.latent.spreads or draws.effects.names != columns
            or draws.coordinates.names != coordinates):
        raise ValueError(f"the draws are of spreads {draws.spreads.names}, {len(draws.effects.names)} effects and "
                         f"coordinates {draws.coordinates.names}; this model has spreads {model.latent.spreads}, "
                         f"{len(columns)} effects and coordinates {coordinates}")
    shapes = {draws.spreads.chains.shape[:2], draws.effects.chains.shape[:2], draws.coordinates.chains.shape[:2]}
    if len(shapes) != 1:
        raise ValueError(f"spreads drawn as {draws.spreads.chains.shape[:2]} (chains, draws), effects as "
                         f"{draws.effects.chains.shape[:2]}, coordinates as {draws.coordinates.chains.shape[:2]}")
    return Posterior(data=data, model=model, sampling=draws.sampling,
                     digest=input_digest(data, draws.sampling, priors), chains=draws.spreads.chains.shape[0],
                     spreads=draws.spreads.flat(), effects=draws.effects.flat(), coordinates=draws.coordinates.flat(),
                     divergences=draws.divergences)


class NotMixed(ValueError):
    """The chains did not mix, even after one retry at twice the length. Nothing is returned: a wider interval is
    not a substitute for chains that explored the posterior."""

    def __init__(self, violations: Sequence[str]) -> None:
        super().__init__("the chains did not mix, after one retry with twice the length: " + "; ".join(violations))
        self.violations = tuple(violations)


def sample_gated(data: ComparisonData[Item, Instrument], *, sampling: Sampling, priors: Priors, gate: Gate,
                 check: Callable[[Posterior[Item, Instrument]], Diagnostics]) -> Posterior[Item, Instrument]:
    """The posterior of `data`, used only if its chains mixed: `check`'s diagnostics of it must pass `gate`. One that
    fails is sampled again with `sampling.longer()`, twice the warmup and twice the draws; if that fails too,
    `NotMixed` names what did. Its chains are seeded from `input_digest` (`sample`'s `seed=None`). `check` says which
    diagnostics the use reads: `Posterior.diagnostics` for everything a stored rating reads,
    `selection.target_diagnostics` for what one decision reads.

    A statistic read off chains that did not mix is chain noise. Where the data are rich, the non-centered geometry
    (module docstring) mixes a spread slowly: at 2 chains of 300 draws, a store with large offsets judged 700 times
    failed the default gate for 165 of 200 seeds, and an interval read off those fits wandered with the seed
    (tests/test_posterior.py, `test_the_prior_mass_marks_a_spread_the_data_did_not_move`)."""
    post = sample(data, sampling=sampling, priors=priors, seed=None)
    if not gate.violations(check(post)):
        return post
    post = sample(data, sampling=sampling.longer(), priors=priors, seed=None)
    bad = gate.violations(check(post))
    if bad:
        raise NotMixed(bad)
    return post


def _estimate(x: np.ndarray) -> Estimate:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return Estimate(float(x.mean()), float(lo), float(hi))


def _spread(x: np.ndarray) -> Spread:
    lo, med, hi = np.percentile(x, [2.5, 50.0, 97.5])
    return Spread(float(med), float(lo), float(hi))


def _prior_mass(post: np.ndarray, prior: np.ndarray) -> float:
    """The prior probability of the posterior's central 95% interval."""
    lo, hi = np.percentile(post, [2.5, 97.5])
    return float(np.mean((prior >= lo) & (prior <= hi)))


class NewInstrument(NamedTuple):
    """A declared new instrument under every draw: its order advantage, its affinity bonus, its four spreads
    (`TERMS`' order; zero for a term the design left out), and its slopes (`model.slopes`' order)."""

    order_advantage: np.ndarray        #: (D,)
    affinity_bonus: np.ndarray         #: (D,)
    spreads: np.ndarray                #: (D, 4)
    slopes: tuple[np.ndarray, ...]     #: each (D,)


class _Normals:
    """One batch's draws of N(0, 1), one array of every draw per key, drawn from `rng` the first time the key is asked
    for: two candidates naming one unseen effect share its draw."""

    def __init__(self, rng: np.random.Generator, n: int) -> None:
        self.rng, self.n = rng, n
        self.drawn: dict[tuple[object, ...], np.ndarray] = {}

    def __call__(self, key: tuple[object, ...]) -> np.ndarray:
        if key not in self.drawn:
            self.drawn[key] = self.rng.standard_normal(self.n)
        return self.drawn[key]


class Posterior(Generic[Item, Instrument]):
    """The draws, and every estimand read from them."""

    def __init__(self, *, data: ComparisonData[Item, Instrument], model: BradleyTerry, sampling: Sampling,
                 digest: str, chains: int, spreads: np.ndarray, effects: np.ndarray, coordinates: np.ndarray,
                 divergences: int) -> None:
        self.data, self.model, self.sampling, self.digest = data, model, sampling, digest
        self.divergences = divergences
        n = spreads.shape[0]
        self._shape = (chains, n // chains)
        self._spreads = spreads                                              # (D, s), the model's order
        self._eff = effects                                                  # (D, n), centered
        self.coordinates = Coordinates(names=model.latent.treatments.coordinates, draws=coordinates)  # (D, c)
        S = len(data.instruments)
        self._sig = np.stack([np.zeros((n, S)) if g in model.left_out else
                              spreads[:, [model.spread_index(instrument_spread(g, s)) for s in range(S)]]
                              for g in range(len(TERMS))], axis=1)           # (D, 4, S), 0 for a left-out term
        self._res = spreads[:, model.spread_index(RESIDUAL)]
        self._fac = spreads[:, [model.spread_index(factor_spread(f)) for f in model.factors]].reshape(n, -1)
        self._w = np.sqrt(self._res ** 2 + np.sum(self._fac ** 2, axis=1))
        rows = [c for t in range(len(data.items)) for c in model.quality_columns(t)]
        items = [t for t in range(len(data.items)) for _ in model.quality_columns(t)]
        quality = sp.csr_matrix((np.ones(len(rows)), (rows, items)), shape=(effects.shape[1], len(data.items)))
        self._q = np.asarray(quality.T @ effects.T).T                       # (D, items)
        self._item_index = {t: i for i, t in enumerate(data.items)}
        self._inst_index = {s: i for i, s in enumerate(data.instruments)}
        self._pct: dict[int, tuple[tuple[Item, ...], np.ndarray]] = {}
        self._unread: dict[tuple[int, int], np.ndarray] = {}
        self._diagnostics: Diagnostics | None = None
        self._prior_draws: np.ndarray | None = None

    # --- the fit's bookkeeping -----------------------------------------------
    def draws(self) -> PosteriorDraws:
        """The chains as sampled: `rebuilt` makes this posterior again from them and the data and priors."""
        c, d = self._shape
        return PosteriorDraws(sampling=self.sampling,
                              spreads=Sample.of(self.model.latent.spreads, self._spreads.reshape(c, d, -1)),
                              effects=Sample.of(tuple(str(j) for j in range(self._eff.shape[1])),
                                                self._eff.reshape(c, d, -1)),
                              coordinates=Sample.of(self.coordinates.names, self.coordinates.draws.reshape(c, d, -1)),
                              divergences=self.divergences)

    @property
    def n_draws(self) -> int:
        return self._shape[0] * self._shape[1]

    @property
    def total_spread(self) -> float:
        """The total spread W's posterior median."""
        return float(np.median(self._w))

    def index(self, instrument: Instrument) -> int:
        return self.data.instruments.index(instrument)

    def count(self, i: int) -> int:
        """How many comparisons instrument i made."""
        return int(np.count_nonzero(self.model.instrument == i))

    def rated(self, i: int) -> tuple[Item, ...]:
        """Every item instrument i rated: its reference set, in item order."""
        return tuple(self.data.items[t] for t in self.model.rated_by(i))

    def spread_draws(self, name: str) -> np.ndarray:
        """Spread `name` (`model.latent.spreads`) under every draw."""
        return np.asarray(self._spreads[:, self.model.spread_index(name)])

    def _sum(self, columns: Sequence[int]) -> np.ndarray:
        """The sum of `columns`' effects under every draw (zero for none)."""
        return np.asarray(self._eff[:, list(columns)].sum(axis=1))

    def _offset(self, t: int, i: int) -> np.ndarray:
        """u_ti under every draw: zero where the design left u out."""
        col = self.model.offset(t, i)
        return np.zeros(self.n_draws) if col is None else np.asarray(self._eff[:, col])

    def _sensitivity(self, t: int, i: int) -> np.ndarray:
        """v_ti under every draw: the posterior's where instrument i showed t first, else a draw from its prior at the
        draw's spread, the same draws however often it is read."""
        col = self.model.v.get((t, i))           # an open set: an item never shown first has no column
        if col is not None:
            return np.asarray(self._eff[:, col])
        if (t, i) not in self._unread:
            rng = np.random.default_rng([int(self.digest[16:32], 16), t, i])
            self._unread[(t, i)] = rng.standard_normal(self.n_draws)
        return np.asarray(self._sig[:, 1, i] * self._unread[(t, i)])

    # --- percentiles ----------------------------------------------------------------------------
    def _percentile_block(self, i: int, idx: Sequence[int]) -> np.ndarray:
        """Each item's mean win probability over the others in `idx`, both orders averaged and
        the affinity bonus removed, for every draw: (n_draws, len(idx)). A pair the instrument
        never compared contributes no pair effects, as the mode's percentile does."""
        m = self.model
        n_r = len(idx)
        t_idx = np.asarray(idx, dtype=np.int64)
        rows, cols = np.nonzero(~np.eye(n_r, dtype=bool))         # row-major: t-major
        T, R = t_idx[rows], t_idx[cols]
        lo, hi = np.minimum(T, R), np.maximum(T, R)
        o = np.where(T == lo, 1.0, -1.0)
        kw = np.array([m.w.get((int(a), int(b), i), -1) for a, b in zip(lo, hi, strict=True)], dtype=np.int64)
        kz = np.array([m.z.get((int(a), int(b), i), -1) for a, b in zip(lo, hi, strict=True)], dtype=np.int64)
        has, kw, kz = kw >= 0, np.maximum(kw, 0), np.maximum(kz, 0)
        qu = np.column_stack([self._q[:, t] + self._offset(int(t), i) for t in t_idx])   # (D, n_r)
        v = np.column_stack([self._sensitivity(int(t), i) for t in t_idx])               # (D, n_r)
        alpha_draws = self._sum(m.alpha[i])[:, None]
        out = np.empty((self.n_draws, n_r))
        step = max(1, _CELLS // max(1, len(T)))
        for a in range(0, self.n_draws, step):
            s = slice(a, a + step)
            e = self._eff[s]
            delta = qu[s][:, rows] - qu[s][:, cols]
            alpha = alpha_draws[s]
            w = np.where(has, e[:, kw], 0.0)
            c = np.where(has, e[:, kz], 0.0)
            p1 = expit(delta + alpha + v[s][:, rows] + o * w + c)
            p2 = expit(-delta + alpha + v[s][:, cols] - o * w + c)
            out[s] = (0.5 * (p1 + 1.0 - p2)).reshape(-1, n_r, n_r - 1).mean(axis=2)
        return out

    def percentile_draws(self, i: int, items: Sequence[Item] | None = None
                         ) -> tuple[tuple[Item, ...], np.ndarray]:
        """Instrument i's percentile of each of `items` (default: every item it rated), among
        `items`, for every draw: (items, (n_draws, len(items)))."""
        if items is None and i in self._pct:
            return self._pct[i]
        rated = self.rated(i)
        chosen = rated if items is None else tuple(items)
        rated_set = set(rated)
        unrated = [t for t in chosen if t not in rated_set]
        if unrated:
            raise ValueError(f"{unrated[0]!r} is not rated by instrument "
                             f"{self.data.instruments[i]!r}")
        if len(chosen) < 2:
            raise ValueError(f"instrument {self.data.instruments[i]!r} rated {len(chosen)} item; "
                             "a percentile is a share of the others")
        got = (chosen, self._percentile_block(i, [self._item_index[t] for t in chosen]))
        if items is None:
            self._pct[i] = got
        return got

    def percentiles(self, i: int) -> dict[Item, Estimate]:
        """Each rated item's percentile: the posterior mean, and the central 95% interval."""
        items, d = self.percentile_draws(i)
        return {t: _estimate(d[:, j]) for j, t in enumerate(items)}

    def quality_draws(self, i: int, items: Sequence[Item]) -> np.ndarray:
        """q + u for each of `items` under instrument i, for every draw. Each must be rated."""
        out = np.empty((self.n_draws, len(items)))
        for j, t in enumerate(items):
            if t not in self._item_index or (self._item_index[t], i) not in self.model.rated:
                raise ValueError(f"{t!r} is not rated by instrument {self.data.instruments[i]!r}")
            out[:, j] = self._q[:, self._item_index[t]] + self._offset(self._item_index[t], i)
        return out

    # --- the instrument's terms ---------------------------------------------------------------
    def terms(self, i: int) -> InstrumentTerms:
        """Instrument i's order advantage and affinity bonus (each its terms' sum) and its four spreads."""
        m = self.model
        across = bool(np.any(m.affinity[m.instrument == i] != 0.0))
        bonus = _estimate(self._sum(m.gamma[i])) if across else None
        return InstrumentTerms(_estimate(self._sum(m.alpha[i])), bonus,
                               Spreads(*(None if k in m.left_out else _spread(self._sig[:, k, i])
                                         for k in range(len(TERMS)))))

    def term_effect_draws(self, term: str) -> tuple[tuple[str, ...], np.ndarray]:
        """An instrument term's level labels, by any of its names, and each level's effect under every draw
        (`BradleyTerry.term_columns`)."""
        levels = self.model.term_columns(term)
        labels = tuple(sorted(levels, key=levels.__getitem__))
        return labels, self._eff[:, [levels[lv] for lv in labels]]

    def term_spread_draws(self, term: str) -> np.ndarray:
        """A learned instrument term's spread under every draw, by any of its names (`BradleyTerry.term_spread`)."""
        return self.spread_draws(self.model.term_spread(term))

    def _prior(self) -> np.ndarray:
        """Draws of every spread from the prior: (_PRIOR_DRAWS, s), the model's order."""
        if self._prior_draws is None:
            rng = np.random.default_rng(int(self.digest[:8], 16))
            self._prior_draws = self.model.latent.treatments.sample(rng, _PRIOR_DRAWS)
        return self._prior_draws

    def spread_prior_mass(self, i: int) -> tuple[float | None, ...]:
        """For each spread, the prior probability of its posterior's central 95% interval. Near
        0.95 the data have not moved it (an equal-tailed interval of an unmoved posterior is the
        prior's); small, they have. The readout marks the first "not identified". A term the design left out has
        no spread, so no mass: None."""
        prior = self._prior()
        return tuple(None if k in self.model.left_out
                     else _prior_mass(self._sig[:, k, i], prior[:, self.model.spread_index(instrument_spread(k, i))])
                     for k in range(len(TERMS)))

    # --- the quality's decomposition ---------------------------------------------------------
    def total_spread_draws(self) -> np.ndarray:
        return self._w

    def residual_spread_draws(self) -> np.ndarray:
        return self._res

    def factor_spread_draws(self) -> np.ndarray:
        """Each kept factor's spread (`model.factors`' order), under every draw."""
        return self._fac

    def _shares(self, res: np.ndarray, fac: np.ndarray) -> np.ndarray:
        total = res ** 2 + np.sum(fac ** 2, axis=1)
        return np.column_stack([res ** 2, fac ** 2]) / total[:, None]

    def share_draws(self) -> np.ndarray:
        """Each draw's division of W^2: the residual's share, then each factor's."""
        return self._shares(self._res, self._fac)

    def effect_draws(self, factor: str) -> tuple[tuple[str, ...], np.ndarray]:
        """A kept factor's level labels, and each level's effect under every draw."""
        if factor not in self.model.levels:
            raise ValueError(f"no quality factor {factor!r} reads columns here; kept: {self.model.factors}")
        levels = self.model.levels[factor]
        labels = tuple(sorted(levels, key=levels.__getitem__))
        return labels, self._eff[:, [levels[lv] for lv in labels]]

    def main_effect_draws(self, factor: str, *, over: str, weighting: Weighting) -> tuple[tuple[str, ...], np.ndarray]:
        """A quality factor's levels, and its main effect at each under every draw, its interactions with attribute
        `over` averaged out under `weighting` (`ratings.main_effects`)."""
        return main_effects.draws(model=self.model, decomposition=self.data.decomposition, effects=self._eff,
                                  spreads=self._spreads, factor=factor, over=over, weighting=weighting)

    def residual_draws(self) -> np.ndarray:
        """epsilon: each item's quality beyond its levels' effects, under every draw."""
        return self._eff[:, self.model.epsilon]

    def share_prior_mass(self) -> tuple[float, ...]:
        """For each share (the residual's, then each factor's), the prior probability of its
        posterior's central 95% interval, as `spread_prior_mass` for the spreads."""
        prior = self._prior()
        m = self.model
        res = prior[:, m.spread_index(RESIDUAL)]
        fac = prior[:, [m.spread_index(factor_spread(f)) for f in m.factors]].reshape(len(prior), -1)
        shares, post = self._shares(res, fac), self.share_draws()
        return tuple(_prior_mass(post[:, j], shares[:, j]) for j in range(post.shape[1]))

    # --- prediction ---------------------------------------------------------------------------
    def _new_side(self, terms: tuple[KeptTerm, ...], levels: Mapping[str, str], normal: _Normals) -> np.ndarray:
        """A new instrument's order advantage or affinity bonus under every draw, term by term: a level the data hold
        reads its fitted column, a new one is drawn once per (term, level) at its term's sd (a fixed term's stated
        one, a learned term's spread under each draw)."""
        out = np.zeros(self.n_draws)
        for k in terms:
            label = self.data.instrument_decomposition.level_of(k.term, levels)
            if label is None:
                continue
            col = k.columns.get(label)          # an open set: a level the data do not hold has no column
            out = out + (self._eff[:, col] if col is not None
                         else k.new_level.sd_of(self.spread_draws) * normal(("term", k.term.name, label)))
        return out

    def _new_instrument(self, name: Hashable, levels: Mapping[str, str], normal: _Normals) -> NewInstrument:
        sig = np.array(self.model.priors.spreads.new_member(levels, name=name, coordinates=self.coordinates,
                                                             normal=normal), dtype=np.float64)
        sig[:, sorted(self.model.left_out)] = 0.0       # a term the design left out stays out
        return NewInstrument(order_advantage=self._new_side(self.model.order_terms, levels, normal),
                             affinity_bonus=self._new_side(self.model.affinity_terms, levels, normal), spreads=sig,
                             slopes=tuple(self._eff[:, k.common] + self._new_side(k.terms, levels, normal)
                                          for k in self.model.slopes))

    def new_instrument_draws(self, new: Mapping[Instrument, Mapping[str, str]],
                             rng: np.random.Generator) -> dict[Instrument, NewInstrument]:
        """Each declared new instrument's terms and spreads under every draw, as `win_draws` draws them from `rng`:
        `new` gives each one's levels of the instruments' attributes (`{}` when none), resolved through the
        decomposition's implications and absent rules. One in the data, or levels the attributes reject, is refused."""
        declared = declared_new(self.data, new)
        normal = _Normals(rng, self.n_draws)
        return {k: self._new_instrument(k, levels, normal) for k, levels in declared.items()}

    def slope_draws(self, i: int, covariate: str) -> np.ndarray:
        """Instrument i's slope on item covariate `covariate` under every draw: the common slope plus its terms."""
        for k in self.model.slopes:
            if k.slope.covariate == covariate:
                return self._sum(k.columns(i))
        raise ValueError(f"no slope on {covariate!r}; declared: {[k.slope.covariate for k in self.model.slopes]}")

    def win_draws(self, candidates: Sequence[Candidate[Item, Instrument]], rng: np.random.Generator, *,
                  new: Mapping[Instrument, Mapping[str, str]],
                  covariates: Mapping[Item, Mapping[str, float]]) -> np.ndarray:
        """P(the first item wins) for each candidate under each draw: (n_draws, candidates). An
        effect the data never touched -- an item's quality, at the total spread W since its
        levels are not in the data; an item under an instrument; a pair; a declared new instrument's terms and its
        spreads (`new`, each one's levels, as `new_instrument_draws` reads them) -- is drawn from its
        prior given the draw's spreads, ONCE per effect: two candidates naming the same unseen
        effect share its draw, and a new instrument is drawn once, the first time a candidate names it, so the verdicts
        of a batch are jointly the posterior predictive's. A new instrument's term at a level the data hold reads its
        fitted column (a new slot of a known judge reads the judge's), and a new level is drawn once per (term, level)
        (two new slots of one new judge share the judge's draw); its spreads are the instruments' prior's
        (`InstrumentSpreads.new_member`), and its item, pair and order effects are drawn from them. Every candidate's
        instrument must be in the data or in `new`. Under a slope, an item the data do not hold reads its covariate's
        value from `covariates` (item -> covariate -> value), never an imputed one."""
        m, D = self.model, self.n_draws
        declared = declared_new(self.data, new)
        check_candidates(self.data, candidates, declared)
        normal = _Normals(rng, D)
        made: dict[Instrument, NewInstrument] = {}
        shown_first: dict[tuple[object, ...], tuple[Item, Item]] = {}

        def effect(col: int | None, spread: np.ndarray, key: tuple[object, ...]) -> np.ndarray:
            return np.asarray(self._eff[:, col]) if col is not None else spread * normal(key)

        out = np.empty((D, len(candidates)))
        for n, c in enumerate(candidates):
            s = self._inst_index.get(c.instrument)      # open: a declared new instrument is not in the data
            if s is None:
                if c.instrument not in made:
                    made[c.instrument] = self._new_instrument(c.instrument, declared[c.instrument], normal)
                held = made[c.instrument]
                alpha, gamma, sig = held.order_advantage, held.affinity_bonus, held.spreads
                slopes = held.slopes
            else:
                alpha, gamma, sig = self._sum(m.alpha[s]), self._sum(m.gamma[s]), self._sig[:, :, s]
                slopes = tuple(self._sum(k.columns(s)) for k in m.slopes)
            ti, tj = self._item_index.get(c.first), self._item_index.get(c.second)

            def quality(t: int | None, label: Item) -> np.ndarray:
                q = self._q[:, t] if t is not None else self._w * normal(("q", label))
                # sig[:, 0] is zero where the design left u out, so its effect is too
                col = None if t is None or s is None else m.u.get((t, s))
                return q + effect(col, sig[:, 0], ("u", label, c.instrument))

            v = effect(None if ti is None or s is None else m.v.get((ti, s)), sig[:, 1], ("v", c.first, c.instrument))
            kw: int | None = None
            kz: int | None = None
            o = 1.0
            if ti is not None and tj is not None and s is not None:
                kw, kz = m.w.get((min(ti, tj), max(ti, tj), s)), m.z.get((min(ti, tj), max(ti, tj), s))
                o = 1.0 if ti < tj else -1.0
            if kw is not None and kz is not None:
                pair = o * self._eff[:, kw] + self._eff[:, kz]
            else:
                key: tuple[object, ...] = ("pair", frozenset((c.first, c.second)), c.instrument)
                o = 1.0 if shown_first.setdefault(key, (c.first, c.second)) == (
                    c.first, c.second) else -1.0
                pair = o * sig[:, 2] * normal((*key, "w")) + sig[:, 3] * normal((*key, "z"))
            eta = (quality(ti, c.first) - quality(tj, c.second) + alpha
                   + v + pair + gamma * (c.first_affine - c.second_affine))
            for k, b in zip(m.slopes, slopes, strict=True):
                eta = eta + b * difference(k, self._item_index, covariates, c.first, c.second)
            out[:, n] = expit(eta)
        return out

    def predict(self, candidates: Sequence[Candidate[Item, Instrument]], *,
                new: Mapping[Instrument, Mapping[str, str]],
                covariates: Mapping[Item, Mapping[str, float]]) -> np.ndarray:
        """P(the first item wins) for each candidate, averaged over the draws: the posterior
        predictive (`win_draws`, seeded from the digest). The instrument must be in the data or declared in `new`;
        `covariates` as `win_draws` reads them."""
        rng = np.random.default_rng(int(self.digest[8:16], 16))
        return np.asarray(self.win_draws(candidates, rng, new=new, covariates=covariates).mean(axis=0))

    # --- did the chains mix? --------------------------------------------------------------------
    def diagnostics(self) -> Diagnostics:
        """R-hat and effective sample size over everything a rating stores: the total spread,
        with factors its shares and the level effects, the four spreads and the order advantage
        of every instrument, each instrument term's level effects and each learned one's spread, and every
        percentile."""
        if self._diagnostics is None:
            m, (C, D) = self.model, self._shape
            kept = [g for g in range(len(TERMS)) if g not in m.left_out]
            q = {"total_spread": self._w.reshape(C, D),
                 "alpha": np.column_stack([self._sum(a) for a in m.alpha]).reshape(C, D, -1)}
            terms = sorted({c for k in (*m.order_terms, *m.affinity_terms, *(t for sl in m.slopes for t in sl.terms))
                            for c in k.columns.values()})
            if terms:                               # a decomposition may declare no instrument term
                q["instrument terms"] = self._eff[:, terms].reshape(C, D, -1)
            taus = sorted(set(m.term_spreads.values()))
            if taus:
                q["tau"] = np.column_stack([self.spread_draws(t) for t in taus]).reshape(C, D, -1)
            if m.slopes:
                q["slopes"] = self._eff[:, [k.common for k in m.slopes]].reshape(C, D, -1)
            if kept:                                # the drop rule can leave out all four (one judgment)
                q["sigma"] = self._sig[:, kept].reshape(C, D, -1)
            if m.factors:
                q["shares"] = self.share_draws().reshape(C, D, -1)
                q["beta"] = self._eff[:, [c for f in m.factors for c in sorted(m.levels[f].values())]
                                      ].reshape(C, D, -1)
            for i in range(len(self.data.instruments)):
                if len(self.rated(i)) >= 2:
                    q[f"percentile[{i}]"] = self.percentile_draws(i)[1].reshape(C, D, -1)
            self._diagnostics = diagnose(q, self.divergences)
        return self._diagnostics
