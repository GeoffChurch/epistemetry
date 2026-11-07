"""The posterior of `epistemetry.ratings.pairwise`'s model, sampled.

a consumer's docs/specs/2026-09-22-benchmark-design.md §5 (amended 2026-09-28) says why.
`PairwiseFit` plugs the spreads in at their mode, and where the data are thin that mode is the floor, where a term
adds no uncertainty: its 95% intervals covered x of true percentiles at about 40 judgments per judge, against
y for the posterior. Here every effect and every spread is sampled together, so an interval carries the
uncertainty about the spreads too.

The model is `pairwise.BradleyTerry`'s latent model, exactly, sampled by `epistemetry.models.posterior`: NUTS over
the treatments' coordinates and the latent field at unit scale (non-centred, the right geometry exactly where the data
are weak: there a centred effect and its spread form a funnel). `Posterior` reads every estimand off those draws by
label, through the model's columns. The Stan reference fixture (`tests/data/stan_bradley_terry/`) and simulation-based
calibration check the sampler; `tests/data/pairwise_reference/` records the old hand-built sampler's log density,
which the general one equals at mapped positions.

An effect the posterior holds no column for is read at its prior, drawn once per effect from a stream seeded by the
digest: an item's order sensitivity under an instrument that never showed it first (the old design held a column for
it that no comparison read), and in `win_draws` every effect a candidate names that the data never touched.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Generic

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
    Estimate,
    Instrument,
    InstrumentTerms,
    Item,
    Priors,
    Spread,
    Spreads,
    factor_spread,
    instrument_spread,
)
from epistemetry.stats.diagnostics import Diagnostics, Gate, diagnose
from epistemetry.stats.retention import Sample

#: Bumped whenever the sampler or the model changes what a seed produces, so a stored fit under
#: an older sampler is not mistaken for current (`input_digest`). 3: the general model's
#: position (step 3 of the latent-model spec).
SAMPLER_VERSION = 3
#: Draws of the prior, for `Posterior.spread_prior_mass`.
_PRIOR_DRAWS = 20000
#: A percentile block is computed in chunks of draws so that no array holds more than this many
#: cells: (draws in the chunk) x (ordered pairs of the reference set). At 136 items that is 216
#: draws per chunk and 32 MB per array; at 8 items the whole sample is one chunk.
_CELLS = 4_000_000


def input_digest(data: ComparisonData[Item, Instrument], sampling: Sampling, priors: Priors) -> str:
    """A digest of everything a fit is a function of: the comparisons and their labels, the
    factors, the sampler's settings, the priors, and `SAMPLER_VERSION`. Its first 16
    hex digits seed the chains, so one machine reproduces a fit; another agrees statistically,
    not to the last digit (a vectorized `exp` can differ by CPU)."""
    text = repr((SAMPLER_VERSION, data.items, data.instruments, data.comparisons, data.decomposition.canonical(),
                 asdict(sampling), priors.record()))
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
                     spreads=draws.spreads(), effects=draws.effects(), divergences=draws.divergences)


@dataclass(frozen=True, kw_only=True)
class PosteriorDraws:
    """A posterior's chains as sampled, and how they were: what `rebuilt` makes the posterior again from, without
    sampling. Kept whole (`stats.retention.Sample`), since every readout of the posterior reads them."""

    sampling: Sampling
    spreads: Sample          #: the model's spreads, by name (`LatentModel.spreads`)
    effects: Sample          #: the latent effects, centred, by column index
    divergences: int


def rebuilt(data: ComparisonData[Item, Instrument], *, priors: Priors,
            draws: PosteriorDraws) -> Posterior[Item, Instrument]:
    """The posterior `draws` were sampled as, from `data` and `priors`, without sampling. The model is rebuilt, and must
    be the one the draws are of: its spreads by name, its effects by number."""
    model = BradleyTerry.of(data, priors)
    columns = tuple(str(j) for j in range(len(model.latent.spread_of)))
    if draws.spreads.names != model.latent.spreads or draws.effects.names != columns:
        raise ValueError(f"the draws are of spreads {draws.spreads.names} and {len(draws.effects.names)} effects; "
                         f"this model has spreads {model.latent.spreads} and {len(columns)} effects")
    if draws.spreads.chains.shape[:2] != draws.effects.chains.shape[:2]:
        raise ValueError(f"spreads drawn as {draws.spreads.chains.shape[:2]} (chains, draws), effects as "
                         f"{draws.effects.chains.shape[:2]}")
    return Posterior(data=data, model=model, sampling=draws.sampling,
                     digest=input_digest(data, draws.sampling, priors), chains=draws.spreads.chains.shape[0],
                     spreads=draws.spreads.flat(), effects=draws.effects.flat(), divergences=draws.divergences)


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


class Posterior(Generic[Item, Instrument]):
    """The draws, and every estimand read from them."""

    def __init__(self, *, data: ComparisonData[Item, Instrument], model: BradleyTerry, sampling: Sampling,
                 digest: str, chains: int, spreads: np.ndarray, effects: np.ndarray, divergences: int) -> None:
        self.data, self.model, self.sampling, self.digest = data, model, sampling, digest
        self.divergences = divergences
        n = spreads.shape[0]
        self._shape = (chains, n // chains)
        self._spreads = spreads                                              # (D, s), the model's order
        self._eff = effects                                                  # (D, n), centred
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
        alpha_col = int(m.alpha[i])
        out = np.empty((self.n_draws, n_r))
        step = max(1, _CELLS // max(1, len(T)))
        for a in range(0, self.n_draws, step):
            s = slice(a, a + step)
            e = self._eff[s]
            delta = qu[s][:, rows] - qu[s][:, cols]
            alpha = e[:, [alpha_col]]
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
        m = self.model
        across = bool(np.any(m.affinity[m.instrument == i] != 0.0))
        bonus = _estimate(self._eff[:, m.gamma[i]]) if across else None
        return InstrumentTerms(_estimate(self._eff[:, m.alpha[i]]), bonus,
                               Spreads(*(None if k in m.left_out else _spread(self._sig[:, k, i])
                                         for k in range(len(TERMS)))))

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
    def win_draws(self, candidates: Sequence[Candidate[Item, Instrument]],
                  rng: np.random.Generator) -> np.ndarray:
        """P(the first item wins) for each candidate under each draw: (n_draws, candidates). An
        effect the data never touched -- an item's quality, at the total spread W since its
        levels are not in the data; an item under an instrument; a pair -- is drawn from its
        prior given the draw's spreads, ONCE per effect: two candidates naming the same unseen
        effect share its draw, so the verdicts of a batch are jointly the posterior predictive's.
        Every candidate's instrument must be in the data."""
        m, D = self.model, self.n_draws
        unseen: dict[tuple[object, ...], np.ndarray] = {}
        shown_first: dict[tuple[object, ...], tuple[Item, Item]] = {}

        def fresh(key: tuple[object, ...]) -> np.ndarray:
            if key not in unseen:
                unseen[key] = rng.standard_normal(D)
            return unseen[key]

        def effect(col: int | None, spread: np.ndarray, key: tuple[object, ...]) -> np.ndarray:
            return np.asarray(self._eff[:, col]) if col is not None else spread * fresh(key)

        out = np.empty((D, len(candidates)))
        for n, c in enumerate(candidates):
            if c.instrument not in self._inst_index:
                raise ValueError(f"instrument {c.instrument!r} is not in the data")
            s = self._inst_index[c.instrument]
            sig = self._sig[:, :, s]
            ti, tj = self._item_index.get(c.first), self._item_index.get(c.second)

            def quality(t: int | None, label: Item) -> np.ndarray:
                q = self._q[:, t] if t is not None else self._w * fresh(("q", label))
                # sig[:, 0] is zero where the design left u out, so its effect is too
                return q + effect(None if t is None else m.u.get((t, s)), sig[:, 0], ("u", label, s))

            v = effect(None if ti is None else m.v.get((ti, s)), sig[:, 1], ("v", c.first, s))
            kw: int | None = None
            kz: int | None = None
            o = 1.0
            if ti is not None and tj is not None:
                kw, kz = m.w.get((min(ti, tj), max(ti, tj), s)), m.z.get((min(ti, tj), max(ti, tj), s))
                o = 1.0 if ti < tj else -1.0
            if kw is not None and kz is not None:
                pair = o * self._eff[:, kw] + self._eff[:, kz]
            else:
                key: tuple[object, ...] = ("pair", frozenset((c.first, c.second)), s)
                o = 1.0 if shown_first.setdefault(key, (c.first, c.second)) == (
                    c.first, c.second) else -1.0
                pair = o * sig[:, 2] * fresh((*key, "w")) + sig[:, 3] * fresh((*key, "z"))
            eta = (quality(ti, c.first) - quality(tj, c.second) + self._eff[:, m.alpha[s]]
                   + v + pair + self._eff[:, m.gamma[s]] * (c.first_affine - c.second_affine))
            out[:, n] = expit(eta)
        return out

    def predict(self, candidates: Sequence[Candidate[Item, Instrument]]) -> np.ndarray:
        """P(the first item wins) for each candidate, averaged over the draws: the posterior
        predictive (`win_draws`, seeded from the digest). The instrument must be in the data."""
        rng = np.random.default_rng(int(self.digest[8:16], 16))
        return np.asarray(self.win_draws(candidates, rng).mean(axis=0))

    # --- did the chains mix? --------------------------------------------------------------------
    def diagnostics(self) -> Diagnostics:
        """R-hat and effective sample size over everything a rating stores: the total spread,
        with factors its shares and the level effects, the four spreads and the order advantage
        of every instrument, and every percentile."""
        if self._diagnostics is None:
            m, (C, D) = self.model, self._shape
            kept = [g for g in range(len(TERMS)) if g not in m.left_out]
            q = {"total_spread": self._w.reshape(C, D),
                 "alpha": self._eff[:, m.alpha].reshape(C, D, -1)}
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
