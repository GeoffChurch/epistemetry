"""The posterior of `epistemetry.ratings.pairwise`'s model, sampled.

a consumer's docs/specs/2026-09-22-benchmark-design.md §5 (amended
2026-09-28) says why. `PairwiseFit` plugs the four random-effect spreads in at their mode, and
where the data are thin that mode is the floor, where a term adds no uncertainty: its 95%
intervals covered x of true percentiles at about 40 judgments per judge, against y for
the posterior. Here every effect and every spread is sampled together, so an interval carries
the uncertainty about the spreads too.

The model is `pairwise`'s, exactly. For a comparison by instrument s with item a shown first:
eta = J theta, with theta = scale * z. Each item's quality is its residual plus its levels'
effects, q_t = epsilon_t + sum over factors f of beta_f[level_f(t)] (spec §5, decisions 28-36):
epsilon is N(0, sigma_epsilon^2) and each factor's level effects N(0, sigma_f^2), with those
spreads the division of one total W^2 by `epistemetry.stats.shares`, and W ~ Gamma(2) with its mode at
QUALITY_SPREAD_MODE. The order advantage and the affinity bonus are N(0, BIAS_SD^2); each random
effect is N(0, spread^2) with its spread drawn from a `SpreadPrior`. The random effects are
NON-CENTERED (z standard normal, the spread a factor), which is the right geometry exactly where
the data are weak: there a centered effect and its spread form a funnel.

The position of the sampler is phi = [log W | the shares' coordinates | u | z]: `u` is the
prior's parameters (for `PenalizedComplexity`, the four log spreads per instrument). Without
factors the shares have no coordinates and the residual's spread is W, so this is the model
before factors exactly: `tests/data/autodiff_gradient.json` is unchanged.
"""
from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Generic

import numpy as np
from scipy.special import expit

from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings.pairwise import (
    BIAS_SD,
    QUALITY_SPREAD_MODE,
    QUALITY_SPREAD_START,
    ComparisonData,
    Design,
    Estimate,
    Instrument,
    InstrumentTerms,
    Item,
    Spread,
    Spreads,
)
from epistemetry.ratings.spread_priors import SpreadPrior
from epistemetry.stats import shares
from epistemetry.stats.diagnostics import Diagnostics, Gate, diagnose
from epistemetry.stats.nuts import ChainResult, run_chain


class Model:
    def __init__(self, design: Design, prior: SpreadPrior) -> None:
        self.design, self.prior = design, prior
        self.n_u = prior.n_params(design.n_inst)
        self.k = len(design.factors.names)
        self.n_c = shares.n_coords(self.k)
        self.dim = 1 + self.n_c + self.n_u + design.n
        self._factor_blocks = design.factor_blocks()
        self._jt = design.J.T.tocsr()
        self._scale = np.empty(design.n)
        self._scale[design.o_a:design.o_u] = BIAS_SD          # the order advantage and the bonus

    def start(self, rng: np.random.Generator) -> np.ndarray:
        phi = np.empty(self.dim)
        nc = self.n_c
        phi[0] = math.log(QUALITY_SPREAD_START) + 0.1 * rng.standard_normal()
        if nc > 0:              # without factors, the start draws exactly what it drew before
            phi[1:1 + nc] = 0.1 * rng.standard_normal(nc)
        phi[1 + nc:1 + nc + self.n_u] = self.prior.start(self.design.n_inst, rng)
        phi[1 + nc + self.n_u:] = 0.1 * rng.standard_normal(self.design.n)
        return phi

    def logp_grad(self, phi: np.ndarray) -> tuple[float, np.ndarray]:
        """The log posterior, up to a constant, and its gradient. eta is linear in theta, so the
        gradient is two sparse matrix-vector products and a few bincounts. The quality's spreads
        take their gradient in log sigma from the same sums, and `shares.gradient` carries it to
        the shares' coordinates."""
        d, S, k, nc = self.design, self.design.n_inst, self.k, self.n_c
        c = phi[1:1 + nc]
        u, z = phi[1 + nc:1 + nc + self.n_u], phi[1 + nc + self.n_u:]
        w = math.exp(phi[0])
        res, fac = shares.spreads(phi[0], shares.divide(c, k))
        sig = self.prior.spreads(u, S)
        sc = self._scale
        sc[:d.n_item] = float(res)
        for kk, (a, b, owner) in enumerate(d.blocks()):
            sc[a:b] = sig[kk][owner]
        for f, (a, b) in enumerate(self._factor_blocks):
            sc[a:b] = fac[f]
        eta = d.J @ (sc * z)
        ll = float(d.y @ eta - np.logaddexp(0.0, eta).sum())
        gth = self._jt @ (d.y - expit(eta))
        t = gth * z
        g = np.empty(self.dim)
        g[1 + nc + self.n_u:] = sc * gth - z
        g_ls = np.empty((4, S))
        for kk, (a, b, owner) in enumerate(d.blocks()):
            g_ls[kk] = sig[kk] * np.bincount(owner, weights=t[a:b], minlength=S)
        lp_u, g[1 + nc:1 + nc + self.n_u] = self.prior.logp_grad(u, S, g_ls)
        g_res = float(res) * float(t[:d.n_item].sum())
        g_fac = np.array([fac[f] * float(t[a:b].sum())
                          for f, (a, b) in enumerate(self._factor_blocks)])
        g[0] = g_res + float(g_fac.sum()) + 2.0 - w / QUALITY_SPREAD_MODE
        g[1:1 + nc] = shares.gradient(c, k, g_res, g_fac)
        lp = (ll - 0.5 * float(z @ z) + 2.0 * phi[0] - w / QUALITY_SPREAD_MODE + lp_u
              + shares.log_prior(c, k))
        return lp, g


#: Bumped whenever the sampler or the model changes what a seed produces, so a stored fit under
#: an older sampler is not mistaken for current (`input_digest`).
SAMPLER_VERSION = 2
#: Draws of the prior, for `Posterior.spread_prior_mass`.
_PRIOR_DRAWS = 20000
#: A percentile block is computed in chunks of draws so that no array holds more than this many
#: cells: (draws in the chunk) x (ordered pairs of the reference set). At 136 items that is 216
#: draws per chunk and 32 MB per array; at 8 items the whole sample is one chunk.
_CELLS = 4_000_000


@dataclass(frozen=True, kw_only=True)
class Sampling:
    """How the posterior is sampled: chains, warmup and draws per chain, and NUTS's target acceptance and maximum tree
    depth. Every field changes a fit, so every one is stated where the caller is configured (consumer's stored ratings:
    4 chains of 1000 warmup and 1000 draws, at 0.9 and depth 10)."""

    chains: int
    warmup: int
    draws: int
    target_accept: float
    max_depth: int

    def __post_init__(self) -> None:
        if self.chains < 1:
            raise ValueError(f"chains must be at least 1, got {self.chains}")
        if self.warmup < 20:
            raise ValueError(f"warmup must be at least 20, got {self.warmup}")
        if self.draws < 4:
            raise ValueError(f"draws must be at least 4 (diagnostics split each chain), "
                             f"got {self.draws}")

    def longer(self) -> Sampling:
        """The same, with twice the warmup and twice the draws: the retry of a fit that did not
        mix."""
        return replace(self, warmup=2 * self.warmup, draws=2 * self.draws)


def input_digest(data: ComparisonData[Item, Instrument], sampling: Sampling,
                 prior: SpreadPrior) -> str:
    """A digest of everything a fit is a function of: the comparisons and their labels, the
    factor design, the sampler's settings, the spread prior, and `SAMPLER_VERSION`. Its first 16
    hex digits seed the chains, so one machine reproduces a fit; another agrees statistically,
    not to the last digit (a vectorized `exp` can differ by CPU)."""
    text = repr((SAMPLER_VERSION, data.items, data.instruments, data.comparisons, data.factors,
                 asdict(sampling), prior.record()))
    return hashlib.sha256(text.encode()).hexdigest()


def _run_one(job: tuple[Model, np.ndarray, np.random.SeedSequence, Sampling]) -> ChainResult:
    model, start, seed, s = job
    return run_chain(model.logp_grad, start, warmup=s.warmup, draws=s.draws, seed=seed,
                     target_accept=s.target_accept, max_depth=s.max_depth)


def sample(data: ComparisonData[Item, Instrument], *, sampling: Sampling, prior: SpreadPrior, seed: int | None,
           parallel: bool = True) -> Posterior[Item, Instrument]:
    """Sample the posterior. `seed=None` derives the seed from `input_digest`, so one machine reproduces a fit from
    its inputs (a stored rating's choice); an int seeds it directly. Chains run in forked processes when `parallel` and
    there is more than one; a caller that is itself a worker process passes `parallel=False`. `parallel` keeps a
    default because it cannot change a result: each chain's seed is fixed whichever process runs it."""
    digest = input_digest(data, sampling, prior)
    root = np.random.SeedSequence(int(digest[:16], 16) if seed is None else seed)
    design = Design.of(data)
    model = Model(design, prior)
    jobs = [(model, model.start(np.random.default_rng(c.spawn(1)[0])), c, sampling)
            for c in root.spawn(sampling.chains)]
    if parallel and sampling.chains > 1:
        with mp.get_context("fork").Pool(sampling.chains) as pool:
            results = pool.map(_run_one, jobs)
    else:
        results = [_run_one(j) for j in jobs]
    return Posterior(data, design, prior, sampling, digest, np.stack([r.draws for r in results]),
                     results)



class NotMixed(ValueError):
    """The chains did not mix, even after one retry at twice the length. Nothing is returned: a wider interval is
    not a substitute for chains that explored the posterior."""

    def __init__(self, violations: Sequence[str]) -> None:
        super().__init__("the chains did not mix, after one retry with twice the length: " + "; ".join(violations))
        self.violations = tuple(violations)


def sample_gated(data: ComparisonData[Item, Instrument], *, sampling: Sampling, prior: SpreadPrior, gate: Gate,
                 check: Callable[[Posterior[Item, Instrument]], Diagnostics]) -> Posterior[Item, Instrument]:
    """The posterior of `data`, used only if its chains mixed: `check`'s diagnostics of it must pass `gate`. One that
    fails is sampled again with `sampling.longer()`, twice the warmup and twice the draws; if that fails too,
    `NotMixed` names what did. Its chains are seeded from `input_digest` (`sample`'s `seed=None`). `check` says which
    diagnostics the use reads: `Posterior.diagnostics` for everything
    a stored rating reads, `selection.target_diagnostics` for what one decision reads.

    A statistic read off chains that did not mix is chain noise. Where the data are rich, the non-centered geometry
    (module docstring) mixes a spread slowly: at 2 chains of 300 draws, a store with large offsets judged 700 times
    failed the default gate for 165 of 200 seeds, and an interval read off those fits wandered with the seed
    (tests/test_posterior.py, `test_the_prior_mass_marks_a_spread_the_data_did_not_move`)."""
    post = sample(data, sampling=sampling, prior=prior, seed=None)
    if not gate.violations(check(post)):
        return post
    post = sample(data, sampling=sampling.longer(), prior=prior, seed=None)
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


class Posterior(Generic[Item, Instrument]):
    """The draws, and every estimand read from them."""

    def __init__(self, data: ComparisonData[Item, Instrument], design: Design, prior: SpreadPrior,
                 sampling: Sampling, digest: str, phi: np.ndarray,
                 results: Sequence[ChainResult]) -> None:
        self.data, self.design, self.prior = data, design, prior
        self.sampling, self.digest, self.chain_results = sampling, digest, tuple(results)
        chains, draws, _ = phi.shape
        self._shape = (chains, draws)
        flat = phi.reshape(chains * draws, -1)
        k = len(design.factors.names)
        n_c = shares.n_coords(k)
        n_u = prior.n_params(design.n_inst)
        log_w = flat[:, 0]
        division = shares.divide(flat[:, 1:1 + n_c], k)
        self._w = np.exp(log_w)
        self._rho, self._pi = division.residual, division.factors
        self._res, self._fac = shares.spreads(log_w, division)              # (D,), (D, k)
        self._sig = prior.spreads(flat[:, 1 + n_c:1 + n_c + n_u], design.n_inst)  # (D, 4, S)
        self._z = flat[:, 1 + n_c + n_u:]
        per_level = np.concatenate([np.repeat(self._fac[:, [f]], len(lv), axis=1)
                                    for f, lv in enumerate(design.factors.levels)]
                                   or [np.empty((len(flat), 0))], axis=1)
        self._beta = per_level * self._z[:, design.o_b:design.o_w]           # (D, levels)
        self._eps = self._res[:, None] * self._z[:, :design.n_item]          # (D, items)
        self._q = self._eps + np.asarray((design.indicator @ self._beta.T).T)
        self._item_index = {t: i for i, t in enumerate(data.items)}
        self._inst_index = {s: i for i, s in enumerate(data.instruments)}
        self._pct: dict[int, tuple[tuple[Item, ...], np.ndarray]] = {}
        self._diagnostics: Diagnostics | None = None
        self._prior_draws: np.ndarray | None = None

    # --- the fit's bookkeeping -----------------------------------------------
    @property
    def n_draws(self) -> int:
        return self._shape[0] * self._shape[1]

    @property
    def divergences(self) -> int:
        return sum(r.divergences for r in self.chain_results)

    @property
    def total_spread(self) -> float:
        """The total spread W's posterior median."""
        return float(np.median(self._w))

    def index(self, instrument: Instrument) -> int:
        return self.data.instruments.index(instrument)

    def count(self, i: int) -> int:
        """How many comparisons instrument i made."""
        return int(np.count_nonzero(self.design.instrument == i))

    def rated(self, i: int) -> tuple[Item, ...]:
        """Every item instrument i rated: its reference set."""
        return tuple(self.data.items[t] for (t, s) in sorted(self.design.ts) if s == i)

    # --- percentiles ----------------------------------------------------------------------------
    def _percentile_block(self, i: int, idx: Sequence[int]) -> np.ndarray:
        """Each item's mean win probability over the others in `idx`, both orders averaged and
        the affinity bonus removed, for every draw: (n_draws, len(idx)). A pair the instrument
        never compared contributes no pair effects, as the mode's percentile does."""
        d = self.design
        n_r = len(idx)
        t_idx = np.asarray(idx, dtype=np.int64)
        rows, cols = np.nonzero(~np.eye(n_r, dtype=bool))         # row-major: t-major
        T, R = t_idx[rows], t_idx[cols]
        lo, hi = np.minimum(T, R), np.maximum(T, R)
        o = np.where(T == lo, 1.0, -1.0)
        k = np.array([d.pairs.get((int(a), int(b), i), -1) for a, b in zip(lo, hi, strict=True)],
                     dtype=np.int64)
        has, ks = k >= 0, np.where(k >= 0, k, 0)
        ut = np.array([d.ts[(int(t), i)] for t in T], dtype=np.int64)
        ur = np.array([d.ts[(int(r), i)] for r in R], dtype=np.int64)
        out = np.empty((self.n_draws, n_r))
        step = max(1, _CELLS // max(1, len(T)))
        for a in range(0, self.n_draws, step):
            s = slice(a, a + step)
            z, q, sig = self._z[s], self._q[s], self._sig[s, :, i]
            su, sv = sig[:, 0][:, None], sig[:, 1][:, None]
            delta = q[:, T] + su * z[:, d.o_u + ut] - q[:, R] - su * z[:, d.o_u + ur]
            alpha = BIAS_SD * z[:, d.o_a + i][:, None]
            w = np.where(has, sig[:, 2][:, None] * z[:, d.o_w + ks], 0.0)
            c = np.where(has, sig[:, 3][:, None] * z[:, d.o_z + ks], 0.0)
            p1 = expit(delta + alpha + sv * z[:, d.o_v + ut] + o * w + c)
            p2 = expit(-delta + alpha + sv * z[:, d.o_v + ur] - o * w + c)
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
        d = self.design
        out = np.empty((self.n_draws, len(items)))
        for j, t in enumerate(items):
            k = d.ts.get((self._item_index[t], i)) if t in self._item_index else None
            if k is None:
                raise ValueError(f"{t!r} is not rated by instrument {self.data.instruments[i]!r}")
            out[:, j] = self._q[:, self._item_index[t]] + self._sig[:, 0, i] * self._z[:, d.o_u + k]
        return out

    # --- the instrument's terms ---------------------------------------------------------------
    def terms(self, i: int) -> InstrumentTerms:
        d = self.design
        across = bool(np.any(d.affinity[d.instrument == i] != 0.0))
        bonus = _estimate(BIAS_SD * self._z[:, d.o_g + i]) if across else None
        return InstrumentTerms(_estimate(BIAS_SD * self._z[:, d.o_a + i]), bonus,
                               Spreads(*(_spread(self._sig[:, k, i]) for k in range(4))))

    def spread_prior_mass(self, i: int) -> tuple[float, ...]:
        """For each spread, the prior probability of its posterior's central 95% interval. Near
        0.95 the data have not moved it (an equal-tailed interval of an unmoved posterior is the
        prior's); small, they have. The readout marks the first "not identified"."""
        if self._prior_draws is None:
            rng = np.random.default_rng(int(self.digest[:8], 16))
            self._prior_draws = self.prior.sample(rng, self.design.n_inst, _PRIOR_DRAWS)
        out = []
        for k in range(4):
            lo, hi = np.percentile(self._sig[:, k, i], [2.5, 97.5])
            col = self._prior_draws[:, k, i]
            out.append(float(np.mean((col >= lo) & (col <= hi))))
        return tuple(out)

    # --- the quality's decomposition ---------------------------------------------------------
    def total_spread_draws(self) -> np.ndarray:
        return self._w

    def residual_spread_draws(self) -> np.ndarray:
        return self._res

    def factor_spread_draws(self) -> np.ndarray:
        return self._fac

    def share_draws(self) -> np.ndarray:
        """Each draw's division of W^2: the residual's share, then each factor's."""
        return np.column_stack([self._rho, (1.0 - self._rho)[:, None] * self._pi])

    def effect_draws(self, factor: str) -> tuple[tuple[str, ...], np.ndarray]:
        """A factor's level labels, and each level's effect under every draw."""
        f = self.design.factors.index(factor)
        a, b = self.design.factor_blocks()[f]
        o = self.design.o_b
        return self.design.factors.levels[f], self._beta[:, a - o:b - o]

    def residual_draws(self) -> np.ndarray:
        """epsilon: each item's quality beyond its levels' effects, under every draw."""
        return self._eps

    def share_prior_mass(self) -> tuple[float, ...]:
        """For each share (the residual's, then each factor's), the prior probability of its
        posterior's central 95% interval, as `spread_prior_mass` for the spreads."""
        rng = np.random.default_rng(int(self.digest[:8], 16) + 1)
        d = shares.sample(rng, len(self.design.factors.names), _PRIOR_DRAWS)
        prior = np.column_stack([d.residual, (1.0 - d.residual)[:, None] * d.factors])
        post = self.share_draws()
        out = []
        for j in range(post.shape[1]):
            lo, hi = np.percentile(post[:, j], [2.5, 97.5])
            out.append(float(np.mean((prior[:, j] >= lo) & (prior[:, j] <= hi))))
        return tuple(out)

    # --- prediction ---------------------------------------------------------------------------
    def win_draws(self, candidates: Sequence[Candidate[Item, Instrument]],
                  rng: np.random.Generator) -> np.ndarray:
        """P(the first item wins) for each candidate under each draw: (n_draws, candidates). An
        effect the data never touched -- an item's quality, at the total spread W since its
        levels are not in the data; an item under an instrument; a pair -- is drawn from its
        prior given the draw's spreads, ONCE per effect: two candidates naming the same unseen
        effect share its draw, so the verdicts of a batch are jointly the posterior predictive's.
        Every candidate's instrument must be in the data."""
        d, D = self.design, self.n_draws
        unseen: dict[tuple[object, ...], np.ndarray] = {}
        shown_first: dict[tuple[object, ...], tuple[Item, Item]] = {}

        def fresh(key: tuple[object, ...]) -> np.ndarray:
            if key not in unseen:
                unseen[key] = rng.standard_normal(D)
            return unseen[key]

        out = np.empty((D, len(candidates)))
        for n, c in enumerate(candidates):
            if c.instrument not in self._inst_index:
                raise ValueError(f"instrument {c.instrument!r} is not in the data")
            s = self._inst_index[c.instrument]
            sig = self._sig[:, :, s]
            ti, tj = self._item_index.get(c.first), self._item_index.get(c.second)

            def quality(t: int | None, label: Item) -> np.ndarray:
                q = self._q[:, t] if t is not None else self._w * fresh(("q", label))
                k = d.ts.get((t, s)) if t is not None else None
                u = self._z[:, d.o_u + k] if k is not None else fresh(("u", label, s))
                return q + sig[:, 0] * u

            kf = d.ts.get((ti, s)) if ti is not None else None
            v = sig[:, 1] * (self._z[:, d.o_v + kf] if kf is not None
                             else fresh(("v", c.first, s)))
            kp: int | None = None
            o = 1.0
            if ti is not None and tj is not None:
                kp = d.pairs.get((min(ti, tj), max(ti, tj), s))
                o = 1.0 if ti < tj else -1.0
            if kp is not None:
                pair = (o * sig[:, 2] * self._z[:, d.o_w + kp]
                        + sig[:, 3] * self._z[:, d.o_z + kp])
            else:
                key: tuple[object, ...] = ("pair", frozenset((c.first, c.second)), s)
                o = 1.0 if shown_first.setdefault(key, (c.first, c.second)) == (
                    c.first, c.second) else -1.0
                pair = o * sig[:, 2] * fresh((*key, "w")) + sig[:, 3] * fresh((*key, "z"))
            eta = (quality(ti, c.first) - quality(tj, c.second) + BIAS_SD * self._z[:, d.o_a + s]
                   + v + pair
                   + BIAS_SD * self._z[:, d.o_g + s] * (c.first_affine - c.second_affine))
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
            d, (C, D) = self.design, self._shape
            q = {"total_spread": self._w.reshape(C, D),
                 "sigma": self._sig.reshape(C, D, -1),
                 "alpha": (BIAS_SD * self._z[:, d.o_a:d.o_g]).reshape(C, D, -1)}
            if d.factors.names:
                q["shares"] = self.share_draws().reshape(C, D, -1)
                q["beta"] = self._beta.reshape(C, D, -1)
            for i in range(d.n_inst):
                if len(self.rated(i)) >= 2:
                    q[f"percentile[{i}]"] = self.percentile_draws(i)[1].reshape(C, D, -1)
            self._diagnostics = diagnose(q, self.divergences)
        return self._diagnostics
