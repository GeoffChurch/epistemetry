"""A simulator for the joint pairwise model: known terms, drawn comparisons (no decisiveness).

An item is affine to an instrument when they share a group: `group[item] == the instrument's
group`, consumer's "its judge's own model family wrote this item" in the abstract.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from epistemetry.models.laplace import EliminateSmallBlocks, Fitting, Newton, Optimizer
from epistemetry.models.posterior import NonCentered, Parametrization, PartiallyCentered, Sampling
from epistemetry.ratings.pairwise import (
    TERMS, Comparison, ComparisonData, InstrumentDecomposition, InstrumentPriors, InstrumentSpreads,
    Decomposition, PenalizedComplexitySpreads, PooledSpreads, Priors, QualityPrior, instrument_spread,
)
from epistemetry.ratings.posterior import Posterior, sample
from epistemetry.stats import shares
from epistemetry.stats.diagnostics import Gate
from epistemetry.stats.priors import PC_RATE

#: The priors these tests fit under: a consumer's stored ratings' (the order advantage's sd 2 on the logit
#: scale; the quality total's mode 1; the spreads in [0.001, 10], starting at 0.1 and the total at 1; the
#: instruments' spreads, and a learned instrument term's, penalized-complexity at P(spread > 1) = 0.05).
FLOOR, CAP = 1e-3, 10.0
PENALIZED_COMPLEXITY = PenalizedComplexitySpreads(rate=PC_RATE, floor=FLOOR, cap=CAP, start_spread=0.1)
#: The pooled alternative at consumer's weakly informative hyperparameters.
POOLED = PooledSpreads(by=(), mean=float(np.log(0.25)), mean_sd=1.5, scale=1.0, start_spread=0.1, start_scale=0.5)
QUALITY = QualityPrior(total_mode=1.0, floor=FLOOR, cap=CAP, start_total=1.0)
BIAS_SD = 2.0
INSTRUMENTS = InstrumentPriors(bias_sd=BIAS_SD, rate=PC_RATE, floor=FLOOR, cap=CAP, start_spread=0.1)
PRIORS = Priors(instruments=INSTRUMENTS, quality=QUALITY, spreads=PENALIZED_COMPLEXITY)
#: How the fit at the mode is found here: Newton to a decrement of 1e-20, L-BFGS-B at the old fit's tolerances, the
#: pair blocks eliminated.
FITTING = Fitting(newton=Newton(tolerance=1e-20, max_iterations=100),
                  optimizer=Optimizer(max_iterations=500, ftol=1e-12, gtol=1e-6),
                  elimination=EliminateSmallBlocks(max_block=4))


def priors_with(spreads: InstrumentSpreads) -> Priors:
    return Priors(instruments=INSTRUMENTS, quality=QUALITY, spreads=spreads)


class Levels(NamedTuple):
    """A factor design by index, as a simulation draws it: the factors' names, each one's level labels, and each
    item's level index of each."""

    names: tuple[str, ...]
    labels: tuple[tuple[str, ...], ...]
    level_of: tuple[tuple[int, ...], ...]

    def decomposition(self) -> Decomposition:
        return Decomposition.categorical(self.names, [{n: self.labels[f][row[f]] for f, n in enumerate(self.names)}
                                           for row in self.level_of])


def instrument_spreads_from_prior(rng: np.random.Generator, spreads: InstrumentSpreads,
                                  instruments: InstrumentDecomposition) -> np.ndarray:
    """One draw of every instrument's four spreads from `spreads`' prior: (4, instruments)."""
    t = spreads.treatment(instruments.resolved())
    drawn = dict(zip(t.spreads, t.sample(rng, 1)[0], strict=True))
    return np.array([[drawn[instrument_spread(g, s)] for s in range(len(instruments.levels))]
                     for g in range(len(TERMS))])

Spreadish = float | Sequence[float] | np.ndarray


def _per_instrument(x: Spreadish, n_inst: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(x, dtype=np.float64), (n_inst,))


class Truth(NamedTuple):
    q: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: dict[tuple[int, int, int], float]
    z: dict[tuple[int, int, int], float]
    group: np.ndarray
    instruments: tuple[tuple[float, float, int], ...]    #: (order advantage, bonus, group)
    beta: tuple[np.ndarray, ...] = ()                    #: each factor's level effects


def simulate(rng: np.random.Generator, n_item: int,
             instruments: tuple[tuple[float, float, int], ...], n: int, *,
             sq: float = 1.0, sw: Spreadish = 0.0, sz: Spreadish = 0.0, su: Spreadish = 0.0,
             sv: Spreadish = 0.0,
             pairs: list[tuple[int, int]] | None = None,
             group: np.ndarray | None = None,
             factors: Levels | None = None,
             beta: Sequence[np.ndarray] = ()) -> tuple[list[Comparison], Truth]:
    q = rng.normal(0, sq, n_item)
    if factors is not None:
        q = q + sum(beta[f][[row[f] for row in factors.level_of]]
                    for f in range(len(factors.names)))
    grp = group if group is not None else rng.integers(0, 2, n_item)
    S = len(instruments)
    su_s, sv_s, sw_s, sz_s = (_per_instrument(x, S) for x in (su, sv, sw, sz))
    u = rng.normal(0, su_s, (n_item, S)) if su_s.any() else np.zeros((n_item, S))
    v = rng.normal(0, sv_s, (n_item, S)) if sv_s.any() else np.zeros((n_item, S))
    W: dict[tuple[int, int, int], float] = {}
    Z: dict[tuple[int, int, int], float] = {}
    out: list[Comparison] = []
    for _ in range(n):
        s = int(rng.integers(0, S))
        if pairs is None:
            a, b = (int(x) for x in rng.choice(n_item, 2, replace=False))
        else:
            a, b = pairs[int(rng.integers(0, len(pairs)))]
            if rng.random() < 0.5:
                a, b = b, a
        alpha, gamma, jg = instruments[s]
        lo, hi = min(a, b), max(a, b)
        if (lo, hi, s) not in W:
            W[(lo, hi, s)] = float(rng.normal(0, sw_s[s])) if sw_s[s] else 0.0
            Z[(lo, hi, s)] = float(rng.normal(0, sz_s[s])) if sz_s[s] else 0.0
        o = 1.0 if a == lo else -1.0
        sa, sb = float(grp[a] == jg), float(grp[b] == jg)
        eta = (q[a] + u[a, s] - q[b] - u[b, s] + alpha + v[a, s] + o * W[(lo, hi, s)]
               + Z[(lo, hi, s)] + gamma * (sa - sb))
        out.append(Comparison(instrument=s, first=a, second=b,
                              first_won=float(rng.random() < expit(eta)), first_affine=sa, second_affine=sb))
    return out, Truth(q, u, v, W, Z, grp, instruments, tuple(beta))


def simulate_from_prior(rng: np.random.Generator, n_item: int, n_inst: int, n: int, *,
                        spreads: InstrumentSpreads) -> tuple[list[Comparison], Truth]:
    """One store drawn from the model's own prior: the quality spread from Gamma(2) with its
    mode at the stated one, each instrument's order advantage and affinity bonus from
    N(0, BIAS_SD^2), its four spreads from `spreads`. Instrument s is in group `s % 2`, so about
    half of every instrument's comparisons cross its affinity."""
    sq = float(rng.gamma(2.0, QUALITY.total_mode))
    sig = instrument_spreads_from_prior(rng, spreads, InstrumentDecomposition.independent(n_inst))
    instruments = tuple((float(rng.normal(0, BIAS_SD)), float(rng.normal(0, BIAS_SD)), s % 2)
                        for s in range(n_inst))
    return simulate(rng, n_item, instruments, n, sq=sq, su=sig[0], sv=sig[1], sw=sig[2], sz=sig[3])


def simulate_factors_from_prior(rng: np.random.Generator, n_item: int, n_inst: int, n: int,
                                levels: Sequence[int], *, spreads: InstrumentSpreads
                                ) -> tuple[ComparisonData[str, str], Truth]:
    """One store drawn from the factor model's own prior: the total spread W from Gamma(2) with
    its mode at the stated one, its division from `shares.sample`, each factor's level
    effects and each item's residual from their spreads, and the instrument terms as
    `simulate_from_prior` draws them. Factor f (named `f"f{f}"`) has `levels[f]` levels, assigned
    to the items round-robin and then permuted, so every level is held."""
    k = len(levels)
    w = float(rng.gamma(2.0, QUALITY.total_mode))
    res, fac = shares.spreads(np.log(w), shares.sample(rng, k, 1))
    beta = [rng.normal(0.0, float(fac[0, f]), n_l) for f, n_l in enumerate(levels)]
    assigned = [rng.permutation(np.arange(n_item) % n_l) for n_l in levels]
    design = Levels(names=tuple(f"f{f}" for f in range(k)),
                    labels=tuple(tuple(f"f{f}_{j}" for j in range(n_l)) for f, n_l in enumerate(levels)),
                    level_of=tuple(tuple(int(a[t]) for a in assigned) for t in range(n_item)))
    sig = instrument_spreads_from_prior(rng, spreads, InstrumentDecomposition.independent(n_inst))
    instruments = tuple((float(rng.normal(0, BIAS_SD)), float(rng.normal(0, BIAS_SD)), s % 2)
                        for s in range(n_inst))
    cs, truth = simulate(rng, n_item, instruments, n, sq=float(res[0]), su=sig[0], sv=sig[1],
                         sw=sig[2], sz=sig[3], factors=design, beta=beta)
    return data_of(cs, n_item, n_inst, factors=design), truth


class Judged(NamedTuple):
    """A store drawn under `InstrumentDecomposition.pooled_by("judge", ...)`'s prior, and its truth: each judge's order
    advantage and affinity bonus, each instrument's deviations from them, and their spreads."""

    data: ComparisonData[str, str]
    truth: Truth
    judge: tuple[str, ...]                 #: each instrument's judge
    advantage: np.ndarray                  #: each instrument's order advantage, its judge's plus its deviation
    bonus: np.ndarray                      #: each instrument's affinity bonus, likewise
    tau: tuple[float, float]               #: the deviations' spreads: the order advantage's, the affinity bonus's


def simulate_judged_from_prior(rng: np.random.Generator, n_item: int, judges: Sequence[str], n: int, *,
                               spreads: InstrumentSpreads) -> Judged:
    """One store drawn from the model's own prior under `pooled_by("judge", judges)`: each judge's order advantage and
    affinity bonus from N(0, BIAS_SD^2), each instrument's deviations from N(0, tau^2) with each tau exponential at the
    instrument terms' rate, its four spreads from `spreads`, the quality as `simulate_from_prior` draws it. Instrument
    s is in affinity group `s % 2`."""
    names = sorted(set(judges))
    instruments = InstrumentDecomposition.pooled_by("judge", judges)
    sq = float(rng.gamma(2.0, QUALITY.total_mode))
    sig = instrument_spreads_from_prior(rng, spreads, instruments)
    a = dict(zip(names, rng.normal(0.0, BIAS_SD, len(names)), strict=True))
    c = dict(zip(names, rng.normal(0.0, BIAS_SD, len(names)), strict=True))
    tau = (float(rng.exponential(1.0 / INSTRUMENTS.rate)), float(rng.exponential(1.0 / INSTRUMENTS.rate)))
    advantage = np.array([a[j] for j in judges]) + rng.normal(0.0, tau[0], len(judges))
    bonus = np.array([c[j] for j in judges]) + rng.normal(0.0, tau[1], len(judges))
    cs, truth = simulate(rng, n_item, tuple((float(x), float(y), s % 2) for s, (x, y) in enumerate(zip(advantage, bonus))),
                         n, sq=sq, su=sig[0], sv=sig[1], sw=sig[2], sz=sig[3])
    return Judged(data=data_of(cs, n_item, len(judges), instruments=instruments), truth=truth, judge=tuple(judges),
                  advantage=advantage, bonus=bonus, tau=tau)


def true_percentiles(t: Truth, s: int, rated: list[int]) -> dict[int, float]:
    """Each rated item's percentile under instrument s: both orders averaged, bonus removed."""
    alpha = t.instruments[s][0]
    out = {}
    for a in rated:
        acc = 0.0
        for b in rated:
            if b == a:
                continue
            lo, hi = min(a, b), max(a, b)
            o = 1.0 if a == lo else -1.0
            w, z = t.w.get((lo, hi, s), 0.0), t.z.get((lo, hi, s), 0.0)
            dq = t.q[a] + t.u[a, s] - t.q[b] - t.u[b, s]
            acc += 0.5 * (expit(dq + alpha + t.v[a, s] + o * w + z)
                          + 1 - expit(-dq + alpha + t.v[b, s] - o * w + z))
        out[a] = acc / (len(rated) - 1)
    return out


def data_of(comparisons: list[Comparison], n_item: int, n_inst: int,
            factors: Levels | None = None, instruments: InstrumentDecomposition | None = None
            ) -> ComparisonData[str, str]:
    """The fit's input with placeholder labels: item i is `f"item{i:03d}"`, instrument s `f"instrument{s}"`; each
    instrument's terms its own (`InstrumentDecomposition.independent`) unless `instruments` says otherwise."""
    return ComparisonData.of(tuple(f"item{i:03d}" for i in range(n_item)),
                             tuple(f"instrument{s}" for s in range(n_inst)), comparisons,
                             Decomposition.none(n_item) if factors is None else factors.decomposition(),
                             instrument_decomposition=InstrumentDecomposition.independent(n_inst)
                             if instruments is None else instruments)


def factor_store(seed: int = 0, n: int = 1500, *, noise: bool = False
                 ) -> tuple[ComparisonData[str, str], Truth]:
    """Twelve items, one instrument: factor `a` (three levels, effects -1, 0, 1) and `b` (two,
    0.6 and -0.6), a residual spread of 0.3; with `noise`, a third factor `noise` of two levels
    with no effect. Every level is held by some item. With and without `noise` the comparisons
    are the same: the noise labels come from their own stream."""
    rng = np.random.default_rng(seed)
    names: tuple[str, ...] = ("a", "b")
    levels: tuple[tuple[str, ...], ...] = (("a0", "a1", "a2"), ("b0", "b1"))
    rows: list[tuple[int, ...]] = [(t % 3, (t // 3) % 2) for t in range(12)]
    beta: list[np.ndarray] = [np.array([-1.0, 0.0, 1.0]), np.array([0.6, -0.6])]
    if noise:
        names, levels = (*names, "noise"), (*levels, ("n0", "n1"))
        flip = np.random.default_rng(seed + 1000).permutation(12) < 6
        rows = [(*r, int(f)) for r, f in zip(rows, flip)]
        beta.append(np.zeros(2))
    design = Levels(names=names, labels=levels, level_of=tuple(rows))
    cs, truth = simulate(rng, 12, ((0.2, 0.0, 9),), n, sq=0.3, factors=design, beta=beta)
    return data_of(cs, 12, 1, factors=design), truth


class ItemTruth(NamedTuple):
    """A item store's quality decomposition: each factor's spread and the residual's (#19's region is a high
    total, a low residual share and a high `group` share)."""

    group: float
    model: float
    slot: float
    residual: float


def item_store(seed: int, *, truth: ItemTruth, n: int, groups: int, slots: int, models: int, judges: int,
                  judge_slots: int, instrument_spread: float, bias_sd: float, within_slot: bool
                  ) -> tuple[ComparisonData[str, str], Truth]:
    """A store shaped like a consumer's item store (#19): `groups` groups of `slots` items each, one per
    slot, so the item factor `group` holds `slots` items per level, crossed with `slot` and with `model` (group b written
    by model `b % models`); `judges` judges of `judge_slots` instrument slots each, every instrument its own terms
    (`InstrumentDecomposition.independent`), affine to its judge's model's items, its offset, sensitivity and pair
    terms at `instrument_spread` and its order advantage and affinity bonus N(0, bias_sd^2); `n` judgments of uniformly
    drawn pairs, of items in one slot when `within_slot` (a tournament per slot). At 13 groups of 3 slots and 756
    judgments, each of the 39 items appears about 39 times."""
    rng = np.random.default_rng(seed)
    n_item = groups * slots
    rows = tuple((b, b % models, s) for b in range(groups) for s in range(slots))
    design = Levels(names=("group", "model", "slot"),
                    labels=(tuple(f"group{b}" for b in range(groups)), tuple(f"model{m}" for m in range(models)),
                            tuple(f"slot{s}" for s in range(slots))), level_of=rows)
    beta = [rng.normal(0.0, truth.group, groups), rng.normal(0.0, truth.model, models),
            rng.normal(0.0, truth.slot, slots)]
    instruments = tuple((float(rng.normal(0.0, bias_sd)), float(rng.normal(0.0, bias_sd)), j)
                        for j in range(judges) for _ in range(judge_slots))
    s = instrument_spread
    pairs = ([(a, b) for a in range(n_item) for b in range(a + 1, n_item) if rows[a][2] == rows[b][2]] if within_slot
             else None)
    cs, sim = simulate(rng, n_item, instruments, n, sq=truth.residual, su=s, sv=s, sw=s, sz=s, pairs=pairs,
                       group=np.array([r[1] for r in rows]), factors=design, beta=beta)
    return data_of(cs, n_item, len(instruments), factors=design), sim


class Tournaments(NamedTuple):
    """A store of tournaments, and the last one's calls in the order they were made: a sequence to forecast one step
    ahead (`ratings.lfo`), the other tournaments its base."""

    data: ComparisonData[str, str]
    held_out: tuple[Comparison, ...]


def tournament_store(seed: int, *, tournaments: int, items: int, calls: int, judges: Sequence[str],
                     base_instruments: Sequence[int], held_out_instruments: Sequence[int], quality_spread: float,
                     judge_sd: float, deviation_spread: float, instrument_spread: float) -> Tournaments:
    """A store shaped like a consumer's sequence of tournaments (GeoffChurch/epistemetry#20): `tournaments`
    tournaments of `calls` calls each, every one over its own `items` items, a call a uniformly drawn pair in a random
    order. Instrument s is judge `judges[s]`'s under `pooled_by("judge", judges)`: its order advantage and affinity
    bonus its judge's N(0, judge_sd^2) plus its own N(0, deviation_spread^2), its offsets, sensitivities and pair terms
    at `instrument_spread`; it is affine to items of group `s % 2`. Every tournament but the last is judged by
    `base_instruments`, uniformly, and the last by `held_out_instruments`: one of those the base does not hold is new
    to every fit of the base. The qualities are N(0, quality_spread^2)."""
    rng = np.random.default_rng(seed)
    n_item, S = tournaments * items, len(judges)
    names = sorted(set(judges))
    q = rng.normal(0.0, quality_spread, n_item)
    group = rng.integers(0, 2, n_item)
    judge_advantage = dict(zip(names, rng.normal(0.0, judge_sd, len(names)), strict=True))
    judge_bonus = dict(zip(names, rng.normal(0.0, judge_sd, len(names)), strict=True))
    alpha = np.array([judge_advantage[j] for j in judges]) + rng.normal(0.0, deviation_spread, S)
    gamma = np.array([judge_bonus[j] for j in judges]) + rng.normal(0.0, deviation_spread, S)
    u, v = rng.normal(0.0, instrument_spread, (2, n_item, S))
    w: dict[tuple[int, int, int], float] = {}
    z: dict[tuple[int, int, int], float] = {}
    made: list[list[Comparison]] = []
    for t in range(tournaments):
        instruments = base_instruments if t < tournaments - 1 else held_out_instruments
        made.append([])
        for _ in range(calls):
            s = int(instruments[int(rng.integers(0, len(instruments)))])
            a, b = (int(x) + t * items for x in rng.choice(items, 2, replace=False))
            key = (min(a, b), max(a, b), s)
            if key not in w:
                w[key], z[key] = (float(x) for x in rng.normal(0.0, instrument_spread, 2))
            sa, sb = float(group[a] == s % 2), float(group[b] == s % 2)
            eta = (q[a] + u[a, s] - q[b] - u[b, s] + alpha[s] + v[a, s] + (1.0 if a < b else -1.0) * w[key] + z[key]
                   + gamma[s] * (sa - sb))
            made[-1].append(Comparison(instrument=s, first=a, second=b,
                                       first_won=float(rng.random() < expit(eta)), first_affine=sa, second_affine=sb))
    data = data_of([c for cs in made for c in cs], n_item, S,
                   instruments=InstrumentDecomposition.pooled_by("judge", judges))
    return Tournaments(data=data, held_out=tuple(made[-1]))


#: Partial centering (`models.posterior`) at the fit at the mode the tests use.
PARTIALLY_CENTERED = PartiallyCentered(fitting=FITTING)
#: Every parametrization, by the name a test is parametrized with.
PARAMETRIZATIONS: dict[str, Parametrization] = {"non_centered": NonCentered(), "partially_centered": PARTIALLY_CENTERED}

#: The gate a stored rating must pass (a consumer's): what these tests mean by a fit that mixed.
GATE = Gate(r_hat_max=1.05, ess_min=100.0, max_divergences=0)


def sampled[I, J](data: ComparisonData[I, J], sampling: Sampling) -> Posterior[I, J]:
    """`data`'s posterior under `PRIORS`, seeded from its inputs: what these tests sample."""
    return sample(data, sampling=sampling, priors=PRIORS, seed=None)
