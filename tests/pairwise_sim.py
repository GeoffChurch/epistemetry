"""A simulator for the joint pairwise model: known terms, drawn comparisons (no decisiveness).

An item is affine to an instrument when they share a group: `group[item] == the instrument's
group`, consumer's "its judge's own model family wrote this item" in the abstract.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from epistemetry.ratings.pairwise import BIAS_SD, QUALITY_SPREAD_MODE, Comparison, ComparisonData, Design, FactorDesign
from epistemetry.models.posterior import Sampling
from epistemetry.ratings.posterior import Model, Posterior, sample
from epistemetry.ratings.spread_priors import PENALIZED_COMPLEXITY, SpreadPrior
from epistemetry.stats import shares
from epistemetry.stats.diagnostics import Gate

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
             factors: FactorDesign | None = None,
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
        out.append(Comparison(s, a, b, float(rng.random() < expit(eta)), sa, sb))
    return out, Truth(q, u, v, W, Z, grp, instruments, tuple(beta))


def simulate_from_prior(rng: np.random.Generator, n_item: int, n_inst: int, n: int, *,
                        prior: SpreadPrior = PENALIZED_COMPLEXITY
                        ) -> tuple[list[Comparison], Truth]:
    """One store drawn from the model's own prior: the quality spread from Gamma(2) with its
    mode at QUALITY_SPREAD_MODE, each instrument's order advantage and affinity bonus from
    N(0, BIAS_SD^2), its four spreads from `prior`. Instrument s is in group `s % 2`, so about
    half of every instrument's comparisons cross its affinity."""
    sq = float(rng.gamma(2.0, QUALITY_SPREAD_MODE))
    sig = prior.sample(rng, n_inst, 1)[0]                                  # (4, S)
    instruments = tuple((float(rng.normal(0, BIAS_SD)), float(rng.normal(0, BIAS_SD)), s % 2)
                        for s in range(n_inst))
    return simulate(rng, n_item, instruments, n, sq=sq, su=sig[0], sv=sig[1], sw=sig[2], sz=sig[3])


def simulate_factors_from_prior(rng: np.random.Generator, n_item: int, n_inst: int, n: int,
                                levels: Sequence[int], *,
                                prior: SpreadPrior = PENALIZED_COMPLEXITY
                                ) -> tuple[ComparisonData[str, str], Truth]:
    """One store drawn from the factor model's own prior: the total spread W from Gamma(2) with
    its mode at QUALITY_SPREAD_MODE, its division from `shares.sample`, each factor's level
    effects and each item's residual from their spreads, and the instrument terms as
    `simulate_from_prior` draws them. Factor f (named `f"f{f}"`) has `levels[f]` levels, assigned
    to the items round-robin and then permuted, so every level is held."""
    k = len(levels)
    w = float(rng.gamma(2.0, QUALITY_SPREAD_MODE))
    res, fac = shares.spreads(np.log(w), shares.sample(rng, k, 1))
    beta = [rng.normal(0.0, float(fac[0, f]), n_l) for f, n_l in enumerate(levels)]
    assigned = [rng.permutation(np.arange(n_item) % n_l) for n_l in levels]
    design = FactorDesign(names=tuple(f"f{f}" for f in range(k)),
                          levels=tuple(tuple(f"f{f}_{j}" for j in range(n_l))
                                for f, n_l in enumerate(levels)),
                          level_of=tuple(tuple(int(a[t]) for a in assigned) for t in range(n_item)))
    sig = prior.sample(rng, n_inst, 1)[0]                                  # (4, S)
    instruments = tuple((float(rng.normal(0, BIAS_SD)), float(rng.normal(0, BIAS_SD)), s % 2)
                        for s in range(n_inst))
    cs, truth = simulate(rng, n_item, instruments, n, sq=float(res[0]), su=sig[0], sv=sig[1],
                         sw=sig[2], sz=sig[3], factors=design, beta=beta)
    return data_of(cs, n_item, n_inst, factors=design), truth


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
            factors: FactorDesign | None = None) -> ComparisonData[str, str]:
    """The fit's input with placeholder labels: item i is `f"item{i:03d}"`."""
    return ComparisonData.of(tuple(f"item{i:03d}" for i in range(n_item)),
                             tuple(f"instrument{s}" for s in range(n_inst)), comparisons,
                             factors)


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
    design = FactorDesign(names=names, levels=levels, level_of=tuple(rows))
    cs, truth = simulate(rng, 12, ((0.2, 0.0, 9),), n, sq=0.3, factors=design, beta=beta)
    return data_of(cs, 12, 1, factors=design), truth


def reference_problem() -> tuple[Design, Model, np.ndarray]:
    """The fixed problem the autodiff reference (`experiments/autodiff_reference.py`) was
    computed on: 5 items, 2 instruments, 40 comparisons, and a fixed point of the sampler's
    position."""
    cs, _ = simulate(np.random.default_rng(0), 5, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 40,
                     sw=0.3, su=0.3)
    design = Design.of(data_of(cs, 5, 2))
    model = Model(design, PENALIZED_COMPLEXITY)
    rng = np.random.default_rng(1)
    return design, model, model.start(rng) + 0.3 * rng.standard_normal(model.dim)


def reference_problem_factors() -> tuple[Design, Model, np.ndarray]:
    """`reference_problem`'s comparisons with two factors (two and three levels): the fixed
    problem `experiments/autodiff_reference.py` states again in JAX for the factor model."""
    design = FactorDesign(names=("f", "g"), levels=(("f0", "f1"), ("g0", "g1", "g2")),
                          level_of=((0, 0), (1, 1), (0, 2), (1, 0), (0, 1)))
    cs, _ = simulate(np.random.default_rng(0), 5, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 40,
                     sw=0.3, su=0.3, factors=design, beta=(np.array([0.4, -0.4]),
                                                          np.array([0.5, 0.0, -0.5])))
    d = Design.of(data_of(cs, 5, 2, factors=design))
    model = Model(d, PENALIZED_COMPLEXITY)
    rng = np.random.default_rng(1)
    return d, model, model.start(rng) + 0.3 * rng.standard_normal(model.dim)


#: The gate a stored rating must pass (a consumer's): what these tests mean by a fit that mixed.
GATE = Gate(r_hat_max=1.05, ess_min=100.0, max_divergences=0)


def sampled[I, J](data: ComparisonData[I, J], sampling: Sampling) -> Posterior[I, J]:
    """`data`'s posterior under the penalized-complexity prior, seeded from its inputs: what these tests sample."""
    return sample(data, sampling=sampling, prior=PENALIZED_COMPLEXITY, seed=None)
