"""A simulator for the joint pairwise model: known terms, drawn comparisons (no decisiveness).

An item is affine to an instrument when they share a group: `group[item] == the instrument's
group`, consumer's "its judge's own model family wrote this item" in the abstract.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import expit

from kernelcore.pairwise import Comparison, ComparisonData, Design
from kernelcore.posterior import Model
from kernelcore.spread_priors import PENALIZED_COMPLEXITY


class Truth(NamedTuple):
    q: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: dict[tuple[int, int, int], float]
    z: dict[tuple[int, int, int], float]
    group: np.ndarray
    instruments: tuple[tuple[float, float, int], ...]    #: (order advantage, bonus, group)


def simulate(rng: np.random.Generator, n_item: int,
             instruments: tuple[tuple[float, float, int], ...], n: int, *,
             sq: float = 1.0, sw: float = 0.0, sz: float = 0.0, su: float = 0.0, sv: float = 0.0,
             pairs: list[tuple[int, int]] | None = None,
             group: np.ndarray | None = None) -> tuple[list[Comparison], Truth]:
    q = rng.normal(0, sq, n_item)
    grp = group if group is not None else rng.integers(0, 2, n_item)
    S = len(instruments)
    u = rng.normal(0, su, (n_item, S)) if su else np.zeros((n_item, S))
    v = rng.normal(0, sv, (n_item, S)) if sv else np.zeros((n_item, S))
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
            W[(lo, hi, s)] = float(rng.normal(0, sw)) if sw else 0.0
            Z[(lo, hi, s)] = float(rng.normal(0, sz)) if sz else 0.0
        o = 1.0 if a == lo else -1.0
        sa, sb = float(grp[a] == jg), float(grp[b] == jg)
        eta = (q[a] + u[a, s] - q[b] - u[b, s] + alpha + v[a, s] + o * W[(lo, hi, s)]
               + Z[(lo, hi, s)] + gamma * (sa - sb))
        out.append(Comparison(s, a, b, float(rng.random() < expit(eta)), sa, sb))
    return out, Truth(q, u, v, W, Z, grp, instruments)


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


def data_of(comparisons: list[Comparison], n_item: int, n_inst: int) -> ComparisonData[str, str]:
    """The fit's input with placeholder labels: item i is `f"item{i:03d}"`."""
    return ComparisonData.of(tuple(f"item{i:03d}" for i in range(n_item)),
                             tuple(f"instrument{s}" for s in range(n_inst)), comparisons)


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
