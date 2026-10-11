"""The recalibration layer and the calibration utilities (docs/superpowers/specs/2026-10-11-decision-layer-design.md
§1, §3).

A structural core gives each decision functional a centre and a scale; its ERROR SHAPE comes from data. An
`ErrorPool` holds standardized errors (truth - centre) / scale from held-out groups, keyed by an opaque state (for
a consumer: the step a run sits at); a `RevisionPool` holds what an action of a kind did from a state: the
centre's standardized move (centre_after - centre_now) / scale_now and the scale ratio scale_after / scale_now. That
is calibrated regression (Kuleshov, Fenner, Ermon 2018) at the quantity a decision reads. It exists because a
Gaussian with the right variance is still miscalibrated when errors are spike-and-slab and shared by a group's
units (measured on consumer's learning curves; reproduced synthetically in tests/test_calibrate.py).

`recalibrated_draws` produces the (centres, scales, inner) triple `kernelcore.decide.value` reads, functionals
drawn independently of each other.

A pool below `min_count` follows the caller's declared `fallback` to a coarser key; a key with no pool that
reaches the count raises, naming it: a gap in the evidence is reported, never filled silently.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from kernelcore._shape import Float


def _resolve(pools: Mapping[Hashable, np.ndarray], key: Hashable, fallback: Mapping[Hashable, Hashable],
             min_count: int) -> np.ndarray:
    seen = []
    k: Hashable = key
    while True:
        seen.append(k)
        p = pools.get(k)
        if p is not None and len(p) >= min_count:
            return p
        if k not in fallback or fallback[k] in seen:
            raise ValueError(f"no pool of at least {min_count} for {key!r} (followed {seen})")
        k = fallback[k]


@dataclass(frozen=True)
class ErrorPool:
    """Standardized errors by state."""

    errors: Mapping[Hashable, np.ndarray]
    fallback: Mapping[Hashable, Hashable]
    min_count: int

    @staticmethod
    def build(rows: Iterable[tuple[Hashable, float, float, float]], *, fallback: Mapping[Hashable, Hashable],
              min_count: int) -> ErrorPool:
        """From (state, truth, centre, scale) rows of held-out groups."""
        acc: dict[Hashable, list[float]] = defaultdict(list)
        for key, truth, centre, scale in rows:
            if not (math.isfinite(scale) and scale > 0):
                raise ValueError(f"scale must be positive and finite, got {scale} for {key!r}")
            acc[key].append((truth - centre) / scale)
        return ErrorPool({k: np.array(v) for k, v in acc.items()}, dict(fallback), min_count)

    def pool(self, key: Hashable) -> np.ndarray:
        return _resolve(self.errors, key, self.fallback, self.min_count)

    def draws(self, key: Hashable, rng: np.random.Generator, n: int) -> np.ndarray:
        p = self.pool(key)
        return p[rng.integers(0, len(p), n)]


@dataclass(frozen=True)
class RevisionPool:
    """Standardized revisions (centre's move, scale ratio) by (state, action kind) key."""

    revisions: Mapping[Hashable, np.ndarray]
    fallback: Mapping[Hashable, Hashable]
    min_count: int

    @staticmethod
    def build(rows: Iterable[tuple[Hashable, float, float, float, float]], *,
              fallback: Mapping[Hashable, Hashable], min_count: int) -> RevisionPool:
        """From (key, centre_now, scale_now, centre_after, scale_after) rows; scale_after 0 is an action that ends
        the uncertainty (a run finished)."""
        acc: dict[Hashable, list[tuple[float, float]]] = defaultdict(list)
        for key, c0, s0, c1, s1 in rows:
            if not (math.isfinite(s0) and s0 > 0 and math.isfinite(s1) and s1 >= 0):
                raise ValueError(f"scales must be finite, the scale now positive; got {s0}, {s1} for {key!r}")
            acc[key].append(((c1 - c0) / s0, s1 / s0))
        return RevisionPool({k: np.array(v) for k, v in acc.items()}, dict(fallback), min_count)

    def draws(self, key: Hashable, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        p = _resolve(self.revisions, key, self.fallback, self.min_count)
        pick = p[rng.integers(0, len(p), n)]
        return pick[:, 0], pick[:, 1]


def recalibrated_draws(centre: Float[np.ndarray, "p"], scale: Float[np.ndarray, "p"], *,
                       revision_keys: Sequence[Hashable], error_keys: Sequence[Hashable], revisions: RevisionPool,
                       errors: ErrorPool, rng: np.random.Generator, outer: int,
                       inner: int) -> tuple[Float[np.ndarray, "o p"], Float[np.ndarray, "o p"], Float[np.ndarray, "d p"]]:
    """For each functional j: outer draws of its centre after the action (centre + scale * move) and its scale after
    (scale * ratio) from `revision_keys[j]`'s pool, and one shared set of inner standardized errors from
    `error_keys[j]`'s pool (the state after the action). Functionals are drawn independently of each other."""
    p = len(centre)
    if len(scale) != p or len(revision_keys) != p or len(error_keys) != p:
        raise ValueError("centre, scale, revision_keys and error_keys must have one entry per functional")
    centres, scales, inn = np.empty((outer, p)), np.empty((outer, p)), np.empty((inner, p))
    for j in range(p):
        move, ratio = revisions.draws(revision_keys[j], rng, outer)
        centres[:, j] = centre[j] + scale[j] * move
        scales[:, j] = scale[j] * ratio
        inn[:, j] = errors.draws(error_keys[j], rng, inner)
    return centres, scales, inn


def pit(draws: Float[np.ndarray, "d"], truth: float) -> float:
    """The probability integral transform of `truth` under the predictive `draws`: uniform when calibrated."""
    return float(np.mean(draws < truth))


def pit_shares(pits: Float[np.ndarray, "n"], *, bins: int) -> np.ndarray:
    """The share of PITs in each of `bins` equal bins: 1 / bins each when calibrated."""
    counts, _ = np.histogram(pits, bins=bins, range=(0.0, 1.0))
    return np.asarray(counts / len(pits))


def held_out_folds(groups: Sequence[Hashable], *, k: int, seed: int) -> dict[Hashable, int]:
    """Assign each distinct group to one of `k` folds, a seeded permutation of the groups in a canonical order, so a
    group's units are never split (their errors are correlated, and row-level splits overstate calibration)."""
    distinct = sorted(set(groups), key=repr)
    if len(distinct) < k:
        raise ValueError(f"{len(distinct)} groups cannot fill {k} folds")
    order = np.random.default_rng(seed).permutation(len(distinct))
    return {distinct[i]: int(rank % k) for rank, i in enumerate(order)}
