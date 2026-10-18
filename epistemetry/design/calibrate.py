"""The recalibration layer (docs/superpowers/specs/2026-10-11-decision-layer-design.md §1, §3). Its calibration
utilities, `pit`, `pit_shares` and `held_out_folds`, are model checks and live in `epistemetry.stats.checks`.

A structural core gives each decision functional a centre and a scale; its ERROR SHAPE comes from data. An
`ErrorPool` holds standardized errors (truth - centre) / scale from held-out groups, keyed by an opaque state (for
a consumer: the step a run sits at); a `RevisionPool` holds what an action of a kind did from a state: the
centre's standardized move (centre_after - centre_now) / scale_now and the scale ratio scale_after / scale_now. That
is calibrated regression (Kuleshov, Fenner, Ermon 2018) at the quantity a decision reads. It exists because a
Gaussian with the right variance is still miscalibrated when errors are spike-and-slab and shared by a group's
units (measured on consumer's learning curves; reproduced synthetically in tests/test_calibrate.py).

`recalibrated_draws` produces a location-scale revision's (centres, scales, inner), which
`epistemetry.design.decide.location_scale` turns into the draws `epistemetry.design.decide.value` reads. Its inner
errors come from an `ErrorSource`, a Strategy chosen by the caller: an `ErrorPool` draws each functional's errors
independently, and a `JointErrorPool` draws them coupled, from joint error records (one held-out group's
standardized errors at one state, its members exchangeable: arms against one base at one rung). The revisions are
drawn per functional either way.

A pool below `min_count` follows the caller's declared `fallback` to a coarser key; a key with no pool that
reaches the count raises, naming it: a gap in the evidence is reported, never filled silently.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float


class ErrorSource(Protocol):
    """Where `recalibrated_draws` gets its inner errors."""

    def inner(self, keys: Sequence[Hashable], rng: np.random.Generator, n: int) -> Float[np.ndarray, "n p"]:
        """n draws of one standardized error per functional, functional j at state `keys[j]`."""
        ...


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


@dataclass(frozen=True, kw_only=True)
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
        return ErrorPool(errors={k: np.array(v) for k, v in acc.items()}, fallback=dict(fallback), min_count=min_count)

    def pool(self, key: Hashable) -> np.ndarray:
        return _resolve(self.errors, key, self.fallback, self.min_count)

    def draws(self, key: Hashable, rng: np.random.Generator, n: int) -> np.ndarray:
        p = self.pool(key)
        return p[rng.integers(0, len(p), n)]

    def inner(self, keys: Sequence[Hashable], rng: np.random.Generator, n: int) -> Float[np.ndarray, "n p"]:
        """Each functional's errors drawn independently, from its own state's pool."""
        out = np.empty((n, len(keys)))
        for j, key in enumerate(keys):
            out[:, j] = self.draws(key, rng, n)
        return out


@dataclass(frozen=True, kw_only=True)
class JointErrorPool:
    """Joint error records by state: each record one held-out group's standardized errors at that state, its members
    exchangeable. A coupled draw of p errors takes one record with at least p members and p distinct members of it,
    so the members' shared component survives (an `ErrorPool` draws each functional on its own and loses it)."""

    records: Mapping[Hashable, tuple[np.ndarray, ...]]
    fallback: Mapping[Hashable, Hashable]
    #: The fewest records, each with enough members, a state needs before its fallback is followed.
    min_count: int

    def __post_init__(self) -> None:
        if self.min_count < 1:
            raise ValueError(f"min_count must be at least 1, got {self.min_count}")

    @staticmethod
    def build(rows: Iterable[tuple[Hashable, Hashable, float, float, float]], *,
              fallback: Mapping[Hashable, Hashable], min_count: int) -> JointErrorPool:
        """From (group, state, truth, centre, scale) rows of held-out groups: one record per (group, state)."""
        acc: dict[Hashable, dict[Hashable, list[float]]] = defaultdict(lambda: defaultdict(list))
        for group, key, truth, centre, scale in rows:
            if not (math.isfinite(scale) and scale > 0):
                raise ValueError(f"scale must be positive and finite, got {scale} for {key!r}")
            acc[key][group].append((truth - centre) / scale)
        return JointErrorPool(records={k: tuple(np.array(v) for v in groups.values()) for k, groups in acc.items()},
                              fallback=dict(fallback), min_count=min_count)

    def _eligible(self, key: Hashable, members: int) -> tuple[np.ndarray, ...]:
        seen = []
        k: Hashable = key
        while True:
            seen.append(k)
            found = tuple(r for r in self.records.get(k, ()) if len(r) >= members)
            if len(found) >= self.min_count:
                return found
            if k not in self.fallback or self.fallback[k] in seen:
                raise ValueError(f"no pool of at least {self.min_count} records of {members} members for {key!r} "
                                 f"(followed {seen})")
            k = self.fallback[k]

    def inner(self, keys: Sequence[Hashable], rng: np.random.Generator, n: int) -> Float[np.ndarray, "n p"]:
        """n coupled draws: every functional at the keys' one state, each draw one record's distinct members."""
        if len(set(keys)) > 1:
            raise ValueError(f"coupled draws need one state for every functional, got {list(keys)!r}")
        p = len(keys)
        out = np.empty((n, p))
        if p == 0:
            return out
        records = self._eligible(keys[0], p)
        which = rng.integers(0, len(records), n)
        for r in np.unique(which):
            rows = np.flatnonzero(which == r)
            rec = records[r]
            out[rows] = rec[np.argsort(rng.random((len(rows), len(rec))), axis=1)[:, :p]]
        return out


@dataclass(frozen=True, kw_only=True)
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
        return RevisionPool(revisions={k: np.array(v) for k, v in acc.items()}, fallback=dict(fallback),
                            min_count=min_count)

    def draws(self, key: Hashable, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        p = _resolve(self.revisions, key, self.fallback, self.min_count)
        pick = p[rng.integers(0, len(p), n)]
        return pick[:, 0], pick[:, 1]


def recalibrated_draws(centre: Float[np.ndarray, "p"], scale: Float[np.ndarray, "p"], *,
                       revision_keys: Sequence[Hashable], error_keys: Sequence[Hashable], revisions: RevisionPool,
                       errors: ErrorSource, rng: np.random.Generator, outer: int,
                       inner: int) -> tuple[Float[np.ndarray, "o p"], Float[np.ndarray, "o p"], Float[np.ndarray, "d p"]]:
    """For each functional j: outer draws of its centre after the action (centre + scale * move) and its scale after
    (scale * ratio) from `revision_keys[j]`'s pool; then one shared set of inner standardized errors from `errors` at
    `error_keys` (the states after the action), independent per functional or coupled, as the source draws them."""
    p = len(centre)
    if len(scale) != p or len(revision_keys) != p or len(error_keys) != p:
        raise ValueError("centre, scale, revision_keys and error_keys must have one entry per functional")
    centres, scales = np.empty((outer, p)), np.empty((outer, p))
    for j in range(p):
        move, ratio = revisions.draws(revision_keys[j], rng, outer)
        centres[:, j] = centre[j] + scale[j] * move
        scales[:, j] = scale[j] * ratio
    return centres, scales, errors.inner(error_keys, rng, inner)
