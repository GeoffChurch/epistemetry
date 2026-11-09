"""A quality factor's main effect with its interactions averaged out, under a named weighting, draw by draw, from either
centering (the step 5 plan's 7e; E10, amended).

For a factor F over attributes S and another attribute T, the factors read are F and every declared quality factor H
with S a proper subset of H's attributes, and those within S and T: F's interactions with T. A cell is a level a of F
and a level v of T; c(a, v) is the sum of those factors' effects there, and F's main effect at a is

    m_a = sum_v W(a, v) c(a, v) / W(a)  -  sum_{a, v} W(a, v) c(a, v) / W,

each level's weighted average over T, less the weighted average over every cell, so the main effects average to zero
under the weighting. T's own main effect is not among the factors read: it is another factor's, and an average over T
of it at fixed a would mix how T is spread across F's levels into F's effect.

Under `RatedItems` W counts the rated items in each cell, each once, so a main effect reads the items as they are made
and a combination no item holds weighs nothing. Under `Orthogonal(weights=PER_ITEM)` interactions, F's interactions
average to zero over each of F's levels among those items, so this readout of F is F's own effects centered over the
items, draw by draw: what the orthogonal centering reads off a raw fit. Under `EachCell` every cell of the grid of F's
observed levels by T's observed levels weighs one, and an empty cell's interactions are drawn from their prior,
N(0, sigma^2) at each draw's spread, sigma the spread of the factor they belong to.

Every part read is a categorical attribute under an identity kernel, unshifted, as `Orthogonal` requires: a cell's
level of each factor is then its attributes' labels, so an empty cell has one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry.models.declarations import Categorical, Part
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import LEVEL_JOIN
from epistemetry.ratings.pairwise import BradleyTerry, Decomposition, QualityFactor


class Weighting(Protocol):
    """How much each cell of F's levels by T's weighs in a main effect."""

    def weights(self, counts: Float[np.ndarray, "a v"], *, constraint: str | None) -> Float[np.ndarray, "a v"]:
        """Each cell's weight, given how many rated items it holds and the declared constraint between the two
        attributes (a nesting or an implication, which leaves some cells of the grid impossible), if any."""
        ...

    def unseen(self, draws: int, cells: int) -> Float[np.ndarray, "draws cells"]:
        """Standard normal draws, one column per empty cell's interaction it weighs."""
        ...


@dataclass(frozen=True, kw_only=True)
class RatedItems:
    """Each rated item counted once: the weighting `Orthogonal(weights=PER_ITEM)` centers over."""

    def weights(self, counts: Float[np.ndarray, "a v"], *, constraint: str | None) -> Float[np.ndarray, "a v"]:
        return counts

    def unseen(self, draws: int, cells: int) -> Float[np.ndarray, "draws cells"]:
        if cells:
            raise ValueError(f"the rated items weigh no empty cell, and {cells} were asked for")
        return np.zeros((draws, 0))


@dataclass(frozen=True, kw_only=True)
class EachCell:
    """Every cell of the observed levels' grid equally, an empty cell's interactions drawn from their prior with the
    generator seeded at `seed`. A grid two attributes constrain has impossible cells, so it is refused."""

    seed: int

    def weights(self, counts: Float[np.ndarray, "a v"], *, constraint: str | None) -> Float[np.ndarray, "a v"]:
        if constraint is not None:
            raise ValueError(f"{constraint}, so the grid has cells no item could hold, and each cell equally would "
                             "average over them")
        return np.ones_like(counts)

    def unseen(self, draws: int, cells: int) -> Float[np.ndarray, "draws cells"]:
        return np.random.default_rng(self.seed).standard_normal((draws, cells))


def _constraint(decomposition: Decomposition, s: tuple[str, ...], t: str) -> str | None:
    """The first declared constraint between `t` and an attribute of `s`, as a sentence; None if there is none."""
    for x in s:
        for n in decomposition.nestings:
            if {n.outer, n.inner} == {x, t}:
                return f"{n.inner!r} is nested in {n.outer!r}"
        for imp in decomposition.implications:
            for out, src in ((x, t), (t, x)):
                if out in imp.outputs and src in (*imp.sources, *imp.outputs):
                    return f"{out!r} is implied by {src!r}"
    return None


def _readable(h: QualityFactor, decomposition: Decomposition) -> None:
    attributes = decomposition.declarations()
    for p in h.parts:
        if not (isinstance(p, Part) and isinstance(p.kernel, Identity)
                and isinstance(attributes.attribute(p.attribute), Categorical)):
            raise ValueError(f"factor {h.name!r}: part {p.attribute!r} is not a categorical attribute under an "
                             "identity kernel, unshifted, so a cell has no level of it")


def draws(*, model: BradleyTerry, decomposition: Decomposition, effects: Float[np.ndarray, "D n"],
          spreads: Float[np.ndarray, "D s"], factor: str, over: str,
          weighting: Weighting) -> tuple[tuple[str, ...], Float[np.ndarray, "D a"]]:
    """Quality factor `factor`'s levels, and its main effect at each under every draw, its interactions with attribute
    `over` averaged out under `weighting` (the module's docstring). `effects` are a fit's centered effects per draw in
    the model's columns, `spreads` its spreads in the latent model's order."""
    declared = {f.name: f for f in decomposition.factors}
    if factor not in declared:
        raise ValueError(f"no quality factor {factor!r} is declared; declared: {tuple(declared)}")
    if factor not in model.kept_as:
        raise ValueError(f"quality factor {factor!r} separates nothing among these items, so it has no main effect")
    s = tuple(p.attribute for p in declared[factor].parts)
    rows = decomposition.resolved()
    if over in s:
        raise ValueError(f"{over!r} is one of {factor!r}'s own attributes")
    if over not in rows[0]:
        raise ValueError(f"no attribute {over!r} is declared")
    within = {*s, over}
    read = [h for h in decomposition.factors
            if set(s) <= {p.attribute for p in h.parts} <= within and h.name in model.kept_as]
    for h in read:
        _readable(h, decomposition)
    left_out = [h.name for h in decomposition.factors
                if set(s) <= {p.attribute for p in h.parts} <= within and h.name not in model.kept_as]
    unknown = [n for n in left_out if n not in model.structure.left_out]
    if unknown:
        raise ValueError(f"quality factor(s) {unknown} read no columns and were not left out by the design")

    item_a = [tuple(r[x] for x in s) for r in rows]
    item_v = [r[over] for r in rows]
    a_levels, v_levels = sorted(set(item_a)), sorted(set(item_v))
    a_at = {a: k for k, a in enumerate(a_levels)}
    v_at = {v: k for k, v in enumerate(v_levels)}
    counts = np.zeros((len(a_levels), len(v_levels)))
    for a, v in zip(item_a, item_v, strict=True):
        counts[a_at[a], v_at[v]] += 1
    weight = weighting.weights(counts, constraint=_constraint(decomposition, s, over))

    # Each weighted cell's columns, and its empty interactions by (kept factor, cell): a factor merged into another
    # is that factor's columns, so it is read once.
    columns: dict[tuple[int, int], set[int]] = {}
    empty: dict[tuple[int, int], set[tuple[str, tuple[str, ...], str]]] = {}
    for i, a in enumerate(a_levels):
        for j, v in enumerate(v_levels):
            if weight[i, j] == 0:
                continue
            cell = {**dict(zip(s, a, strict=True)), over: v}
            columns[(i, j)], empty[(i, j)] = set(), set()
            for h in read:
                label = LEVEL_JOIN.join(cell[p.attribute] for p in h.parts)
                if label in model.levels[h.name]:
                    columns[(i, j)].add(model.levels[h.name][label])
                elif counts[i, j]:
                    raise AssertionError(f"factor {h.name!r} has no level {label!r}, which a rated item holds")
                else:
                    empty[(i, j)].add((model.kept_as[h.name], a, v))
    keys = sorted({k for e in empty.values() for k in e})
    spread_of = {model.kept_as[h.name]: model.spread_index(model.factor_spread(h.name)) for h in read}
    z = weighting.unseen(effects.shape[0], len(keys))
    drawn = {k: spreads[:, spread_of[k[0]]] * z[:, n] for n, k in enumerate(keys)}

    total = np.zeros((effects.shape[0], len(a_levels)))
    for (i, j), cols in columns.items():
        c = effects[:, sorted(cols)].sum(axis=1) + sum((drawn[k] for k in sorted(empty[(i, j)])),
                                                       start=np.zeros(effects.shape[0]))
        total[:, i] += weight[i, j] * c
    per_level = weight.sum(axis=1)
    main = total / per_level
    center = total.sum(axis=1) / per_level.sum()
    return tuple(LEVEL_JOIN.join(a) for a in a_levels), main - center[:, None]
