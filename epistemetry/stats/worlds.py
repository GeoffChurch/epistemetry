"""A belief over finitely many possible worlds: a matrix of worlds and their weights (GeoffChurch/epistemetry#34).

A `Block` is `values`, one row per world and one column per variable (each row a joint assignment), `weights` over
the rows summing to 1, and the indices of its variables in the whole belief. Everything a consumer asks of it is a
function of those two arrays:

- a variable's chance, or any event's, is `weights @ events` (`chances`, `marginals`);
- observing some variables keeps the worlds that agree with what was seen and renormalizes (`condition`), which is
  exact Bayesian conditioning, whatever the dependence between variables;
- the chance of each answer an observation could return sums the weights of the worlds that give it (`answers`).

Blocks are independent of one another, so a belief over many variables whose dependencies split into small groups
is a tuple of small matrices, and an observation touching one block leaves the others as they were. A block of up to
about 2^20 worlds is enumerated. A sampler's output (Gibbs over hard constraints, say) is the same object, its draws
as worlds of equal weight; it is then not exact, and earns its place by measurement.

`FiniteWorlds` adapts a tuple of blocks to `epistemetry.stats.belief.Belief`, so `epistemetry.design.decide` values
observations of it. Its parameters are the variables, numbered across blocks by each block's `variables`; an action
is a set of variables to observe. Its revision draws the observed variables' joint answer from its exact chance
(the outer draws) and every other variable conditioned on that answer exactly (the inner draws), on common random
numbers: one uniform per block per inner draw, read through each conditional's inverse distribution function. Pooled
over the outer draws the inner draws are draws of the belief now, and an observation that informs nothing yields the
same inner draws whatever its answer, so its value is exactly 0.

A discrete belief has no predictive-mean believer (`believe`): value a set of observations as one action.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from epistemetry._shape import Bool, Float, Int
from epistemetry.stats.belief import Representation


def _pick(cumulative: Float[np.ndarray, "m"], u: Float[np.ndarray, "d"]) -> Int[np.ndarray, "d"]:
    """Inverse distribution function: for each uniform in [0, 1), the index whose cumulative weight first exceeds it
    (scaled by the total). A zero-weight index is never picked."""
    return np.minimum(np.searchsorted(cumulative, u * cumulative[-1], side="right"), len(cumulative) - 1)


@dataclass(frozen=True, kw_only=True)
class Block:
    """`values[i]` is world i's value of each of the block's variables (`variables[j]` is column j's index in the
    whole belief); `weights[i]` its probability. Weights are non-negative and sum to 1."""

    variables: Int[np.ndarray, "k"]
    values: Float[np.ndarray, "m k"]
    weights: Float[np.ndarray, "m"]

    def __post_init__(self) -> None:
        variables = np.asarray(self.variables)
        values, weights = np.asarray(self.values, dtype=float), np.asarray(self.weights, dtype=float)
        if variables.ndim != 1 or not np.issubdtype(variables.dtype, np.integer) or (variables < 0).any():
            raise ValueError("variables must be a 1-d array of non-negative integer indices")
        if len(set(variables.tolist())) != len(variables):
            raise ValueError("a block names each variable once")
        if values.ndim != 2 or values.shape[1] != len(variables) or values.shape[0] == 0:
            raise ValueError(f"values must be (worlds, {len(variables)}) with at least one world, got {values.shape}")
        if weights.shape != (values.shape[0],):
            raise ValueError(f"weights must be ({values.shape[0]},), got {weights.shape}")
        if not (np.isfinite(values).all() and np.isfinite(weights).all()) or (weights < 0).any():
            raise ValueError("values must be finite and weights finite and non-negative")
        if abs(weights.sum() - 1.0) > 1e-9:  # a check on the input, not a setting: it changes no result
            raise ValueError(f"weights must sum to 1, got {weights.sum()!r}")
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "weights", weights)


def chances(block: Block, events: Float[np.ndarray, "m e"]) -> Float[np.ndarray, "e"]:
    """Each event's chance: `events` holds, per world, whether it is in each event (or any value to average)."""
    events = np.asarray(events, dtype=float)
    if events.shape[0] != len(block.weights):
        raise ValueError(f"events need one row per world ({len(block.weights)}), got {events.shape[0]}")
    return np.asarray(block.weights @ events)


def marginals(block: Block) -> Float[np.ndarray, "k"]:
    """Each variable's mean (its chance, for a 0/1 variable)."""
    return chances(block, block.values)


def covariance(block: Block) -> Float[np.ndarray, "k k"]:
    """The variables' covariance."""
    mean = marginals(block)
    return np.asarray((block.values * block.weights[:, None]).T @ block.values - np.outer(mean, mean))


@dataclass(frozen=True, kw_only=True)
class Answers:
    """What observing some columns can return: each distinct answer (`values`, one row each), its chance, and which
    answer each world gives (`of_world`, an index into the rows)."""

    values: Float[np.ndarray, "q c"]
    chances: Float[np.ndarray, "q"]
    of_world: Int[np.ndarray, "m"]


def answers(block: Block, columns: Int[np.ndarray, "c"]) -> Answers:
    """The answers observing `columns` (the block's own column positions) can return, with their exact chances."""
    seen, of_world = np.unique(block.values[:, columns], axis=0, return_inverse=True)
    of_world = of_world.reshape(-1)
    return Answers(values=seen, chances=np.bincount(of_world, weights=block.weights, minlength=len(seen)),
                   of_world=of_world)


def condition(block: Block, columns: Int[np.ndarray, "c"], answer: Float[np.ndarray, "c"]) -> Block:
    """The block after observing `answer` on `columns`: the worlds that agree, renormalized. Refuses an answer of
    chance 0."""
    keep = (block.values[:, columns] == np.asarray(answer, dtype=float)).all(axis=1)
    total = block.weights[keep].sum()
    if total <= 0:
        raise ValueError(f"the answer {answer!r} on columns {columns!r} has chance 0")
    return Block(variables=block.variables, values=block.values[keep], weights=block.weights[keep] / total)


def determined(block: Block) -> Bool[np.ndarray, "k"]:
    """Whether each variable takes one value in every world of positive weight: observing it tells nothing."""
    live = block.values[block.weights > 0]
    return np.asarray((live == live[0]).all(axis=0))


@dataclass(frozen=True, kw_only=True)
class FiniteWorlds:
    """Independent blocks over variables 0 .. n-1, each variable in exactly one block: a `Belief` whose action is a
    set of variables to observe."""

    blocks: tuple[Block, ...]

    def __post_init__(self) -> None:
        if not self.blocks:
            raise ValueError("a belief needs at least one block")
        named = np.concatenate([b.variables for b in self.blocks])
        if sorted(named.tolist()) != list(range(len(named))):
            raise ValueError("the blocks' variables must be 0 .. n-1, each in exactly one block")

    @property
    def n(self) -> int:
        return sum(len(b.variables) for b in self.blocks)

    @property
    def representation(self) -> Representation:
        return Representation(kind="worlds", exact=True, settings={})

    def _columns(self, action: frozenset[int]) -> list[Int[np.ndarray, "c"]]:
        """Per block, the positions of the action's variables among its columns."""
        unknown = set(action) - set(range(self.n))
        if unknown:
            raise ValueError(f"no variables {sorted(unknown)} in a belief over {self.n}")
        return [np.flatnonzero(np.isin(b.variables, list(action))) for b in self.blocks]

    def moments(self, functionals: Float[np.ndarray, "p n"]) -> tuple[Float[np.ndarray, "p"], Float[np.ndarray, "p p"]]:
        mean, cov = np.zeros(self.n), np.zeros((self.n, self.n))
        for b in self.blocks:
            mean[b.variables] = marginals(b)
            cov[np.ix_(b.variables, b.variables)] = covariance(b)
        return np.asarray(functionals @ mean), np.asarray(functionals @ cov @ functionals.T)

    def draw(self, functionals: Float[np.ndarray, "p n"], rng: np.random.Generator, *,
             draws: int) -> Float[np.ndarray, "d p"]:
        u = rng.random((draws, len(self.blocks)))
        x = np.empty((draws, self.n))
        for j, b in enumerate(self.blocks):
            x[:, b.variables] = b.values[_pick(np.cumsum(b.weights), u[:, j])]
        return np.asarray(x @ functionals.T)

    def adds(self, action: frozenset[int]) -> bool:
        return any(bool((~determined(b)[cols]).any()) for b, cols in zip(self.blocks, self._columns(action)))

    def revise(self, action: frozenset[int], functionals: Float[np.ndarray, "p n"]) -> WorldsRevision:
        return WorldsRevision(belief=self, columns=tuple(self._columns(action)), functionals=functionals)

    def believe(self, action: frozenset[int]) -> FiniteWorlds:
        raise NotImplementedError("a finite-world belief has no predictive-mean believer: value a set of "
                                  "observations as one action")


@dataclass(frozen=True, kw_only=True)
class WorldsRevision:
    """Observing `columns` (per block, the observed positions) of `belief`, read through `functionals`."""

    belief: FiniteWorlds
    columns: tuple[Int[np.ndarray, "c"], ...]
    functionals: Float[np.ndarray, "p n"]

    def draws(self, rng: np.random.Generator, *, outer: int, inner: int) -> Float[np.ndarray, "o d p"]:
        blocks = self.belief.blocks
        u_outer, u_inner = rng.random((outer, len(blocks))), rng.random((inner, len(blocks)))
        x = np.empty((outer, inner, self.belief.n))
        everyone = np.arange(inner)
        for j, (b, cols) in enumerate(zip(blocks, self.columns)):
            if len(cols) == 0:
                x[:, :, b.variables] = b.values[_pick(np.cumsum(b.weights), u_inner[:, j])][None]
                continue
            seen = answers(b, cols)
            found = _pick(np.cumsum(seen.chances), u_outer[:, j])
            for q in np.unique(found):
                worlds = np.flatnonzero(seen.of_world == q)
                picked = worlds[_pick(np.cumsum(b.weights[worlds]), u_inner[:, j])]
                x[np.ix_(np.flatnonzero(found == q), everyone, b.variables)] = b.values[picked][None]
        return np.asarray(x @ self.functionals.T)
