"""Replaying a decision policy over a finished design: the adoption test for a policy, made cheap.

A finished design holds every unit's outcome under every arm (a city block's gain under each variant; a seed's final
score) and what observing each unit cost. Its own calls, made on all of it, are the truth a policy's calls are judged
against. `replay` runs a policy over many orders of the units: in each, the policy sees units in that order and says
how many more to observe, until it stops; it is charged what those units cost and its calls are scored against the
calls it makes on the whole design (`Scoring`: `Exact`, or `AsksApart` for a target that can ask the owner, such as
`epistemetry.design.decide.AdoptKeepAsk`, whose asks are questions rather than errors). Two policies replayed on the same orders are compared order by order, which is
what an adoption test reads ("does the new policy beat the one in use, at what cost").

`ValueOfMoreUnits` is the decision layer's own policy: after a floor of units, it values observing the next h units
for each horizon h (KG*, `kg_star`) at the cost its `CostModel` predicts, observes at most `step` units of the best
horizon's and decides again, and stops when its rule is met (read over every horizon's valuation). Its belief is
a Strategy (`BeliefOf`): `Bootstrap` is the finite-population Bayesian bootstrap (`epistemetry.stats.urn`), which
assumes nothing about the outcomes' distribution and is exact once every unit is seen.

The units are observed in the order given, so a policy cannot choose WHICH units come next, only how many: a policy
that chose units by anything correlated with their outcomes would break the exchangeability `Bootstrap` assumes.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry.design.decide import Action, DrawTarget, Evidence, StopRule, kg_star, recorded
from epistemetry.stats.belief import Belief
from epistemetry.stats.urn import FinitePopulation


@dataclass(frozen=True, eq=False)
class Design:
    """A finished design: `outcomes` (units by arms) and what observing each unit cost (every arm of it). Not
    comparable with `==`: it holds arrays."""

    outcomes: Float[np.ndarray, "u k"]
    costs: Float[np.ndarray, "u"]

    def __post_init__(self) -> None:
        if self.outcomes.ndim != 2 or self.costs.shape != (len(self.outcomes),):
            raise ValueError(f"one cost per unit: costs {self.costs.shape} for {self.outcomes.shape[0]} units")
        if not np.all(np.isfinite(self.outcomes)):
            raise ValueError("every outcome must be finite")
        if not np.all(np.isfinite(self.costs) & (self.costs > 0)):
            raise ValueError("every unit's cost must be positive and finite")


def random_orders(units: int, *, count: int, rng: np.random.Generator) -> list[np.ndarray]:
    """`count` uniformly random orders of `units` units."""
    return [rng.permutation(units) for _ in range(count)]


class Policy(Protocol):
    def next(self, seen: Float[np.ndarray, "n k"], seen_costs: Float[np.ndarray, "n"], upcoming: np.ndarray, *,
             rng: np.random.Generator) -> int:
        """How many more units to observe (0: stop), given the units seen so far, what they cost, and the indices of
        the units still to come, in order (for a cost model that knows something per unit)."""
        ...

    def calls(self, seen: Float[np.ndarray, "n k"], *, population: int, rng: np.random.Generator) -> np.ndarray:
        """The decision reported on the units seen, of a population of `population` units."""
        ...


class Scoring(Protocol):
    def score(self, calls: np.ndarray, full: np.ndarray) -> tuple[int, int]:
        """A run's calls against the whole design's: (wrong calls, asks)."""
        ...


@dataclass(frozen=True)
class Exact:
    """Every call that differs from the whole design's is wrong; nothing is an ask."""

    def score(self, calls: np.ndarray, full: np.ndarray) -> tuple[int, int]:
        return int(np.sum(calls != full)), 0


@dataclass(frozen=True)
class AsksApart:
    """A call of `ask` (`epistemetry.design.decide.ASK`, say) is a question for the owner, counted apart and never
    wrong; a definite call is wrong when it differs from the whole design's, including where the whole design asks
    (it answered a question that turns on what only the owner knows)."""

    ask: int

    def score(self, calls: np.ndarray, full: np.ndarray) -> tuple[int, int]:
        asked = calls == self.ask
        return int(np.sum(~asked & (calls != full))), int(np.sum(asked))


@dataclass(frozen=True, eq=False)
class Run:
    """One order's replay: how many units the policy observed, what they cost, its calls, how many of them are wrong
    against its calls on the whole design, and how many ask the owner (`Scoring`)."""

    units: int
    cost: float
    calls: np.ndarray
    wrong: int
    asks: int


@dataclass(frozen=True, eq=False)
class Replay:
    """Every order's run, with the calls on the whole design and what the whole design cost."""

    full_calls: np.ndarray
    total_cost: float
    runs: tuple[Run, ...]

    @property
    def cost_fraction(self) -> float:
        """The mean share of the whole design's cost a run spent."""
        return float(np.mean([r.cost for r in self.runs]) / self.total_cost)

    @property
    def wrong(self) -> float:
        """The mean number of wrong calls a run made."""
        return float(np.mean([r.wrong for r in self.runs]))

    @property
    def any_wrong(self) -> float:
        """The share of runs with at least one wrong call."""
        return float(np.mean([r.wrong > 0 for r in self.runs]))

    @property
    def asks(self) -> float:
        """The mean number of questions a run put to the owner."""
        return float(np.mean([r.asks for r in self.runs]))


def replay(design: Design, policy: Policy, *, orders: Sequence[np.ndarray], rng: np.random.Generator,
           scoring: Scoring) -> Replay:
    """`policy` over each order of `design`'s units (each order its own stream of `rng`), its calls scored against
    its calls on the whole design by `scoring`."""
    u = len(design.outcomes)
    if not orders:
        raise ValueError("replay needs at least one order")
    streams = rng.spawn(len(orders) + 1)
    full = np.asarray(policy.calls(design.outcomes, population=u, rng=streams[0]))
    runs = []
    for order, r in zip(orders, streams[1:]):
        if sorted(order.tolist()) != list(range(u)):
            raise ValueError(f"an order must be a permutation of the {u} units")
        n = 0
        while n < u:
            k = policy.next(design.outcomes[order[:n]], design.costs[order[:n]], order[n:], rng=r)
            if k == 0:
                break
            if not 1 <= k <= u - n:
                raise ValueError(f"a policy observes between 1 and the {u - n} units left, or stops; got {k}")
            n += k
        calls = np.asarray(policy.calls(design.outcomes[order[:n]], population=u, rng=r))
        wrong, asks = scoring.score(calls, full)
        runs.append(Run(units=n, cost=float(design.costs[order[:n]].sum()), calls=calls, wrong=wrong, asks=asks))
    return Replay(full_calls=full, total_cost=float(design.costs.sum()), runs=tuple(runs))


class BeliefOf(Protocol):
    def of(self, seen: Float[np.ndarray, "n k"], *, population: int) -> Belief[int]:
        """The belief over the arms' population means given the units seen, its actions numbers of units."""
        ...


@dataclass(frozen=True)
class Bootstrap:
    """The finite-population Bayesian bootstrap (`epistemetry.stats.urn.FinitePopulation`)."""

    def of(self, seen: Float[np.ndarray, "n k"], *, population: int) -> FinitePopulation:
        return FinitePopulation(population=population, observed=seen)


class CostModel(Protocol):
    def predict(self, seen_costs: Float[np.ndarray, "n"], upcoming: np.ndarray) -> float:
        """What observing the `upcoming` units (their indices) is expected to cost."""
        ...


@dataclass(frozen=True)
class MeanSoFar:
    """Each upcoming unit costs the mean of the units seen."""

    def predict(self, seen_costs: Float[np.ndarray, "n"], upcoming: np.ndarray) -> float:
        if not len(seen_costs):
            raise ValueError("MeanSoFar predicts from the units seen, and none are")
        return float(np.mean(seen_costs) * len(upcoming))


@dataclass(frozen=True, eq=False)
class ValueOfMoreUnits:
    """Observe `floor` units, then, while `stop` is not met, value observing the next h units for every horizon h
    (`kg_star` over `horizons`, each capped at the units left, at the cost the `CostModel` predicts), observe at most
    `step` units of the best one's, and decide again. The calls are `target`'s decision on `draws` joint draws of
    `functionals` (rows over the arms) under the belief; `stop` reads every horizon's valuation and those draws.

    `step` is how far the policy commits before deciding again. Value of information is not concave in the units, so
    the best horizon is often a long one, the rest of the design included; run whole, it commits to all of it on one
    valuation. `step = 1` is KG*'s standard policy (value by horizons, measure one unit), and a step at least the
    longest horizon runs each chosen horizon whole. Not comparable with `==`: it holds an array."""

    belief: BeliefOf
    functionals: Float[np.ndarray, "p k"]
    target: DrawTarget
    horizons: tuple[int, ...]
    step: int
    cost: CostModel
    stop: StopRule
    floor: int
    outer: int
    inner: int
    blocks: int
    draws: int

    def __post_init__(self) -> None:
        if self.floor < 1:
            raise ValueError(f"floor must be at least 1 (a belief needs a unit seen), got {self.floor}")
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError(f"horizons must be positive numbers of units, got {self.horizons}")
        if self.step < 1:
            raise ValueError(f"step must be at least one unit, got {self.step}")

    def next(self, seen: Float[np.ndarray, "n k"], seen_costs: Float[np.ndarray, "n"], upcoming: np.ndarray, *,
             rng: np.random.Generator) -> int:
        n, left = len(seen), len(upcoming)
        if left == 0:
            return 0
        if n < self.floor:
            return min(self.floor - n, left)
        b = self.belief.of(seen, population=n + left)
        acts = [Action(label=f"+{h}", take=h, cost=self.cost.predict(seen_costs, upcoming[:h]))
                for h in sorted({min(h, left) for h in self.horizons})]
        best, vals = kg_star(b, self.functionals, self.target, acts, rng=rng, outer=self.outer, inner=self.inner,
                             blocks=self.blocks)
        evidence = Evidence(valuations=tuple(vals), level=math.nan, level_se=math.nan,
                            draws=b.draw(self.functionals, rng, draws=self.draws))
        if self.stop.met_reading(recorded(self.stop.reading(evidence))):
            return 0
        return min(self.step, int(best.take))

    def calls(self, seen: Float[np.ndarray, "n k"], *, population: int, rng: np.random.Generator) -> np.ndarray:
        b = self.belief.of(seen, population=population)
        return np.asarray(self.target.decide(b.draw(self.functionals, rng, draws=self.draws)))
