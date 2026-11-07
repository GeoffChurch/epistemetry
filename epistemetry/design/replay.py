"""Replaying a decision policy over a finished screen: the adoption test for a policy, made cheap.

A finished screen holds every unit's outcome under every arm (a city block's gain under each variant over the base; a
seed's final score), what observing each arm on each unit cost, and what is known of every unit beforehand (its
covariates). Its own calls, made on all of it, are the truth a policy's calls are judged against. `replay` runs a
policy over many orders of the units, each run the live screen's own loop (`epistemetry.design.screen.advance`) given
the whole design through that order (`Design.arrived`), so a replay and a live screen cannot fork. In each order the
policy sees units in that order and says which arms observe how many more, until it stops; it is charged what those
observations cost and its calls are scored against the TRUTH, the calls made on the whole design (`Truth.of`,
computed once and passed to every replay compared on it, so two policies are judged against the same calls by
construction), by a `Scoring`: `Exact`, or `AsksApart` for a target that can ask the owner, such as
`epistemetry.design.decide.AdoptKeepAsk`, whose asks are questions rather than errors. Each `Order` carries a seed,
and every draw a run makes is keyed by that seed and the draw's place (`epistemetry.design.screen.stream`), so two
policies replayed on the same orders see the same random numbers and are compared order by order, which is what an
adoption test reads ("does the new policy beat the one in use, at what cost"). A run carries its order and records
each of its decisions (`Decision`), so a verdict is re-derived from the record alone; its calls are one row per arm
whatever the policy.

The drop rule travels with the truth (`Truth.drop`): an arm the rule drops is called by it, on the whole design as in
a run, and every run scored against a truth runs under the rule that truth was made under. The truth and the scoring
are a replay's alone: a live screen has no whole design to call against.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.design.screen import (PERMUTE, TRUTH, Arrived, Decision, DropRule, Policy, Prefix, Screen, Stopped,
                                       advance, as_calls, stream)
from epistemetry.stats.records import Recordable


@dataclass(frozen=True, eq=False, kw_only=True)
class Design(ByValue):
    """A finished screen of k arms against a shared base, over u units: `outcomes[i, j]` is arm j's outcome on unit i
    in c columns (GeoffChurch/REU_Slum_Optimization's: its gain over the base and its extra cost, `AdoptKeepAsk`'s
    pair), `costs[i, j]` what observing arm j on unit i cost, and `base_costs[i]` what observing the base on unit i cost
    (zero where its runs exist already). Each arm's outcome is already over the base, so the base has no outcome of its
    own. A design whose costs are per unit states how they split among its arms (one arm whose columns are every variant
    takes them whole). `covariates` are what is known of every unit before any is observed, by name, each array's
    leading axis the units (the base's GPU-seconds on each block, which a cost model scales by: `ProportionalTo`); a
    design with none states `{}`. Compared by value, its arrays element by element (`ByValue`)."""

    outcomes: Float[np.ndarray, "u k c"]
    costs: Float[np.ndarray, "u k"]
    base_costs: Float[np.ndarray, "u"]
    covariates: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        if self.outcomes.ndim != 3:
            raise ValueError(f"outcomes are units by arms by columns, got shape {self.outcomes.shape}")
        if self.costs.shape != self.outcomes.shape[:2]:
            raise ValueError(f"one cost per unit and arm: costs {self.costs.shape} for outcomes "
                             f"{self.outcomes.shape}")
        if self.base_costs.shape != self.outcomes.shape[:1]:
            raise ValueError(f"one base cost per unit: base_costs {self.base_costs.shape} for "
                             f"{self.outcomes.shape[0]} units")
        if not np.all(np.isfinite(self.outcomes)):
            raise ValueError("every outcome must be finite")
        if not np.all(np.isfinite(self.costs) & (self.costs > 0)):
            raise ValueError("every arm's cost on a unit must be positive and finite")
        if not np.all(np.isfinite(self.base_costs) & (self.base_costs >= 0)):
            raise ValueError("every base cost must be finite and non-negative")
        for name, values in self.covariates.items():
            if values.shape[:1] != self.outcomes.shape[:1]:
                raise ValueError(f"covariate {name!r} must have one value per unit along its first axis: shape "
                                 f"{values.shape} for {self.outcomes.shape[0]} units")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"covariate {name!r} must be finite")

    def arrived(self, order: np.ndarray) -> Arrived:
        """The whole design seen through `order`: every arm's whole prefix, as a screen run over it receives it."""
        order = np.asarray(order, dtype=int)
        return Arrived(order=order, arms=tuple(Prefix(units=order, outcomes=self.outcomes[order, j],
                                                      costs=self.costs[order, j])
                                               for j in range(self.costs.shape[1])),
                       base_costs=self.base_costs[order], covariates=self.covariates)


@dataclass(frozen=True, kw_only=True)
class Order(Recordable, namespace="epistemetry"):
    """One order of a design's units, and the seed every draw of a run over it is keyed by (`stream`), so every policy
    replayed on this order sees the same numbers. Recordable: a run's order is part of its record."""

    units: tuple[int, ...]
    seed: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.seed or any(w < 0 for w in self.seed):
            raise ValueError(f"a seed is one or more non-negative integers, got {self.seed}")


def random_orders(units: int, *, count: int, seed: tuple[int, ...]) -> list[Order]:
    """`count` uniformly random orders of `units` units: order o's permutation from `stream(seed, PERMUTE, o)`, and its
    seed `(*seed, o)`."""
    return [Order(units=tuple(int(x) for x in stream(seed, PERMUTE, o).permutation(units)), seed=(*seed, o))
            for o in range(count)]


class Scoring(Protocol):
    def score(self, calls: np.ndarray, full: np.ndarray) -> tuple[int, int]:
        """A run's calls against the whole design's: (wrong calls, asks)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Exact(Recordable, namespace="epistemetry"):
    """Every call that differs from the whole design's is wrong; nothing is an ask."""

    def score(self, calls: np.ndarray, full: np.ndarray) -> tuple[int, int]:
        return int(np.sum(calls != full)), 0


@dataclass(frozen=True, kw_only=True)
class AsksApart(Recordable, namespace="epistemetry"):
    """A call of `ask` (`epistemetry.design.decide.ASK`, say) is a question for the owner, counted apart and never
    wrong; a definite call is wrong when it differs from the whole design's, including where the whole design asks
    (it answered a question that turns on what only the owner knows)."""

    ask: int

    def score(self, calls: np.ndarray, full: np.ndarray) -> tuple[int, int]:
        asked = calls == self.ask
        return int(np.sum(~asked & (calls != full))), int(np.sum(asked))


@dataclass(frozen=True, eq=False, kw_only=True)
class Run(ByValue):
    """One order's replay: the order, the units any arm observed (the base's), each arm's, what they cost, the calls
    (one row per arm), how many of them are wrong against the truth, how many ask the owner (`Scoring`), the arms the
    drop rule dropped, and each decision in turn. Compared by value, so a migration that reproduced its runs is `==`
    (`ByValue`)."""

    order: Order
    units: int
    arm_units: tuple[int, ...]
    cost: float
    calls: np.ndarray
    wrong: int
    asks: int
    vetoed: frozenset[int]
    decisions: tuple[Decision, ...]


@dataclass(frozen=True, eq=False, kw_only=True)
class Replay(ByValue):
    """Every order's run, with the truth they were scored against and what the whole design cost. Compared by value
    (`ByValue`)."""

    truth: Truth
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


def _vetoed(design: Design, j: int, drop: DropRule) -> int | None:
    """The drop rule's call on arm j over the design's units, the first unit with a verdict deciding."""
    for i in range(design.outcomes.shape[0]):
        call = drop.verdict(design.outcomes[i, j])
        if call is not None:
            return call
    return None


@dataclass(frozen=True, eq=False, kw_only=True)
class Truth(ByValue):
    """What a replay's runs are scored against: the calls a policy makes on the whole design (`calls`, one row per
    arm, integers), the drop rule's where it drops an arm, as it would in a run, and that drop rule (`drop`), which
    every run scored against this truth applies, so no run can be scored against a truth made under another rule.
    Computed once (`Truth.of`) and passed to every replay compared on it, it is the same truth for every policy by
    construction. Compared by value, so a guard that several policies share one truth is `==` (`ByValue`)."""

    calls: np.ndarray
    drop: DropRule

    @classmethod
    def of(cls, design: Design, policy: Policy, *, seed: tuple[int, ...], drop: DropRule) -> Truth:
        """`policy`'s calls on the whole of `design`, drawn from `stream(seed, TRUTH)`, under the drop rule `drop`."""
        u, k = design.costs.shape
        vetoed = {j: c for j in range(k) if (c := _vetoed(design, j, drop)) is not None}
        seen = design.arrived(np.arange(u)).seen(reach=[u] * k, n=u, live=frozenset(range(k)))
        return cls(calls=np.array(as_calls(policy.calls(seen, rng=stream(seed, TRUTH)), arms=k, vetoed=vetoed)),
                   drop=drop)


def replay(design: Design, policy: Policy, *, orders: Sequence[Order], truth: Truth, scoring: Scoring) -> Replay:
    """`policy` over each order of `design`'s units, each run the live screen's loop on the whole design through that
    order (`epistemetry.design.screen.advance`), under the truth's drop rule and the order's seed, its calls scored
    against `truth` (`Truth.of`) by `scoring`."""
    u, k = design.costs.shape
    if not orders:
        raise ValueError("replay needs at least one order")
    if truth.calls.ndim != 2 or truth.calls.shape[0] != k:
        raise ValueError(f"the truth must be one row per arm, (k, m) with k = {k}; got shape {truth.calls.shape}")
    runs = []
    for o in orders:
        if sorted(o.units) != list(range(u)):
            raise ValueError(f"an order must be a permutation of the {u} units")
        order = np.asarray(o.units, dtype=int)
        stopped = advance(Screen(policy=policy, drop=truth.drop, seed=o.seed), ledger=(),
                          arrived=design.arrived(order))
        assert isinstance(stopped, Stopped), "a whole design never runs out of units"
        calls = np.array(stopped.calls)
        if calls.shape != truth.calls.shape:
            raise ValueError(f"a run's calls {calls.shape} and the truth {truth.calls.shape} must have one shape")
        wrong, asks = scoring.score(calls, truth.calls)
        n = max(stopped.arm_units)
        cost = (sum(float(design.costs[order[:m], j].sum()) for j, m in enumerate(stopped.arm_units))
                + float(design.base_costs[order[:n]].sum()))
        runs.append(Run(order=o, units=n, arm_units=stopped.arm_units, cost=cost, calls=calls, wrong=wrong,
                        asks=asks, vetoed=frozenset(stopped.vetoed), decisions=stopped.decisions))
    return Replay(truth=truth, total_cost=float(design.costs.sum()) + float(design.base_costs.sum()),
                  runs=tuple(runs))
