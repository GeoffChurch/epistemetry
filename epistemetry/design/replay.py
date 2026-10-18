"""Replaying a decision policy over a finished screen: the adoption test for a policy, made cheap.

A finished screen holds every unit's outcome under every arm (a city block's gain under each variant over the base; a
seed's final score) and what observing each arm on each unit cost. Its own calls, made on all of it, are the truth a
policy's calls are judged against. `replay` runs a policy over many orders of the units: in each, the policy sees units
in that order and says which arms observe how many more, until it stops; it is charged what those observations cost
and its calls are scored against the TRUTH, the calls made on the whole design (`Truth.of`, computed once and passed to
every replay compared on it, so two policies are judged against the same calls by construction), by a `Scoring`:
`Exact`, or `AsksApart` for a target that can ask the owner, such as `epistemetry.design.decide.AdoptKeepAsk`, whose
asks are questions rather than errors. Each `Order` carries a seed, and every draw a run makes is keyed by that seed
and the draw's place (`stream`: decision k's from `NEXT, k`, the final calls' from `CALLS`; the truth's from its own
seed and `TRUTH`), so no generator is carried from one draw to the next: decision k draws the same numbers whatever
earlier decisions drew, and a live screen resumed in another process draws what it would have drawn in one. Two
policies replayed on the same orders therefore see the same random numbers and are compared order by order, which is
what an adoption test reads ("does the new policy beat the one in use, at what cost"). A run carries its order and records each of its
decisions (`Decision`: each arm's prefix then, the step, and for each arm a rule judged, the rule and the reading that
decided it, from the policy's `Judgement`), so a verdict is re-derived from the record alone; its calls are one row
per arm whatever the policy.

EACH ARM STOPS ON ITS OWN. A screen of several arms against one base asks a question of each arm (adopt it, keep the
base, or ask the owner), and an arm whose answer is settled should stop costing while the others go on: charged every
arm for every unit, GeoffChurch/reblock's many-arm screens mostly ran every arm to the end. So the harness tracks
each arm:
- ARMS ON PREFIXES OF THE ONE ORDER. Every arm observes the units in the replay's order, each a prefix of it. A step
  names the live arms that observe the next units, and a live arm left out is dropped for good, so the live arms
  always share one prefix and a dropped arm's prefix stops where it was dropped. A policy is shown each arm's prefix
  and nothing past it: an arm that stops costing must also stop being seen, or a policy could read an outcome it did
  not pay for (a cost mask alone is that trap). Its calls are made per arm, from what that arm saw.
- COSTS PER (UNIT, ARM), AND THE BASE'S ONCE. `Design.costs[i, j]` is what observing arm j on unit i costs. The base
  every live arm is measured against is charged on every unit any arm observes (`Design.base_costs`, zero where its
  runs exist already), and a policy valuing an arm's continuation charges it the cost that continuation adds: the
  base only to the last live arm (the marginal cost).
- A DROP RULE BESIDE THE POLICY. A unit can drop an arm at once on what it shows, whatever any policy would decide:
  seqscreen's collapse veto (`VetoBelow`), or `NoVeto`. It is the screen's rule, applied to every policy replayed and
  to the truth alike: an arm the rule drops is called by it, on the whole design as in a run. It travels with the
  truth (`Truth.drop`), so every run scored against a truth applies the rule that truth was made under.

`ValueOfMoreUnits` is the decision layer's own policy: after a floor of units, for each live arm it values observing
that arm on the next h units for each horizon h (KG*, `kg_star`) on a belief from that arm's own prefix, at the
marginal cost its `CostModel` predicts. An arm goes on while its rule, read over every horizon's valuation, is not
met (the reading recorded is the one that decided: for an arm that would go on alone, the one priced with the base),
and every arm observes at most `step` units before deciding again. EACH ARM HAS ITS OWN TARGET, chosen at each
decision from what has been paid for (`TargetOf`; `SameTarget` is one target for all): one price for every arm
cannot say what each arm's call is worth (GeoffChurch/reblock prices a 0-1 call by the arm's own stake), and a price
computed from the data seen would otherwise mean a new policy at every decision. The arm's valuations, the price its
rule compares a value per cost against (`epistemetry.design.decide.PricedTarget.price`, carried to it in the
evidence) and its call all come from that target, so a per-arm price needs no rule of its own and no rule can hold a
price that disagrees with the target its values are of. One rule judges every arm (`stop`): a rule chosen per arm
used to be how a per-arm price was stated, and the price is the target's now. A settled arm's value is near zero, so
it stops by itself: there is no confidence threshold. This needs the target's risk to be the sum of the arms' own
terms, and that is how it is stated rather than assumed: each arm's target is ONE arm's, applied to that arm's draws
alone.
A decision whose risk does not decompose over arms (the best of several variants) is a one-arm screen whose outcome
columns are the variants, observed together, as every screen was before arms could stop on their own. Its belief is
a Strategy (`BeliefOf`): `Bootstrap` is the finite-population Bayesian bootstrap (`epistemetry.stats.urn`), which
assumes nothing about the outcomes' distribution and is exact once every unit is seen.

The units are observed in the order given, so a policy cannot choose WHICH units come next, only how many and for
which arms: a policy that chose units by anything correlated with their outcomes would break the exchangeability
`Bootstrap` assumes.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float, Int
from epistemetry._values import ByValue
from epistemetry.design.decide import (Action, Evidence, PricedTarget, Recorded, StopRule, Valuation, best_per_cost,
                                       kg_star, recorded)
from epistemetry.stats.belief import Belief
from epistemetry.stats.records import Recordable
from epistemetry.stats.urn import FinitePopulation


@dataclass(frozen=True, eq=False, kw_only=True)
class Design(ByValue):
    """A finished screen of k arms against a shared base, over u units: `outcomes[i, j]` is arm j's outcome on unit i
    in c columns (GeoffChurch/reblock's: its gain over the base and its extra cost, `AdoptKeepAsk`'s pair),
    `costs[i, j]` what observing arm j on unit i cost, and `base_costs[i]` what observing the base on unit i cost (zero
    where its runs exist already). Each arm's outcome is already over the base, so the base has no outcome of its own.
    A design whose costs are per unit states how they split among its arms (one arm whose columns are every variant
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


#: The places a screen draws from under one seed, kept apart (`stream`): each decision's (with its index), the final
#: calls', the truth's, and a random order's permutation (with its index).
NEXT, CALLS, TRUTH, PERMUTE = 0, 1, 2, 3


def stream(seed: tuple[int, ...], *place: int) -> np.random.Generator:
    """The random stream at `place` under `seed`, a pure function of both. The seed is written with its length,
    because `numpy.random.SeedSequence` reads [1] and [1, 0] as one entropy, and the place is its spawn key; the bit
    generator is named (PCG64) rather than taken from `default_rng`, whose choice NumPy may change (NEP 19)."""
    if not seed or any(w < 0 for w in seed):
        raise ValueError(f"a seed is one or more non-negative integers, got {seed}")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([len(seed), *seed], spawn_key=place)))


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


@dataclass(frozen=True, kw_only=True)
class Step(Recordable, namespace="epistemetry"):
    """The live arms that observe the next `units` units of the order. Every live arm not among `arms` is dropped and
    never observed again; no arms is the screen's stop (`STOP`)."""

    units: int
    arms: frozenset[int]

    def __post_init__(self) -> None:
        if self.arms and self.units < 1:
            raise ValueError(f"a step observes at least one unit, got {self.units}")
        if not self.arms and self.units != 0:
            raise ValueError(f"a step with no arms is the stop, and observes no units; got {self.units}")


#: The screen's stop: no arm observes anything more.
STOP = Step(units=0, arms=frozenset())


@dataclass(frozen=True, kw_only=True)
class Judgement(Recordable, namespace="epistemetry"):
    """A policy's decision: the step it takes and, for each arm a rule judged, the rule (`rules`) and the reading that
    decided the arm's take, as recorded (`readings`), so `rules[j].met_reading(readings[j])` is arm j's verdict, the
    stopping rules' ledger form. An arm no rule judged (the floor, a fixed schedule) has no entry. Both are keyed by
    arm. It is recordable when its rules are (`epistemetry.stats.records`): its record is a ledger's entry."""

    step: Step
    rules: Mapping[int, StopRule]
    readings: Mapping[int, Recorded]

    def __post_init__(self) -> None:
        if set(self.rules) != set(self.readings):
            raise ValueError(f"a judgement records a rule and a reading for the same arms; rules for "
                             f"{sorted(self.rules)}, readings for {sorted(self.readings)}")

    @classmethod
    def unjudged(cls, step: Step) -> Judgement:
        """A step no rule decided: a fixed schedule's, or the floor's."""
        return cls(step=step, rules={}, readings={})


@dataclass(frozen=True, eq=False, kw_only=True)
class Prefix(ByValue):
    """One arm's prefix of the order: the units it observed, in order, its outcomes on them and what each cost it.
    Compared by value (`ByValue`)."""

    units: Int[np.ndarray, "n"]
    outcomes: Float[np.ndarray, "n c"]
    costs: Float[np.ndarray, "n"]


@dataclass(frozen=True, eq=False, kw_only=True)
class Seen(ByValue):
    """What a policy has paid for at one decision: each arm's prefix (`arms`, a dropped arm's ending where it was
    dropped), the units the base was observed on (`base`, the order's first n: every live arm's prefix) and what it
    cost on them, the live arms, the units still to come, in order, and every unit's covariates, indexed by unit id
    (`Design.covariates`: known before any unit is observed, so a cost model reads them on the units to come).
    Compared by value (`ByValue`)."""

    arms: tuple[Prefix, ...]
    base: Int[np.ndarray, "n"]
    base_costs: Float[np.ndarray, "n"]
    live: frozenset[int]
    upcoming: Int[np.ndarray, "r"]
    covariates: Mapping[str, np.ndarray]

    @property
    def population(self) -> int:
        """The units in the design: those observed and those still to come."""
        return len(self.base) + len(self.upcoming)


class Policy(Protocol):
    @property
    def covariates(self) -> frozenset[str]:
        """The design's covariates it reads: a replay refuses a design without them before anything is valued."""
        ...

    def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgement:
        """Which live arms observe how many more units (`STOP`: none), given what has been paid for, and what decided
        each arm a rule judged."""
        ...

    def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
        """The decision, one row per arm (a 2-D array, (k, 1) for one call an arm), each made from the units that arm
        observed, of a population of `seen.population` units."""
        ...


class DropRule(Protocol):
    def verdict(self, outcome: Float[np.ndarray, "c"]) -> int | None:
        """The call that drops an arm at once on its `outcome` on one unit, or None: the arm goes on."""
        ...


@dataclass(frozen=True, kw_only=True)
class NoVeto(Recordable, namespace="epistemetry"):
    """No unit drops an arm; only the policy does."""

    def verdict(self, outcome: Float[np.ndarray, "c"]) -> int | None:
        return None


@dataclass(frozen=True, kw_only=True)
class VetoBelow(Recordable, namespace="epistemetry"):
    """seqscreen's collapse veto: an arm whose outcome's `column` on a unit falls below `threshold` is dropped at once
    and called `call` (GeoffChurch/reblock's: a gain over the base below -0.1 keeps the base, `KEEP`)."""

    threshold: float
    column: int
    call: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold):
            raise ValueError(f"threshold must be finite, got {self.threshold}")
        if self.column < 0:
            raise ValueError(f"column must be an outcome column's index, got {self.column}")

    def verdict(self, outcome: Float[np.ndarray, "c"]) -> int | None:
        return self.call if outcome[self.column] < self.threshold else None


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


@dataclass(frozen=True, kw_only=True)
class Decision(Recordable, namespace="epistemetry"):
    """One decision of a run: the units of the order seen when it was made (the base's), each arm's prefix of the
    order then (its length: arm j had observed `Run.order.units[:arm_units[j]]`, a dropped arm's prefix ending where it
    was dropped), the arms live then, and the policy's `Judgement`: the step it took (`STOP` included) and, for each
    arm a rule judged, the rule and the reading that decided its take. A verdict is re-derived from the record alone,
    with no `Seen` rebuilt, and the record round-trips through JSON (`epistemetry.stats.records`): a run's decisions are
    its ledger. It holds the judgement whole rather than its fields, so a field a judgement gains reaches every
    ledger."""

    at: int
    arm_units: tuple[int, ...]
    live: frozenset[int]
    judgement: Judgement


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


def _seen(design: Design, order: np.ndarray, reach: Sequence[int], n: int, live: frozenset[int]) -> Seen:
    """What a policy is shown: arm j's first `reach[j]` units of `order`, the base's first `n`, nothing more."""
    return Seen(arms=tuple(Prefix(units=order[:m].copy(), outcomes=design.outcomes[order[:m], j],
                                  costs=design.costs[order[:m], j]) for j, m in enumerate(reach)),
                base=order[:n].copy(), base_costs=design.base_costs[order[:n]], live=live,
                upcoming=order[n:].copy(), covariates=design.covariates)


def _vetoed(design: Design, order: np.ndarray, j: int, drop: DropRule) -> int | None:
    """The drop rule's call on arm j over the units of `order`, the first unit with a verdict deciding."""
    for i in order:
        call = drop.verdict(design.outcomes[i, j])
        if call is not None:
            return call
    return None


def _overruled(calls: np.ndarray, vetoed: Mapping[int, int]) -> np.ndarray:
    """`calls` (one row per arm) with each vetoed arm's row set to the drop rule's call."""
    out = np.array(calls, dtype=np.result_type(calls, *vetoed.values()))
    for j, call in vetoed.items():
        out[j] = call
    return out


def _rows(calls: np.ndarray, k: int, *, of: str) -> np.ndarray:
    """`calls` as the policy returned them, refused unless one row per arm."""
    calls = np.asarray(calls)
    if calls.ndim != 2 or calls.shape[0] != k:
        raise ValueError(f"{of} must be one row per arm, (k, m) with k = {k} (a (k, 1) array for one call an arm), "
                         f"got shape {calls.shape}")
    return calls


@dataclass(frozen=True, eq=False, kw_only=True)
class Truth(ByValue):
    """What a replay's runs are scored against: the calls a policy makes on the whole design (`calls`, one row per
    arm), the drop rule's where it drops an arm, as it would in a run, and that drop rule (`drop`), which every run
    scored against this truth applies, so no run can be scored against a truth made under another rule. Computed once
    (`Truth.of`) and passed to every replay compared on it, it is the same truth for every policy by construction.
    Compared by value, so a guard that several policies share one truth is `==` (`ByValue`)."""

    calls: np.ndarray
    drop: DropRule

    @classmethod
    def of(cls, design: Design, policy: Policy, *, seed: tuple[int, ...], drop: DropRule) -> Truth:
        """`policy`'s calls on the whole of `design`, drawn from `stream(seed, TRUTH)`, under the drop rule `drop`."""
        u, k = design.costs.shape
        every = np.arange(u)
        vetoed = {j: c for j in range(k) if (c := _vetoed(design, every, j, drop)) is not None}
        calls = policy.calls(_seen(design, every, [u] * k, u, frozenset(range(k))), rng=stream(seed, TRUTH))
        return cls(calls=_overruled(_rows(calls, k, of="the truth's calls"), vetoed), drop=drop)


def replay(design: Design, policy: Policy, *, orders: Sequence[Order], truth: Truth, scoring: Scoring) -> Replay:
    """`policy` over each order of `design`'s units, the truth's drop rule dropping an arm at once on a unit whatever
    the step, its calls scored against `truth` (`Truth.of`) by `scoring`. Each run's draws are keyed by its order's
    seed and their place (`stream`), so every policy replayed on the same orders sees the same random numbers."""
    u, k = design.costs.shape
    if not orders:
        raise ValueError("replay needs at least one order")
    missing = sorted(policy.covariates - set(design.covariates))
    if missing:
        raise ValueError(f"the policy reads the covariates {missing}, which the design lacks (it has "
                         f"{sorted(design.covariates)})")
    if truth.calls.ndim != 2 or truth.calls.shape[0] != k:
        raise ValueError(f"the truth must be one row per arm, (k, m) with k = {k}; got shape {truth.calls.shape}")
    drop = truth.drop
    runs = []
    for o in orders:
        order = np.asarray(o.units, dtype=int)
        if sorted(o.units) != list(range(u)):
            raise ValueError(f"an order must be a permutation of the {u} units")
        n, reach, live = 0, [0] * k, frozenset(range(k))
        vetoed: dict[int, int] = {}
        decisions: list[Decision] = []
        while live and n < u:
            judged = policy.next(_seen(design, order, reach, n, live), rng=stream(o.seed, NEXT, len(decisions)))
            if not set(judged.rules) <= live:
                raise ValueError(f"a judgement names live arms only; {sorted(set(judged.rules) - live)} are not live")
            step = judged.step
            decisions.append(Decision(at=n, arm_units=tuple(reach), live=live, judgement=judged))
            if not step.arms:
                break
            if not step.arms <= live:
                raise ValueError(f"a step names live arms only; {sorted(step.arms - live)} are not live")
            if step.units > u - n:
                raise ValueError(f"a step observes at most the {u - n} units left; got {step.units}")
            live = step.arms
            for i in order[n:n + step.units]:
                for j in sorted(live):
                    reach[j] += 1
                    call = drop.verdict(design.outcomes[i, j])
                    if call is not None:
                        vetoed[j] = call
                        live = live - {j}
                n += 1
                if not live:
                    break
        calls = _overruled(_rows(policy.calls(_seen(design, order, reach, n, live), rng=stream(o.seed, CALLS)), k,
                                 of="a run's calls"), vetoed)
        if calls.shape != truth.calls.shape:
            raise ValueError(f"a run's calls {calls.shape} and the truth {truth.calls.shape} must have one shape")
        wrong, asks = scoring.score(calls, truth.calls)
        cost = (sum(float(design.costs[order[:m], j].sum()) for j, m in enumerate(reach))
                + float(design.base_costs[order[:n]].sum()))
        runs.append(Run(order=o, units=n, arm_units=tuple(reach), cost=cost, calls=calls, wrong=wrong, asks=asks,
                        vetoed=frozenset(vetoed), decisions=tuple(decisions)))
    return Replay(truth=truth, total_cost=float(design.costs.sum()) + float(design.base_costs.sum()),
                  runs=tuple(runs))


class BeliefOf(Protocol):
    def of(self, seen: Float[np.ndarray, "n c"], *, population: int) -> Belief[int]:
        """The belief over one arm's population means (of its outcome columns) given the units it observed, its
        actions numbers of units."""
        ...


@dataclass(frozen=True, kw_only=True)
class Bootstrap(Recordable, namespace="epistemetry"):
    """The finite-population Bayesian bootstrap (`epistemetry.stats.urn.FinitePopulation`)."""

    def of(self, seen: Float[np.ndarray, "n c"], *, population: int) -> FinitePopulation:
        return FinitePopulation(population=population, observed=seen)


class CostModel(Protocol):
    """What observing units is expected to cost: configuration, reading what it needs per unit off `Seen` (the units
    each arm observed and what each cost it, and the design's covariates on every unit), so it holds no data and
    records as configuration."""

    @property
    def covariates(self) -> frozenset[str]:
        """The design's covariates it reads."""
        ...

    def predict(self, seen: Seen, *, arm: int, upcoming: Int[np.ndarray, "h"]) -> float:
        """What observing arm `arm` on the `upcoming` units (their ids, in order) is expected to cost."""
        ...

    def predict_base(self, seen: Seen, *, upcoming: Int[np.ndarray, "h"]) -> float:
        """The same for the shared base."""
        ...


@dataclass(frozen=True, kw_only=True)
class MeanSoFar(Recordable, namespace="epistemetry"):
    """Each upcoming unit costs the mean of the units seen, for each arm and for the base."""

    @property
    def covariates(self) -> frozenset[str]:
        return frozenset()

    def predict(self, seen: Seen, *, arm: int, upcoming: Int[np.ndarray, "h"]) -> float:
        return self._mean(seen.arms[arm].costs, upcoming)

    def predict_base(self, seen: Seen, *, upcoming: Int[np.ndarray, "h"]) -> float:
        return self._mean(seen.base_costs, upcoming)

    @staticmethod
    def _mean(seen_costs: np.ndarray, upcoming: np.ndarray) -> float:
        if not len(seen_costs):
            raise ValueError("MeanSoFar predicts from the units seen, and none are")
        return float(np.mean(seen_costs) * len(upcoming))


@dataclass(frozen=True, kw_only=True)
class ProportionalTo(Recordable, namespace="epistemetry"):
    """Each upcoming unit costs its `covariate` times the ratio of the costs observed to the covariate on the units
    observed, for each arm and for the base: a cost proportional to a size known for every unit before any is run
    (GeoffChurch/reblock's: an arm's GPU-seconds on a block against the base's on it)."""

    covariate: str

    @property
    def covariates(self) -> frozenset[str]:
        return frozenset({self.covariate})

    def predict(self, seen: Seen, *, arm: int, upcoming: Int[np.ndarray, "h"]) -> float:
        mine = seen.arms[arm]
        return self._scaled(seen, mine.units, mine.costs, upcoming)

    def predict_base(self, seen: Seen, *, upcoming: Int[np.ndarray, "h"]) -> float:
        return self._scaled(seen, seen.base, seen.base_costs, upcoming)

    def _scaled(self, seen: Seen, units: np.ndarray, costs: np.ndarray, upcoming: np.ndarray) -> float:
        size = seen.covariates[self.covariate]
        if size.ndim != 1:
            raise ValueError(f"covariate {self.covariate!r} must be one number per unit, got shape {size.shape}")
        observed = float(size[units].sum())
        if not observed > 0.0:
            raise ValueError(f"ProportionalTo predicts from the units seen, whose {self.covariate!r} sums to "
                             f"{observed}")
        return float(costs.sum()) / observed * float(size[upcoming].sum())


class TargetOf(Protocol):
    def of(self, seen: Seen, *, arm: int) -> PricedTarget:
        """The target arm `arm` is valued, priced and called by at this decision, given what has been paid for (each
        arm's own price, say, computed from its prefix)."""
        ...


@dataclass(frozen=True, kw_only=True)
class SameTarget(Recordable, namespace="epistemetry"):
    """One target for every arm at every decision."""

    target: PricedTarget

    def of(self, seen: Seen, *, arm: int) -> PricedTarget:
        return self.target


@dataclass(frozen=True, eq=False, kw_only=True)
class _Valued:
    """One arm's valuation at a decision: its horizons, each one's value at the arm's own predicted cost (a value does
    not depend on what it costs, so the base can be priced in later without valuing again), the draws its stop reads,
    and the price of the target it was valued by. Not comparable with `==`: it holds an array."""

    horizons: tuple[int, ...]
    valuations: tuple[Valuation, ...]
    draws: Float[np.ndarray, "d p"]
    price: float


@dataclass(frozen=True, kw_only=True)
class _Take:
    """One arm's take at a decision: the units it observes before deciding again (0: its rule is met), and the reading
    that decided it."""

    units: int
    reading: Recorded


@dataclass(frozen=True, kw_only=True)
class ValueOfMoreUnits(Recordable, namespace="epistemetry"):
    """Observe `floor` units on every arm, then, for each live arm, while `stop` is not met: value observing it on the
    next h units for every horizon h (`kg_star` over `horizons`, each capped at the units left) on `belief` of its
    own prefix, at its marginal cost (`CostModel`), and go on with the arms whose rule is not met, each for at most
    `step` units of its best horizon's; the step is the shortest of those, and every arm decides again after it. An
    arm whose rule is met is dropped. The base costs no arm's continuation anything while another arm goes on, and an
    arm that would go on alone pays for it: it is priced again with the base (its values unchanged) and decides
    again.

    `target` gives each arm its target at each decision (`TargetOf`), one arm's: its risk on draws of `functionals`
    (rows over one arm's outcome columns) is that arm's term of the screen's risk, which is their sum. The calls are
    each arm's decision by its target chosen from what was seen last, on `draws` joint draws from the belief of that
    arm's prefix; `stop` reads every horizon's valuation, those draws and the arm's target's price. A target is asked
    for past the floor, and for the calls; the rule, past the floor only.

    `step` is how far the policy commits before deciding again. Value of information is not concave in the units, so
    the best horizon is often a long one, the rest of the design included; run whole, it commits to all of it on one
    valuation. `step = 1` is KG*'s standard policy (value by horizons, measure one unit), and a step at least the
    longest horizon runs each chosen horizon whole.

    `functionals` is a small matrix, p rows over the c outcome columns, usually the identity: it maps an arm's columns
    to what its target reads, so it is the problem's layout, not the target's (the same target reads differently laid
    out designs through different functionals). It is a tuple of rows so the policy holds no data: with every Strategy
    recordable, the policy records and revives as itself, compares by value, and its record is a run's identity."""

    belief: BeliefOf
    functionals: tuple[tuple[float, ...], ...]
    target: TargetOf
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
        widths = {len(row) for row in self.functionals}
        if (not self.functionals or widths == {0} or len(widths) != 1
                or not all(math.isfinite(x) for row in self.functionals for x in row)):
            raise ValueError(f"functionals must be a non-empty rectangular matrix of finite numbers (rows over the "
                             f"outcome columns), got {self.functionals}")
        if self.floor < 1:
            raise ValueError(f"floor must be at least 1 (a belief needs a unit seen), got {self.floor}")
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError(f"horizons must be positive numbers of units, got {self.horizons}")
        if self.step < 1:
            raise ValueError(f"step must be at least one unit, got {self.step}")

    @property
    def covariates(self) -> frozenset[str]:
        return self.cost.covariates

    @property
    def _matrix(self) -> Float[np.ndarray, "p c"]:
        return np.asarray(self.functionals, dtype=float)

    def next(self, seen: Seen, *, rng: np.random.Generator) -> Judgement:
        live, left, n = sorted(seen.live), len(seen.upcoming), len(seen.base)
        if left == 0 or not live:
            return Judgement.unjudged(STOP)
        if n < self.floor:
            return Judgement.unjudged(Step(units=min(self.floor - n, left), arms=frozenset(live)))
        valued = {j: self._value(seen, j, self.target.of(seen, arm=j), rng=rng) for j in live}
        rules = {j: self.stop for j in live}
        if len(live) == 1:
            takes = {live[0]: self._take(valued[live[0]], rules[live[0]],
                                         extra=self._base(seen, valued[live[0]]))}
        else:
            takes = {j: self._take(v, rules[j], extra=np.zeros(len(v.horizons))) for j, v in valued.items()}
            going = [j for j in live if takes[j].units]
            if len(going) == 1:
                # It alone would pay for the base: this reading, not the one without the base, decides its take.
                takes[going[0]] = self._take(valued[going[0]], rules[going[0]],
                                             extra=self._base(seen, valued[going[0]]))
        go = {j: t.units for j, t in takes.items() if t.units}
        step = Step(units=min(go.values()), arms=frozenset(go)) if go else STOP
        return Judgement(step=step, rules=rules, readings={j: t.reading for j, t in takes.items()})

    def _value(self, seen: Seen, arm: int, target: PricedTarget, *, rng: np.random.Generator) -> _Valued:
        """Arm `arm`'s value of each horizon by its `target`, on the belief of its own prefix, at its own predicted
        cost."""
        mine = seen.arms[arm]
        horizons = tuple(sorted({min(h, len(seen.upcoming)) for h in self.horizons}))
        b = self.belief.of(mine.outcomes, population=seen.population)
        acts = [Action(label=f"+{h}", take=h, cost=self.cost.predict(seen, arm=arm, upcoming=seen.upcoming[:h]))
                for h in horizons]
        _, vals = kg_star(b, self._matrix, target, acts, rng=rng, outer=self.outer, inner=self.inner,
                          blocks=self.blocks)
        return _Valued(horizons=horizons, valuations=tuple(vals),
                       draws=b.draw(self._matrix, rng, draws=self.draws), price=target.price)

    def _base(self, seen: Seen, valued: _Valued) -> np.ndarray:
        """The base's predicted cost over each of `valued`'s horizons."""
        return np.array([self.cost.predict_base(seen, upcoming=seen.upcoming[:h]) for h in valued.horizons])

    def _take(self, valued: _Valued, rule: StopRule, *, extra: np.ndarray) -> _Take:
        """The units an arm observes before deciding again, its horizons costing `extra` more each, or 0 when its
        `rule` is met, with the reading that decided it."""
        vals = tuple(Valuation(label=v.label, value=v.value, se=v.se, cost=v.cost + float(x))
                     for v, x in zip(valued.valuations, extra, strict=True))
        evidence = Evidence(valuations=vals, level=math.nan, level_se=math.nan, price=valued.price,
                            draws=valued.draws)
        reading = recorded(rule.reading(evidence))
        if rule.met_reading(reading):
            return _Take(units=0, reading=reading)
        return _Take(units=min(self.step, valued.horizons[best_per_cost(vals)]), reading=reading)

    def calls(self, seen: Seen, *, rng: np.random.Generator) -> np.ndarray:
        return np.stack([np.asarray(self.target.of(seen, arm=j).decide(
                             self.belief.of(a.outcomes, population=seen.population)
                             .draw(self._matrix, rng, draws=self.draws)))
                         for j, a in enumerate(seen.arms)])
