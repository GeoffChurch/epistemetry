"""A screen: a policy run over a population of units in one order, live as units arrive or replayed over a finished
design, by one loop (`advance`).

A screen asks a question of each of its arms against one base (adopt the arm, keep the base, or ask the owner) and
observes the population's units in a fixed order, each arm a prefix of it. `advance` is a pure function of the
screen's configuration (`Screen`: the policy, the drop rule and a seed), the decisions it has already made (its
ledger) and what has arrived (`Arrived`): it carries the loop on as far as the data allow and returns the units it
needs next (`Running`) or its calls (`Stopped`), both recordable, so a live screen's ledger round-trips through JSON.
`epistemetry.design.replay.replay` is `advance` called on a finished design, so a live screen and its replay are one
loop and cannot fork, as `StopRule.met_reading` makes a live rule's verdict and its replay one. Every draw is keyed by
the seed and the draw's place (`stream`): decision k's from `NEXT, k`, the calls' from `CALLS`. No generator is
carried between draws, so decision k's numbers do not depend on what earlier decisions drew, a screen resumed in
another process from its ledger draws what it would have drawn in one, and continuing from any prefix of a ledger
gives what starting afresh gives. The ledger's decisions are kept as they were made: a decision the data place
elsewhere is refused rather than recomputed, so a change shipped between two waves cannot rewrite the decisions that
chose the earlier waves.

EACH ARM STOPS ON ITS OWN. A screen of several arms against one base asks a question of each arm, and an arm whose
answer is settled should stop costing while the others go on: charged every arm for every unit, GeoffChurch/reblock's
many-arm screens mostly ran every arm to the end. So the screen tracks each arm:
- ARMS ON PREFIXES OF THE ONE ORDER. A step names the live arms that observe the next units, and a live arm left out
  is dropped for good, so the live arms always share one prefix and a dropped arm's prefix stops where it was dropped.
  A policy is shown each arm's prefix and nothing past it (`Arrived.seen`): an arm that stops costing must also stop
  being seen, or a policy could read an outcome it did not pay for (a cost mask alone is that trap). An arm's prefix
  that has arrived past what the screen asked for (a parallel wave that overran a stop) is never read. Its calls are
  made per arm, from what that arm saw.
- COSTS PER (UNIT, ARM), AND THE BASE'S ONCE. Observing arm j on a unit has its own cost, and the base every live arm
  is measured against is charged on every unit any arm observes (zero where its runs exist already); a policy valuing
  an arm's continuation charges it the cost that continuation adds: the base only to the last live arm (the marginal
  cost).
- A DROP RULE BESIDE THE POLICY. A unit can drop an arm at once on what it shows, whatever the policy would decide:
  seqscreen's collapse veto (`VetoBelow`), or `NoVeto`. It is the screen's (`Screen.drop`), applied live and replayed
  alike, a step's units taken one at a time so a veto mid-step stops the arm there. (A live screen that runs a whole
  step as one parallel wave pays for the units past a veto; only its cost differs, GeoffChurch/epistemetry#10.)

`ValueOfMoreUnits` is the decision layer's own policy, and recordable configuration: after a floor of units, for each
live arm it values observing that arm on the next h units for each horizon h (KG*, `kg_star`) on a belief from that
arm's own prefix, at the marginal cost its `CostModel` predicts (from `Seen`, the design's per-unit covariates
included). An arm goes on while the rule, read over every horizon's valuation, is not met (the reading recorded is the
one that decided: for an arm that would go on alone, the one priced with the base), and every arm observes at most
`step` units before deciding again. EACH ARM HAS ITS OWN TARGET, chosen at each decision from what has been paid for
(`TargetOf`; `SameTarget` is one target for all): one price for every arm cannot say what each arm's call is worth
(GeoffChurch/reblock prices a 0-1 call by the arm's own stake), and a price computed from the data seen would otherwise
mean a new policy at every decision. The arm's valuations, the price its rule compares a value per cost against
(`epistemetry.design.decide.PricedTarget.price`, carried to it in the evidence) and its call all come from that
target, so a per-arm price needs no rule of its own and no rule can hold a price that disagrees with the target its
values are of. A settled arm's value is near zero, so it stops by itself: there is no confidence threshold. This needs
the target's risk to be the sum of the arms' own terms, and that is how it is stated rather than assumed: each arm's
target is ONE arm's, applied to that arm's draws alone. A decision whose risk does not decompose over arms (the best of
several variants) is a one-arm screen whose outcome columns are the variants, observed together. Its belief is a
Strategy (`BeliefOf`): `Bootstrap` is the finite-population Bayesian bootstrap (`epistemetry.stats.urn`), which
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
    (`Arrived.covariates`: known before any unit is observed, so a cost model reads them on the units to come).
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
        """The covariates it reads: a screen refuses data without them before anything is valued."""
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


@dataclass(frozen=True, kw_only=True)
class Decision(Recordable, namespace="epistemetry"):
    """One decision of a screen: the units of the order seen when it was made (the base's), each arm's prefix of the
    order then (its length: arm j had observed the order's first `arm_units[j]` units, a dropped arm's prefix ending
    where it was dropped), the arms live then, and the policy's `Judgement`: the step it took (`STOP` included) and,
    for each arm a rule judged, the rule and the reading that decided its take. A verdict is re-derived from the record
    alone, with no `Seen` rebuilt, and the record round-trips through JSON (`epistemetry.stats.records`): a screen's
    decisions are its ledger. It holds the judgement whole rather than its fields, so a field a judgement gains
    reaches every ledger."""

    at: int
    arm_units: tuple[int, ...]
    live: frozenset[int]
    judgement: Judgement


@dataclass(frozen=True, eq=False, kw_only=True)
class Arrived(ByValue):
    """What a screen has observed of its population, and what is known of every unit before it is observed: the
    population's unit ids in the screen's order (a permutation of 0..u-1), each arm's prefix of that order (its units,
    outcomes and costs), the base's cost on the longest prefix, and every unit's covariates, indexed by unit id. An
    arm's prefix may run past what the screen asked for (a wave run in parallel overran a stop): the screen reads only
    what it needs. A finished design is every arm's whole prefix (`epistemetry.design.replay.Design.arrived`). Compared
    by value (`ByValue`)."""

    order: Int[np.ndarray, "u"]
    arms: tuple[Prefix, ...]
    base_costs: Float[np.ndarray, "n"]
    covariates: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        u = len(self.order)
        if sorted(self.order.tolist()) != list(range(u)):
            raise ValueError(f"an order is a permutation of the population's {u} unit ids")
        if not self.arms:
            raise ValueError("a screen has at least one arm")
        columns = {a.outcomes.shape[1:] for a in self.arms}
        if len(columns) != 1:
            raise ValueError(f"every arm has the same outcome columns, got {sorted(columns)}")
        for j, a in enumerate(self.arms):
            m = len(a.units)
            if not np.array_equal(a.units, self.order[:m]):
                raise ValueError(f"arm {j}'s units must be a prefix of the order")
            if a.outcomes.shape[0] != m or a.costs.shape != (m,):
                raise ValueError(f"arm {j} has one outcome row and one cost per unit: {m} units, outcomes "
                                 f"{a.outcomes.shape}, costs {a.costs.shape}")
            if not (np.all(np.isfinite(a.outcomes)) and np.all(np.isfinite(a.costs) & (a.costs > 0))):
                raise ValueError(f"arm {j}'s outcomes must be finite and its costs positive and finite")
        if len(self.base_costs) != max(len(a.units) for a in self.arms):
            raise ValueError(f"the base's costs cover the longest prefix: {len(self.base_costs)} costs for "
                             f"{max(len(a.units) for a in self.arms)} units")
        for name, values in self.covariates.items():
            if values.shape[:1] != (u,) or not np.all(np.isfinite(values)):
                raise ValueError(f"covariate {name!r} must be finite, one value per unit along its first axis: shape "
                                 f"{values.shape} for {u} units")

    def seen(self, *, reach: Sequence[int], n: int, live: frozenset[int]) -> Seen:
        """What a policy is shown: arm j's first `reach[j]` units, the base's first `n`, nothing more."""
        return Seen(arms=tuple(Prefix(units=a.units[:m], outcomes=a.outcomes[:m], costs=a.costs[:m])
                               for a, m in zip(self.arms, reach, strict=True)),
                    base=self.order[:n].copy(), base_costs=self.base_costs[:n], live=live,
                    upcoming=self.order[n:].copy(), covariates=self.covariates)


@dataclass(frozen=True, kw_only=True)
class Screen(Recordable, namespace="epistemetry"):
    """A screen's configuration, and its identity: the policy, the drop rule it runs under, and the seed every draw
    is keyed by (`stream`). Its record is a run's identity when its policy and drop rule record."""

    policy: Policy
    drop: DropRule
    seed: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.seed or any(w < 0 for w in self.seed):
            raise ValueError(f"a seed is one or more non-negative integers, got {self.seed}")


@dataclass(frozen=True, kw_only=True)
class Running(Recordable, namespace="epistemetry"):
    """A screen waiting for units: its decisions so far, and the unit ids each arm needs next, in order (the rest of
    its step). A consumer runs them and calls `advance` again, `decisions` as its ledger."""

    decisions: tuple[Decision, ...]
    want: Mapping[int, tuple[int, ...]]


@dataclass(frozen=True, kw_only=True)
class Stopped(Recordable, namespace="epistemetry"):
    """A screen that has made its calls: its decisions, each arm's prefix at the stop, the arms the drop rule dropped
    with its call, and the calls, one row per arm (the drop rule's on a vetoed arm). Why an arm stopped is read off
    the record: vetoed (in `vetoed`), its rule met (its last judgement), or the order run out (its prefix the whole
    order)."""

    decisions: tuple[Decision, ...]
    arm_units: tuple[int, ...]
    vetoed: Mapping[int, int]
    calls: tuple[tuple[int, ...], ...]


def advance(screen: Screen, *, ledger: tuple[Decision, ...], arrived: Arrived) -> Running | Stopped:
    """The screen after `arrived`: the decisions in `ledger` kept as they were made, then the loop carried on as far as
    `arrived` allows, to the next units it needs (`Running`) or to its calls (`Stopped`). A pure function of its
    arguments: decision k draws from `stream(screen.seed, NEXT, k)` and the calls from `stream(screen.seed, CALLS)`,
    so continuing from any prefix of a screen's ledger gives what starting afresh gives.

    The loop walks the order. At each decision point it takes the ledger's next decision, refused unless it was made
    at this point (its units, each arm's prefix and the live arms), or asks the policy for one. It then takes the
    step's units one at a time for each of its arms, the drop rule dropping an arm at its first verdict, its prefix
    ending there. It stops when the step is `STOP`, no arm is live, or every unit is observed."""
    policy, drop = screen.policy, screen.drop
    missing = sorted(policy.covariates - set(arrived.covariates))
    if missing:
        raise ValueError(f"the policy reads the covariates {missing}, which the screen lacks (it has "
                         f"{sorted(arrived.covariates)})")
    order, u, k = arrived.order, len(arrived.order), len(arrived.arms)
    n, reach, live = 0, [0] * k, frozenset(range(k))
    vetoed: dict[int, int] = {}
    decisions: list[Decision] = []
    while live and n < u:
        if len(decisions) < len(ledger):
            d = ledger[len(decisions)]
            if (d.at, d.arm_units, d.live) != (n, tuple(reach), live):
                raise ValueError(f"the ledger's decision {len(decisions)} was made at {d.at} units, prefixes "
                                 f"{d.arm_units}, arms {sorted(d.live)} live, where these data put it at {n}, "
                                 f"{tuple(reach)}, {sorted(live)}: the ledger is not this screen's")
        else:
            judged = policy.next(arrived.seen(reach=reach, n=n, live=live),
                                 rng=stream(screen.seed, NEXT, len(decisions)))
            if not set(judged.rules) <= live:
                raise ValueError(f"a judgement names live arms only; {sorted(set(judged.rules) - live)} are not live")
            d = Decision(at=n, arm_units=tuple(reach), live=live, judgement=judged)
        decisions.append(d)
        step = d.judgement.step
        if not step.arms:
            break
        if not step.arms <= live:
            raise ValueError(f"a step names live arms only; {sorted(step.arms - live)} are not live")
        if step.units > u - n:
            raise ValueError(f"a step observes at most the {u - n} units left; got {step.units}")
        live = step.arms
        end = d.at + step.units
        while n < end and live:
            if any(reach[j] >= len(arrived.arms[j].units) for j in live):
                return Running(decisions=tuple(decisions),
                               want={j: tuple(int(i) for i in order[reach[j]:end]) for j in sorted(live)})
            for j in sorted(live):
                call = drop.verdict(arrived.arms[j].outcomes[reach[j]])
                reach[j] += 1
                if call is not None:
                    vetoed[j] = call
                    live = live - {j}
            n += 1
    if len(decisions) < len(ledger):
        raise ValueError(f"the ledger holds {len(ledger)} decisions where these data stop after {len(decisions)}: the "
                         f"ledger is not this screen's")
    calls = as_calls(policy.calls(arrived.seen(reach=reach, n=n, live=live), rng=stream(screen.seed, CALLS)), arms=k,
                     vetoed=vetoed)
    return Stopped(decisions=tuple(decisions), arm_units=tuple(reach), vetoed=vetoed, calls=calls)


def as_calls(calls: np.ndarray, *, arms: int, vetoed: Mapping[int, int]) -> tuple[tuple[int, ...], ...]:
    """A policy's calls as a record holds them: one row per arm, refused unless (arms, m) (a (k, 1) array for one call
    an arm), each call an integer (a class label or an index; a boolean is 0 or 1), and each vetoed arm's row the drop
    rule's call."""
    calls = np.asarray(calls)
    if calls.ndim != 2 or calls.shape[0] != arms:
        raise ValueError(f"a policy's calls are one row per arm, (k, m) with k = {arms} (a (k, 1) array for one call "
                         f"an arm), got shape {calls.shape}")
    if not np.all(calls == np.round(calls)):
        raise ValueError(f"a call is a class label or an index, an integer; got {calls.tolist()}")
    rows = [tuple(int(x) for x in row) for row in calls]
    for j, c in vetoed.items():
        rows[j] = (c,) * calls.shape[1]
    return tuple(rows)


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
        if mine.outcomes.shape[1] != len(self.functionals[0]):
            raise ValueError(f"the functionals read {len(self.functionals[0])} outcome columns, and the screen's arms "
                             f"have {mine.outcomes.shape[1]}")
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
