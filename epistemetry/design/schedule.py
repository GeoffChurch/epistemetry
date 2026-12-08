"""One scheduling problem: what to run, and how, against every resource it uses.

THE PROBLEM. Value sources (campaigns) state actions; an action is the measurements it takes, the jobs it launches
(`Launch`: a place and a `Use`, named resource quantities held for a run time) and its cost. An action launching
several jobs is a BUNDLE: its value is the source's for all of them together, which is how a value that is not additive
(one unmeasured baseline worth nothing, the four worth the most) is stated. Resource models own disjoint sets of
resource names and answer for them: what is free (`snapshot`), and for one use or a set, whether it fits, what it costs
and when it is expected to start (`quote`, `fits`).

ALTERNATIVES ARE ACTIONS, AND THEIR EQUIVALENCE IS THE BELIEF'S. Two ways to run one
job (a builder at 1 or 8 CPUs, a run on two card models) are two actions, each its own candidate measurement in the
statement's belief. Their outcomes share every latent the run's outcome has (for example a seed's draw, shared
across arms, and the run's own residual, shared only by alternatives of that run) and differ by an independent deviation
of variance tau^2, each candidate's own noise (`FactoredGaussian.noise`). With tau small a second alternative tells
almost nothing once the first is believed, so the solver takes it only when nothing else is worth more: the equivalence
is soft evidence, and the solver rediscovers it at the bottom of the barrel. A SHARED ERROR MUST BE A LATENT, never each
alternative's independent noise: alternatives with independent residuals look like fresh seeds and are valued as such.
tau = 0, which only a typed guarantee licenses, is one measurement both actions name (one take), so once one is believed
the other adds nothing; never two candidates with no deviation, whose second would be conditioned on a predictive
variance of zero. tau is the source's required setting, recorded with its belief, and what sets it is what differs
between the alternatives.

THE PROTOCOLS ARE STRUCTURAL (`typing.Protocol`), so a project implements one without importing epistemetry, and what
crosses between a source, a model and a solver is a plain record (`epistemetry.stats.records`): a `Statement`, a
`Quote`, a `Capacity`.

ONE ROUTE: A STATEMENT CARRIES THE SOURCE'S BELIEF. A source states, for one round, its belief
(`StatedBelief`: any `epistemetry.stats.belief.Belief` over boolean masks of its declared measurements, read through
linear functionals and conditioned by `believe` and `revise`, naming its `Representation` and with a record of its own),
the rows of its decisions (`functionals`), its candidate actions (each a mask of the measurements it takes, whose rows
are the belief's, with its launches and cost), its jobs underway, its priced target and stop rule, and its horizon. A
solver values any action given any others taken from that statement alone, with epistemetry's own valuation, never
calling the source: in process it reads the very belief the source holds (no copy), and across a process boundary the
statement's record, which revives each belief implementation by its type. How the belief is held (dense, factored;
later an approximation or a remote one) is the source's Strategy, and the solver cannot tell them apart.

THE COMPOSITION RULE (`Composition`). An action's price is the sum of its models' prices; it fits when every model it
uses says so; its start is the latest of their starts (never before now), and it arrives when its last launch ends.
That rule is only right for independent models, so two models naming one resource are refused when composed: coupled
resources belong to one model. A model's quote and fit are its own admission rule run as a dry run, never
re-implemented here (`FixedModel`'s are one function, `admits`); the launch check is that rule once more, at launch
(`admit`), where concurrent deciders are serialized, so a launch refused after a fitting quote is an observation of
that model (`Refusal`), and its rate a canary, never a solver error. Each model's quoted start is recorded beside the
start that happened (`StartForecast`), the forecast canary.

THE SOLVER IS A STRATEGY (`Scheduler`), chosen once in configuration. `Decomposed` is today's arrangement made
explicit: each source solves its own subset problem over its actions against the models' quotes, greedily as
`epistemetry.design.decide.greedy_batch` does, and with no price and no delay it picks exactly what `greedy_batch`
picks. A joint solver over every source's statement and an exact one for recorded rounds
(`Exact`) implement the same Protocol later.

THE VALUE OF TIME is computed, not assumed: an offer arriving at T is valued on the statement's belief
with the jobs that land no later than T believed (`Belief.believe`), so a delay costs value only when a related result
lands first; past the source's required horizon it is worth nothing. Lost steering is not modeled.

Time is one unit throughout, the caller's: moments (`at`, `start`, `arrival`, `horizon`) and run times alike.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.design.decide import (Evidence, PricedTarget, StopRule, Valuation, advance, best_per_cost, recorded,
                                       replicated, value)
from epistemetry.stats.belief import Belief, Representation
from epistemetry.stats.records import Recordable

#: The `Statement` record's version. A solver reads statements of its own version only, so sources at different
#: commits and epistemetry versions are solved together exactly when they share it. 2: a statement
#: carries its belief. 3 since 2026-11-01: an action is its take, launches and cost, with no shape menu.
STATEMENT_VERSION = 3


# ---- the problem's records -------------------------------------------------------------------------------------------

def _finite(name: str, x: float) -> None:
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")


def _non_negative(name: str, x: float) -> None:
    if not (math.isfinite(x) and x >= 0.0):
        raise ValueError(f"{name} must be finite and non-negative, got {x}")


@dataclass(frozen=True, kw_only=True)
class Use(Recordable, namespace="epistemetry"):
    """What one job holds while it runs: named resource quantities (`{"cards": 1, "cpus": 8, "gb": 3.4}`), for
    `runtime` in the problem's one unit of time (the caller's)."""

    amounts: Mapping[str, float]
    runtime: float

    def __post_init__(self) -> None:
        _non_negative("runtime", self.runtime)
        for r, q in self.amounts.items():
            _non_negative(f"the amount of {r!r}", q)


@dataclass(frozen=True, kw_only=True)
class Launch(Recordable, namespace="epistemetry"):
    """One job an action launches: its use, at a place (a node; a model whose resources have no place ignores it)."""

    where: str
    use: Use


@dataclass(frozen=True, kw_only=True)
class Quote(Recordable, namespace="epistemetry"):
    """A model's answer for one use: whether it fits now, its price, and its expected start (a moment)."""

    fits: bool
    price: float
    start: float

    def __post_init__(self) -> None:
        _non_negative("a price", self.price)
        _finite("a start", self.start)


@dataclass(frozen=True, kw_only=True)
class Capacity(Recordable, namespace="epistemetry"):
    """What is free for this account, per place and resource, and the moment it was read."""

    at: float
    free: Mapping[str, Mapping[str, float]]

    def __post_init__(self) -> None:
        _finite("a capacity's moment", self.at)


# ---- the protocols ---------------------------------------------------------------------------------------------------

class ResourceModel(Protocol):
    """A market, a budget, a quota: what an action costs and whether it fits, for the resources it owns."""

    def resources(self) -> frozenset[str]:
        """The names it owns; two models naming one resource are refused when composed."""
        ...

    def snapshot(self) -> Capacity:
        """What is free for this account now, with the moment it was read."""
        ...

    def quote(self, use: Use, *, where: str) -> Quote:
        """For one use of its resources at a place: whether it fits now, its price, its expected start. Its own
        admission rule run as a dry run."""
        ...

    def fits(self, uses: Mapping[str, Sequence[Use]]) -> bool:
        """Whether a set of uses, by place, fits now together (fitting is not additive): the same admission rule."""
        ...


def admits(capacity: Capacity, uses: Mapping[str, Sequence[Use]]) -> bool:
    """`FixedModel`'s admission rule, the one function its quote, its fit and a launch check all evaluate: every
    place's uses, summed per resource, within what is free there."""
    for where, at in uses.items():
        if where not in capacity.free:
            raise ValueError(f"no capacity is stated at {where!r}; the places are {sorted(capacity.free)}")
        free = capacity.free[where]
        held: dict[str, float] = {}
        for u in at:
            for r, q in u.amounts.items():
                if r not in free:
                    raise ValueError(f"{r!r} is not a resource of this capacity, whose resources at {where!r} are "
                                     f"{sorted(free)}")
                held[r] = held.get(r, 0.0) + q
        if any(q > free[r] for r, q in held.items()):
            return False
    return True


@dataclass(frozen=True, kw_only=True)
class FixedModel(Recordable, namespace="epistemetry"):
    """A resource model whose capacity, prices and start forecasts are given: for tests and replays. A price is per
    unit of a resource per unit of run time. A use that does not fit now is expected to start at its place's `later`
    moment. Its quote and fit are `admits` on its capacity; a launch check against it after the cluster moved is a
    `FixedModel` with the capacity that is free then."""

    owned: frozenset[str]
    capacity: Capacity
    prices: Mapping[str, float]
    later: Mapping[str, float]

    def __post_init__(self) -> None:
        if set(self.prices) != set(self.owned):
            raise ValueError(f"prices must name exactly the owned resources {sorted(self.owned)}, got "
                             f"{sorted(self.prices)}")
        for r, p in self.prices.items():
            _non_negative(f"the price of {r!r}", p)
        if set(self.later) != set(self.capacity.free):
            raise ValueError(f"later must give a start for exactly the places {sorted(self.capacity.free)}, got "
                             f"{sorted(self.later)}")
        for where, free in self.capacity.free.items():
            if set(free) != set(self.owned):
                raise ValueError(f"the free capacity at {where!r} must name exactly the owned resources "
                                 f"{sorted(self.owned)}, got {sorted(free)}")

    def resources(self) -> frozenset[str]:
        return self.owned

    def snapshot(self) -> Capacity:
        return self.capacity

    def quote(self, use: Use, *, where: str) -> Quote:
        unowned = sorted(set(use.amounts) - self.owned)
        if unowned:
            raise ValueError(f"{unowned} are not this model's resources, which are {sorted(self.owned)}")
        fits = admits(self.capacity, {where: (use,)})
        price = sum(self.prices[r] * q * use.runtime for r, q in use.amounts.items())
        return Quote(fits=fits, price=price, start=self.capacity.at if fits else self.later[where])

    def fits(self, uses: Mapping[str, Sequence[Use]]) -> bool:
        return admits(self.capacity, uses)


# ---- the composition rule ----------------------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Quoted:
    """An action's composed quote: whether every model fits it now, the sum of their prices, its start (the latest of
    theirs, never before now), its arrival (when its last launch ends), and each launch's quotes by model."""

    fits: bool
    price: float
    start: float
    arrival: float
    quotes: tuple[Mapping[str, Quote], ...]


@dataclass(frozen=True, kw_only=True)
class Composition:
    """The resource models of a solver, by the names configuration gives them (an open set, resolved once where the
    solver is built). Two models owning one resource are refused here."""

    models: Mapping[str, ResourceModel]

    def __post_init__(self) -> None:
        self._owners()

    def _owners(self) -> dict[str, str]:
        owner: dict[str, str] = {}
        for name, m in self.models.items():
            for r in sorted(m.resources()):
                if r in owner:
                    raise ValueError(f"{r!r} is owned by two models, {owner[r]!r} and {name!r}: resources whose fit "
                                     f"is one question belong to one model")
                owner[r] = name
        return owner

    def _split(self, use: Use, owner: Mapping[str, str]) -> dict[str, Use]:
        """`use`'s part for each model it touches."""
        unowned = sorted(set(use.amounts) - set(owner))
        if unowned:
            raise ValueError(f"no model owns {unowned}; the models own {sorted(owner)}")
        parts: dict[str, dict[str, float]] = {}
        for r, q in use.amounts.items():
            parts.setdefault(owner[r], {})[r] = q
        return {name: Use(amounts=a, runtime=use.runtime) for name, a in parts.items()}

    def quote(self, launches: Sequence[Launch], *, now: float) -> Quoted:
        """The composed quote of an action's launches."""
        owner = self._owners()
        quotes = tuple({name: self.models[name].quote(part, where=launch.where)
                        for name, part in self._split(launch.use, owner).items()} for launch in launches)
        starts = [max([now, *(q.start for q in qs.values())]) for qs in quotes]
        return Quoted(fits=all(q.fits for qs in quotes for q in qs.values()),
                      price=sum(q.price for qs in quotes for q in qs.values()), start=max(starts),
                      arrival=max(s + launch.use.runtime for s, launch in zip(starts, launches, strict=True)),
                      quotes=quotes)

    def refusing(self, launches: Sequence[Launch]) -> tuple[str, ...]:
        """The models that refuse these launches together, by name, sorted."""
        owner = self._owners()
        by_model: dict[str, dict[str, list[Use]]] = {}
        for launch in launches:
            for name, part in self._split(launch.use, owner).items():
                by_model.setdefault(name, {}).setdefault(launch.where, []).append(part)
        return tuple(sorted(name for name, uses in by_model.items() if not self.models[name].fits(uses)))

    def fits(self, launches: Sequence[Launch]) -> bool:
        """Whether every model fits these launches together."""
        return not self.refusing(launches)


# ---- what a source states ------------------------------------------------------------------------------------------

class StatedBelief(Belief[np.ndarray], Protocol):
    """A statement's belief: a `Belief` whose actions are boolean masks of its declared measurements,
    read through linear functionals (`moments`, `draw`) and conditioned (`believe`, as if a measurement were taken at
    its predictive mean: the redundancy between picks and the value of time are both that; `revise`, the
    preposterior), which names how it is held and has a record of its own, revived by type. The implementations:
    `epistemetry.stats.belief.LinearGaussian` (dense) and `FactoredGaussian` (a latent belief and each candidate's
    loadings)."""

    def representation(self) -> Representation:
        """How it is held: its kind, whether it is exact, its settings."""
        ...

    def record(self) -> dict[str, object]:
        """Its record (`epistemetry.stats.records`), whose type names the implementation."""
        ...


@dataclass(frozen=True, eq=False, kw_only=True)
class Action(ByValue, Recordable, namespace="epistemetry"):
    """A candidate action of a statement: `take`, the measurements it adds (a boolean mask over its belief's declared
    measurements, whose rows are the belief's), the jobs it launches, and its `cost` in the source's own cost unit
    (what the source charges itself, a GPU-second say; under `Decomposed` a model's price is added to it). A bundle is
    an action whose take covers several jobs and which launches them all. Another way to run the same job is another
    action, its equivalence to this one stated in the belief (the module's doc)."""

    label: str
    take: np.ndarray
    cost: float
    launches: tuple[Launch, ...]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cost) and self.cost > 0.0):
            raise ValueError(f"the cost of action {self.label!r} must be positive and finite, got {self.cost}")
        if not self.launches:
            raise ValueError(f"action {self.label!r} must launch at least one job")


@dataclass(frozen=True, eq=False, kw_only=True)
class Underway(ByValue, Recordable, namespace="epistemetry"):
    """A job of the source's already running (or granted) and not yet measured: `take` in its belief's terms, and the
    moment its result is expected."""

    label: str
    take: np.ndarray
    finish: float

    def __post_init__(self) -> None:
        _finite("a finish", self.finish)


@dataclass(frozen=True, eq=False, kw_only=True)
class Statement(ByValue, Recordable, namespace="epistemetry"):
    """A value source's statement for one round (a versioned record): its belief, the rows its decisions read
    (`functionals`, over the belief's parameters), its candidate actions, its jobs underway, the target its decisions
    are priced by (the price it puts on risk) and its stop rule, and its horizon, the moment past which a result is
    worth nothing to it (None: no horizon). `version` is `STATEMENT_VERSION` where the source was built. In process the
    belief is the source's own object; the record holds the belief's record, so the representation is named by its
    type (`representation`)."""

    source: str
    version: int
    at: float
    horizon: float | None
    belief: StatedBelief
    functionals: Float[np.ndarray, "p n"]
    target: PricedTarget
    stop: StopRule
    actions: tuple[Action, ...]
    underway: tuple[Underway, ...]

    def __post_init__(self) -> None:
        _finite("a statement's moment", self.at)
        if self.horizon is not None:
            _finite("a horizon", self.horizon)
        labels = [a.label for a in self.actions]
        if len(set(labels)) != len(labels):
            raise ValueError(f"each action is labeled once; got {labels}")
        if self.functionals.ndim != 2:
            raise ValueError(f"functionals are rows over the belief's parameters, got shape {self.functionals.shape}")
        for take in (*(a.take for a in self.actions), *(u.take for u in self.underway)):
            self.belief.adds(take)                              # refuses a take its belief cannot read

    def representation(self) -> Representation:
        """How the belief is held: the belief's own answer."""
        return self.belief.representation()


class ValueSource(Protocol):
    """A campaign: what an action's result is worth to it, stated as its belief and menu."""

    def statement(self, *, now: float) -> Statement:
        """Its belief, actions, jobs underway, priced target, stop rule and horizon this round."""
        ...


@dataclass(frozen=True, kw_only=True)
class _Offer:
    """One action a step offers: its cost (the action's own plus its models' price) and the moment its result is
    expected to arrive."""

    action: str
    cost: float
    arrival: float


@dataclass(frozen=True, kw_only=True)
class Valued(Recordable, namespace="epistemetry"):
    """An offer's value to its source, in the source's own units, and the value's Monte Carlo standard error."""

    action: str
    value: float
    se: float
    cost: float
    arrival: float


@dataclass(frozen=True, kw_only=True)
class Appraisal(Recordable, namespace="epistemetry"):
    """One step's valuation of a source's offers: those valued (an action that measures nothing new is left out), and
    whether its stopping rule is met on them."""

    valued: tuple[Valued, ...]
    stop: bool


@dataclass(frozen=True, kw_only=True)
class Chosen(Recordable, namespace="epistemetry"):
    """An action a solver chose for a source: what it launches, each launch's quotes by model, the composed price,
    start and arrival, and its value and cost (the action's own plus the price) when chosen. It starts now when every
    quote fits (`fits_now`); otherwise it is chosen to wait for its expected start, which commits to nothing, since the
    next round solves again."""

    source: str
    action: str
    launches: tuple[Launch, ...]
    quotes: tuple[Mapping[str, Quote], ...]
    price: float
    start: float
    arrival: float
    value: float
    se: float
    cost: float

    def fits_now(self) -> bool:
        return all(q.fits for qs in self.quotes for q in qs.values())


@dataclass(frozen=True, kw_only=True)
class Plan(Recordable, namespace="epistemetry"):
    """One source's round: its statement, each step's appraisal, what was chosen in order, and whether the source's
    stop ended it."""

    statement: Statement
    appraisals: tuple[Appraisal, ...]
    chosen: tuple[Chosen, ...]
    stopped: bool


class Scheduler(Protocol):
    """How one round is solved: a Strategy chosen once, in configuration."""

    def choose(self, statements: Sequence[Statement], *, now: float, rng: np.random.Generator) -> tuple[Plan, ...]:
        """Each statement's plan for this round, in the statements' order, valued on `rng`'s draws."""
        ...


@dataclass(frozen=True, kw_only=True)
class Decomposed:
    """Today's arrangement, made explicit: each source, alone and against the same quotes, solves
    its own subset problem over its actions, greedily as `epistemetry.design.decide.greedy_batch` does. Each step
    offers every remaining action that fits beside what this source has already launched this round (one whose quote
    does not fit now is offered to wait for its expected start), at its own cost plus its models' price, and picks the
    best value per cost (the first among ties) unless the source's stop is met. Sources are not compared, so it needs
    no exchange rate; arbitrating between them is each model's own rule. Alternatives of one job are actions like any
    other, and the belief says what a second one is worth beside the first (the module's doc).

    Values come from the statement's belief, with the value of time: an offer arriving at T is valued
    (`epistemetry.design.decide.value` of its action's revision) on the belief with the jobs expected to land no later
    than T believed at their predictive means (`Belief.believe`): the source's jobs underway and the actions already
    chosen this round, at their arrivals. So delay costs value only when something the source is waiting on lands
    first and answers part of the same question (redundancy); an unrelated landing leaves the value as it was. Past
    the statement's horizon an offer is worth nothing. Every valuation of one step reads one set of random numbers
    (each from its own copy of `rng`, which then moves on as `kg_star`'s does), and the stop is read at the target's
    price on the values and on `stop_draws` draws of the statement's belief as it is, drawn once per statement (as
    `greedy_batch` reads it). `outer`, `inner` and `replicates` are the Monte Carlo sizes of every valuation
    (`replicated`, `value`). Lost steering is not modeled."""

    models: Composition
    outer: int
    inner: int
    replicates: int
    stop_draws: int

    def choose(self, statements: Sequence[Statement], *, now: float, rng: np.random.Generator) -> tuple[Plan, ...]:
        return tuple(self._one(st, now=now, rng=rng) for st in statements)

    def _one(self, st: Statement, *, now: float, rng: np.random.Generator) -> Plan:
        if st.version != STATEMENT_VERSION:
            raise ValueError(f"source {st.source!r} states version {st.version}; this solver reads version "
                             f"{STATEMENT_VERSION}")
        menu = {a.label: a for a in st.actions}
        quoted = {a.label: self.models.quote(a.launches, now=now) for a in st.actions}
        remaining = list(menu)
        chosen: list[Chosen] = []
        launched: list[Launch] = []
        appraisals: list[Appraisal] = []
        stopped = False
        # The stop's draws come from a child of `rng` (`spawn` leaves `rng`'s own stream where it was), so the
        # valuations read the random numbers they read without them, as `greedy_batch`'s do.
        draws = st.belief.draw(st.functionals, rng.spawn(1)[0], draws=self.stop_draws)
        while True:
            offers = [_Offer(action=a, cost=menu[a].cost + quoted[a].price, arrival=quoted[a].arrival)
                      for a in remaining if not quoted[a].fits or self.models.fits([*launched, *menu[a].launches])]
            if not offers:
                break
            jobs = (*st.underway, *(Underway(label=c.action, take=menu[c.action].take, finish=c.arrival)
                                    for c in chosen))
            ap = self._appraise(st, offers, jobs=jobs, draws=draws, rng=rng)
            appraisals.append(ap)
            if ap.stop:
                stopped = True
                break
            if not ap.valued:
                break
            v = ap.valued[best_per_cost([Valuation(label=x.action, value=x.value, se=x.se, cost=x.cost)
                                         for x in ap.valued])]
            q, launches = quoted[v.action], menu[v.action].launches
            chosen.append(Chosen(source=st.source, action=v.action, launches=launches, quotes=q.quotes, price=q.price,
                                 start=q.start, arrival=q.arrival, value=v.value, se=v.se, cost=v.cost))
            remaining.remove(v.action)
            if q.fits:
                launched.extend(launches)
        return Plan(statement=st, appraisals=tuple(appraisals), chosen=tuple(chosen), stopped=stopped)

    def _appraise(self, st: Statement, offers: Sequence[_Offer], *, jobs: Sequence[Underway],
                  draws: Float[np.ndarray, "d p"], rng: np.random.Generator) -> Appraisal:
        """The offers' values, each on the statement's belief with the jobs landed by its arrival believed, and
        whether the stop is met (the class's doc)."""
        takes = {a.label: a.take for a in st.actions}
        believed = _believed(st.belief, [j.take for j in jobs])
        offered = [o for o in offers if believed.adds(takes[o.action])]
        if not offered:
            return Appraisal(valued=(), stop=False)
        entry = copy.deepcopy(rng)
        # An offer is valued on the belief with the jobs that land no later than it does believed (`landed`); offers
        # landing after the same jobs share that conditioned belief.
        conditioned: dict[tuple[int, ...], Belief[np.ndarray]] = {tuple(range(len(jobs))): believed}
        valued = []
        for o in offered:
            if not _within(o.arrival, st.horizon):
                valued.append(Valued(action=o.action, value=0.0, se=0.0, cost=o.cost, arrival=o.arrival))
                continue
            landed = tuple(i for i, j in enumerate(jobs) if j.finish <= o.arrival)
            if landed not in conditioned:
                conditioned[landed] = _believed(st.belief, [jobs[i].take for i in landed])
            v = value(st.target, replicated(conditioned[landed].revise(takes[o.action], st.functionals),
                                            copy.deepcopy(entry), outer=self.outer, inner=self.inner,
                                            replicates=self.replicates))
            valued.append(Valued(action=o.action, value=v.value, se=v.se, cost=o.cost, arrival=o.arrival))
        # `rng` moves on by the replicates' standard draws, as `kg_star`'s does, whatever was valued.
        advance(rng, p=st.functionals.shape[0], outer=self.outer, inner=self.inner, replicates=self.replicates)
        evidence = Evidence(valuations=tuple(Valuation(label=x.action, value=x.value, se=x.se, cost=x.cost)
                                             for x in valued),
                            target=st.target, draws=draws)
        return Appraisal(valued=tuple(valued), stop=st.stop.met_reading(recorded(st.stop.reading(evidence))))


def _believed(belief: Belief[np.ndarray], takes: Sequence[np.ndarray]) -> Belief[np.ndarray]:
    """`belief` with each of `takes` believed (measured at its predictive mean), in order."""
    for t in takes:
        belief = belief.believe(t)
    return belief


def _within(arrival: float, horizon: float | None) -> bool:
    """Whether a result arriving at `arrival` is worth anything to a source whose horizon is `horizon`."""
    return horizon is None or arrival <= horizon


# ---- the launch check, and what it records for the canaries -------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Refusal(Recordable, namespace="epistemetry"):
    """A launch refused after its quote fitted: the cluster moved between the round's read (`quoted_at`) and the
    launch (`refused_at`), and `models` are those whose admission refused it. One more observation of those models;
    their rate of these is a canary (stale or wrong quotes), never a solver error."""

    source: str
    action: str
    quoted_at: float
    refused_at: float
    models: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Admission(Recordable, namespace="epistemetry"):
    """A round's launch check: the chosen jobs launched, in order, and those refused."""

    at: float
    launched: tuple[Chosen, ...]
    refused: tuple[Refusal, ...]


def admit(plans: Sequence[Plan], *, models: Composition, at: float) -> Admission:
    """Each plan's chosen jobs that start now, in the plans' order and then each plan's, admitted by the models' own
    rule (`Composition.fits`) beside those admitted before it: the launch check, which serializes deciders that read
    one snapshot. A job chosen to wait is not launched. `models` are the models as they are at `at`."""
    launched: list[Chosen] = []
    held: list[Launch] = []
    refused: list[Refusal] = []
    for plan in plans:
        for c in plan.chosen:
            if not c.fits_now():
                continue
            refusing = models.refusing([*held, *c.launches])
            if refusing:
                refused.append(Refusal(source=c.source, action=c.action, quoted_at=plan.statement.at, refused_at=at,
                                       models=refusing))
            else:
                launched.append(c)
                held.extend(c.launches)
    return Admission(at=at, launched=tuple(launched), refused=tuple(refused))


def refusal_rate(admissions: Sequence[Admission]) -> float | None:
    """The share of launches attempted after a fitting quote that were refused (a canary); None when none
    was attempted."""
    refused = sum(len(a.refused) for a in admissions)
    attempted = refused + sum(len(a.launched) for a in admissions)
    return refused / attempted if attempted else None


@dataclass(frozen=True, kw_only=True)
class StartForecast(Recordable, namespace="epistemetry"):
    """A model's quoted start for one launch, beside the start that happened: the forecast
    error is measured from the first round."""

    source: str
    action: str
    where: str
    model: str
    quoted_at: float
    quoted: float
    actual: float


def forecasts(chosen: Chosen, *, quoted_at: float, actual: float) -> tuple[StartForecast, ...]:
    """One record per launch and model of a chosen job that started at `actual`, quoted in the round at `quoted_at`."""
    return tuple(StartForecast(source=chosen.source, action=chosen.action, where=launch.where, model=name,
                               quoted_at=quoted_at, quoted=q.start, actual=actual)
                 for launch, qs in zip(chosen.launches, chosen.quotes, strict=True)
                 for name, q in qs.items())


def start_errors(records: Sequence[StartForecast]) -> dict[str, tuple[float, ...]]:
    """Each model's start forecast errors (actual minus quoted), in the records' order: the forecast canary."""
    out: dict[str, list[float]] = {}
    for r in records:
        out.setdefault(r.model, []).append(r.actual - r.quoted)
    return {m: tuple(e) for m, e in out.items()}
