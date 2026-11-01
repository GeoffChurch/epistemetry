"""One scheduling problem: what to run, in what shape, against every resource it uses
(docs/superpowers/specs/2026-11-01-joint-scheduling.md; this module is step 1 of its order of work).

THE PROBLEM. Value sources (campaigns) state actions; each action has a menu of SHAPES, alternatives that give the same
result, each launching one or more jobs (`Launch`: a place and a `Use`, named resource quantities held for a run time).
An action whose shape launches several jobs is a BUNDLE: its value is the source's for all of them together, which is
how a value that is not additive (one unmeasured baseline worth nothing, the four worth the most) is stated. Resource
models own disjoint sets of resource names and answer for them: what is free (`snapshot`), and for one use or a set,
whether it fits, what it costs and when it is expected to start (`quote`, `fits`).

THE PROTOCOLS ARE STRUCTURAL (`typing.Protocol`), so a project implements one without importing epistemetry, and what
crosses between a source, a model and a solver is a plain record (`epistemetry.stats.records`): a `Statement`, a
`Quote`, a `Capacity`, an `Offer`.

THE COMPOSITION RULE (`Composition`). A shape's price is the sum of its models' prices; it fits when every model it
uses says so; its start is the latest of their starts (never before now), and it arrives when its last launch ends.
That rule is only right for independent models, so two models naming one resource are refused when composed: coupled
resources belong to one model. A model's quote and fit are its own admission rule run as a dry run, never
re-implemented here (`FixedModel`'s are one function, `admits`); the launch check is that rule once more, at launch
(`admit`), where concurrent deciders are serialised, so a launch refused after a fitting quote is an observation of
that model (`Refusal`), and its rate a canary, never a solver error.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from epistemetry.stats.records import Recordable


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
    """One job of a shape: its use, at a place (a node; a model whose resources have no place ignores it)."""

    where: str
    use: Use


@dataclass(frozen=True, kw_only=True)
class Shape(Recordable, namespace="epistemetry"):
    """One way to take an action, giving the same result as its other shapes (the source asserts that, and its tests
    prove it): the jobs it launches, and its `cost` in the source's own cost unit (what the source charges itself,
    a GPU-second say; under `Decomposed` a model's price is added to it)."""

    label: str
    cost: float
    launches: tuple[Launch, ...]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cost) and self.cost > 0.0):
            raise ValueError(f"the cost of shape {self.label!r} must be positive and finite, got {self.cost}")
        if not self.launches:
            raise ValueError(f"shape {self.label!r} must launch at least one job")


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
    """A shape's composed quote: whether every model fits it now, the sum of their prices, its start (the latest of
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

    def quote(self, shape: Shape, *, now: float) -> Quoted:
        owner = self._owners()
        quotes = tuple({name: self.models[name].quote(part, where=launch.where)
                        for name, part in self._split(launch.use, owner).items()} for launch in shape.launches)
        starts = [max([now, *(q.start for q in qs.values())]) for qs in quotes]
        return Quoted(fits=all(q.fits for qs in quotes for q in qs.values()),
                      price=sum(q.price for qs in quotes for q in qs.values()), start=max(starts),
                      arrival=max(s + launch.use.runtime for s, launch in zip(starts, shape.launches, strict=True)),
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
