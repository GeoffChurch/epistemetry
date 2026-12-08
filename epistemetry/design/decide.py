"""Deciding what to measure next, and when to stop.

TARGETS ARE RISKS ON JOINT DRAWS of the functionals a decision reads (an arm's realized mean, a contrast, a grid
value), vectorized over leading axes: `risk(draws)` takes (..., d, p) and returns (...). An action's VALUE is the
risk now minus the expected risk after it, from its revision's draws (`epistemetry.stats.belief.Revision`). For a
Bayesian revision the predictive now is exactly the mixture of the predictives after, so `value` computes the risk
now from the same pooled draws as the risks after: common random numbers by construction, which cancels the terms
that dominate a naive estimate's noise (for `BestArm`, both E[max]). The inner draws (what is left unknown after the
action) come from ONE set of random numbers shared by every outer draw: drawn afresh per outer draw, a risk with a
max of sample means (`BestArm`) is biased up by ~sigma / sqrt(d) after but not in the pooled now, and a measurement
that adds nothing came out worth +7 standard errors (measured). Shared, the bias enters now and after alike and
cancels. Because every outer draw of one set shares those inner draws, the outer draws are not independent of each
other, and batch means over them miss the inner draws' error (a reported 0.024 against a spread of 0.039 over seeds,
measured): the standard error is over independent REPLICATES (`replicated`), each a fresh set of outer and inner draws
with its own common random numbers.

A target's risk is in its own units: the probability of a wrong class for `ThreeWay`, `LevelSet` and `AdoptKeepAsk`, and
an opportunity loss in the functionals' units for `BestArm` and `AdoptKeepAskByStake` (what a wrong call forgoes, so a
near-tie risks little). A target a stopping rule reads has a PRICE, what a unit of cost is worth in those units
(`PricedTarget`). The evidence a rule reads carries the priced target its values are of (`Evidence.target`), set by
whoever builds the evidence, and every rule reads the decision from there: `ValueOfInformation` its price (recorded in
its reading), `ProbabilisticRegret` its regret, `AtLevel` its risk. No rule holds a target or a price of its own, so
none can be paired with another target's (GeoffChurch/REU_Slum_Optimization once priced a stop at a per-use rate beside
a target whose risk was over 820 uses, and its screens ran past their stops), and a verdict is still re-derived from the
rule's record and its reading alone. A rule's tolerances (`AtLevel.level`, `ProbabilisticRegret.epsilon`) are in its
target's units, stated for a kind of target as a margin is. For the first four targets the price is the owner's to
state, a preference between a unit of cost and a unit of risk, stated beside the target by `Priced`;
`AdoptKeepAskByStake`'s loss already holds the owner's exchange between gain and cost, so it derives its own price from
its rates and is priced as it stands. A target that only decides or computes a risk (`kg_star`, `value`, an escalation's
`outcome`) takes a plain `DrawTarget`, with no price to state.

Every target, stopping rule and escalation rule here records itself as data and is rebuilt from that record
(`epistemetry.stats.records`), so a verdict stored with its rule's record is re-derived from it alone.

`kg_star` values every candidate action on the same random numbers (common random numbers across actions too: each
revision samples from a copy of one generator), on any `epistemetry.stats.belief.Belief`, which refuses an action it
cannot take (a `LinearGaussian`: a measurement before its predecessor), and returns the best value per cost with
every valuation, which is what a stopping rule reads and a ledger records. Where the actions are valued is a `Pool`
(`Serial`, or `Threads`: numpy's array work releases the GIL, so a menu's valuations run in parallel), which changes
no valuation: each is computed from its own copy of the generator, made before any is valued.

STOPPING turns evidence into a flat READING (value per unit cost) and decides from the reading alone, so a live run
and a replay of its recorded readings cannot disagree about a rule. Every result-affecting number (price, level,
margin, replicates) is required.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.stats.belief import Belief, Revision
from epistemetry.stats.pools import SERIAL, Pool
from epistemetry.stats.records import Recordable

#: An action's payload, in the belief's own terms.
T = TypeVar("T")

#: A reading as recorded: a non-finite number is `None`, and a rule reads `None` as "not met".
Recorded = Mapping[str, float | None]


# ---- targets -------------------------------------------------------------------------------------------------------

class DrawTarget(Protocol):
    """A decision on functionals, judged by a risk computed from joint draws."""

    def risk(self, draws: np.ndarray) -> np.ndarray:
        """(..., d, p) draws of p functionals -> (...) risks: the mean of `regret`."""
        ...

    def regret(self, draws: np.ndarray) -> np.ndarray:
        """(..., d, p) draws -> (..., d): each draw's loss from the decision the draws imply."""
        ...

    def decide(self, draws: np.ndarray) -> np.ndarray:
        """(d, p) draws -> the decision they imply."""
        ...


@dataclass(frozen=True, kw_only=True)
class BestArm(Recordable, namespace="epistemetry"):
    """Choose the functional with the highest value; the risk is the expected opportunity loss E[max] - max E. Its
    value under a Bayesian revision is the knowledge gradient (Frazier, Powell, Dayanik 2008)."""

    def risk(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray(draws.max(-1).mean(-1) - draws.mean(-2).max(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        chosen = draws.mean(-2).argmax(-1)[..., None, None]                    # (..., 1, 1)
        return np.asarray(draws.max(-1) - np.take_along_axis(draws, chosen, -1)[..., 0])

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return np.array([int(np.argmax(draws.mean(0)))])


@dataclass(frozen=True, kw_only=True)
class ThreeWay(Recordable, namespace="epistemetry"):
    """Class each functional worse (<= -margin), within, or better (>= margin); the risk is the sum over
    functionals of 1 - the likeliest class's probability."""

    margin: float

    def __post_init__(self) -> None:
        _positive("margin", self.margin)

    def _fractions(self, draws: np.ndarray) -> np.ndarray:
        worse = (draws <= -self.margin).mean(-2)
        better = (draws >= self.margin).mean(-2)
        return np.stack([worse, 1 - worse - better, better], -1)

    def risk(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray((1 - self._fractions(draws).max(-1)).sum(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        decided = self._fractions(draws).argmax(-1) - 1                        # (..., p)
        classed = (draws >= self.margin).astype(int) - (draws <= -self.margin).astype(int)
        return np.asarray((classed != decided[..., None, :]).sum(-1))

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray(self._fractions(draws).argmax(-1) - 1)


@dataclass(frozen=True, kw_only=True)
class LevelSet(Recordable, namespace="epistemetry"):
    """Class each functional above or not above `threshold`; the risk is the sum of the minority probabilities."""

    threshold: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold):
            raise ValueError(f"threshold must be finite, got {self.threshold}")

    def risk(self, draws: np.ndarray) -> np.ndarray:
        above = (draws > self.threshold).mean(-2)
        return np.asarray(np.minimum(above, 1 - above).sum(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        above = draws > self.threshold
        decided = above.mean(-2) > 0.5                                         # (..., p)
        return np.asarray((above != decided[..., None, :]).sum(-1))

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray((draws > self.threshold).mean(0) > 0.5)


@dataclass(frozen=True, kw_only=True)
class LogScore(Recordable, namespace="epistemetry"):
    """Predict each binary functional (draws in {0, 1}) with its probability q, the draws' mean; a draw's regret is
    -sum_p log2 q_p(x_p), so the risk is the summed binary entropy in bits and `value` under it is Lindley's expected
    information gain about the functionals.

    The entropy is the plug-in one, with no small-sample correction. Under common inner draws (`Revision.draws`) an
    action that informs nothing yields the same inner draws for every outer draw, so the pooled and per-outer risks
    are identical and its value is exactly 0. A correction such as Miller-Madow computed with the pooled count breaks
    that: the pooled draws' effective number is the inner count, not the pooled one, and measured on 19 functionals an
    uninformative action came out at -0.069 bits. A functional the action moves keeps a small downward bias, from the
    risk now: `value` reads it from each replicate's pooled draws, which hold `outer` draws of what the action finds,
    so a functional the action settles reads low by about 1 / (2 outer ln 2) bits.

    A q of 0 or 1 never meets a contradicting draw, as q is read from the same draws, so the regret is finite."""

    @staticmethod
    def _q(draws: np.ndarray) -> np.ndarray:
        if not np.isin(draws, (0.0, 1.0)).all():
            raise ValueError("LogScore reads binary functionals: every draw must be 0 or 1")
        return np.asarray(draws.mean(-2))

    def risk(self, draws: np.ndarray) -> np.ndarray:
        q = self._q(draws)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -(np.where(q > 0, q * np.log2(q), 0.0) + np.where(q < 1, (1 - q) * np.log2(1 - q), 0.0))
        return np.asarray(h.sum(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        q = self._q(draws)[..., None, :]                                       # (..., 1, p)
        with np.errstate(divide="ignore"):
            hit = np.where(draws == 1.0, np.log2(np.where(q > 0, q, 1.0)), np.log2(np.where(q < 1, 1 - q, 1.0)))
        return np.asarray(-hit.sum(-1))

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return self._q(draws)


class PricedTarget(DrawTarget, Protocol):
    """A target a stopping rule reads: a `DrawTarget` with the price of a unit of cost in its risk's units."""

    @property
    def price(self) -> float:
        """What a unit of cost is worth in this target's risk units: what a stopping rule compares an action's value
        per cost against."""
        ...


@dataclass(frozen=True, kw_only=True)
class Priced(Recordable, namespace="epistemetry"):
    """`target` at `price`, what a unit of cost is worth in its risk's units: its risk, regret and decision are the
    target's. The price is the owner's preference between a unit of cost and a unit of the target's risk, stated once
    here beside the target it prices, so a stop reading this target's evidence reads this price and no other."""

    target: DrawTarget
    price: float

    def __post_init__(self) -> None:
        _positive("price", self.price)

    def risk(self, draws: np.ndarray) -> np.ndarray:
        return self.target.risk(draws)

    def regret(self, draws: np.ndarray) -> np.ndarray:
        return self.target.regret(draws)

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return self.target.decide(draws)


#: `AdoptKeepAsk`'s calls, ordered as `ThreeWay`'s worse, within and better.
KEEP, ASK, ADOPT = -1, 0, 1


@dataclass(frozen=True, kw_only=True)
class AdoptKeepAsk(Recordable, namespace="epistemetry"):
    """Adopt an arm over the base when its gain is worth its extra cost at every rate in [low, high], keep the base
    when it is worth it at none, and ask when the call turns on the rate: a question for the owner in units they can
    judge, this much gain for this much more cost (GeoffChurch/REU_Slum_Optimization's seqscreen, whose rate in
    quality per GPU-second is known only within a bracket). The functionals are the arms' gains, then their extra
    costs in the same order: 2m of them for m arms. Arm j is worth adopting at rate r when g_j > r c_j, which is
    linear in r, so it holds at every rate in the bracket exactly when it holds at both ends; a cheaper arm (c_j < 0)
    may be adopted at a small loss. Each arm's decision is its likeliest call (`KEEP`, `ASK`, `ADOPT`), and the risk
    the sum over arms of the probability of the other calls, as `ThreeWay`'s. A stop reads it at a price the bracket
    does not imply, the owner's preference (`Priced`); `AdoptKeepAskByStake` derives its own."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and 0.0 <= self.low < self.high):
            raise ValueError(f"the rate bracket must be finite, with 0 <= low < high; got [{self.low}, {self.high}]")

    def _calls(self, draws: np.ndarray) -> np.ndarray:
        """(..., d, 2m) draws -> (..., d, m): each draw's call per arm."""
        p = draws.shape[-1]
        if p % 2:
            raise ValueError(f"the functionals are the arms' gains, then their extra costs: an even number, got {p}")
        g, c = draws[..., :p // 2], draws[..., p // 2:]
        at_low, at_high = g - self.low * c, g - self.high * c
        return np.where(np.minimum(at_low, at_high) > 0, ADOPT,
                        np.where(np.maximum(at_low, at_high) < 0, KEEP, ASK))

    def _fractions(self, draws: np.ndarray) -> np.ndarray:
        calls = self._calls(draws)
        return np.stack([(calls == KEEP).mean(-2), (calls == ASK).mean(-2), (calls == ADOPT).mean(-2)], -1)

    def risk(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray((1 - self._fractions(draws).max(-1)).sum(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        decided = self._fractions(draws).argmax(-1) - 1                        # (..., m)
        return np.asarray((self._calls(draws) != decided[..., None, :]).sum(-1))

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray(self._fractions(draws).argmax(-1) - 1)


@dataclass(frozen=True, kw_only=True)
class AdoptKeepAskByStake(Recordable, namespace="epistemetry"):
    """`AdoptKeepAsk`'s calls, judged by what a wrong call loses rather than by whether it is wrong
    (GeoffChurch/REU_Slum_Optimization's realized loss, its item 7). At rate r an arm's net value is v_r = g_j - r c_j;
    the right call at r is `ADOPT` when v_r > 0, else `KEEP`, and a wrong one loses |v_r|. The owner's rate is known
    only within a bracket, given as weighted points (`rates`, increasing, and `weights`, summing to 1: a log-uniform
    bracket is points spaced evenly in log rate, equally weighted).

    An ask is free and queued: it records the question, leaves the default as it is, and the owner answers it at the
    true rate from the screen's posterior means. So at each rate the call is the Bayes action under linear loss
    (`ADOPT` iff E[v_r] > 0; a tie keeps), whose expected loss is min(E[(v_r)+], E[(-v_r)+]); the risk is that, summed
    over arms and averaged over the rate points. Each arm's decision is the call every rate point agrees on, or `ASK`
    where they differ. A near-tie risks little whichever way it goes, which `AdoptKeepAsk`'s probability of a wrong
    call cannot see.

    The call governs `uses` future uses (for example, the runs a default serves), and a wrong call loses on
    each, so the risk and the regret are the loss over all of them, in the gain's units. So is a measurement's value
    (the risk now minus the expected risk after), and the target carries its own price (`price`), the exchange a
    stopping rule needs: what a unit of cost is worth in that gain. At the owner's rate r it is r, by the rate's
    definition; the owner's rate is one of the points, with its weight, and the cost is linear in r, so the expected
    worth is exactly the mean rate sum_r w_r r. `ValueOfInformation` on this target's evidence then stops when every
    measurement's expected utility to the owner, its value less its cost at the true rate, is negative. The price is
    derived, not stated beside the target, so the loss and its exchange cannot disagree.

    The rates are gain per unit of the costs' unit, which is three things at once: the extra-cost functionals', the
    actions' (what measuring costs), and the rates'. A rate in another unit (per GPU-hour against GPU-second costs)
    moves the calls and the price together, consistently and wrongly, which nothing here can see:
    state the unit in the name of the constant the rates come from."""

    rates: tuple[float, ...]
    weights: tuple[float, ...]
    uses: float

    def __post_init__(self) -> None:
        r = np.asarray(self.rates, dtype=float)
        if r.ndim != 1 or len(r) == 0 or not np.all(np.isfinite(r)) or np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
            raise ValueError(f"the rates must be one or more finite positive numbers, strictly increasing; got "
                             f"{self.rates}")
        w = np.asarray(self.weights, dtype=float)
        if (w.shape != r.shape or not np.all(np.isfinite(w)) or np.any(w <= 0.0)
                or not math.isclose(float(w.sum()), 1.0, abs_tol=1e-9)):
            raise ValueError(f"the weights must be one positive number per rate, summing to 1; got {self.weights} for "
                             f"{len(self.rates)} rates")
        _positive("uses", self.uses)

    @property
    def price(self) -> float:
        """What a unit of cost is worth in this target's risk: the mean rate (the class's doc)."""
        return float(np.asarray(self.rates) @ np.asarray(self.weights))

    def _net(self, draws: np.ndarray) -> np.ndarray:
        """(..., d, 2m) draws -> (..., d, m, R): each draw's net value per arm at each rate point."""
        p = draws.shape[-1]
        if p % 2:
            raise ValueError(f"the functionals are the arms' gains, then their extra costs: an even number, got {p}")
        g, c = draws[..., :p // 2], draws[..., p // 2:]
        return np.asarray(g[..., None] - np.asarray(self.rates) * c[..., None])

    @staticmethod
    def _adopt(net: np.ndarray) -> np.ndarray:
        """(..., d, m, R) -> (..., m, R): the Bayes action at each rate point, True for `ADOPT`."""
        return np.asarray(net.mean(-3) > 0.0)

    def risk(self, draws: np.ndarray) -> np.ndarray:
        net = self._net(draws)
        loss = np.minimum(np.maximum(net, 0.0).mean(-3), np.maximum(-net, 0.0).mean(-3))      # (..., m, R)
        return np.asarray(self.uses * (loss @ np.asarray(self.weights)).sum(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        net = self._net(draws)
        wrong = self._adopt(net)[..., None, :, :] != (net > 0.0)                               # (..., d, m, R)
        return np.asarray(self.uses * ((np.abs(net) * wrong) @ np.asarray(self.weights)).sum(-1))

    def decide(self, draws: np.ndarray) -> np.ndarray:
        adopt = self._adopt(self._net(draws))                                                   # (..., m, R)
        return np.asarray(np.where(adopt.all(-1), ADOPT, np.where(~adopt.any(-1), KEEP, ASK)))


# ---- values --------------------------------------------------------------------------------------------------------

def location_scale(centers: Float[np.ndarray, "o p"], scales: Float[np.ndarray, "o p"],
                   inner: Float[np.ndarray, "d p"]) -> Float[np.ndarray, "o d p"]:
    """The draws after of a location-scale revision (`epistemetry.design.calibrate.recalibrated_draws`): outer draw o's
    are centers[o] + scales[o] * inner, `inner` one set shared by every outer draw."""
    if scales.shape != centers.shape:
        raise ValueError(f"scales {scales.shape} must match centers {centers.shape}")
    return np.asarray(centers[:, None, :] + scales[:, None, :] * inner[None, :, :])


@dataclass(frozen=True, kw_only=True)
class Value:
    value: float
    se: float


def replicated(revision: Revision, rng: np.random.Generator, *, outer: int, inner: int,
               replicates: int) -> Iterator[Float[np.ndarray, "o d p"]]:
    """`replicates` independent sets of a revision's draws after, read from `rng` in turn: what `value` reads. Made
    one at a time, so at most one set is held."""
    if replicates < 2:
        raise ValueError(f"replicates must be at least 2 (a standard error needs two), got {replicates}")
    return (revision.draws(rng, outer=outer, inner=inner) for _ in range(replicates))


def value(target: DrawTarget, replicates: Iterable[Float[np.ndarray, "o d p"]]) -> Value:
    """Risk now minus expected risk after, from independent replicates of a revision's draws after (`replicated`),
    each with its own common random numbers. In each, the risk now is from its pooled draws; the value is the mean
    over replicates, and the standard error their spread, which holds the inner draws' error as well as the outer
    draws' (this module's doc)."""
    vals = np.array([float(target.risk(after.reshape(-1, after.shape[-1]))) - float(target.risk(after).mean())
                     for after in replicates])
    if len(vals) < 2:
        raise ValueError(f"a value's standard error needs at least two replicates, got {len(vals)}")
    return Value(value=float(vals.mean()), se=float(vals.std(ddof=1) / math.sqrt(len(vals))))


# ---- actions and the policy --------------------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Action(Generic[T]):
    """`take`, in the belief's own terms (a `LinearGaussian`: a boolean mask of the measurements to take), at `cost` in
    the caller's units."""

    label: str
    take: T
    cost: float

    def __post_init__(self) -> None:
        _positive(f"cost of {self.label!r}", self.cost)


@dataclass(frozen=True, kw_only=True)
class Valuation:
    """One action's value, its Monte Carlo standard error, and its cost."""

    label: str
    value: float
    se: float
    cost: float


def kg_star(b: Belief[T], functionals: Float[np.ndarray, "p n"], target: DrawTarget, actions: Sequence[Action[T]], *,
            rng: np.random.Generator, outer: int, inner: int, replicates: int,
            pool: Pool = SERIAL) -> tuple[Action[T], list[Valuation]]:
    """Every action valued from the same standard draws (`replicates` sets of `outer` by `inner`); the best value per
    cost first. An action menu holding several horizons of one unit set (continue 10 steps, 40, to the end) is KG*:
    value of information is not concave in the measurements (Frazier & Powell 2010). Each action is valued on `pool`
    from its own copy of `rng`."""
    if not actions:
        raise ValueError("kg_star needs at least one action")

    def valued(job: tuple[Action[T], np.random.Generator]) -> Valuation:
        a, own = job
        v = value(target, replicated(b.revise(a.take, functionals), own, outer=outer, inner=inner,
                                     replicates=replicates))
        return Valuation(label=a.label, value=v.value, se=v.se, cost=a.cost)

    vals = pool.map(valued, [(a, copy.deepcopy(rng)) for a in actions])
    # `rng` itself moves on by the replicates' standard normal draws, whatever the belief, so a caller's later draws
    # do not depend on what was valued.
    advance(rng, p=functionals.shape[0], outer=outer, inner=inner, replicates=replicates)
    return actions[best_per_cost(vals)], vals


def advance(rng: np.random.Generator, *, p: int, outer: int, inner: int, replicates: int) -> None:
    """Move `rng` on by what `replicates` Gaussian revisions of p functionals read, as a valuer does after valuing
    from copies of it."""
    for _ in range(replicates):
        rng.standard_normal((outer, p))
        rng.standard_normal((inner, p))


def best_per_cost(valuations: Sequence[Valuation]) -> int:
    """The index of the valuation with the most value per cost, the first among ties: `kg_star`'s pick, for a caller
    that prices the same values again (an action's value does not depend on its cost)."""
    if not valuations:
        raise ValueError("best_per_cost needs at least one valuation")
    return max(range(len(valuations)), key=lambda i: (valuations[i].value / valuations[i].cost, -i))


@dataclass(frozen=True, kw_only=True)
class Pick:
    """One action of a batch, with its valuation when it was picked."""

    action: Action[Any]
    valuation: Valuation


def greedy_batch(b: Belief[T], functionals: Float[np.ndarray, "p n"], target: PricedTarget,
                 actions: Sequence[Action[T]], stop: StopRule, *, draws: Float[np.ndarray, "d p"], capacity: int,
                 rng: np.random.Generator, outer: int, inner: int, replicates: int,
                 pool: Pool = SERIAL) -> list[Pick]:
    """Fill up to `capacity` slots (free GPUs, say) greedily: each pick the best value per cost given the picks
    before it as pending (`Belief.believe`), until the capacity is full, nothing measures anything new, or `stop` is
    met on what remains, each pick's menu valued on `pool`. A Gaussian belief's covariance after a batch does not
    depend on its outcomes, so the approximation is only in valuing each pick by its own information rather than the
    batch's joint value. `stop` reads the values at `target`'s price, and `draws`: the decision's draws now, of
    `functionals` under `b` (`b.draw`), the same at every pick. They are the caller's, sized for the stop's margin
    and shareable with its other readings of the same decision, and not the valuation's `inner` draws, too few for a
    stop's tail, nor the believed belief's, whose covariance the pending picks have shrunk before any is measured."""
    if capacity < 1:
        raise ValueError(f"capacity must be at least 1, got {capacity}")
    if draws.ndim != 2 or draws.shape[1] != functionals.shape[0]:
        raise ValueError(f"draws must be (d, {functionals.shape[0]}), one column per functional; got {draws.shape}")
    picks: list[Pick] = []
    believed = b
    remaining = list(actions)
    for _ in range(capacity):
        offered = [(i, a) for i, a in enumerate(remaining) if believed.adds(a.take)]
        if not offered:
            break
        best, vals = kg_star(believed, functionals, target, [a for _, a in offered], rng=rng, outer=outer,
                             inner=inner, replicates=replicates, pool=pool)
        evidence = Evidence(valuations=tuple(vals), target=target, draws=draws)
        if stop.met_reading(recorded(stop.reading(evidence))):
            break
        j = next(k for k, (_, a) in enumerate(offered) if a is best)
        chosen = remaining.pop(offered[j][0])
        picks.append(Pick(action=chosen, valuation=vals[j]))
        believed = believed.believe(chosen.take)
    return picks


# ---- stopping ------------------------------------------------------------------------------------------------------

def _positive(name: str, x: float) -> None:
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {x}")


def recorded(reading: Mapping[str, float]) -> dict[str, float | None]:
    """`reading` as a ledger or a replay holds it: a non-finite number becomes `None`."""
    return {k: (v if math.isfinite(v) else None) for k, v in reading.items()}


@dataclass(frozen=True, eq=False, kw_only=True)
class Evidence(ByValue):
    """What a rule reads at one decision point: the actions' valuations, the priced target they are values of (set by
    whoever builds the evidence, from the target the values were computed for), and the decision's joint draws now, d
    draws of the p functionals it reads (`Belief.draw`). A rule reads the target's price (`ValueOfInformation`), its
    regret (`ProbabilisticRegret`) or its risk (`AtLevel`) from here, so no rule holds a target or a price of its own
    that could disagree with the decision's. Compared by value, its draws element by element (`ByValue`)."""

    valuations: tuple[Valuation, ...]
    target: PricedTarget
    draws: Float[np.ndarray, "d p"]


@dataclass(frozen=True, kw_only=True)
class StandardErrors(Recordable, namespace="epistemetry"):
    """A reading must clear its threshold by `k` Monte Carlo standard errors (k = 2 is a common choice)."""

    k: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.k) and self.k >= 0.0):
            raise ValueError(f"k must be finite and non-negative, got {self.k}")


class StopRule(Protocol):
    def reading(self, e: Evidence) -> dict[str, float]: ...

    def met_reading(self, r: Recorded) -> bool: ...

    def record(self) -> dict[str, object]:
        """The rule as data, which `epistemetry.stats.records.revive` rebuilds it from (every rule here is
        `Recordable`)."""
        ...


@dataclass(frozen=True, kw_only=True)
class ValueOfInformation(Recordable, namespace="epistemetry"):
    """Met when every valued action's value per cost, plus the margin, is below the target's price (the exchange
    rate between one unit of cost and the target's risk, the evidence's `target.price`); nothing valued is never
    met. The rule holds no price of its own, so it cannot be paired with another target's: its reading records the
    price it compared against, and `met_reading` reads it from there, so the verdict is re-derived from the rule's
    record and the reading alone."""

    margin: StandardErrors

    def reading(self, e: Evidence) -> dict[str, float]:
        out: dict[str, float] = {"price": e.target.price}
        for v in e.valuations:
            out[f"value_per_cost[{v.label}]"] = v.value / v.cost
            out[f"value_per_cost_se[{v.label}]"] = v.se / v.cost
        return out

    def met_reading(self, r: Recorded) -> bool:
        labels = [k[len("value_per_cost["):-1] for k in r if k.startswith("value_per_cost[")]
        price = r["price"]
        if not labels or price is None:
            return False
        for lab in labels:
            v, se = r[f"value_per_cost[{lab}]"], r[f"value_per_cost_se[{lab}]"]
            if v is None or se is None or not v + self.margin.k * se < price:
                return False
        return True


@dataclass(frozen=True, kw_only=True)
class AtLevel(Recordable, namespace="epistemetry"):
    """Met when the target's level plus the margin is at or below `level`, in the target's own units. The level is the
    evidence's target's risk on the evidence's draws, its standard error by batch means over `blocks` blocks of them,
    as `value`'s is."""

    level: float
    margin: StandardErrors
    blocks: int

    def __post_init__(self) -> None:
        _positive("level", self.level)
        if self.blocks < 2:
            raise ValueError(f"blocks must be at least 2 (a standard error needs two batches), got {self.blocks}")

    def reading(self, e: Evidence) -> dict[str, float]:
        d = len(e.draws)
        if d < 2 * self.blocks:
            raise ValueError(f"{d} draws cannot make {self.blocks} blocks of two or more")
        size = d // self.blocks
        batches = e.target.risk(e.draws[:size * self.blocks].reshape(self.blocks, size, -1))
        return {"level": float(e.target.risk(e.draws)),
                "level_se": float(np.std(batches, ddof=1) / math.sqrt(self.blocks))}

    def met_reading(self, r: Recorded) -> bool:
        lv, se = r["level"], r["level_se"]
        return lv is not None and se is not None and lv + self.margin.k * se <= self.level


@dataclass(frozen=True, kw_only=True)
class ProbabilisticRegret(Recordable, namespace="epistemetry"):
    """Wilson's rule (NeurIPS 2024): met when the posterior probability that the decision's regret exceeds `epsilon`
    is at most `delta`, estimated over the evidence's joint draws, which must be independent. The estimate must
    clear `delta` by the margin's standard errors, the standard error taken at `delta` itself (the score interval of
    a proportion), so zero exceedances among d draws bound the probability only to about k^2 / d rather than to 0.
    Its own price-free rule, not a margin of `ValueOfInformation`: it asks whether the decision is good enough, not
    whether more information is worth its cost. The decision is the evidence's target's: the rule holds no target of
    its own that could disagree with it, and `epsilon` is a tolerance in that target's regret units, as `AtLevel`'s
    level is in its risk units."""

    epsilon: float
    delta: float
    margin: StandardErrors

    def __post_init__(self) -> None:
        if not (math.isfinite(self.epsilon) and self.epsilon >= 0.0):
            raise ValueError(f"epsilon must be finite and non-negative, got {self.epsilon}")
        if not 0.0 < self.delta < 1.0:
            raise ValueError(f"delta must lie strictly between 0 and 1, got {self.delta}")

    def reading(self, e: Evidence) -> dict[str, float]:
        regret = e.target.regret(e.draws)
        return {"regret_exceedance": float((regret > self.epsilon).mean()), "regret_draws": float(len(regret))}

    def met_reading(self, r: Recorded) -> bool:
        p, d = r["regret_exceedance"], r["regret_draws"]
        if p is None or d is None:
            return False
        return p <= self.delta and (self.delta - p) ** 2 >= self.margin.k ** 2 * self.delta * (1 - self.delta) / d


@dataclass(frozen=True, kw_only=True)
class Observed(Recordable, namespace="epistemetry"):
    """Records every rule's reading and is never met: the replay's rule."""

    rules: tuple[StopRule, ...]

    def reading(self, e: Evidence) -> dict[str, float]:
        out: dict[str, float] = {}
        for rule in self.rules:
            out |= rule.reading(e)
        return out

    def met_reading(self, r: Recorded) -> bool:
        return False


# --- screening by Pandora's-box indices -------------------------------------------------------------------------------

def pandora_index(draws: Float[np.ndarray, "n d"], costs: Float[np.ndarray, "n"]) -> np.ndarray:
    """Each unit's reservation value (Weitzman, Econometrica 1979): the sigma solving E[(X - sigma)^+] = cost, X the
    unit's value under its predictive `draws` (one row per unit, equally weighted) and `cost` what learning X costs,
    in the value's units. E[(X - sigma)^+] is piecewise linear between the sorted draws, so sigma is exact: with a
    row's draws sorted descending, x_(1) >= ... >= x_(d), and S_k the sum of the first k, it is (S_k - d cost) / k
    for the k whose interval [x_(k+1), x_(k)] holds it (x_(d+1) = -inf). A free unit's index is its best draw."""
    x = np.asarray(draws, dtype=float)
    c = np.asarray(costs, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0 or not np.all(np.isfinite(x)):
        raise ValueError("draws must be a finite (units, draws) array with at least one draw")
    if c.shape != (x.shape[0],):
        raise ValueError(f"one cost per unit: {c.shape} costs for {x.shape[0]} units")
    if not np.all(np.isfinite(c)) or np.any(c < 0):
        raise ValueError("a cost must be finite and non-negative")
    n, d = x.shape
    s = -np.sort(-x, axis=1)
    sigma = (np.cumsum(s, axis=1) - d * c[:, None]) / np.arange(1, d + 1)
    lower = np.concatenate([s[:, 1:], np.full((n, 1), -np.inf)], axis=1)
    tol = 1e-12 * (1.0 + np.abs(s).max(axis=1, keepdims=True))
    holds = (sigma <= s + tol) & (sigma >= lower - tol)
    return np.asarray(sigma[np.arange(n), np.argmax(holds, axis=1)])


@dataclass(frozen=True, kw_only=True)
class GittinsIndex(Recordable, namespace="epistemetry"):
    """Screening by Pandora's-box indices: open the unit whose reservation value is highest while it
    beats the best value found, and stop once the best found beats every unopened unit's index. For units whose
    values are independent this order is optimal among adaptive searches (Weitzman 1979). `price` converts the
    consumer's cost unit (a GPU-second, say) into a unit's value, the units' own scale, which is not a target's
    risk: a search over units has no `PricedTarget`, so its price is its own and stays here. Compared with `kg_star` in
    the consumer's replay before either becomes its default."""

    price: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.price) and self.price >= 0):
            raise ValueError(f"price must be finite and non-negative, got {self.price}")

    def indices(self, draws: Float[np.ndarray, "n d"], costs: Float[np.ndarray, "n"]) -> np.ndarray:
        return pandora_index(draws, self.price * np.asarray(costs, dtype=float))

    def choose(self, draws: Float[np.ndarray, "n d"], costs: Float[np.ndarray, "n"], *,
               best_found: float) -> int | None:
        """The row of `draws` (the unopened units) to open next, or None to stop."""
        idx = self.indices(draws, costs)
        i = int(np.argmax(idx))
        return i if idx[i] > best_found else None
