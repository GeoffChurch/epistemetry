"""Deciding what to measure next, and when to stop (docs/superpowers/specs/2026-10-11-decision-layer-design.md §1-2).

TARGETS ARE RISKS ON JOINT DRAWS of the functionals a decision reads (an arm's realised mean, a contrast, a grid
value), vectorized over leading axes: `risk(draws)` takes (..., d, p) and returns (...). An action's VALUE is the
risk now minus the expected risk after it. For a Bayesian revision the predictive now is exactly the mixture of the
predictives after, so `value` computes the risk now from the same pooled draws as the risks after: common random
numbers by construction, which cancels the terms that dominate a naive estimate's noise (for `BestArm`, both
E[max]). The inner draws (the error left after the action) are ONE set shared by every outer draw: drawn afresh per
outer draw, a risk with a max of sample means (`BestArm`) is biased up by ~sigma / sqrt(d) after but not in the
pooled now, and a measurement that adds nothing came out worth +7 standard errors (measured). Shared, the bias
enters now and after alike and cancels. The standard error is by batch means over blocks of outer draws, as
`selection.level_reading` does.

`kg_star` values every candidate action from one set of standard draws (common random numbers across actions too),
refuses an action that takes a measurement before its predecessor, and returns the best value per cost with every
valuation, which is what a stopping rule reads and a ledger records.

STOPPING turns evidence into a flat READING and decides from the reading alone (a consumer's
`consumer/stopping.py`, generalised from value per call to value per unit cost), so a live run and a replay of its
recorded readings cannot disagree about a rule. Every result-affecting number (price, level, margin) is required.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry.design.belief import GaussianRevision, LinearGaussian, revise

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


@dataclass(frozen=True)
class BestArm:
    """Choose the functional with the highest value; the risk is the expected opportunity loss E[max] - max E. Its
    value under a Bayesian revision is the knowledge gradient (Frazier, Powell, Dayanik 2008)."""

    def risk(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray(draws.max(-1).mean(-1) - draws.mean(-2).max(-1))

    def regret(self, draws: np.ndarray) -> np.ndarray:
        chosen = draws.mean(-2).argmax(-1)[..., None, None]                    # (..., 1, 1)
        return np.asarray(draws.max(-1) - np.take_along_axis(draws, chosen, -1)[..., 0])

    def decide(self, draws: np.ndarray) -> np.ndarray:
        return np.array([int(np.argmax(draws.mean(0)))])


@dataclass(frozen=True)
class ThreeWay:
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


@dataclass(frozen=True)
class LevelSet:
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


# ---- values --------------------------------------------------------------------------------------------------------

def _psd_root(cov: np.ndarray) -> np.ndarray:
    """L with L L^T = cov: a symmetrised eigendecomposition with negative eigenvalues clipped, since a shift
    covariance cov_now - cov_after is PSD in exact arithmetic but often low-rank."""
    w, V = np.linalg.eigh((cov + cov.T) / 2)
    return np.asarray(V * np.sqrt(np.clip(w, 0.0, None)))


def _draws_from(rev: GaussianRevision, z_outer: np.ndarray,
                z_inner: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centres = rev.centre + z_outer @ _psd_root(rev.shift_cov).T
    return centres, np.ones_like(centres), z_inner @ _psd_root(rev.cov_after).T


def gaussian_draws(rev: GaussianRevision, rng: np.random.Generator, *, outer: int,
                   inner: int) -> tuple[Float[np.ndarray, "o p"], Float[np.ndarray, "o p"], Float[np.ndarray, "d p"]]:
    """Outer draws of the functionals' posterior mean after the action, their scales (1: the Gaussian inner draws
    carry the covariance after themselves), and one shared set of inner draws of the remaining error."""
    p = len(rev.centre)
    return _draws_from(rev, rng.standard_normal((outer, p)), rng.standard_normal((inner, p)))


def predictive_draws(b: LinearGaussian, functionals: Float[np.ndarray, "p n"], rng: np.random.Generator, *,
                     draws: int) -> Float[np.ndarray, "d p"]:
    """Joint draws of the functionals under the posterior now: what a decision made now reads."""
    rev = revise(b, b.present, functionals)
    return np.asarray(rev.centre + rng.standard_normal((draws, len(rev.centre))) @ _psd_root(rev.cov_now).T)


@dataclass(frozen=True)
class Value:
    value: float
    se: float


def value(target: DrawTarget, centres: Float[np.ndarray, "o p"], scales: Float[np.ndarray, "o p"],
          inner: Float[np.ndarray, "d p"], *, blocks: int) -> Value:
    """Risk now minus expected risk after, the draws after an outer draw o being centres[o] + scales[o] * inner. The
    risk now is from the pooled after-draws of each block; the standard error by batch means over `blocks` blocks
    of outer draws. `inner` is one set of draws shared by every outer draw."""
    o = len(centres)
    if blocks < 2 or o < 2 * blocks:
        raise ValueError(f"{o} outer draws cannot make {blocks} blocks of two or more")
    if scales.shape != centres.shape:
        raise ValueError(f"scales {scales.shape} must match centres {centres.shape}")
    after = centres[:, None, :] + scales[:, None, :] * inner[None, :, :]     # (o, d, p)
    risk_after = target.risk(after)                           # (o,)
    size = o // blocks
    vals = []
    for b in range(blocks):
        sl = slice(b * size, o if b == blocks - 1 else (b + 1) * size)
        pooled = after[sl].reshape(-1, after.shape[-1])
        vals.append(float(target.risk(pooled)) - float(risk_after[sl].mean()))
    v = np.array(vals)
    return Value(value=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(blocks)))


# ---- actions and the policy --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Precedence:
    """`predecessor[i]` is the measurement that must be present before measurement i is taken (-1: none): a run's
    later forecast needs its earlier one."""

    predecessor: np.ndarray

    def check(self, present_now: np.ndarray, present_after: np.ndarray) -> None:
        for i in np.flatnonzero(present_after & ~present_now):
            j = int(self.predecessor[i])
            if j >= 0 and not present_after[j]:
                raise ValueError(f"measurement {int(i)} is taken before its predecessor {j}")


@dataclass(frozen=True)
class Action:
    """Take the measurements in `present_after` (a superset of those present), at `cost` in the caller's units."""

    label: str
    present_after: np.ndarray
    cost: float

    def __post_init__(self) -> None:
        _positive(f"cost of {self.label!r}", self.cost)


@dataclass(frozen=True)
class Valuation:
    """One action's value, its Monte Carlo standard error, and its cost."""

    label: str
    value: float
    se: float
    cost: float


def kg_star(b: LinearGaussian, functionals: Float[np.ndarray, "p n"], target: DrawTarget,
            actions: Sequence[Action], precedence: Precedence, *, rng: np.random.Generator, outer: int,
            inner: int, blocks: int) -> tuple[Action, list[Valuation]]:
    """Every action valued from one set of standard draws; the best value per cost first. An action menu holding
    several horizons of one unit set (continue 10 steps, 40, to the end) is KG*: value of information is not concave
    in the measurements (Frazier & Powell 2010)."""
    if not actions:
        raise ValueError("kg_star needs at least one action")
    p = functionals.shape[0]
    z_outer, z_inner = rng.standard_normal((outer, p)), rng.standard_normal((inner, p))
    vals = []
    for a in actions:
        precedence.check(b.present, a.present_after)
        centres, scales, inn = _draws_from(revise(b, a.present_after, functionals), z_outer, z_inner)
        v = value(target, centres, scales, inn, blocks=blocks)
        vals.append(Valuation(label=a.label, value=v.value, se=v.se, cost=a.cost))
    best = max(range(len(actions)), key=lambda i: (vals[i].value / vals[i].cost, -i))
    return actions[best], vals


def believe_pending(b: LinearGaussian, present_pending: np.ndarray) -> LinearGaussian:
    """`b` with the pending measurements marked present at their predictive means given what is already present
    (the kriging believer, Ginsbourger, Le Riche, Carraro 2010): the posterior mean is unchanged and the covariance
    shrinks as if they had been taken. The predictive mean includes the noise correlation with present
    measurements -- a run's later forecast shares its earlier forecast's error -- so it is not rows @ posterior
    mean."""
    if present_pending.shape != b.present.shape or present_pending.dtype != np.bool_:
        raise ValueError("present_pending must be a boolean mask over the same potential measurements")
    if np.any(b.present & ~present_pending):
        raise ValueError("pending measurements cannot withdraw one already taken")
    new = present_pending & ~b.present
    if not new.any():
        return b
    values = b.values.copy()
    p = b.present
    values[new] = b.rows[new] @ b.prior_mean
    if p.any():
        H = b.rows[p]
        S = H @ b.prior_cov @ H.T + b.noise_cov[np.ix_(p, p)]
        C = b.rows[new] @ b.prior_cov @ H.T + b.noise_cov[np.ix_(new, p)]
        values[new] += C @ np.linalg.solve(S, b.values[p] - H @ b.prior_mean)
    return LinearGaussian(prior_mean=b.prior_mean, prior_cov=b.prior_cov, rows=b.rows, values=values,
                          noise_cov=b.noise_cov, present=present_pending.copy())


@dataclass(frozen=True)
class Pick:
    """One action of a batch, with its valuation when it was picked."""

    action: Action
    valuation: Valuation


def greedy_batch(b: LinearGaussian, functionals: Float[np.ndarray, "p n"], target: DrawTarget,
                 actions: Sequence[Action], precedence: Precedence, stop: StopRule, *, capacity: int,
                 rng: np.random.Generator, outer: int, inner: int, blocks: int) -> list[Pick]:
    """Fill up to `capacity` slots (free GPUs, say) greedily: each pick the best value per cost given the picks
    before it as pending (`believe_pending`), until the capacity is full, nothing adds a measurement, or `stop` is
    met on what remains. A Gaussian belief's covariance after a batch does not depend on its outcomes, so the
    approximation is only in valuing each pick by its own information rather than the batch's joint value."""
    if capacity < 1:
        raise ValueError(f"capacity must be at least 1, got {capacity}")
    picks: list[Pick] = []
    pending = b.present.copy()
    remaining = list(actions)
    for _ in range(capacity):
        offered = [(i, Action(label=a.label, present_after=a.present_after | pending, cost=a.cost))
                   for i, a in enumerate(remaining) if np.any(a.present_after & ~pending)]
        if not offered:
            break
        believed = believe_pending(b, pending)
        best, vals = kg_star(believed, functionals, target, [a for _, a in offered], precedence,
                             rng=rng, outer=outer, inner=inner, blocks=blocks)
        evidence = Evidence(valuations=tuple(vals), level=math.nan, level_se=math.nan,
                            draws=predictive_draws(believed, functionals, rng, draws=inner))
        if stop.met_reading(recorded(stop.reading(evidence))):
            break
        j = next(k for k, (_, a) in enumerate(offered) if a is best)
        chosen = remaining.pop(offered[j][0])
        picks.append(Pick(action=chosen, valuation=vals[j]))
        pending = pending | chosen.present_after
    return picks


# ---- stopping ------------------------------------------------------------------------------------------------------

def _positive(name: str, x: float) -> None:
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {x}")


def recorded(reading: Mapping[str, float]) -> dict[str, float | None]:
    """`reading` as a ledger or a replay holds it: a non-finite number becomes `None`."""
    return {k: (v if math.isfinite(v) else None) for k, v in reading.items()}


@dataclass(frozen=True, eq=False)
class Evidence:
    """What a rule reads at one decision point: the actions' valuations, the target's level (NaN when not
    computed), and the decision's joint draws now, d draws of the p functionals it reads (`predictive_draws` for a
    Gaussian belief). Not comparable with `==`: it holds an array."""

    valuations: tuple[Valuation, ...]
    level: float
    level_se: float
    draws: Float[np.ndarray, "d p"]


@dataclass(frozen=True)
class StandardErrors:
    """A reading must clear its threshold by `k` Monte Carlo standard errors (consumer's rule: k = 2)."""

    k: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.k) and self.k >= 0.0):
            raise ValueError(f"k must be finite and non-negative, got {self.k}")


class StopRule(Protocol):
    def reading(self, e: Evidence) -> dict[str, float]: ...

    def met_reading(self, r: Recorded) -> bool: ...

    def record(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class ValueOfInformation:
    """Met when every valued action's value per cost, plus the margin, is below `price` (the exchange rate between
    one unit of cost and the target's risk); nothing valued is never met."""

    price: float
    margin: StandardErrors

    def __post_init__(self) -> None:
        _positive("price", self.price)

    def reading(self, e: Evidence) -> dict[str, float]:
        out: dict[str, float] = {}
        for v in e.valuations:
            out[f"value_per_cost[{v.label}]"] = v.value / v.cost
            out[f"value_per_cost_se[{v.label}]"] = v.se / v.cost
        return out

    def met_reading(self, r: Recorded) -> bool:
        labels = [k[len("value_per_cost["):-1] for k in r if k.startswith("value_per_cost[")]
        if not labels:
            return False
        for lab in labels:
            v, se = r[f"value_per_cost[{lab}]"], r[f"value_per_cost_se[{lab}]"]
            if v is None or se is None or not v + self.margin.k * se < self.price:
                return False
        return True

    def record(self) -> dict[str, object]:
        return {"stop": "value_of_information", "price": self.price, "margin_k": self.margin.k}


@dataclass(frozen=True)
class AtLevel:
    """Met when the target's level plus the margin is at or below `level`, in the target's own units."""

    level: float
    margin: StandardErrors

    def __post_init__(self) -> None:
        _positive("level", self.level)

    def reading(self, e: Evidence) -> dict[str, float]:
        return {"level": e.level, "level_se": e.level_se}

    def met_reading(self, r: Recorded) -> bool:
        lv, se = r["level"], r["level_se"]
        return lv is not None and se is not None and lv + self.margin.k * se <= self.level

    def record(self) -> dict[str, object]:
        return {"stop": "at_level", "level": self.level, "margin_k": self.margin.k}


@dataclass(frozen=True)
class ProbabilisticRegret:
    """Wilson's rule (NeurIPS 2024): met when the posterior probability that the decision's regret exceeds `epsilon`
    is at most `delta`, estimated over the evidence's joint draws, which must be independent. The estimate must
    clear `delta` by the margin's standard errors, the standard error taken at `delta` itself (the score interval of
    a proportion), so zero exceedances among d draws bound the probability only to about k^2 / d rather than to 0.
    Its own price-free rule, not a margin of `ValueOfInformation`: it asks whether the decision is good enough, not
    whether more information is worth its cost."""

    target: DrawTarget
    epsilon: float
    delta: float
    margin: StandardErrors

    def __post_init__(self) -> None:
        if not (math.isfinite(self.epsilon) and self.epsilon >= 0.0):
            raise ValueError(f"epsilon must be finite and non-negative, got {self.epsilon}")
        if not 0.0 < self.delta < 1.0:
            raise ValueError(f"delta must lie strictly between 0 and 1, got {self.delta}")

    def reading(self, e: Evidence) -> dict[str, float]:
        regret = self.target.regret(e.draws)
        return {"regret_exceedance": float((regret > self.epsilon).mean()), "regret_draws": float(len(regret))}

    def met_reading(self, r: Recorded) -> bool:
        p, d = r["regret_exceedance"], r["regret_draws"]
        if p is None or d is None:
            return False
        return p <= self.delta and (self.delta - p) ** 2 >= self.margin.k ** 2 * self.delta * (1 - self.delta) / d

    def record(self) -> dict[str, object]:
        return {"stop": "probabilistic_regret", "target": repr(self.target), "epsilon": self.epsilon,
                "delta": self.delta, "margin_k": self.margin.k}


@dataclass(frozen=True)
class Observed:
    """Records every rule's reading and is never met: the replay's rule."""

    rules: tuple[StopRule, ...]

    def reading(self, e: Evidence) -> dict[str, float]:
        out: dict[str, float] = {}
        for rule in self.rules:
            out |= rule.reading(e)
        return out

    def met_reading(self, r: Recorded) -> bool:
        return False

    def record(self) -> dict[str, object]:
        return {"stop": "observed", "rules": [rule.record() for rule in self.rules]}


# --- screening by Pandora's-box indices (the spec's GittinsIndex) ------------------------------------------------------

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


@dataclass(frozen=True)
class GittinsIndex:
    """Screening by Pandora's-box indices (the spec's §2): open the unit whose reservation value is highest while it
    beats the best value found, and stop once the best found beats every unopened unit's index. For units whose
    values are independent this order is optimal among adaptive searches (Weitzman 1979). `price` converts the
    consumer's cost unit (consumer: a GPU-second) into the value's. Compared with `kg_star` in the consumer's replay
    before either becomes its default."""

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
