"""Escalation: when an adaptive campaign should stop deciding for itself and ask (a human, an agent).

A belief values information WITHIN itself; it cannot value repairing itself, since it cannot see its own
misspecification. So asking someone to look is not an action `decide` can price. These rules are model criticism
instead: after each result they read it against the belief held just before it, in the stopping rules' shape
(`epistemetry.design.decide`): a flat READING, recorded in the ledger, and a decision from the reading alone, so a live
campaign and a replay of its recorded readings cannot disagree about when it asked.

    unexpected   `Surprise` (a result's standardized predictive error past a bound), `CalibrationDrift` (the recent
                 errors' root mean square too far above 1, the belief too sure, or too far below, too unsure; each
                 side its own tolerance), `RiskRise` (the target's risk after a result higher than all but a tail of
                 the risks after the belief before it predicted)
    significant  `SettledFlip` (a call that was settled before this result, by the share of draws agreeing with
                 it, changed with it), `DecisionChange` (any call changed: chatty while a belief is wide)

`AnyOf` combines them and records every reading. `outcome` builds what they read from the beliefs before and after a
measurement. Every bound is required."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.design.decide import DrawTarget
from epistemetry.stats.belief import LinearGaussian, psd_root
from epistemetry.stats.checks import BoundOnZ, DriftOfZ
from epistemetry.stats.records import Recordable

#: A reading as recorded: a non-finite number is `None`, and a rule reads `None` as "not met".
Recorded = Mapping[str, float | None]


def _positive(name: str, x: float) -> None:
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {x}")


@dataclass(frozen=True, eq=False, kw_only=True)
class Outcome(ByValue):
    """One result read against the belief before it: each new measurement's standardized predictive error `z`, the
    target's decisions and level (its risk) before and after, the levels after that the belief before predicted (its
    preposterior: one per outcome it could have found, read on the same random numbers as `level_after`), each call's
    confidence before (the share of the draws whose own decision is the decided one), and the recent standardized
    errors this one ends (the window a drift rule reads). Compared by value, its arrays element by element
    (`ByValue`)."""

    label: str
    z: Float[np.ndarray, "k"]
    decided_before: np.ndarray
    decided_after: np.ndarray
    level_before: float
    level_after: float
    level_predicted: Float[np.ndarray, "o"]
    recent_z: Float[np.ndarray, "r"]
    confidence_before: Float[np.ndarray, "q"]


class EscalateRule(Protocol):
    def reading(self, o: Outcome) -> dict[str, float]: ...

    def met_reading(self, r: Recorded) -> bool: ...

    def record(self) -> dict[str, object]:
        """The rule as data, which `epistemetry.stats.records.revive` rebuilds it from (every rule here is
        `Recordable`)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Surprise(Recordable, BoundOnZ, namespace="epistemetry"):
    """Met when some new measurement lies more than `bound` predictive standard deviations from what the belief
    expected."""

    bound: float

    def __post_init__(self) -> None:
        _positive("bound", self.bound)

    def reading(self, o: Outcome) -> dict[str, float]:
        return {"max_abs_z": float(np.abs(o.z).max()) if o.z.size else math.nan}

    def met_reading(self, r: Recorded) -> bool:
        z = r["max_abs_z"]
        return z is not None and z > self.bound


@dataclass(frozen=True, kw_only=True)
class DecisionChange(Recordable, namespace="epistemetry"):
    """Met when any call the target makes differs after the result."""

    def reading(self, o: Outcome) -> dict[str, float]:
        if o.decided_before.shape != o.decided_after.shape:
            raise ValueError(f"decisions before {o.decided_before.shape} and after {o.decided_after.shape} differ "
                             "in shape")
        return {"decisions_changed": float((o.decided_before != o.decided_after).sum())}

    def met_reading(self, r: Recorded) -> bool:
        n = r["decisions_changed"]
        return n is not None and n >= 1


@dataclass(frozen=True, kw_only=True)
class SettledFlip(Recordable, namespace="epistemetry"):
    """Met when a call whose decision had at least `confidence` of the draws behind it before the result changed with
    it: a finding, where `DecisionChange` also counts the open calls a wide belief keeps reshuffling."""

    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError(f"confidence is a probability in (0, 1], got {self.confidence}")

    def reading(self, o: Outcome) -> dict[str, float]:
        settled = o.confidence_before >= self.confidence
        return {"settled_flips": float((settled & (o.decided_before != o.decided_after)).sum())}

    def met_reading(self, r: Recorded) -> bool:
        n = r["settled_flips"]
        return n is not None and n >= 1


@dataclass(frozen=True, kw_only=True)
class RiskRise(Recordable, namespace="epistemetry"):
    """Met when the target's risk after a result lies in the upper `tail` of what the belief before it predicted: the
    reading is the predictive probability that the risk after is at least the one found, (1 + k) / (1 + o) over the o
    predicted risks (`Outcome.level_predicted`) of which k are at least it, which the risk found is exchangeable with
    under the belief, so a correct belief meets the rule on at most a `tail` share of results.

    Upper tail only: a result that leaves the decision less certain than the belief expected is the surprise worth a
    person's attention, and one that lowers the risk, however far, is the campaign learning, which every measurement is
    chosen to do (a fall past the predictive comes with a result far from what the belief expected, which `Surprise`
    reads). Scale-free, and defined at a risk before of 0, where a shift relative to it is not
    (GeoffChurch/epistemetry#12). The reading cannot go below 1 / (1 + o), so a tail below that is never met. Also
    records the change in risk, for a reader."""

    tail: float

    def __post_init__(self) -> None:
        if not 0.0 < self.tail < 1.0:
            raise ValueError(f"tail is a probability in (0, 1), got {self.tail}")

    def reading(self, o: Outcome) -> dict[str, float]:
        k = int((o.level_predicted >= o.level_after).sum())
        return {"risk_upper_tail": (1 + k) / (1 + o.level_predicted.size),
                "risk_change": o.level_after - o.level_before}

    def met_reading(self, r: Recorded) -> bool:
        p = r["risk_upper_tail"]
        return p is not None and p <= self.tail


@dataclass(frozen=True, kw_only=True)
class CalibrationDrift(Recordable, DriftOfZ, namespace="epistemetry"):
    """Met when the root mean square of the last `window` standardized errors lies more than `too_sure` above 1 (a
    calibrated belief's: the belief is too sure, and calls settle early) or more than `too_unsure` below it (too unsure:
    runs spent where they teach little). The sides are separate because they cost differently: a campaign that keeps
    its prior wide on purpose loosens the second without loosening the first. `too_unsure` is at most 1, where the
    lower side can never be met. Not met before the window is full."""

    window: int
    too_sure: float
    too_unsure: float

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be at least 1, got {self.window}")
        _positive("too_sure", self.too_sure)
        if not 0.0 < self.too_unsure <= 1.0:
            raise ValueError(f"too_unsure must be in (0, 1], got {self.too_unsure}")

    def reading(self, o: Outcome) -> dict[str, float]:
        recent = o.recent_z[-self.window:]
        return {"rms_recent_z": float(np.sqrt(np.mean(recent ** 2))) if recent.size else math.nan,
                "n_recent": float(recent.size)}

    def met_reading(self, r: Recorded) -> bool:
        rms, n = r["rms_recent_z"], r["n_recent"]
        return (rms is not None and n is not None and n >= self.window
                and (rms > 1.0 + self.too_sure or rms < 1.0 - self.too_unsure))


@dataclass(frozen=True, kw_only=True)
class AnyOf(Recordable, namespace="epistemetry"):
    """Records every rule's reading; met when any rule is."""

    rules: tuple[EscalateRule, ...]

    def reading(self, o: Outcome) -> dict[str, float]:
        out: dict[str, float] = {}
        for rule in self.rules:
            out |= rule.reading(o)
        return out

    def met_reading(self, r: Recorded) -> bool:
        return any(rule.met_reading(r) for rule in self.rules)


def outcome(before: LinearGaussian, after: LinearGaussian, take: np.ndarray, *,
            measurement_var: Float[np.ndarray, "k"], target: DrawTarget, functionals: Float[np.ndarray, "p n"],
            rng: np.random.Generator, draws: int, outer: int, recent_z: Float[np.ndarray, "r"],
            label: str) -> Outcome:
    """What the rules read after the measurements `take` arrived: `before` the belief that chose them, `after` the
    belief with their values present. Each new value is standardized by its marginal predictive under `before`; the
    decisions and the level before are the target's on `draws` joint draws of the functionals under each belief.

    `measurement_var` is each new reading's own realized error variance, in `take`'s order (a value forecast from a
    partial learning curve carries its forecast variance; an exact one 0), and `before` is read with it added to those
    measurements' noise (`LinearGaussian.with_measurement_var`), for z and for the preposterior alike: added to z's
    denominator alone, the levels after the belief predicted would be an exact reading's, narrower than the one found,
    and `RiskRise`'s tail would not be exact (a consumer, 2026-11-08; the calibration-views spec, §4). `after`
    must have conditioned on the same noise: its noise over every measurement present after is `before`'s with the
    variance added, or the outcome is refused.

    The level after and the `outer` levels after the belief before predicted (its preposterior, `before.revise`) are
    read on ONE set of `draws` draws of what is left unknown after (whose covariance a Gaussian belief fixes before
    the values arrive): the mean after found, and each mean after predicted, plus the same spread. Read on fresh draws,
    the level found would differ from every predicted one by its Monte Carlo error alone, and a result that taught
    nothing would read as above all of them half the time; on shared ones it is exchangeable with them under the
    belief, so `RiskRise`'s tail is exact."""
    if outer < 1:
        raise ValueError(f"outer must be at least 1, got {outer}")
    new = take & ~before.present
    if not after.present[new].all():
        raise ValueError("every measurement of the outcome must be present after it")
    before = before.with_measurement_var(take, measurement_var)
    seen = after.present
    if not np.allclose(after.noise_cov[np.ix_(seen, seen)], before.noise_cov[np.ix_(seen, seen)], rtol=1e-12, atol=0.0):
        raise ValueError("the belief after conditioned on another noise than the belief before with the readings' "
                         "measurement variances added")
    mean, cov = before.predictive(take)
    z = (after.values[new] - mean) / np.sqrt(np.diag(cov))
    d_before = before.draw(functionals, rng, draws=draws)
    d_after = after.draw(functionals, rng, draws=draws)
    decided = target.decide(d_before)
    # Each draw decided on its own, one at a time (a target's `decide` reads its draws on axis 0 or -2, so a batch of
    # one-draw sets is not portable across targets): the share agreeing with the decision.
    per_draw = np.stack([np.asarray(target.decide(d_before[i:i + 1])) for i in range(len(d_before))])
    revision = before.revise(take, functionals)
    p = len(revision.centre)
    spread = rng.standard_normal((draws, p)) @ psd_root(revision.cov_after).T
    means = revision.centre + rng.standard_normal((outer, p)) @ psd_root(revision.shift_cov).T
    mean_after, _ = after.moments(functionals)
    # One outcome at a time: an (outer, draws, p) array of them all can outgrow a small job's memory.
    predicted = np.array([float(target.risk(m + spread)) for m in means])
    return Outcome(label=label, z=z, decided_before=decided, decided_after=target.decide(d_after),
                   level_before=float(target.risk(d_before)), level_after=float(target.risk(mean_after + spread)),
                   level_predicted=predicted, recent_z=np.concatenate([recent_z, z]),
                   confidence_before=np.asarray((per_draw == decided).mean(axis=0), dtype=float))
