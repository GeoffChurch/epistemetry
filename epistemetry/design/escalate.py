"""Escalation: when an adaptive campaign should stop deciding for itself and ask (a human, an agent).

A belief values information WITHIN itself; it cannot value repairing itself, since it cannot see its own
misspecification. So asking someone to look is not an action `decide` can price. These rules are model criticism
instead: after each result they read it against the belief held just before it, in the stopping rules' shape
(`epistemetry.design.decide`): a flat READING, recorded in the ledger, and a decision from the reading alone, so a live
campaign and a replay of its recorded readings cannot disagree about when it asked.

    unexpected   `Surprise` (a result's standardized predictive error past a bound), `CalibrationDrift` (the recent
                 errors' root mean square too far above 1, the belief too sure, or too far below, too unsure; each
                 side its own tolerance)
    significant  `SettledFlip` (a call that was settled before this result, by the share of draws agreeing with
                 it, changed with it), `DecisionChange` (any call changed: chatty while a belief is wide),
                 `LevelShift` (one result moved the target's level by more than a fraction)

`AnyOf` combines them and records every reading. `outcome` builds what they read from the beliefs before and after a
measurement. Every bound is required."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Float
from epistemetry.design.decide import DrawTarget, predictive_draws
from epistemetry.stats.belief import LinearGaussian

#: A reading as recorded: a non-finite number is `None`, and a rule reads `None` as "not met".
Recorded = Mapping[str, float | None]


def _positive(name: str, x: float) -> None:
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {x}")


@dataclass(frozen=True, eq=False)
class Outcome:
    """One result read against the belief before it: each new measurement's standardized predictive error `z`, the
    target's decisions and level before and after, each call's confidence before (the share of the draws whose own
    decision is the decided one), and the recent standardized errors this one ends (the window a drift rule reads).
    Not comparable with `==`: it holds arrays."""

    label: str
    z: Float[np.ndarray, "k"]
    decided_before: np.ndarray
    decided_after: np.ndarray
    level_before: float
    level_after: float
    recent_z: Float[np.ndarray, "r"]
    confidence_before: Float[np.ndarray, "q"]


class EscalateRule(Protocol):
    def reading(self, o: Outcome) -> dict[str, float]: ...

    def met_reading(self, r: Recorded) -> bool: ...

    def record(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class Surprise:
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

    def record(self) -> dict[str, object]:
        return {"escalate": "surprise", "bound": self.bound}


@dataclass(frozen=True)
class DecisionChange:
    """Met when any call the target makes differs after the result."""

    def reading(self, o: Outcome) -> dict[str, float]:
        if o.decided_before.shape != o.decided_after.shape:
            raise ValueError(f"decisions before {o.decided_before.shape} and after {o.decided_after.shape} differ "
                             "in shape")
        return {"decisions_changed": float((o.decided_before != o.decided_after).sum())}

    def met_reading(self, r: Recorded) -> bool:
        n = r["decisions_changed"]
        return n is not None and n >= 1

    def record(self) -> dict[str, object]:
        return {"escalate": "decision_change"}


@dataclass(frozen=True)
class SettledFlip:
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

    def record(self) -> dict[str, object]:
        return {"escalate": "settled_flip", "confidence": self.confidence}


@dataclass(frozen=True)
class LevelShift:
    """Met when one result moved the target's level by more than `fraction` of the level before it."""

    fraction: float

    def __post_init__(self) -> None:
        _positive("fraction", self.fraction)

    def reading(self, o: Outcome) -> dict[str, float]:
        if o.level_before == 0:
            return {"level_shift": math.nan}
        return {"level_shift": abs(o.level_after - o.level_before) / abs(o.level_before)}

    def met_reading(self, r: Recorded) -> bool:
        s = r["level_shift"]
        return s is not None and s > self.fraction

    def record(self) -> dict[str, object]:
        return {"escalate": "level_shift", "fraction": self.fraction}


@dataclass(frozen=True)
class CalibrationDrift:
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

    def record(self) -> dict[str, object]:
        return {"escalate": "calibration_drift", "window": self.window, "too_sure": self.too_sure,
                "too_unsure": self.too_unsure}


@dataclass(frozen=True)
class AnyOf:
    """Records every rule's reading; met when any rule is."""

    rules: tuple[EscalateRule, ...]

    def reading(self, o: Outcome) -> dict[str, float]:
        out: dict[str, float] = {}
        for rule in self.rules:
            out |= rule.reading(o)
        return out

    def met_reading(self, r: Recorded) -> bool:
        return any(rule.met_reading(r) for rule in self.rules)

    def record(self) -> dict[str, object]:
        return {"escalate": "any_of", "rules": [rule.record() for rule in self.rules]}


def outcome(before: LinearGaussian, after: LinearGaussian, take: np.ndarray, *, target: DrawTarget,
            functionals: Float[np.ndarray, "p n"], rng: np.random.Generator, draws: int,
            recent_z: Float[np.ndarray, "r"], label: str) -> Outcome:
    """What the rules read after the measurements `take` arrived: `before` the belief that chose them, `after` the
    belief with their values present. Each new value is standardized by its marginal predictive under `before`; the
    decisions and levels are the target's on `draws` joint draws of the functionals under each belief."""
    new = take & ~before.present
    if not after.present[new].all():
        raise ValueError("every measurement of the outcome must be present after it")
    mean, cov = before.predictive(take)
    z = (after.values[new] - mean) / np.sqrt(np.diag(cov))
    d_before = predictive_draws(before, functionals, rng, draws=draws)
    d_after = predictive_draws(after, functionals, rng, draws=draws)
    decided = target.decide(d_before)
    # Each draw decided on its own, one at a time (a target's `decide` reads its draws on axis 0 or -2, so a batch of
    # one-draw sets is not portable across targets): the share agreeing with the decision.
    per_draw = np.stack([np.asarray(target.decide(d_before[i:i + 1])) for i in range(len(d_before))])
    return Outcome(label=label, z=z, decided_before=decided, decided_after=target.decide(d_after),
                   level_before=float(target.risk(d_before)), level_after=float(target.risk(d_after)),
                   recent_z=np.concatenate([recent_z, z]),
                   confidence_before=np.asarray((per_draw == decided).mean(axis=0), dtype=float))
