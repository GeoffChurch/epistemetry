"""Priors over a model's hyperparameters that the REML search maximizes with the restricted log-likelihood
(`lgm.ExactGaussian.of(hyperpriors=)`, `lgm.fit_reml`): the latent-model spec's open question 8, for a group of spreads
the data measure unevenly.

A `HyperPrior` is a Strategy: it names the hyperparameters it reads, those whose density it states on the log scale
(which the search must then move on the log scale, so the density is in the coordinates it maximizes over), and
returns its log density with its gradient in the hyperparameters themselves, as every other piece of the objective
does. It has a name, what it is known by across models: one round's model may hold members of a group that the fit it
reads (made under another model, with that group's prior of the same name) did not, and the fit's prior places them
from every member the fit measured, whether or not this round's model declares them.

`ExchangeableLogNormal` is a consumer's per-pair interaction spreads' prior (its `PairsByAxes`, which won its
held-out check against one shared spread, 2026-11-10): each member's log sd normal about a shared log scale mu at a
stated sd tau, mu flat and integrated out. Its density is that of the log sds' deviations from their mean,
    -(P-1)/2 log(2 pi tau^2) - 1/2 log P - sum_p (l_p - mean l)^2 / (2 tau^2)
over the P members, so a common scale is the data's alone, a member the data barely measure is drawn toward the
others rather than to the search's bound, and a group of one is not shrunk at all. Where `spread_priors.Pooled` learns
its groups' location and spread as sampler coordinates, this fixes tau and integrates the location out, which is what a
mode search over the spreads alone can maximize.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

from epistemetry.stats.records import Recordable


class LogPrior(NamedTuple):
    """A log prior density at one theta and its derivative in each hyperparameter it is stated over (for
    `ExactGaussian.log_prior`, every hyperparameter the model names, zero for one no prior reads)."""

    value: float
    gradient: Mapping[str, float]


@runtime_checkable
class HyperPrior(Protocol):
    """A prior over some of a model's hyperparameters, added to the REML search's objective."""

    @property
    def name(self) -> str:
        """What it is known by across models: a fit's hyperprior of this name places this one's unseen members."""
        ...

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The hyperparameters it reads."""
        ...

    @property
    def log_scale(self) -> frozenset[str]:
        """Those whose density it states on the log scale: the search must move them on the log scale."""
        ...

    def log_prior(self, theta: Mapping[str, float]) -> LogPrior:
        """Its log density at `theta` (which names at least `hyperparameters`), and its derivative in exactly
        `hyperparameters`, each in the hyperparameter itself (not its log)."""
        ...

    def placed(self, theta: Mapping[str, float], *, members: Sequence[str]) -> dict[str, float]:
        """A value for each of `members`, members of this prior in another model that `theta` (a fit under this one)
        does not hold, from the members this one holds there: where the prior puts a member given the fitted ones.
        Plugged in, not integrated over."""
        ...


@dataclass(frozen=True, kw_only=True)
class ExchangeableLogNormal(Recordable, namespace="epistemetry"):
    """The members' log sds exchangeable: each N(mu, tau^2) about a shared mu, mu flat and integrated out (the module's
    density). `tau` is how far the members may part a priori: at 1, a member within a factor of e of their geometric
    mean at one sd. Every member is searched on the log scale. A member a fit does not hold is placed at the geometric
    mean of every member the fit holds, the shared scale's estimate under its flat prior. `name` is the group's across
    models (consumer's pair spreads, whichever pairs a round declares)."""

    name: str
    spreads: tuple[str, ...]
    tau: float

    def __post_init__(self) -> None:
        if not self.spreads:
            raise ValueError("an exchangeable log-normal prior needs at least one spread")
        twice = sorted({s for s in self.spreads if self.spreads.count(s) > 1})
        if twice:
            raise ValueError(f"an exchangeable log-normal prior names {twice} twice")
        if not (math.isfinite(self.tau) and self.tau > 0):
            raise ValueError(f"tau must be finite and positive, got {self.tau}")

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return self.spreads

    @property
    def log_scale(self) -> frozenset[str]:
        return frozenset(self.spreads)

    def log_prior(self, theta: Mapping[str, float]) -> LogPrior:
        """The density, and its gradient: the deviations sum to zero, so its derivative in a member's log sd is
        -(l_p - mean l) / tau^2, and in the sd that over the sd."""
        sds = [theta[s] for s in self.spreads]
        bad = sorted(s for s, v in zip(self.spreads, sds, strict=True) if not v > 0)
        if bad:
            raise ValueError(f"an exchangeable log-normal prior's spreads must be positive: {bad}")
        logs = [math.log(v) for v in sds]
        mean = math.fsum(logs) / len(logs)
        away = [v - mean for v in logs]
        tau2 = self.tau ** 2
        p = len(logs)
        value = (-(p - 1) / 2 * math.log(2 * math.pi * tau2) - 0.5 * math.log(p)
                 - math.fsum(d * d for d in away) / (2 * tau2))
        gradient = {s: -d / tau2 / v for s, d, v in zip(self.spreads, away, sds, strict=True)}
        return LogPrior(value=value, gradient=gradient)

    def placed(self, theta: Mapping[str, float], *, members: Sequence[str]) -> dict[str, float]:
        held = sorted(set(members) & set(theta))
        if held:
            raise ValueError(f"{held} are held by the fit, not placed")
        if not members:
            return {}
        fitted = [theta[s] for s in self.spreads if s in theta]
        if not fitted:
            raise ValueError(f"the fit holds none of group {self.name!r}'s spreads to place {list(members)} by")
        center = math.exp(math.fsum(math.log(v) for v in fitted) / len(fitted))
        return dict.fromkeys(members, center)
