"""Priors over a model's hyperparameters that the REML search maximizes with the restricted log-likelihood
(`lgm.ExactGaussian.of(hyperpriors=)`, `lgm.fit_reml`), for a group of spreads the data measure unevenly.

A `HyperPrior` is a Strategy: it names the hyperparameters it reads, those whose density it states on the log scale
(which the search must then move on the log scale, so the density is in the coordinates it maximizes over), and
returns its log density with its gradient in the hyperparameters themselves, as every other piece of the objective
does. It has a name, what it is known by across models: one round's model may hold members of a group that the fit it
reads (made under another model, with that group's prior of the same name) did not, and the fit's prior places them
from every member the fit measured, whether or not this round's model declares them.

`ExchangeableLogNormal` is a prior for spreads such as per-pair interaction spreads, each pair its own: each member's
log sd normal about a shared log scale mu at a stated sd tau, mu flat and integrated out. Its density is that of the log
sds' deviations from their mean,
    -(P-1)/2 log(2 pi tau^2) - 1/2 log P - sum_p (l_p - mean l)^2 / (2 tau^2)
over the P members, so a common scale is the data's alone, a member the data barely measure is drawn toward the
others rather than to the search's bound, and a group of one is not shrunk at all. Where `spread_priors.Pooled` learns
its groups' location and spread as sampler coordinates, this fixes tau and integrates the location out, which is what a
mode search over the spreads alone can maximize.

`NestedByAxis` is the same group with a hierarchy inside it: the members are pairs of axes (an interaction spread per
pair of mechanisms), and each axis in `nested` (the mechanisms a campaign introduces, say) has a center of its own for
its members' log sds, drawn about the group's. Each member's log sd is still N(mu, tau^2) marginally; what the
hierarchy changes is how a nested axis's members move together, by a share rho of their spread that is the axis's,
integrated over its uniform prior by Gauss-Legendre points. It is a full density over every member, so a posterior
over all of them (`hyperposterior.LaplaceHyperposterior`) reads it as it reads the exchangeable one.

Every `HyperPrior` also states its Hessian (`log_prior_hessian`), in the hyperparameters themselves: a Laplace
approximation over the hyperparameters reads it beside the restricted log-likelihood's
(`lgm.ExactGaussian.restricted_curvature`).
"""
from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry.stats.records import Recordable

_LOG_2PI = math.log(2 * math.pi)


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

    def log_prior_hessian(self, theta: Mapping[str, float]) -> Float[np.ndarray, "h h"]:
        """Its log density's second derivatives at `theta`, over `hyperparameters` in their order, each in the
        hyperparameters themselves (not their logs): what a Laplace approximation over them reads
        (`hyperposterior.LaplaceHyperposterior`)."""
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
    models (a set of pair spreads, whichever pairs a round declares)."""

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

    def log_prior_hessian(self, theta: Mapping[str, float]) -> Float[np.ndarray, "h h"]:
        """In the log sds the density is quadratic, its Hessian -(I - 1 1^T / P) / tau^2; in the sds that is divided
        by both members' sds, less the log-sd gradient over the sd squared on the diagonal (`_on_sds`)."""
        sds = np.array([theta[s] for s in self.spreads], dtype=np.float64)
        if not np.all(sds > 0):
            raise ValueError(f"an exchangeable log-normal prior's spreads must be positive: {self.spreads}")
        logs = np.log(sds)
        p = len(logs)
        tau2 = self.tau ** 2
        gradient = -(logs - logs.mean()) / tau2
        return _on_sds(gradient, -(np.eye(p) - np.full((p, p), 1.0 / p)) / tau2, sds)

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


def _on_sds(gradient: Float[np.ndarray, "h"], hessian: Float[np.ndarray, "h h"],
            sds: Float[np.ndarray, "h"]) -> Float[np.ndarray, "h h"]:
    """A density's Hessian in the sds from its gradient and Hessian in their logs: d/ds = (1/s) d/dl, so
    d^2/ds_p ds_q = H_pq / (s_p s_q) - [p = q] g_p / s_p^2."""
    out = hessian / np.outer(sds, sds) - np.diag(gradient / sds ** 2)
    return np.asarray((out + out.T) / 2)


class _Component(NamedTuple):
    """One share point of `NestedByAxis`: its log weight (the rule's), and its restricted density's quadratic form
    Q and constant, the density being constant - l^T Q l / 2."""

    log_weight: float
    q: np.ndarray
    constant: float


def _restricted(cov: np.ndarray) -> tuple[np.ndarray, float]:
    """For log sds N(mu 1, `cov`) with mu flat and integrated out: the quadratic form Q = C^-1 - C^-1 1 1^T C^-1 /
    1^T C^-1 1 of their restricted density, and its constant -1/2 [log |C| + log 1^T C^-1 1 + (P - 1) log 2 pi]
    (at C = tau^2 I, `ExchangeableLogNormal`'s)."""
    inv = np.linalg.inv(cov)
    a = inv.sum(axis=1)
    total = float(a.sum())
    q = inv - np.outer(a, a) / total
    constant = -0.5 * (float(np.linalg.slogdet(cov)[1]) + math.log(total) + (len(cov) - 1) * _LOG_2PI)
    return (q + q.T) / 2, constant


@dataclass(frozen=True, kw_only=True)
class NestedByAxis(Recordable, namespace="epistemetry"):
    """The members' log sds about a shared mu (flat, integrated out), each nested axis's members about a center of
    their own: l_p = mu + (the mean of its nested axes' centers c_a) + e_p, c_a ~ N(0, rho tau^2), e_p ~ N(0, (1 -
    rho r_p) tau^2) with r_p its loadings' squares summed (1 on one nested axis, 1/2 on two), and a member on no nested
    axis e_p ~ N(0, tau^2). Each log sd is N(mu, tau^2) marginally, as under `ExchangeableLogNormal`; the hierarchy only
    makes a nested axis's members move together. rho, the share of a nested member's spread that is its axis's, is
    uniform on (0, 1) and integrated by `share_points` Gauss-Legendre points, so the density is a mixture of restricted
    Gaussians, rho -> 0 the exchangeable one. Every member is searched on the log scale.

    `axes` names each member's axes (a pair spread's two), for every member and for any member it may be asked to
    place; `nested` names the axes whose members share a center. A member a fit does not hold is placed at the
    mixture's conditional mean of its log sd given the members the fit holds."""

    name: str
    spreads: tuple[str, ...]
    axes: Mapping[str, frozenset[str]]
    nested: frozenset[str]
    tau: float
    share_points: int

    def __post_init__(self) -> None:
        if not self.spreads:
            raise ValueError("a nested prior needs at least one spread")
        twice = sorted({s for s in self.spreads if self.spreads.count(s) > 1})
        if twice:
            raise ValueError(f"a nested prior names {twice} twice")
        missing = sorted(set(self.spreads) - set(self.axes))
        if missing:
            raise ValueError(f"a nested prior needs every member's axes, and {missing} have none")
        if not self.nested:
            raise ValueError("a nested prior needs at least one axis to nest by")
        if not (math.isfinite(self.tau) and self.tau > 0):
            raise ValueError(f"tau must be finite and positive, got {self.tau}")
        if self.share_points < 1:
            raise ValueError(f"a nested prior needs at least one share point, got {self.share_points}")

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return self.spreads

    @property
    def log_scale(self) -> frozenset[str]:
        return frozenset(self.spreads)

    def shares(self) -> tuple[Float[np.ndarray, "k"], Float[np.ndarray, "k"]]:
        """The rule over rho: its points on (0, 1) and its weights, summing to 1."""
        x, w = np.polynomial.legendre.leggauss(self.share_points)
        return (x + 1) / 2, w / w.sum()

    def covariances(self, members: Sequence[str]) -> Float[np.ndarray, "k p p"]:
        """The log sds' covariance about mu at each share point, over `members` (each of which `axes` names):
        tau^2 (rho Lambda Lambda^T + diag(1 - rho r)), Lambda each member's loading on each nested axis (one over the
        number of nested axes it is on)."""
        unknown = sorted(set(members) - set(self.axes))
        if unknown:
            raise ValueError(f"group {self.name!r} names no axes for {unknown}")
        order = sorted(self.nested)
        loading = np.zeros((len(members), len(order)))
        for i, m in enumerate(members):
            on = [j for j, a in enumerate(order) if a in self.axes[m]]
            if on:
                loading[i, on] = 1.0 / len(on)
        reach = (loading ** 2).sum(axis=1)
        points, _ = self.shares()
        return np.array([self.tau ** 2 * (rho * loading @ loading.T + np.diag(1.0 - rho * reach)) for rho in points])

    @functools.cached_property
    def _components(self) -> tuple[_Component, ...]:
        """Each share point's restricted density over `spreads`, made once: a function of the fields alone."""
        _, weights = self.shares()
        out = []
        for cov, w in zip(self.covariances(self.spreads), weights, strict=True):
            q, constant = _restricted(cov)
            out.append(_Component(log_weight=math.log(w), q=q, constant=constant))
        return tuple(out)

    def _sds(self, theta: Mapping[str, float]) -> np.ndarray:
        sds = np.array([theta[s] for s in self.spreads], dtype=np.float64)
        if not np.all(sds > 0):
            raise ValueError(f"a nested prior's spreads must be positive: {self.spreads}")
        return sds

    def in_logs(self, logs: Float[np.ndarray, "h"]) -> tuple[float, Float[np.ndarray, "h"], Float[np.ndarray, "h h"]]:
        """The density at the log sds `logs` (in `spreads`' order), and its gradient and Hessian in them: with each
        share point's f_k = constant_k - l^T Q_k l / 2 and responsibility r_k, g = sum_k r_k g_k (g_k = -Q_k l) and
        H = sum_k r_k (g_k g_k^T - Q_k) - g g^T."""
        values = np.array([c.log_weight + c.constant - 0.5 * float(logs @ c.q @ logs) for c in self._components])
        total = float(np.logaddexp.reduce(values))
        r = np.exp(values - total)
        slopes = np.array([-c.q @ logs for c in self._components])
        gradient = r @ slopes
        hessian = (np.einsum("k,ki,kj->ij", r, slopes, slopes) - np.einsum("k,kij->ij", r, np.array(
            [c.q for c in self._components])) - np.outer(gradient, gradient))
        return total, gradient, (hessian + hessian.T) / 2

    def log_prior(self, theta: Mapping[str, float]) -> LogPrior:
        sds = self._sds(theta)
        value, gradient, _ = self.in_logs(np.log(sds))
        return LogPrior(value=value, gradient=dict(zip(self.spreads, (gradient / sds).tolist(), strict=True)))

    def log_prior_hessian(self, theta: Mapping[str, float]) -> Float[np.ndarray, "h h"]:
        sds = self._sds(theta)
        _, gradient, hessian = self.in_logs(np.log(sds))
        return _on_sds(gradient, hessian, sds)

    def placed(self, theta: Mapping[str, float], *, members: Sequence[str]) -> dict[str, float]:
        """Each of `members` at exp of its log sd's conditional mean given the members `theta` holds: each share
        point's Gaussian conditional with mu flat (-Q_SS^-1 Q_SF l_F), weighted by its rule weight and the held
        members' restricted density under it."""
        held = sorted(set(members) & set(theta))
        if held:
            raise ValueError(f"{held} are held by the fit, not placed")
        if not members:
            return {}
        fitted = [s for s in self.spreads if s in theta]
        if not fitted:
            raise ValueError(f"the fit holds none of group {self.name!r}'s spreads to place {list(members)} by")
        free = list(members)
        s = len(free)
        logs = np.log(np.array([theta[h] for h in fitted], dtype=np.float64))
        _, weights = self.shares()
        log_evidence, means = [], []
        for cov, w in zip(self.covariances([*free, *fitted]), weights, strict=True):
            q, _ = _restricted(cov)
            means.append(-np.linalg.solve(q[:s, :s], q[:s, s:] @ logs))
            q_f, constant_f = _restricted(cov[s:, s:])
            log_evidence.append(math.log(w) + constant_f - 0.5 * float(logs @ q_f @ logs))
        lv = np.array(log_evidence)
        mean = np.exp(lv - np.logaddexp.reduce(lv)) @ np.array(means)
        return {m: math.exp(float(v)) for m, v in zip(free, mean, strict=True)}
