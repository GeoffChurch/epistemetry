"""The prior over a model's random-effect spreads, as a Strategy.

`epistemetry.ratings.pairwise` has four random-effect spreads per instrument (`TERMS`). Where the data are
thin, what is assumed of them decides the answer, so it is an object chosen once, upstream, and
handed to the sampler; the sampler never asks which it has (a consumer's
docs/specs/2026-09-22-benchmark-design.md §5, §10).

A prior OWNS the parameters that carry the spreads -- the `u` block of the sampler's position --
so a prior with hyperparameters (`Pooled`) adds them there and nowhere else. It reports the log
prior density of `u` with the Jacobian of `u -> spreads` included, and pulls the likelihood's
gradient back through that map.

`PenalizedComplexity` puts independent exponential priors on the spreads; at the rate that makes
P(spread > 1) = 0.05 (`PC_RATE`, Simpson et al., 2017) it is named, `PENALIZED_COMPLEXITY`. Its mode
is zero, so a term is off unless the data demand it. Whether the offsets' scale should be learned
across instruments instead is `Pooled`, and is measured before it is used. Every hyperparameter of
both is required: each changes the answer where the data are thin, so the caller states it where it
is configured, and a forgotten one is a TypeError rather than a value no one chose.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry.stats.priors import PC_RATE
from epistemetry.stats.records import Recordable


class SpreadPrior(Protocol):
    def n_params(self, n_inst: int) -> int: ...

    def start(self, n_inst: int, rng: np.random.Generator) -> np.ndarray: ...

    def spreads(self, u: np.ndarray, n_inst: int) -> np.ndarray:
        """`u` of shape (..., n_params) -> the spreads, (..., 4, n_inst)."""
        ...

    def logp_grad(self, u: np.ndarray, n_inst: int,
                  g_ls: np.ndarray) -> tuple[float, np.ndarray]:
        """The log prior density of `u` (Jacobians included), and its gradient plus `g_ls`
        (the gradient of the rest of the log posterior with respect to the log spreads,
        (4, n_inst)) pulled back to `u`."""
        ...

    def sample(self, rng: np.random.Generator, n_inst: int, n: int) -> np.ndarray:
        """`n` draws of the spreads from the prior: (n, 4, n_inst)."""
        ...

    def record(self) -> dict[str, object]:
        """The prior as data, which `epistemetry.stats.records.revive` rebuilds it from."""
        ...


@dataclass(frozen=True, kw_only=True)
class PenalizedComplexity(Recordable, namespace="epistemetry"):
    """Independent exponential priors on the spreads, at `rate`."""

    rate: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rate) and self.rate > 0.0):
            raise ValueError(f"rate must be positive and finite, got {self.rate}")

    def n_params(self, n_inst: int) -> int:
        return 4 * n_inst

    def start(self, n_inst: int, rng: np.random.Generator) -> np.ndarray:
        return math.log(0.23) + 0.1 * rng.standard_normal(4 * n_inst)

    def spreads(self, u: np.ndarray, n_inst: int) -> np.ndarray:
        return np.asarray(np.exp(u)).reshape(*u.shape[:-1], 4, n_inst)

    def logp_grad(self, u: np.ndarray, n_inst: int,
                  g_ls: np.ndarray) -> tuple[float, np.ndarray]:
        sig = np.exp(u)
        return (float(np.sum(math.log(self.rate) - self.rate * sig + u)),
                g_ls.ravel() + 1.0 - self.rate * sig)

    def sample(self, rng: np.random.Generator, n_inst: int, n: int) -> np.ndarray:
        return rng.exponential(1.0 / self.rate, size=(n, 4, n_inst))


#: The penalized-complexity prior at P(spread > 1) = 0.05, for a caller to choose by name.
PENALIZED_COMPLEXITY = PenalizedComplexity(rate=PC_RATE)


@dataclass(frozen=True, kw_only=True)
class Pooled(Recordable, namespace="epistemetry"):
    """Each term's log spread has a population: `log sigma_ks = m_k + s_k * eps_ks`, with
    `m_k ~ N(mean, mean_sd^2)`, `s_k` half-normal with `scale`, and `eps_ks ~ N(0, 1)`.
    Instruments then borrow strength: one with little data has a spread like its peers', not like
    the penalized-complexity prior's zero. The four terms are pooled separately. consumer's weakly
    informative choice is mean log 0.25, mean_sd 1.5 and scale 1, and how much the answer depends
    on them is measured by its `research/measure_spread_prior.py`."""

    mean: float
    mean_sd: float
    scale: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.mean):
            raise ValueError(f"mean must be finite, got {self.mean}")
        for name, x in (("mean_sd", self.mean_sd), ("scale", self.scale)):
            if not (math.isfinite(x) and x > 0.0):
                raise ValueError(f"{name} must be positive and finite, got {x}")

    def n_params(self, n_inst: int) -> int:
        return 8 + 4 * n_inst

    def start(self, n_inst: int, rng: np.random.Generator) -> np.ndarray:
        return np.concatenate([math.log(0.23) + 0.1 * rng.standard_normal(4),
                               math.log(0.5) + 0.1 * rng.standard_normal(4),
                               0.1 * rng.standard_normal(4 * n_inst)])

    def spreads(self, u: np.ndarray, n_inst: int) -> np.ndarray:
        m, ls, eps = u[..., :4], u[..., 4:8], u[..., 8:].reshape(*u.shape[:-1], 4, n_inst)
        return np.asarray(np.exp(m[..., :, None] + np.exp(ls)[..., :, None] * eps))

    def logp_grad(self, u: np.ndarray, n_inst: int,
                  g_ls: np.ndarray) -> tuple[float, np.ndarray]:
        m, ls, eps = u[:4], u[4:8], u[8:].reshape(4, n_inst)
        s = np.exp(ls)
        lp = float(-0.5 * np.sum(((m - self.mean) / self.mean_sd) ** 2)
                   - 0.5 * np.sum((s / self.scale) ** 2) + np.sum(ls) - 0.5 * np.sum(eps ** 2))
        g = np.empty_like(u)
        g[:4] = -(m - self.mean) / self.mean_sd ** 2 + g_ls.sum(axis=1)
        g[4:8] = -(s / self.scale) ** 2 + 1.0 + s * np.sum(g_ls * eps, axis=1)
        g[8:] = (-eps + g_ls * s[:, None]).ravel()
        return lp, g

    def sample(self, rng: np.random.Generator, n_inst: int, n: int) -> np.ndarray:
        m = rng.normal(self.mean, self.mean_sd, (n, 4, 1))
        s = np.abs(rng.normal(0.0, self.scale, (n, 4, 1)))
        return np.asarray(np.exp(m + s * rng.standard_normal((n, 4, n_inst))))

