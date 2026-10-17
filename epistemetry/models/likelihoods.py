"""The likelihood Strategies (the latent-model spec, §3): a link plus a sampling distribution, chosen per observation
kind.

Built so far, for the exact Gaussian path (§5, §10 step 2): the Gaussian sampling distribution's variance, a Strategy
of its own. It is known per observation (a forecast's error), or a declared function of hyperparameters and
per-observation covariates whose parameters are fitted with the spreads: consumer's seed noise,
floor^2 + peak^2 * bump(level), with each observation's level and its arm's peak as covariates, is one (§4's
candidate 1). The binomial, Poisson-binomial, Bernoulli-contrast and mixture Strategies are later steps' (§10).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float


@runtime_checkable
class NoiseVariance(Protocol):
    """The Gaussian sampling distribution's variance per observation."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The names `variance` reads from theta, fitted with the spreads."""
        ...

    @property
    def size(self) -> int:
        """The number of observations it gives a variance for."""
        ...

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        """Each observation's noise variance."""
        ...


def _checked(v: np.ndarray, *, size: int) -> np.ndarray:
    if v.shape != (size,):
        raise ValueError(f"the noise needs one variance per observation, {size}; got shape {v.shape}")
    if not np.all(np.isfinite(v) & (v > 0)):
        raise ValueError("every noise variance must be positive and finite")
    return v


@dataclass(frozen=True, eq=False, kw_only=True)
class KnownVariance:
    """A variance per observation, known: no hyperparameters. Not comparable with `==`: it holds an array."""

    values: Float[np.ndarray, "m"]

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=np.float64)
        if v.ndim != 1:
            raise ValueError(f"a known variance is one value per observation, got shape {v.shape}")
        object.__setattr__(self, "values", _checked(v, size=len(v)))

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    @property
    def size(self) -> int:
        return len(self.values)

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        return self.values


@dataclass(frozen=True, eq=False, kw_only=True)
class VarianceFunction:
    """A declared function of `hyperparameters` and per-observation `covariates` (each one array, one value per
    observation). `function` receives only its own hyperparameters, so the variance cannot read a spread by accident.
    Not comparable with `==`: it holds arrays and a callable."""

    hyperparameters: tuple[str, ...]
    covariates: Mapping[str, Float[np.ndarray, "m"]]
    function: Callable[[Mapping[str, float], Mapping[str, np.ndarray]], np.ndarray]

    def __post_init__(self) -> None:
        if len(set(self.hyperparameters)) != len(self.hyperparameters):
            raise ValueError(f"a variance function names a hyperparameter twice: {self.hyperparameters}")
        if not self.covariates:
            raise ValueError("a variance function needs at least one covariate, which fixes how many observations "
                             "it covers")
        arrays = {k: np.asarray(v, dtype=np.float64) for k, v in self.covariates.items()}
        shapes = {k: a.shape for k, a in arrays.items()}
        if any(len(s) != 1 for s in shapes.values()) or len({s[0] for s in shapes.values()}) != 1:
            raise ValueError(f"a variance function's covariates must be arrays of one length, got {shapes}")
        object.__setattr__(self, "covariates", arrays)

    @property
    def size(self) -> int:
        return len(next(iter(self.covariates.values())))

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        own = {h: float(theta[h]) for h in self.hyperparameters}
        return _checked(np.asarray(self.function(own, self.covariates), dtype=np.float64), size=self.size)
