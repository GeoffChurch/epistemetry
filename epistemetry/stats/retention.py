"""What a sampled posterior keeps of its draws: the draws, their mean and covariance, or each quantity's own moments.

Three retained forms of one set of draws over named quantities, from most to least:

- `Sample`, the draws themselves, per chain: every readout, ranks and quantiles and any function of the quantities
  jointly;
- `MeanCovariance`: every linear contrast's mean and variance (a difference of two items' qualities, an average over
  a factor's levels);
- `Moments`: each quantity's own mean and variance, the marginal questions.

Each is a monoid under merging chains. `merge` of the forms two sets of chains retain is the form their pooled chains
retain, exactly: concatenation for the sample, and for the moments the pairwise update of Chan, Golub and LeVeque
(*The American Statistician* 1983), so no draw is revisited. `empty` is the identity. Chains sampled apart, or a fit
extended by more chains, keep what one run over all of them would.

Which form is kept is a `Retention`, a Strategy chosen where the fit is asked for: the store that keeps the means
decides it, and a reader asks the form it holds, never which one it is. The sample is the largest by far (draws times
quantities, against quantities squared and quantities), and since a seeded fit is reproducible from its inputs, a
caller can keep it as a cache keyed by the fit's input digest rather than as a record.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

from epistemetry._shape import Float


def _names(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    if a != b:
        raise ValueError(f"merging retained draws of different quantities: {a} and {b}")


@dataclass(frozen=True, kw_only=True)
class Moments:
    """Each quantity's draw count, mean and sum of squared deviations from it."""

    names: tuple[str, ...]
    count: int
    mean: Float[np.ndarray, "k"]
    m2: Float[np.ndarray, "k"]

    def __post_init__(self) -> None:
        if self.count < 0 or self.mean.shape != (len(self.names),) or self.m2.shape != self.mean.shape:
            raise ValueError(f"moments of {len(self.names)} quantities over {self.count} draws: means of shape "
                             f"{self.mean.shape}, squared deviations of shape {self.m2.shape}")

    @classmethod
    def empty(cls, names: Sequence[str]) -> Moments:
        k = len(names)
        return cls(names=tuple(names), count=0, mean=np.zeros(k), m2=np.zeros(k))

    @classmethod
    def of(cls, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> Moments:
        x = chains.reshape(-1, chains.shape[-1])
        mean = x.mean(axis=0) if len(x) else np.zeros(x.shape[1])
        return cls(names=tuple(names), count=len(x), mean=mean, m2=((x - mean) ** 2).sum(axis=0))

    def merge(self, other: Moments) -> Moments:
        _names(self.names, other.names)
        n = self.count + other.count
        if n == 0:
            return self
        delta = other.mean - self.mean
        return Moments(names=self.names, count=n, mean=self.mean + delta * other.count / n,
                       m2=self.m2 + other.m2 + delta ** 2 * self.count * other.count / n)

    def variance(self) -> Float[np.ndarray, "k"]:
        """Each quantity's sample variance; refused for fewer than two draws."""
        if self.count < 2:
            raise ValueError(f"a variance needs two draws, not {self.count}")
        return self.m2 / (self.count - 1)


@dataclass(frozen=True, kw_only=True)
class MeanCovariance:
    """The draw count, the quantities' mean and the sum of their deviations' outer products."""

    names: tuple[str, ...]
    count: int
    mean: Float[np.ndarray, "k"]
    comoment: Float[np.ndarray, "k k"]

    def __post_init__(self) -> None:
        k = len(self.names)
        if self.count < 0 or self.mean.shape != (k,) or self.comoment.shape != (k, k):
            raise ValueError(f"a mean and covariance of {k} quantities over {self.count} draws: mean of shape "
                             f"{self.mean.shape}, comoment of shape {self.comoment.shape}")

    @classmethod
    def empty(cls, names: Sequence[str]) -> MeanCovariance:
        k = len(names)
        return cls(names=tuple(names), count=0, mean=np.zeros(k), comoment=np.zeros((k, k)))

    @classmethod
    def of(cls, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> MeanCovariance:
        x = chains.reshape(-1, chains.shape[-1])
        mean = x.mean(axis=0) if len(x) else np.zeros(x.shape[1])
        dev = x - mean
        return cls(names=tuple(names), count=len(x), mean=mean, comoment=dev.T @ dev)

    def merge(self, other: MeanCovariance) -> MeanCovariance:
        _names(self.names, other.names)
        n = self.count + other.count
        if n == 0:
            return self
        delta = other.mean - self.mean
        return MeanCovariance(names=self.names, count=n, mean=self.mean + delta * other.count / n,
                              comoment=self.comoment + other.comoment
                              + np.outer(delta, delta) * self.count * other.count / n)

    def covariance(self) -> Float[np.ndarray, "k k"]:
        """The sample covariance; refused for fewer than two draws."""
        if self.count < 2:
            raise ValueError(f"a covariance needs two draws, not {self.count}")
        return self.comoment / (self.count - 1)

    def contrast(self, weights: Float[np.ndarray, "k"]) -> tuple[float, float]:
        """The mean and variance of the linear combination `weights` of the quantities."""
        return float(weights @ self.mean), float(weights @ self.covariance() @ weights)


@dataclass(frozen=True, kw_only=True)
class Sample:
    """The draws, chain by chain: `chains[c, d, j]` is chain c's d-th draw of quantity j."""

    names: tuple[str, ...]
    chains: Float[np.ndarray, "c d k"]

    def __post_init__(self) -> None:
        if self.chains.ndim != 3 or self.chains.shape[2] != len(self.names):
            raise ValueError(f"draws of {len(self.names)} quantities must be (chains, draws, quantities), not "
                             f"{self.chains.shape}")

    @classmethod
    def empty(cls, names: Sequence[str]) -> Sample:
        return cls(names=tuple(names), chains=np.zeros((0, 0, len(names))))

    @classmethod
    def of(cls, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> Sample:
        return cls(names=tuple(names), chains=chains)

    @property
    def count(self) -> int:
        return self.chains.shape[0] * self.chains.shape[1]

    def merge(self, other: Sample) -> Sample:
        """The chains of both. Chains of different lengths are refused: the split diagnostics read every chain alike."""
        _names(self.names, other.names)
        if not other.count:
            return self
        if not self.count:
            return other
        if self.chains.shape[1] != other.chains.shape[1]:
            raise ValueError(f"merging chains of {self.chains.shape[1]} and {other.chains.shape[1]} draws")
        return Sample(names=self.names, chains=np.concatenate([self.chains, other.chains]))

    def flat(self) -> Float[np.ndarray, "D k"]:
        return self.chains.reshape(-1, len(self.names))


R_co = TypeVar("R_co", Moments, MeanCovariance, Sample, covariant=True)


class Retention(Protocol[R_co]):
    """What a fit keeps of draws of named quantities."""

    def retain(self, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> R_co: ...


@dataclass(frozen=True, kw_only=True)
class KeepMoments:
    def retain(self, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> Moments:
        return Moments.of(names, chains)


@dataclass(frozen=True, kw_only=True)
class KeepMeanCovariance:
    def retain(self, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> MeanCovariance:
        return MeanCovariance.of(names, chains)


@dataclass(frozen=True, kw_only=True)
class KeepSample:
    def retain(self, names: Sequence[str], chains: Float[np.ndarray, "c d k"]) -> Sample:
        return Sample.of(names, chains)
