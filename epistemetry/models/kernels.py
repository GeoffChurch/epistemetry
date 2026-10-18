"""A kernel per (factor, attribute), and the coordinates ordered attributes sit at (the latent-model spec, §2.3).

A factor's covariance over its levels is the product of its parts' kernels, each declared with the factor, so one
attribute can bring a squared-exponential to one factor and a Markov kernel to another (consumer's size: smooth in its
cell factors, Markov in its seed draws, §2.5). A kernel reads one value per level: a categorical part's level codes,
an ordered part's coordinates. A level held apart (§2.1) has no coordinate (NaN): an ordered kernel relates it to
itself and to nothing else.

Every kernel here is a correlation (its diagonal 1): a factor's spread scales it (``declarations.Spread``). A kernel's
length is a hyperparameter named in the declaration, so two kernels naming one length share it (tying, §2.3), and
the caller supplies its value; nothing here has a default.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float


@runtime_checkable
class Coordinate(Protocol):
    """Where an ordered attribute's level sits."""

    def of(self, level: str) -> float: ...


@dataclass(frozen=True, kw_only=True)
class Log2:
    """The base-2 logarithm of a level spelled as a positive number: consumer's sizes in MiB and vocabulary sizes."""

    def of(self, level: str) -> float:
        try:
            x = float(level)
        except ValueError:
            raise ValueError(f"level {level!r} is not a number, so it has no log2 coordinate") from None
        if not (math.isfinite(x) and x > 0):
            raise ValueError(f"level {level!r} is not a positive finite number, so it has no log2 coordinate")
        return math.log2(x)


@dataclass(frozen=True, kw_only=True)
class Table:
    """Each level's coordinate, declared (consumer's kernel quantile: row_max 0.0, cap90 0.9, ...)."""

    values: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        names = [n for n, _ in self.values]
        if len(set(names)) != len(names):
            raise ValueError(f"a coordinate table names a level twice: {names}")
        bad = [n for n, v in self.values if not math.isfinite(v)]
        if bad:
            raise ValueError(f"coordinates must be finite; {bad} are not")

    def of(self, level: str) -> float:
        for name, value in self.values:
            if name == level:
                return value
        raise ValueError(f"level {level!r} has no coordinate in the table")


@runtime_checkable
class Kernel(Protocol):
    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The names of the hyperparameters `matrix` reads from `theta`."""
        ...

    def check(self, coordinate: Coordinate | None) -> None:
        """Refuse an attribute this kernel cannot read: `None` is a categorical attribute's (no coordinate)."""
        ...

    def matrix(self, a: Float[np.ndarray, "n"], b: Float[np.ndarray, "m"], *,
               theta: Mapping[str, float]) -> Float[np.ndarray, "n m"]:
        """The correlation between levels valued `a` and levels valued `b`."""
        ...


@dataclass(frozen=True, kw_only=True)
class Identity:
    """Independent levels: a categorical attribute's kernel, consumer's only case."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def check(self, coordinate: Coordinate | None) -> None:
        if coordinate is not None:
            raise ValueError("the identity kernel is for categorical attributes, and this one is ordered")

    def matrix(self, a: Float[np.ndarray, "n"], b: Float[np.ndarray, "m"], *,
               theta: Mapping[str, float]) -> Float[np.ndarray, "n m"]:
        return (np.asarray(a)[:, None] == np.asarray(b)[None, :]).astype(np.float64)


def _length(name: str, theta: Mapping[str, float]) -> float:
    value = theta[name]
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"length {name!r} must be positive and finite, got {value}")
    return float(value)


def _held_apart(k: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`k` with every held-apart level (NaN) related to itself only."""
    na, nb = np.isnan(a)[:, None], np.isnan(b)[None, :]
    return np.where(na | nb, (na & nb).astype(np.float64), k)


def _ordered(coordinate: Coordinate | None, kernel: str) -> None:
    if coordinate is None:
        raise ValueError(f"the {kernel} kernel is for ordered attributes, and this one is categorical")


@dataclass(frozen=True, kw_only=True)
class SquaredExponential:
    """exp(-d^2 / (2 l^2)) on the coordinate: consumer's size and V kernels."""

    length: str

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.length,)

    def check(self, coordinate: Coordinate | None) -> None:
        _ordered(coordinate, "squared-exponential")

    def matrix(self, a: Float[np.ndarray, "n"], b: Float[np.ndarray, "m"], *,
               theta: Mapping[str, float]) -> Float[np.ndarray, "n m"]:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        d = np.nan_to_num(a[:, None] - b[None, :])
        return _held_apart(np.exp(-d ** 2 / (2 * _length(self.length, theta) ** 2)), a, b)


@dataclass(frozen=True, kw_only=True)
class Exponential:
    """exp(-|d| / l) on the coordinate (Ornstein-Uhlenbeck): Markov, so its precision over ordered levels is
    tridiagonal; one of the seed draw's two kernels in log size (spec §2.5)."""

    length: str

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.length,)

    def check(self, coordinate: Coordinate | None) -> None:
        _ordered(coordinate, "exponential")

    def matrix(self, a: Float[np.ndarray, "n"], b: Float[np.ndarray, "m"], *,
               theta: Mapping[str, float]) -> Float[np.ndarray, "n m"]:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        d = np.nan_to_num(np.abs(a[:, None] - b[None, :]))
        return _held_apart(np.exp(-d / _length(self.length, theta)), a, b)


@dataclass(frozen=True, kw_only=True)
class FinitePoolNesting:
    """Nested prefixes of one shuffled pool of `pool` (in the levels' own units): the run at size z reads the first z
    of the pool, so two sizes of one draw share the smaller's lines, and with the finite-population correction
    corr = sqrt((1/z2 - 1/Z) / (1/z1 - 1/Z)) for z1 < z2 (spec §2.5; 0.51 between 64 and 128 MiB of 200). The form
    and the length are fixed by the mechanism, so it has no hyperparameter. Reads a log2 coordinate."""

    pool: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.pool) and self.pool > 0):
            raise ValueError(f"the pool must be positive and finite, got {self.pool}")

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def check(self, coordinate: Coordinate | None) -> None:
        if not isinstance(coordinate, Log2):
            raise ValueError("the finite-pool nesting kernel reads sizes, so its attribute's coordinate must be Log2")

    def matrix(self, a: Float[np.ndarray, "n"], b: Float[np.ndarray, "m"], *,
               theta: Mapping[str, float]) -> Float[np.ndarray, "n m"]:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        za, zb = np.exp2(np.nan_to_num(a)), np.exp2(np.nan_to_num(b))
        for z, v in ((za, a), (zb, b)):
            past = z[~np.isnan(v) & (z >= self.pool)]
            if past.size:
                raise ValueError(f"size {float(past[0])} is at or past the pool of {self.pool}: no share of the pool "
                                 "is left to vary")
        lo, hi = np.minimum(za[:, None], zb[None, :]), np.maximum(za[:, None], zb[None, :])
        k = np.sqrt((1 / hi - 1 / self.pool) / (1 / lo - 1 / self.pool))
        return _held_apart(k, a, b)
