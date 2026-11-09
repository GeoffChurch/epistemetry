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
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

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


class KernelGradient(NamedTuple):
    """A kernel's derivatives at each of some pairs of values: in each of its hyperparameters, and in the pair's first
    and second value (the coordinates, which a shifted part's offsets move; `models.lgm.Shifted`). Zero wherever the
    correlation does not vary: at a held-apart level, and for a kernel of codes. At a kernel's kink (two coordinates
    meeting under `Exponential` or `FinitePoolNesting`) each is the mean of its two one-sided slopes, zero, which is
    also what two levels moved together read."""

    hyperparameters: Mapping[str, np.ndarray]
    first: np.ndarray
    second: np.ndarray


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

    def pairs(self, a: Float[np.ndarray, "p"], b: Float[np.ndarray, "p"], *,
              theta: Mapping[str, float]) -> Float[np.ndarray, "p"]:
        """The correlation between the level valued `a[i]` and the level valued `b[i]`, for each i: `matrix`'s entries
        at those pairs alone, bit for bit (one formula, `_Elementwise`), so a caller reading a few pairs of many
        levels never forms the whole matrix."""
        ...

    def pair_gradients(self, a: Float[np.ndarray, "p"], b: Float[np.ndarray, "p"], *,
                       theta: Mapping[str, float]) -> KernelGradient:
        """`pairs`' derivatives at each pair: in each hyperparameter, in `a[i]` and in `b[i]`."""
        ...


class _Elementwise(ABC):
    """A kernel that is one formula of each pair of values (`between`, broadcasting), so `matrix` (every pair of `a`
    and `b`) and `pairs` (`a[i]` with `b[i]`) compute each entry by the same operations: the same bits."""

    @abstractmethod
    def between(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> np.ndarray:
        """The correlation at each pair of `a` and `b` (broadcast against each other)."""

    def matrix(self, a: Float[np.ndarray, "n"], b: Float[np.ndarray, "m"], *,
               theta: Mapping[str, float]) -> Float[np.ndarray, "n m"]:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        return self.between(a[:, None], b[None, :], theta=theta)

    def pairs(self, a: Float[np.ndarray, "p"], b: Float[np.ndarray, "p"], *,
              theta: Mapping[str, float]) -> Float[np.ndarray, "p"]:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.ndim != 1 or a.shape != b.shape:
            raise ValueError(f"pairs reads two values per pair: shapes {a.shape} and {b.shape}")
        return self.between(a, b, theta=theta)

    @abstractmethod
    def between_gradients(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> KernelGradient:
        """`between`'s derivatives at each pair of `a` and `b` (broadcast against each other)."""

    def pair_gradients(self, a: Float[np.ndarray, "p"], b: Float[np.ndarray, "p"], *,
                       theta: Mapping[str, float]) -> KernelGradient:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.ndim != 1 or a.shape != b.shape:
            raise ValueError(f"pair_gradients reads two values per pair: shapes {a.shape} and {b.shape}")
        return self.between_gradients(a, b, theta=theta)


@dataclass(frozen=True, kw_only=True)
class Identity(_Elementwise):
    """Independent levels: a categorical attribute's kernel, consumer's only case."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def check(self, coordinate: Coordinate | None) -> None:
        if coordinate is not None:
            raise ValueError("the identity kernel is for categorical attributes, and this one is ordered")

    def between(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> np.ndarray:
        return (a == b).astype(np.float64)

    def between_gradients(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> KernelGradient:
        zero = np.zeros(np.broadcast_shapes(a.shape, b.shape))      # codes are not coordinates: nothing moves them
        return KernelGradient(hyperparameters={}, first=zero, second=zero)


def _length(name: str, theta: Mapping[str, float]) -> float:
    value = theta[name]
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"length {name!r} must be positive and finite, got {value}")
    return float(value)


def _held_apart(k: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`k` with every held-apart level (NaN) related to itself only (`a` and `b` broadcasting against `k`)."""
    na, nb = np.isnan(a), np.isnan(b)
    return np.where(na | nb, (na & nb).astype(np.float64), k)


def _related(d: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`d` with zero wherever either level is held apart (NaN): its correlation there is 0 or 1 whatever moves."""
    return np.where(np.isnan(a) | np.isnan(b), 0.0, d)


def _ordered(coordinate: Coordinate | None, kernel: str) -> None:
    if coordinate is None:
        raise ValueError(f"the {kernel} kernel is for ordered attributes, and this one is categorical")


@dataclass(frozen=True, kw_only=True)
class SquaredExponential(_Elementwise):
    """exp(-d^2 / (2 l^2)) on the coordinate: consumer's size and V kernels."""

    length: str

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.length,)

    def check(self, coordinate: Coordinate | None) -> None:
        _ordered(coordinate, "squared-exponential")

    def between(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> np.ndarray:
        d = np.nan_to_num(a - b)
        return _held_apart(np.exp(-d ** 2 / (2 * _length(self.length, theta) ** 2)), a, b)

    def between_gradients(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> KernelGradient:
        length = _length(self.length, theta)
        d = np.nan_to_num(a - b)
        k = np.exp(-d ** 2 / (2 * length ** 2))
        first = _related(-k * d / length ** 2, a, b)
        return KernelGradient(hyperparameters={self.length: _related(k * d ** 2 / length ** 3, a, b)},
                              first=first, second=-first)


@dataclass(frozen=True, kw_only=True)
class Exponential(_Elementwise):
    """exp(-|d| / l) on the coordinate (Ornstein-Uhlenbeck): Markov, so its precision over ordered levels is
    tridiagonal; one of the seed draw's two kernels in log size (spec §2.5)."""

    length: str

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.length,)

    def check(self, coordinate: Coordinate | None) -> None:
        _ordered(coordinate, "exponential")

    def between(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> np.ndarray:
        d = np.nan_to_num(np.abs(a - b))
        return _held_apart(np.exp(-d / _length(self.length, theta)), a, b)

    def between_gradients(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> KernelGradient:
        length = _length(self.length, theta)
        d = np.nan_to_num(a - b)
        k = np.exp(-np.abs(d) / length)
        first = _related(-k * np.sign(d) / length, a, b)             # the kink at d = 0 reads 0 on both sides
        return KernelGradient(hyperparameters={self.length: _related(k * np.abs(d) / length ** 2, a, b)},
                              first=first, second=-first)


@dataclass(frozen=True, kw_only=True)
class FinitePoolNesting(_Elementwise):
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

    def between(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> np.ndarray:
        za, zb = np.exp2(np.nan_to_num(a)), np.exp2(np.nan_to_num(b))
        for z, v in ((za, a), (zb, b)):
            past = z[~np.isnan(v) & (z >= self.pool)]
            if past.size:
                raise ValueError(f"size {float(past[0])} is at or past the pool of {self.pool}: no share of the pool "
                                 "is left to vary")
        lo, hi = np.minimum(za, zb), np.maximum(za, zb)
        k = np.sqrt((1 / hi - 1 / self.pool) / (1 / lo - 1 / self.pool))
        return _held_apart(k, a, b)

    def between_gradients(self, a: np.ndarray, b: np.ndarray, *, theta: Mapping[str, float]) -> KernelGradient:
        """With u(z) = 1/z - 1/Z and z = 2^c, k = sqrt(u(hi) / u(lo)) and d log u / dc = -log 2 / (1 - z/Z): the
        larger size's coordinate lowers k and the smaller's raises it, and at equal sizes (the kink) both read 0."""
        k = self.between(a, b, theta=theta)
        za, zb = np.exp2(np.nan_to_num(a)), np.exp2(np.nan_to_num(b))
        raises = np.sign(zb - za)                                    # +1 where `a` is the smaller size
        half = 0.5 * math.log(2.0) * k
        return KernelGradient(hyperparameters={}, first=_related(raises * half / (1 - za / self.pool), a, b),
                              second=_related(-raises * half / (1 - zb / self.pool), a, b))
