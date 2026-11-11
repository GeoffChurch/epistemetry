"""The design declarations compile to over a caller's units, and its aliasing readout.

A unit is one observation (a run, a verdict). A factor reads rows: a plain factor its observation's own row, a
composed one (`declarations.Composed`) the rows it names, each a member's levels joined with the observation's own or
the observation's own, each weighted (a Bradley-Terry verdict reads its two items at +1 and -1). A row reads the
factor at one level, scaled by the spread its group names, or not at all where the factor does not apply (an attribute
absent under `NotApplicable`); the observation's reading is its rows' readings summed with their weights
(`CompiledFactor.observed`). The exact Gaussian Strategy reads plain factors only.

**Centering**: a factor declared `Orthogonal` has its effects constrained to average to zero over each of its
constituents' levels, its correlation over its levels gain times Pi (`declarations.Projection`), set once the factors
are compiled; a `Raw` one has none.

**The drop rule**, applied once per compilation:
- an ordered part at one level among the units the factor applies to drops out of the factor's tuple, not the
  factor (on a design at one V, the factors keep their curves over size); a shifted part's level is its
  coordinate in its group, since the groups' offsets move them apart;
- a factor whose units fall into fewer than two classes is left out, a unit the factor does not apply to counting as
  a class of its own (a depth of the arm tree with one applicable arm still adds its shift to that arm), and so is an
  orthogonal factor whose Pi has rank 0, as adding no direction beyond its constituents;
- factors with one structure (the partition, kernels, spread grouping and correlation, `_signature`) whose sum is again a factor
  of that structure (`_sums_to_one`: no covariance between spread groups) are merged into one compiled factor, the first main factor among them or else the first declared, which carries the others' names
  (`CompiledFactor.merged`): the comparisons see only their sum, so kept apart they would take a share of the spread
  each and leave the sampler a ridge between them (a field that records an item's topic under a second name). One share
  per merged factor, not one per name, so a field recording the same split again moves nothing. The merge is computed
  per compilation, so factors that split later units differently are separate there. `Design.structure` names what was
  kept, merged and left out; the aliasing readout still reads every merged main factor.

**Aliasing** is read from the compiled design alone, before any data are spent, over
its main categorical factors: complete aliases are the null space of an intercept and the level indicators, one per
free column of its reduced row echelon form; partial ones are indicators of different factors correlating beyond a
threshold the caller states.

**The exact Gaussian Strategy**: identity link and Gaussian sampling, its variance a Strategy
(`likelihoods`). The marginal covariance over the observations is N + U C U^T: the carried factors as latent cells
(units reading every carried factor at one level and spread share a cell), the normal-prior fixed columns as latent
effects, and in N the noise and the factors a `Folding` Strategy folds, block-diagonal by the groups they relate.
Everything goes through Woodbury with the symmetric B = I + L^T U^T N^-1 U L (C = L L^T), the REML correction
-1/2 log |X^T Sigma^-1 X| included; folding changes no number, only the cost. A shifted part's offsets are
hyperparameters under a normal prior, and the model's `hyperpriors` (`hyperpriors.HyperPrior`, a Strategy: a group of
spreads' exchangeable log-normal) state priors over others; their log density with the offsets'
(`ExactGaussian.log_prior`) is what the fit adds to the restricted log-likelihood and reports apart from it.

**The exact gradient.** With
P = Sigma^-1 - Sigma^-1 X (X^T Sigma^-1 X)^-1 X^T Sigma^-1, the restricted log-likelihood's derivative in a
hyperparameter t is -1/2 tr(P dSigma/dt) + 1/2 (P y)^T (dSigma/dt) (P y), so it is the inner product of dSigma/dt with
Q = -1/2 P + 1/2 (P y)(P y)^T, read where dSigma/dt is not zero: between the latent cells for a carried factor
(U^T Q U, once per evaluation), on the diagonal for the noise, and within the noise blocks for a folded factor
(`ExactGaussian.restricted_gradient`). Each piece that holds a hyperparameter states its own derivative beside its
value: a kernel in its hyperparameters and its coordinates (`kernels.KernelGradient`), a scale (`weight_gradient`), a
shift (`Shift.gradient`), a noise (`variance_gradient`, `bound_gradient`); a compiled factor chains them
(`CompiledFactor.pullback`), and nothing there asks which piece it holds.
"""
from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp

from epistemetry._shape import Float, Int
from epistemetry.models.hyperpriors import HyperPrior, LogPrior
from epistemetry.models.declarations import (
    ABSENT, Composed, Composite, Declarations, Factor, Flat, Itself, Loading, Member, Nesting, Normal, Observation,
    Orthogonal, Part, Projection, Raw, Scale, ScaledSpread, ShiftedPart,
)
from epistemetry.models._threads import one_blas_thread
from epistemetry.models.kernels import Identity, Kernel
from epistemetry.models.likelihoods import NoiseVariance

#: How a joint level's parts are joined in a label.
LEVEL_JOIN = " | "


def level_label(factor: str, level: str) -> str:
    """How a level is named beside its factor's: `factor=level`, in aliases and in readouts."""
    return f"{factor}={level}"


def _sums(index: Int[np.ndarray, "k"], weights: Float[np.ndarray, "k"], size: int) -> Float[np.ndarray, "size"]:
    """`weights` summed by `index`, over 0 to `size` - 1 (`np.bincount`, which gives integers when there are none)."""
    return np.asarray(np.bincount(index, weights=weights, minlength=size), dtype=np.float64)


def _level_sums(index: Int[np.ndarray, "k"], rows: Float[np.ndarray, "k c"], size: int) -> Float[np.ndarray, "size c"]:
    """`rows` summed by `index`, row by row, over 0 to `size` - 1: a sparse indicator's transpose times `rows`."""
    indicator = sp.csr_matrix((np.ones(len(index)), (index, np.arange(len(index)))), shape=(size, len(index)))
    return np.asarray(indicator @ rows, dtype=np.float64)


class FactorTangents(NamedTuple):
    """A compiled factor's forward derivatives (`CompiledFactor.tangents`): each of its hyperparameters' derivative
    of every row's reading, and of the correlation at each of some level pairs (zero where it does not move them)."""

    readings: Mapping[str, Float[np.ndarray, "n"]]
    correlation: Mapping[str, Float[np.ndarray, "p"]]


@dataclass(frozen=True, kw_only=True)
class Unscaled:
    """A spread with no scale: every reading weighted 1 (a factor declared with a plain or grouped spread)."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def weight(self, values: Float[np.ndarray, "k"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "k"]:
        return np.ones(len(values))

    def weight_gradient(self, values: Float[np.ndarray, "k"], *,
                        theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "k"]]:
        return {}


@runtime_checkable
class Shift(Protocol):
    """How a compiled part's levels read its kernel: at their values, or moved by their group's offset."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The offsets its levels read."""
        ...

    def at(self, values: Float[np.ndarray, "L"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "L"]:
        """What the kernel reads at each level, from the part's `values` there."""
        ...

    def gradient(self, moved: Float[np.ndarray, "L"]) -> Mapping[str, float]:
        """Each offset's derivative of a quantity whose derivative in what the kernel reads at each level (`at`) is
        `moved`."""
        ...

    def priors(self, levels: Int[np.ndarray, "k"]) -> dict[str, str]:
        """Each offset `levels` read, and its prior sd."""
        ...

    def key(self, levels: Sequence[int]) -> tuple[str | None, ...]:
        """The offset each of `levels` reads (None where nothing moves it): with its values, what the part reads
        there."""
        ...

    def jacobian(self) -> Mapping[str, Float[np.ndarray, "L"]]:
        """Each offset's derivative of what the kernel reads at each level (`at`): `gradient`'s transpose, the
        forward derivative a second-order quantity reads (`CompiledFactor.tangents`)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Unshifted:
    """A part every level reads at its own value (`declarations.Part`)."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def at(self, values: Float[np.ndarray, "L"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "L"]:
        return values

    def gradient(self, moved: Float[np.ndarray, "L"]) -> Mapping[str, float]:
        return {}

    def priors(self, levels: Int[np.ndarray, "k"]) -> dict[str, str]:
        return {}

    def key(self, levels: Sequence[int]) -> tuple[str | None, ...]:
        return (None,) * len(levels)

    def jacobian(self) -> Mapping[str, Float[np.ndarray, "L"]]:
        return {}


@dataclass(frozen=True, eq=False, kw_only=True)
class Shifted:
    """A shifted part over a factor's levels (`declarations.ShiftedPart`): level l reads its coordinate plus the offset
    `offsets[offset_of[l]]`, each offset with the prior sd `prior`. Not comparable with `==`: it holds an array."""

    offsets: tuple[str, ...]                     #: the offsets its levels read, sorted
    offset_of: Int[np.ndarray, "L"]              #: each level's in `offsets`
    prior: str

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return self.offsets

    def at(self, values: Float[np.ndarray, "L"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "L"]:
        d = np.array([theta[o] for o in self.offsets], dtype=np.float64)
        return np.asarray(values + d[self.offset_of])

    def gradient(self, moved: Float[np.ndarray, "L"]) -> Mapping[str, float]:
        """An offset moves every level that reads it by itself, so its derivative is theirs summed."""
        per_offset = _sums(self.offset_of, moved, len(self.offsets))
        return dict(zip(self.offsets, per_offset.tolist(), strict=True))

    def priors(self, levels: Int[np.ndarray, "k"]) -> dict[str, str]:
        return {self.offsets[k]: self.prior for k in np.unique(self.offset_of[levels]).tolist()}

    def key(self, levels: Sequence[int]) -> tuple[str | None, ...]:
        return tuple(self.offsets[int(self.offset_of[k])] for k in levels)

    def jacobian(self) -> Mapping[str, Float[np.ndarray, "L"]]:
        """An offset moves the levels that read it one for one, and no other."""
        return {o: (self.offset_of == k).astype(np.float64) for k, o in enumerate(self.offsets)}


@runtime_checkable
class Composition(Protocol):
    """How a compiled factor's rows make its observations' readings."""

    def matrix(self, rows: int) -> sp.csr_matrix:
        """The observations-by-rows weights: an observation's reading is this times its rows' readings."""
        ...

    def key(self) -> Hashable:
        """What it reads, for telling two factors' structures apart."""
        ...


@dataclass(frozen=True, kw_only=True)
class Own:
    """A plain factor's: its rows are the observations' own, each at weight 1."""

    def matrix(self, rows: int) -> sp.csr_matrix:
        return sp.identity(rows, format="csr", dtype=np.float64)

    def key(self) -> Hashable:
        return ()


@dataclass(frozen=True, eq=False, kw_only=True)
class Readings:
    """A composed factor's: its row r is a reading of observation `observation_of[r]`, weighted `weight[r]` (its
    reads in turn, each over every observation). Not comparable with `==`: it holds arrays."""

    units: int
    observation_of: Int[np.ndarray, "rows"]
    weight: Float[np.ndarray, "rows"]
    reads: tuple[str, ...]                       #: each read's row and weight, as declared

    def matrix(self, rows: int) -> sp.csr_matrix:
        if rows != len(self.observation_of):
            raise ValueError(f"the factor has {len(self.observation_of)} rows, not {rows}")
        return sp.csr_matrix((self.weight, (self.observation_of, np.arange(rows))), shape=(self.units, rows))

    def key(self) -> Hashable:
        return self.reads, tuple(self.weight.tolist())


@dataclass(frozen=True, eq=False, kw_only=True)
class CompiledFactor:
    """One factor over its rows: the units' own for a plain factor, its reads' for a composed one (`composition`).
    Not comparable with `==`: it holds arrays."""

    name: str
    main: bool                                   #: declared as a tuple of one
    parts: tuple[str, ...]                       #: its attributes, less ordered ones at one level
    kernels: tuple[Kernel, ...]                  #: each part's kernel
    ordered: tuple[bool, ...]                    #: whether each part's attribute is ordered
    levels: tuple[tuple[str, ...], ...]          #: each level's part labels, then `by=group` per group not a part
    values: tuple[Float[np.ndarray, "L"], ...]   #: per part, its coordinate or code at each level
    shifts: tuple[Shift, ...]                    #: per part, how its levels move what its kernel reads
    level_of: Int[np.ndarray, "n"]               #: each row's level, -1 where the factor does not apply
    spreads: tuple[str, ...]                     #: the spreads its units are scaled by
    spread_of: Int[np.ndarray, "n"]              #: each row's spread in `spreads`, -1 where it does not apply
    signed: bool                                 #: its spreads are loadings (`declarations.Loading`), of either sign
    scale: Scale | Unscaled                      #: the spread's weight per unit
    scale_at: Float[np.ndarray, "S"]             #: the distinct coordinates the scale reads
    scale_of: Int[np.ndarray, "n"]               #: each row's in `scale_at`, -1 where it does not apply
    composition: Own | Readings                  #: how its rows make the observations' readings
    centering: Raw | Orthogonal                   #: as declared
    #: An orthogonal factor's correlation over its levels (`declarations.Projection`: gain times Pi), in place of the
    #: kernels' identity; None for a raw one. Set by `Design.of`, which knows its constituents.
    projection: Projection | None
    #: The declared factors of its structure compiled into it, in declaration order (`Design.of`): their names read it.
    merged: tuple[CompiledFactor, ...]

    @property
    def names(self) -> tuple[str, ...]:
        """Its own name, then each merged factor's."""
        return (self.name, *(m.name for m in self.merged))

    def label(self, level: int) -> str:
        return LEVEL_JOIN.join(self.levels[level])

    @property
    def offsets(self) -> tuple[str, ...]:
        """The offsets its shifted parts read."""
        return tuple(dict.fromkeys(o for s in self.shifts for o in s.hyperparameters))

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The hyperparameters its covariance reads."""
        return tuple(dict.fromkeys((*self.spreads, *self.scale.hyperparameters,
                                    *(h for k in self.kernels for h in k.hyperparameters), *self.offsets)))

    def correlation(self, theta: Mapping[str, float]) -> Float[np.ndarray, "L L"]:
        """The product of its parts' kernels over its levels."""
        return self._correlation(np.arange(len(self.levels)), np.arange(len(self.levels)), theta)

    def _correlation(self, a: Int[np.ndarray, "i"], b: Int[np.ndarray, "j"],
                     theta: Mapping[str, float]) -> Float[np.ndarray, "i j"]:
        """The product of its parts' kernels between levels `a` and levels `b` (a kernel is a function of each pair
        of values, so this is the full correlation's block), each read where its shift puts the levels; gain times Pi's block
        for an orthogonal factor, whose kernels are the identity."""
        if self.projection is not None:
            return np.asarray(self.projection.gain * self.projection.projector[np.ix_(a, b)])
        k = np.ones((len(a), len(b)))
        for kernel, v, shift in zip(self.kernels, self.values, self.shifts, strict=True):
            at = shift.at(v, theta=theta)
            k = k * kernel.matrix(at[a], at[b], theta=theta)
        return k

    def pair_correlation(self, a: Int[np.ndarray, "p"], b: Int[np.ndarray, "p"],
                         theta: Mapping[str, float]) -> Float[np.ndarray, "p"]:
        """The product of its parts' kernels between level `a[i]` and level `b[i]`, for each i: `_correlation`'s
        entries at those pairs, bit for bit (each kernel's `pairs`, multiplied in the same order)."""
        if self.projection is not None:
            return np.asarray(self.projection.gain * self.projection.projector[a, b])
        k = np.ones(len(a))
        for kernel, v, shift in zip(self.kernels, self.values, self.shifts, strict=True):
            at = shift.at(v, theta=theta)
            k = k * kernel.pairs(at[a], at[b], theta=theta)
        return k

    def readings(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n"]:
        """Each unit's weight on its level: its spread times its scale's weight, zero where the factor does not
        apply."""
        out = np.zeros(len(self.level_of))
        on = self.level_of >= 0
        sd = np.array([theta[s] for s in self.spreads], dtype=np.float64)
        w = self.scale.weight(self.scale_at, theta=theta)
        out[on] = sd[self.spread_of[on]] * w[self.scale_of[on]]
        return out

    def pullback(self, theta: Mapping[str, float], *, readings: Float[np.ndarray, "n"],
                 level_a: Int[np.ndarray, "p"], level_b: Int[np.ndarray, "p"],
                 correlation: Float[np.ndarray, "p"]) -> dict[str, float]:
        """The derivative, in each of its hyperparameters, of a quantity that reads this factor through its rows'
        readings and its levels' correlations: `readings[r]` is the quantity's derivative in row r's reading
        (`readings`), and `correlation[i]` its derivative in the correlation between levels `level_a[i]` and
        `level_b[i]` (`pair_correlation`). The chain rule over what it is built from, each piece giving its own
        derivative: a reading is its spread times its scale's weight (`Scale.weight_gradient`); the correlation is the
        product of its parts' kernels, each in its hyperparameters and in the coordinates its shift moves
        (`Kernel.pair_gradients`, `Shift.gradient`). An orthogonal factor's correlation is a constant. A name two
        pieces share (a length tied across two parts) gets their sum."""
        out = dict.fromkeys(self.hyperparameters, 0.0)
        on = self.level_of >= 0
        sd = np.array([theta[s] for s in self.spreads], dtype=np.float64)
        spread_of, scale_of, read = self.spread_of[on], self.scale_of[on], readings[on]
        w = self.scale.weight(self.scale_at, theta=theta)
        per_spread = _sums(spread_of, read * w[scale_of], len(self.spreads))
        for name, d in zip(self.spreads, per_spread.tolist(), strict=True):
            out[name] += d
        for name, dw in self.scale.weight_gradient(self.scale_at, theta=theta).items():
            out[name] += float(read @ (sd[spread_of] * dw[scale_of]))
        if self.projection is not None:
            return out
        at = [shift.at(v, theta=theta) for v, shift in zip(self.values, self.shifts, strict=True)]
        ks = [kernel.pairs(x[level_a], x[level_b], theta=theta) for kernel, x in zip(self.kernels, at, strict=True)]
        for j, (kernel, shift) in enumerate(zip(self.kernels, self.shifts, strict=True)):
            if not kernel.hyperparameters and not shift.hyperparameters:
                continue                         # nothing here to differentiate in: its derivatives would be unread
            others = correlation
            for i, k in enumerate(ks):
                if i != j:
                    others = others * k
            g = kernel.pair_gradients(at[j][level_a], at[j][level_b], theta=theta)
            for name, dk in g.hyperparameters.items():
                out[name] += float(others @ dk)
            moved = (_sums(level_a, others * g.first, len(self.levels))
                     + _sums(level_b, others * g.second, len(self.levels)))
            for name, d in shift.gradient(moved).items():
                out[name] += d
        return out

    def tangents(self, theta: Mapping[str, float], *, level_a: Int[np.ndarray, "p"],
                 level_b: Int[np.ndarray, "p"]) -> FactorTangents:
        """`pullback`'s forward counterpart: each of its hyperparameters' derivative of every row's reading
        (`readings`) and of the correlation between levels `level_a[i]` and `level_b[i]` (`pair_correlation`), the
        same chain rule taken the other way. What a second-order quantity reads, where the gradient's one adjoint
        is replaced by one per hyperparameter (`ExactGaussian.restricted_curvature`, `posterior_tangents`)."""
        n = len(self.level_of)
        readings = {h: np.zeros(n) for h in self.hyperparameters}
        correlation = {h: np.zeros(len(level_a)) for h in self.hyperparameters}
        rows = np.flatnonzero(self.level_of >= 0)
        sd = np.array([theta[s] for s in self.spreads], dtype=np.float64)
        w = self.scale.weight(self.scale_at, theta=theta)
        spread_of, scale_of = self.spread_of[rows], self.scale_of[rows]
        for s, name in enumerate(self.spreads):
            mine = spread_of == s
            readings[name][rows[mine]] += w[scale_of[mine]]
        for name, dw in self.scale.weight_gradient(self.scale_at, theta=theta).items():
            readings[name][rows] += sd[spread_of] * dw[scale_of]
        if self.projection is not None:
            return FactorTangents(readings=readings, correlation=correlation)
        at = [shift.at(v, theta=theta) for v, shift in zip(self.values, self.shifts, strict=True)]
        ks = [kernel.pairs(x[level_a], x[level_b], theta=theta) for kernel, x in zip(self.kernels, at, strict=True)]
        for j, (kernel, shift) in enumerate(zip(self.kernels, self.shifts, strict=True)):
            if not kernel.hyperparameters and not shift.hyperparameters:
                continue
            others = np.ones(len(level_a))
            for i, k in enumerate(ks):
                if i != j:
                    others = others * k
            g = kernel.pair_gradients(at[j][level_a], at[j][level_b], theta=theta)
            for name, dk in g.hyperparameters.items():
                correlation[name] += others * dk
            for name, moves in shift.jacobian().items():
                correlation[name] += others * (g.first * moves[level_a] + g.second * moves[level_b])
        return FactorTangents(readings=readings, correlation=correlation)

    def cross_tangents(self, theta: Mapping[str, float], a: Int[np.ndarray, "i"], b: Int[np.ndarray, "j"],
                       v: Float[np.ndarray, "j k"]) -> dict[str, Float[np.ndarray, "i k"]]:
        """Each of its hyperparameters' derivative of `cross(theta, a, b)`, applied to `v`: with W the readings and K
        the correlation, d(W_a K W_b) = dW_a K W_b + W_a K dW_b + W_a dK W_b, each product taken through the levels
        `b` reads (their rows of `v` summed by level), so no units-by-units derivative is formed."""
        la, lb = self.level_of[a], self.level_of[b]
        ua, inverse_a = np.unique(np.where(la >= 0, la, 0), return_inverse=True)
        ub, inverse_b = np.unique(np.where(lb >= 0, lb, 0), return_inverse=True)
        ia, ib = np.asarray(inverse_a).reshape(-1), np.asarray(inverse_b).reshape(-1)
        k = self._correlation(ua, ub, theta)
        t = self.tangents(theta, level_a=np.repeat(ua, len(ub)), level_b=np.tile(ub, len(ua)))
        w = self.readings(theta)
        by_level = _level_sums(ib, w[b][:, None] * v, len(ub))
        through = k[ia] @ by_level                                   # K W_b v, at a's levels
        out = {}
        for h in self.hyperparameters:
            dw = t.readings[h]
            dk = t.correlation[h].reshape(len(ua), len(ub))
            moved = dw[a][:, None] * through + w[a][:, None] * (dk[ia] @ by_level)
            if np.any(dw[b]):
                moved += w[a][:, None] * (k[ia] @ _level_sums(ib, dw[b][:, None] * v, len(ub)))
            out[h] = moved
        return out

    def incidence(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n L"]:
        """A_F: which level each unit reads, weighted by its spread and scale (zero rows where it does not apply)."""
        a = np.zeros((len(self.level_of), len(self.levels)))
        on = self.level_of >= 0
        a[np.flatnonzero(on), self.level_of[on]] = self.readings(theta)[on]
        return a

    def observed(self, theta: Mapping[str, float]) -> sp.csr_matrix:
        """J_F, the observations by the levels: each observation's rows' readings summed with their weights, a level
        two of its rows read with opposite weights canceling (an attribute level both items of a verdict share)."""
        on = np.flatnonzero(self.level_of >= 0)
        a = sp.csr_matrix((self.readings(theta)[on], (on, self.level_of[on])),
                          shape=(len(self.level_of), len(self.levels)))
        out = sp.csr_matrix(self.composition.matrix(len(self.level_of)) @ a)
        out.eliminate_zeros()
        return out

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n"]:
        """Each unit's variance of this factor's effect (every kernel is a correlation, its diagonal 1)."""
        return self.readings(theta) ** 2

    def cross(self, theta: Mapping[str, float], a: Int[np.ndarray, "i"],
              b: Int[np.ndarray, "j"]) -> Float[np.ndarray, "i j"]:
        """A_F[a] K_F A_F[b]^T, the covariance this factor puts between units `a` and units `b`, over the levels they
        read only: a factor with thousands of levels (a seed draw) never forms its whole correlation."""
        return self._cross(self.readings(theta), theta, a, b)

    def _cross(self, w: Float[np.ndarray, "n"], theta: Mapping[str, float], a: Int[np.ndarray, "i"],
               b: Int[np.ndarray, "j"]) -> Float[np.ndarray, "i j"]:
        la, lb = self.level_of[a], self.level_of[b]
        ua, ia = np.unique(np.where(la >= 0, la, 0), return_inverse=True)
        ub, ib = np.unique(np.where(lb >= 0, lb, 0), return_inverse=True)
        k = self._correlation(ua, ub, theta)
        return np.asarray(w[a][:, None] * k[np.ix_(ia.reshape(-1), ib.reshape(-1))] * w[b][None, :])


@dataclass(frozen=True, eq=False, kw_only=True)
class FixedColumns:
    """The fixed effects' design columns over the units, each with its effect's prior. Not comparable with `==`."""

    labels: tuple[str, ...]                      #: `effect[column]`
    x: Float[np.ndarray, "n p"]
    priors: tuple[Flat | Normal, ...]


@dataclass(frozen=True, kw_only=True)
class Alias:
    levels: tuple[str, ...]        #: `factor=level` labels one null-space direction involves
    expected: bool                 #: every attribute it involves is in one declared nesting


@dataclass(frozen=True, kw_only=True)
class PartialAlias:
    a: str
    b: str
    correlation: float
    expected: bool                 #: both levels' attributes are in one declared nesting


@dataclass(frozen=True, kw_only=True)
class Aliasing:
    complete: tuple[Alias, ...]
    partial: tuple[PartialAlias, ...]


def _null_basis(x: np.ndarray) -> list[np.ndarray]:
    """A basis of `x`'s null space, one vector per free column, in canonical sparse form: the reduced row echelon form
    (partial pivoting, tolerance relative to `x`'s scale) gives, for free column j, the vector that is 1 at j and
    `-R[i, j]` at each pivot column i. Each vector names one minimal dependency, the free column against the pivot
    columns it is a combination of. Not the SVD's `vt[rank:]`: that is an arbitrary orthonormal basis, and once the
    null space has two dimensions each of its vectors mixes the independent aliases together."""
    r = np.array(x, dtype=np.float64)
    n_rows, n_cols = r.shape
    tol = max(r.shape) * np.finfo(np.float64).eps * (np.abs(r).max() if r.size else 0.0)
    pivots: list[int] = []
    row = 0
    for col in range(n_cols):
        if row == n_rows:
            break
        best = row + int(np.argmax(np.abs(r[row:, col])))
        if abs(r[best, col]) <= tol:
            continue
        r[[row, best]] = r[[best, row]]
        r[row] /= r[row, col]
        for i in range(n_rows):
            if i != row:
                r[i] -= r[i, col] * r[row]
        pivots.append(col)
        row += 1
    free = [j for j in range(n_cols) if j not in pivots]
    basis = []
    for j in free:
        v = np.zeros(n_cols)
        v[j] = 1.0
        for i, p in enumerate(pivots):
            v[p] = -r[i, j]
        basis.append(v)
    return basis


def _canonical(codes: Sequence[int]) -> tuple[int, ...]:
    """`codes` relabeled by first appearance, -1 (does not apply) kept: equal for two equal partitions."""
    first: dict[int, int] = {}
    return tuple(-1 if c < 0 else first.setdefault(c, len(first)) for c in codes)


def _signature(f: CompiledFactor) -> Hashable:
    """What makes two factors the same random effect over these units: the partition, each part's kernel and what it
    reads at each level (its value and the offset moving it, in the partition's order; a part constant over the
    levels multiplies by 1, so a tuple with a constant part is its other parts' factor; and a factor of categorical
    identities alone is the identity over its levels, so only its partition counts), the spreads' grouping, the
    scale with what it reads, and an orthogonal factor's Pi (rounded, in the partition's order): two factors over one
    partition with different constituents are different effects, and a raw one is never an orthogonal one."""
    order = list(dict.fromkeys(int(k) for k in f.level_of if k >= 0))
    parts = []
    for kernel, v, ordered, shift in zip(f.kernels, f.values, f.ordered, f.shifts, strict=True):
        at = [float(v[k]) for k in order]
        if ordered:                              # coordinates, a held-apart level (NaN) spelled None
            pattern: tuple[object, ...] = tuple(None if math.isnan(x) else x for x in at)
        else:                                    # codes, by first appearance
            code: dict[float, int] = {}
            pattern = tuple(code.setdefault(x, len(code)) for x in at)
        reads = tuple(zip(pattern, shift.key(order), strict=True))
        if len(set(reads)) > 1:                  # a part constant over the levels multiplies by 1 throughout
            parts.append((kernel, reads))
    # Categorical identities only, every level its own combination of codes: the kernel is the identity over the
    # levels, which the partition fixes whatever the parts (an item key's `(key, b)` is the item key's factor).
    if all(isinstance(k, Identity) and not o for k, o in zip(f.kernels, f.ordered, strict=True)) \
            and len({tuple(float(v[k]) for v in f.values) for k in order}) == len(order):
        parts = []
    projection = None if f.projection is None else \
        tuple((np.round(f.projection.correlation[np.ix_(order, order)], 12) + 0.0).ravel().tolist())
    return (_canonical([int(k) for k in f.level_of]), frozenset(parts),
            _canonical([int(s) for s in f.spread_of]), f.scale,
            tuple(None if k < 0 else float(f.scale_at[k]) for k in f.scale_of), f.composition.key(), projection)


def _sums_to_one(f: CompiledFactor) -> bool:
    """Whether two factors of `f`'s signature sum to one factor of it, so merging them changes only the prior: true
    where no two of its rows in different spread groups read levels its kernel relates (at the reference theta). Then
    its covariance has no block between groups, and two spreads per group sum in square as one. Where it does, the sum
    sigma_a sigma_a' + sigma_b sigma_b' between two groups is no product tau tau' unless the two factors' spreads are
    proportional, so they stay apart: a panel's quality and residual factor over one item, each loaded per instrument,
    are a rank-two covariance."""
    if len(f.spreads) == 1:
        return True
    component = _level_components(f, _reference_theta([f]))
    on = f.level_of >= 0
    groups: dict[int, set[int]] = {}
    for c, g in zip(component[f.level_of[on]].tolist(), f.spread_of[on].tolist(), strict=True):
        groups.setdefault(c, set()).add(g)
    return all(len(gs) == 1 for gs in groups.values())


def _shift(p: Part | ShiftedPart, rows: Sequence[Mapping[str, str]]) -> Shift:
    """A kept part's shift over the factor's levels, `rows` a unit's levels at each (a level fixes its group)."""
    if not isinstance(p, ShiftedPart):
        return Unshifted()
    groups = [r[p.by] for r in rows]
    offsets = sorted({p.offset(g) for g in groups})
    position = {o: k for k, o in enumerate(offsets)}
    return Shifted(offsets=tuple(offsets), offset_of=np.array([position[p.offset(g)] for g in groups], dtype=np.int64),
                   prior=p.prior)


def _row(of: Itself | Member) -> str:
    return "itself" if isinstance(of, Itself) else f"member {of.name!r}"


def _rows(f: Factor | Composed,
          resolved: Mapping[Itself | Member, Sequence[Mapping[str, str]]]) -> list[Mapping[str, str]]:
    """`f`'s rows: its reads in turn, each over every observation (`resolved`, by the row it is)."""
    return [r for read in f.reads for r in resolved[read.of]]


def _level_key(r: Mapping[str, str], *, kept: tuple[str, ...], beyond: tuple[str, ...]) -> tuple[str, ...]:
    """A unit's level of a factor: its kept parts' attributes, and the groups they read beyond them as name=value."""
    return (*(r[a] for a in kept), *(f"{x}={r[x]}" for x in beyond))


def _compile_factor(f: Factor | Composed, declarations: Declarations,
                    resolved: Mapping[Itself | Member, Sequence[Mapping[str, str]]],
                    covariates: Sequence[Mapping[str, float]]) -> CompiledFactor:
    """`f` over its rows (`_rows`), its projection unset (`Design.of` sets it)."""
    n = len(covariates)
    rows = _rows(f, resolved)
    composition: Own | Readings = Own()
    if isinstance(f, Composed):
        composition = Readings(
            units=n, observation_of=np.tile(np.arange(n, dtype=np.int64), len(f.reads)),
            weight=np.array([read.weight.at(c) for read in f.reads for c in covariates], dtype=np.float64),
            reads=tuple(f"{_row(read.of)} by {read.weight!r}" for read in f.reads))
    attributes = [declarations.attribute(p.attribute) for p in f.parts]
    applies = [all(r[a.name] != ABSENT or a.absent.applies for a in attributes) for r in rows]
    for u, (r, ok) in enumerate(zip(rows, applies, strict=True)):
        lacking = [x for p in f.parts for x in p.reads if x != p.attribute and r[x] == ABSENT]
        if ok and lacking:
            raise ValueError(f"factor {f.name!r}, unit {u}: a shifted part reads its group from {lacking[0]!r}, which "
                             "the unit does not record")
    on = [r for r, ok in zip(rows, applies, strict=True) if ok]
    # A shifted part's level is its coordinate in its group, so it stays wherever the units read two of those.
    keep = [p for p, a in zip(f.parts, attributes, strict=True)
            if a.coordinate is None or len({tuple(r[x] for x in p.reads) for r in on}) >= 2]
    kept = [declarations.attribute(p.attribute) for p in keep]
    # The groups a kept part reads beyond the parts, so that units in two groups are two levels.
    beyond = tuple(dict.fromkeys(x for p in keep for x in p.reads if x not in {q.attribute for q in keep}))
    key = functools.partial(_level_key, kept=tuple(a.name for a in kept), beyond=beyond)

    first: dict[tuple[str, ...], Mapping[str, str]] = {}
    for r in on:
        first.setdefault(key(r), r)              # a unit at each level, whose groups are the level's
    levels = sorted(first)
    index = {lv: k for k, lv in enumerate(levels)}
    level_of = np.array([index[key(r)] if ok else -1 for r, ok in zip(rows, applies, strict=True)], dtype=np.int64)
    shifts = tuple(_shift(p, [first[lv] for lv in levels]) for p in keep)
    spreads: dict[str, int] = {}
    spread_of = []
    for u, (r, ok) in enumerate(zip(rows, applies, strict=True)):
        if not ok:
            spread_of.append(-1)
            continue
        try:
            name = f.spread.of(r)
        except ValueError as e:
            raise ValueError(f"factor {f.name!r}, unit {u}: {e}") from None
        spread_of.append(spreads.setdefault(name, len(spreads)))
    scale: Scale | Unscaled = Unscaled()
    at: dict[float, int] = {}
    scale_of = []
    if isinstance(f.spread, ScaledSpread):
        scale = f.spread.scale
        attribute = declarations.attribute(scale.attribute)
        for u, (r, ok) in enumerate(zip(rows, applies, strict=True)):
            if not ok:
                scale_of.append(-1)
                continue
            if r[attribute.name] == ABSENT:
                raise ValueError(f"factor {f.name!r}, unit {u}: its spread's scale reads {attribute.name!r}, which the "
                                 "unit does not record")
            scale_of.append(at.setdefault(float(attribute.values([r[attribute.name]])[0]), len(at)))
    else:
        scale_of = [-1 if not ok else at.setdefault(0.0, 0) for ok in applies]
    return CompiledFactor(
        name=f.name, main=f.main, parts=tuple(p.attribute for p in keep), kernels=tuple(p.kernel for p in keep),
        ordered=tuple(a.coordinate is not None for a in kept),
        levels=tuple(levels), values=tuple(a.values([lv[k] for lv in levels]) for k, a in enumerate(kept)),
        shifts=shifts, level_of=level_of, spreads=tuple(spreads), spread_of=np.array(spread_of, dtype=np.int64),
        signed=isinstance(f.spread, Loading), scale=scale, scale_at=np.array(list(at), dtype=np.float64),
        scale_of=np.array(scale_of, dtype=np.int64), composition=composition, centering=f.centering, projection=None,
        merged=())


def _centered(k: int, declared: Sequence[Factor | Composed], compiled: Sequence[CompiledFactor],
             reads: Sequence[Hashable], resolved: Mapping[Itself | Member, Sequence[Mapping[str, str]]]
             ) -> CompiledFactor:
    """Factor k with its projection (`declarations.Centering`). Its constituents are the declared factors whose
    attributes are a proper subset of its own and which read the same rows (one composition, `reads` each factor's
    key): the functional ANOVA's hierarchy over what is declared, whatever the drop rule then keeps or merges."""
    f, c = declared[k], compiled[k]
    mine = {p.attribute for p in f.parts}
    constituents = [g.level_of for d, g, key in zip(declared, compiled, reads, strict=True)
                    if {p.attribute for p in d.parts} < mine and key == reads[k]]
    try:
        projection = f.centering.projection(level_of=c.level_of, rows=_rows(f, resolved), constituents=constituents)
    except ValueError as e:
        raise ValueError(f"factor {f.name!r}: {e}") from None
    return replace(c, projection=projection)


@dataclass(frozen=True, kw_only=True)
class Structure:
    """What a compilation kept, merged and left out, by declared name: two compilations of one set of declarations
    over different units compare with `==`."""

    factors: tuple[tuple[str, ...], ...]   #: each kept factor's names (`CompiledFactor.names`), in design order
    left_out: tuple[str, ...]              #: the declared factors separating nothing, in declaration order


@dataclass(frozen=True, eq=False, kw_only=True)
class Design:
    """The compiled design over `units` observations: its factors (declaration order, less those the drop rule
    leaves out or merges into another), its fixed columns, the declared nestings, and the hyperparameters. A shifted part's offsets are
    declared by the design, one per group among the units its factor applies to (a factor the drop rule leaves out
    included, as its spread is). Not comparable with `==`: it holds arrays."""

    units: int
    factors: tuple[CompiledFactor, ...]
    fixed: FixedColumns
    nestings: tuple[Nesting, ...]
    hyperparameters: tuple[str, ...]             #: every declared one and every offset, sorted: what theta names
    used: tuple[str, ...]                        #: those this design's factors read, and their offsets' prior sds
    offsets: Mapping[str, str]                   #: every offset, sorted, and its prior sd
    left_out: tuple[str, ...]                    #: the declared factors separating nothing, in declaration order

    @property
    def names(self) -> tuple[str, ...]:
        """Each kept factor's own name."""
        return tuple(f.name for f in self.factors)

    @property
    def structure(self) -> Structure:
        return Structure(factors=tuple(f.names for f in self.factors), left_out=self.left_out)

    def factor(self, name: str) -> CompiledFactor:
        """The kept factor `name` reads: its own, or the one it was merged into."""
        for f in self.factors:
            if name in f.names:
                return f
        if name in self.left_out:
            raise ValueError(f"factor {name!r} separates nothing among these units, so the design left it out")
        raise ValueError(f"no factor {name!r} is declared")

    @classmethod
    def of(cls, declarations: Declarations, observations: Sequence[Observation | Composite]) -> Design:
        """Every row the factors read is resolved once per observation, the own rows first and then each member's
        in order of name, the nestings checked over them all; the fixed effects read the own rows."""
        n = len(observations)
        members = sorted({r.of.name for f in declarations.factors for r in f.reads if isinstance(r.of, Member)})
        own = [o.own() if isinstance(o, Composite) else o for o in observations]
        joined: list[Observation] = list(own)
        for m in members:
            for k, o in enumerate(observations):
                if not isinstance(o, Composite):
                    raise ValueError(f"a factor reads member {m!r}, and observation {k} has no members")
                try:
                    joined.append(o.member(m))
                except ValueError as unjoined:
                    raise ValueError(f"observation {k}: {unjoined}") from None
        every = declarations.resolve(joined)
        resolved: dict[Itself | Member, Sequence[Mapping[str, str]]] = {Itself(): every[:n]}
        for j, m in enumerate(members):
            resolved[Member(name=m)] = every[n * (j + 1): n * (j + 2)]
        rows = every[:n]
        covariates = [o.covariates for o in observations]
        compiled = [_compile_factor(f, declarations, resolved, covariates) for f in declarations.factors]
        reads = [c.composition.key() for c in compiled]
        compiled = [_centered(k, declarations.factors, compiled, reads, resolved) for k in range(len(compiled))]
        # Fewer than two classes separates nothing; nor does an orthogonal factor with no direction beyond its
        # constituents (Pi of rank 0).
        separating = [c for c in compiled if len(set(_canonical([int(k) for k in c.level_of]))) >= 2
                      and (c.projection is None or c.projection.rank > 0.5)]
        left_out = tuple(c.name for c in compiled if not any(c is s for s in separating))
        alike: dict[Hashable, list[CompiledFactor]] = {}
        for c in separating:                     # a factor whose sum with its like is no factor merges with none
            alike.setdefault(_signature(c) if _sums_to_one(c) else id(c), []).append(c)
        heads = [next((c for c in group if c.main), group[0]) for group in alike.values()]
        merged = {id(h): replace(h, merged=tuple(c for c in group if c is not h))
                  for h, group in zip(heads, alike.values(), strict=True)}
        factors = [merged[id(c)] for c in separating if id(c) in merged]
        labels: list[str] = []
        columns: list[np.ndarray] = []
        priors: list[Flat | Normal] = []
        for e in declarations.fixed:
            names, x = e.columns.build(rows, covariates,
                                       {a: declarations.attribute(a) for a in e.columns.attributes})
            labels.extend(f"{e.name}[{name}]" for name in names)
            columns.append(x)
            priors.extend([e.prior] * len(names))
        x = np.hstack(columns) if columns else np.zeros((n, 0))
        flat = [k for k, p in enumerate(priors) if isinstance(p, Flat)]
        if flat and np.linalg.matrix_rank(x[:, flat]) < len(flat):
            effects = sorted({labels[k].split("[", 1)[0] for k in flat})
            raise ValueError(f"the flat-prior columns of {effects} are not separable over these units, so REML "
                             "would have nothing to restrict them by")
        declared = {h for f in declarations.factors for h in f.hyperparameters}
        offsets = {o: p for c in compiled for s in c.shifts for o, p in s.priors(np.arange(len(c.levels))).items()}
        clash = sorted(declared & set(offsets))
        if clash:
            raise ValueError(f"hyperparameter(s) {clash} are named as a shifted part names an offset")
        read = {p for c in factors for s in c.shifts for p in s.priors(np.arange(len(c.levels))).values()}
        used = sorted({*(h for c in factors for h in c.hyperparameters), *read})
        return cls(units=n, factors=tuple(factors), fixed=FixedColumns(labels=tuple(labels), x=x,
                                                                       priors=tuple(priors)),
                   nestings=declarations.nestings, hyperparameters=tuple(sorted(declared | set(offsets))),
                   used=tuple(used), offsets=MappingProxyType(dict(sorted(offsets.items()))), left_out=left_out)

    def _theta(self, theta: Mapping[str, float]) -> Mapping[str, float]:
        missing = sorted(set(self.hyperparameters) - set(theta))
        extra = sorted(set(theta) - set(self.hyperparameters))
        if missing or extra:
            raise ValueError(f"theta must name exactly the declared hyperparameters: missing {missing}, "
                             f"not declared {extra}")
        spreads = {s for c in self.factors if not c.signed for s in c.spreads}
        bad = sorted(s for s in spreads if not (math.isfinite(theta[s]) and theta[s] >= 0))
        if bad:
            raise ValueError(f"spreads {bad} must be finite and non-negative")
        loadings = {s for c in self.factors if c.signed for s in c.spreads}
        bad = sorted(s for s in loadings if not math.isfinite(theta[s]))
        if bad:
            raise ValueError(f"loadings {bad} must be finite")
        # A NaN offset would read as a held-apart coordinate, related to nothing: refused, not read.
        bad = sorted(o for o in self.offsets if not math.isfinite(theta[o]))
        if bad:
            raise ValueError(f"offsets {bad} must be finite")
        bad = sorted(s for s in set(self.offsets.values()) if not (math.isfinite(theta[s]) and theta[s] > 0))
        if bad:
            raise ValueError(f"the offsets' prior sds {bad} must be positive and finite")
        return theta

    def __getstate__(self) -> dict[str, object]:
        """Its fields, `offsets` as a plain dict (a mapping proxy does not pickle): how a consumer saves a model or
        ships one to a process of its own."""
        return {**self.__dict__, "offsets": dict(self.offsets)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update({**state, "offsets": MappingProxyType(state["offsets"])})

    def covariance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n n"]:
        """The latent field's covariance over the units, the sum over factors of A_F K_F A_F^T."""
        theta = self._theta(theta)
        out = np.zeros((self.units, self.units))
        for f in self.factors:
            rows = np.arange(len(f.level_of))
            m = f.composition.matrix(len(rows))
            out += np.asarray(m @ (m @ f.cross(theta, rows, rows)).T)
        return out

    def aliasing(self, *, threshold: float) -> Aliasing:
        """Which levels the design cannot separate, over its main categorical factors, those merged into another
        included (a joint factor is aliased with its parts by construction; an ordered one's separability is a matter of degree). Complete: each
        null-space direction of an intercept plus each factor's level indicators (all but the first where the
        factor applies to every unit), one per free column of its reduced row echelon form, as the `factor=level`
        labels it involves. Partial: levels of different factors whose indicators correlate beyond `threshold`."""
        if not 0 < threshold < 1:
            raise ValueError(f"the partial-alias threshold is a correlation in (0, 1), got {threshold}")
        mains = [g for f in self.factors for g in (f, *f.merged) if g.main and g.ordered == (False,)]
        composed = sorted(f.name for f in mains if not isinstance(f.composition, Own))
        if composed:
            raise ValueError(f"the aliasing readout reads each observation's own row, and {composed} are composed "
                             "from several")
        cols, labels = [np.ones(self.units)], ["(intercept)"]
        all_cols: list[np.ndarray] = []
        all_labels: list[str] = []
        all_attribute: list[str] = []
        for f in mains:
            every = bool((f.level_of >= 0).all())
            for j in range(len(f.levels)):
                ind = (f.level_of == j).astype(np.float64)
                label = level_label(f.name, f.label(j))
                all_cols.append(ind)
                all_labels.append(label)
                all_attribute.append(f.parts[0])
                if j > 0 or not every:
                    cols.append(ind)
                    labels.append(label)
        attribute_of = dict(zip(all_labels, all_attribute, strict=True))
        nests = [{n.outer, n.inner} for n in self.nestings]
        complete = []
        for v in _null_basis(np.column_stack(cols)):
            involved = tuple(labels[j] for j in range(1, len(labels)) if abs(v[j]) > 1e-8)
            attrs = {attribute_of[label] for label in involved}
            complete.append(Alias(levels=involved, expected=any(attrs <= n for n in nests)))
        partial = []
        if all_cols:
            corr = np.corrcoef(np.column_stack(all_cols), rowvar=False)
            for i, j in itertools.combinations(range(len(all_cols)), 2):
                if all_attribute[i] != all_attribute[j] and abs(corr[i, j]) > threshold:
                    pair = {all_attribute[i], all_attribute[j]}
                    partial.append(PartialAlias(a=all_labels[i], b=all_labels[j], correlation=float(corr[i, j]),
                                                expected=any(pair <= n for n in nests)))
        return Aliasing(complete=tuple(complete), partial=tuple(partial))


# -- the exact Gaussian Strategy --------------------------------------------------------------------------------------

def _reference_theta(factors: Sequence[CompiledFactor]) -> dict[str, float]:
    """Every hyperparameter at 1 and every offset at 0, its prior mean (the coordinates as declared): where a
    kernel's zeros, and so a factor's structure, are read."""
    return {h: 0.0 if h in f.offsets else 1.0 for f in factors for h in f.hyperparameters}


def _cells(factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> tuple[Int[np.ndarray, "m"],
                                                                                       Int[np.ndarray, "c"]]:
    """Each observed unit's latent cell, and one unit standing for each cell: units reading every one of `factors` at
    one level, one spread and one scale share a cell, so their latent field is one value."""
    if factors:
        key = np.column_stack([a for f in factors
                               for a in (f.level_of[observed], f.spread_of[observed], f.scale_of[observed])])
    else:
        key = np.zeros((len(observed), 1), dtype=np.int64)
    first, cell_of = _unique_rows(key)
    return cell_of, np.asarray(observed[first], dtype=np.int64)


def _unique_rows(key: Int[np.ndarray, "m k"]) -> tuple[Int[np.ndarray, "c"], Int[np.ndarray, "m"]]:
    """`np.unique(key, axis=0, return_index=True, return_inverse=True)`'s index and inverse, by a stable lexsort: the
    distinct rows in lexicographic order, each one's first occurrence, and every row's place among them. numpy's
    row-unique sorts the rows as structured records, which made `FoldCheapest`'s search most of a fitting round
    (16 s of 20, over 963 foldings of 5523 observations)."""
    order = np.lexsort(key.T[::-1])                     # stable: equal rows keep their order, so the first comes first
    ranked = key[order]
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = np.any(ranked[1:] != ranked[:-1], axis=1)
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.cumsum(starts) - 1
    return np.asarray(order[starts], dtype=np.int64), inverse


def _level_components(f: CompiledFactor, reference: Mapping[str, float]) -> Int[np.ndarray, "L"]:
    """Which of `f`'s levels its kernel ever relates: the connected components of its correlation's non-zeros. An
    identity part relates equal levels only, so the levels are split by their identity parts first and each group's
    other kernels read within it: a seed draw's thousands of levels never form one correlation."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(f.levels)
    if f.projection is not None:                 # Pi relates the levels its non-zeros join
        return np.asarray(connected_components(csr_matrix(f.projection.projector != 0), directed=False)[1], dtype=np.int64)
    identity = [k for k, kernel in enumerate(f.kernels) if isinstance(kernel, Identity)]
    other = [k for k in range(len(f.kernels)) if k not in identity]
    if identity:
        _, group = np.unique(np.column_stack([f.values[k] for k in identity]), axis=0, return_inverse=True)
        group = np.asarray(group, dtype=np.int64).reshape(-1)
    else:
        group = np.zeros(n, dtype=np.int64)
    at = {j: f.shifts[j].at(f.values[j], theta=reference) for j in other}
    comp = np.empty(n, dtype=np.int64)
    labels = 0
    order = np.argsort(group, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if not idx.size:
            continue
        if other:
            k = np.ones((len(idx), len(idx)))
            for j in other:
                k = k * f.kernels[j].matrix(at[j][idx], at[j][idx], theta=reference)
            count, within = connected_components(csr_matrix(k != 0), directed=False)
        else:
            count, within = 1, np.zeros(len(idx), dtype=np.int64)
        comp[idx] = labels + np.asarray(within, dtype=np.int64)
        labels += int(count)
    return comp


def _blocks(factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"],
            components: Mapping[str, np.ndarray]) -> tuple[Int[np.ndarray, "_"], ...]:
    """The groups of observed positions (indices into `observed`) that `factors`, folded into the noise, correlate:
    the connected components of observations linked through a related pair of levels. An observation that reads no
    folded factor is left out (its noise is the diagonal's alone); one that reads a folded factor alone is a block of
    one, since the factor's variance is still part of its noise."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(observed)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    offset = 0
    for f in factors:
        comp = components[f.name]
        lv = f.level_of[observed]
        on = np.flatnonzero(lv >= 0)
        rows.append(on)
        cols.append(m + offset + comp[lv[on]])
        offset += int(comp.max()) + 1 if comp.size else 0
    if not offset:
        return ()
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = csr_matrix((np.ones(len(r)), (r, c)), shape=(m + offset, m + offset))
    _, label = connected_components(graph, directed=False)
    obs = label[:m]
    order = np.argsort(obs, kind="stable")
    cut = np.flatnonzero(np.diff(obs[order])) + 1
    reads = np.zeros(m, dtype=bool)
    reads[r] = True
    return tuple(np.sort(g) for g in np.split(order, cut) if reads[g].any())


def _fold_cost(fold: frozenset[str], *, factors: tuple[CompiledFactor, ...], observed: Int[np.ndarray, "m"],
               rank: Mapping[str, np.ndarray], by_name: Mapping[str, CompiledFactor],
               components: Mapping[str, Int[np.ndarray, "L"]]) -> int:
    """`FoldCheapest.cost` with the folding-independent work done (`FoldCheapest._coster`)."""
    carried = [rank[f.name] for f in factors if f.name not in fold]
    cells = len(_unique_rows(np.column_stack(carried))[0]) if carried else min(len(observed), 1)
    blocks = _blocks([by_name[n] for n in sorted(fold)], observed, components)
    return cells ** 3 + sum(len(b) ** 3 for b in blocks)


@runtime_checkable
class Folding(Protocol):
    def folded(self, factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> frozenset[str]:
        """The factors to fold into the noise; every other is carried as latent cells. The results are identical
        either way, so this is cost alone."""
        ...


@dataclass(frozen=True, kw_only=True)
class CarryAll:
    """Every factor carried as latent cells: no search, and no noise blocks."""

    def folded(self, factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True, kw_only=True)
class FoldCheapest:
    """The folding the design's structure makes cheapest, by the cubic cost of the factorizations it needs (the
    latent cells' and each noise block's): a factor that splits cells the others share, such as a seed draw, is
    folded; one constant within every cell is carried. Greedy, over single factors and pairs at each step, so two
    draws that each mask the other's split (two seed draws over one seed) fold together."""

    @staticmethod
    def _coster(factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> Callable[[frozenset[str]], int]:
        reference = _reference_theta(factors)
        components = {f.name: _level_components(f, reference) for f in factors}
        by_name = {f.name: f for f in factors}
        # Each factor's (level, spread, scale) as its rank among them, once: the carried factors' ranks have the
        # distinct rows their key columns have (`_cells`), at a third of the columns and none restacked per fold.
        rank = {f.name: _unique_rows(np.column_stack([f.level_of[observed], f.spread_of[observed],
                                                      f.scale_of[observed]]))[1] for f in factors}

        return functools.partial(_fold_cost, factors=tuple(factors), observed=observed, rank=rank, by_name=by_name,
                                 components=components)

    def cost(self, factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"], fold: frozenset[str]) -> int:
        """The cubic cost of folding `fold` and carrying the rest: the latent cells' count cubed plus each noise
        block's size cubed."""
        return self._coster(factors, observed)(fold)

    def folded(self, factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> frozenset[str]:
        cost = self._coster(factors, observed)
        fold: frozenset[str] = frozenset()
        best = cost(fold)
        while True:
            rest = [f.name for f in factors if f.name not in fold]
            candidates = [frozenset({a}) for a in rest] + [frozenset(p) for p in itertools.combinations(rest, 2)]
            scored = sorted((cost(fold | c), len(c), sorted(c), c) for c in candidates)
            if not scored or scored[0][0] >= best:
                return fold
            best, fold = scored[0][0], fold | scored[0][3]


class _CellPairs(NamedTuple):
    """The pairs of latent cells a carried factor can relate: both cells read it, at equal values of its identity
    parts (an orthogonal factor's: at levels its Pi joins). Every other pair's covariance is exactly zero (a cell the
    factor does not apply to reads it with weight 0, an identity kernel is 0 between unequal values while every kernel
    is finite, and Pi is 0 between levels it does not join), so adding the factor at these pairs alone adds what its
    whole `cross` adds, bit for bit. Each pair's row and column cell, its entry in the cells'
    covariance (row-major, ascending), and its levels as one of the distinct level pairs (`level_row`, `level_col`)."""

    row: Int[np.ndarray, "P"]
    col: Int[np.ndarray, "P"]
    entry: Int[np.ndarray, "P"]
    level_pair: Int[np.ndarray, "P"]
    level_row: Int[np.ndarray, "U"]
    level_col: Int[np.ndarray, "U"]


def _cell_pairs(f: CompiledFactor, representative: Int[np.ndarray, "c"]) -> _CellPairs:
    """`f`'s cell pairs over the cells `representative` stands for (`_CellPairs`). The groups are read value by value
    (a 1-d `np.unique` per identity part, which counts -0.0 equal to 0.0 as the kernel does); two held-apart (NaN)
    values may share a group, which only adds pairs whose covariance is 0."""
    n = len(representative)
    lv = f.level_of[representative]
    on = np.flatnonzero(lv >= 0)
    identity = [k for k, kernel in enumerate(f.kernels) if isinstance(kernel, Identity)]
    if f.projection is not None:                 # Pi relates unequal levels: group by the levels it joins
        group = _level_components(f, {})[lv[on]]
    elif identity and on.size:
        codes = [np.asarray(np.unique(f.values[k][lv[on]], return_inverse=True)[1], dtype=np.int64).reshape(-1)
                 for k in identity]
        group = _unique_rows(np.column_stack(codes))[1]
    else:
        group = np.zeros(len(on), dtype=np.int64)
    order = np.argsort(group, kind="stable")
    members, sorted_group = on[order], group[order]
    count = np.bincount(group) if group.size else np.zeros(0, dtype=np.int64)
    start = np.cumsum(count) - count
    repeat = count[sorted_group]
    within = np.arange(int(repeat.sum())) - np.repeat(np.cumsum(repeat) - repeat, repeat)
    row = np.repeat(members, repeat)
    col = members[np.repeat(start[sorted_group], repeat) + within]
    entry = row * n + col
    by_entry = np.argsort(entry, kind="stable")
    row, col, entry = row[by_entry], col[by_entry], entry[by_entry]
    levels = len(f.levels)
    code = lv[row] * levels + lv[col]
    distinct, level_pair = np.unique(code, return_inverse=True)
    return _CellPairs(row=np.asarray(row, dtype=np.int64), col=np.asarray(col, dtype=np.int64),
                      entry=np.asarray(entry, dtype=np.int64),
                      level_pair=np.asarray(level_pair, dtype=np.int64).reshape(-1),
                      level_row=np.asarray(distinct // levels, dtype=np.int64),
                      level_col=np.asarray(distinct % levels, dtype=np.int64))


class _NoiseBlock(NamedTuple):
    """One of N's blocks: its observations (positions in `observed`), its Cholesky factor, the columns of U its
    observations read, and U's rows there over those columns, dense."""

    at: np.ndarray
    chol: np.ndarray
    columns: np.ndarray
    u: np.ndarray


class _Factorized(NamedTuple):
    """Sigma = N + U C U^T over the observations, factorized: N's diagonal and its blocks, U (sparse: one-hot over
    the cells, then the normal-prior columns), A = U^T N^-1 U, C's root L, the symmetric B = I + L^T A L's Cholesky
    factor, and log |Sigma|."""

    diagonal: np.ndarray
    blocks: tuple[_NoiseBlock, ...]
    u: Any
    a: np.ndarray
    root: np.ndarray
    chol_b: np.ndarray
    logdet: float


class _Restricted(NamedTuple):
    """The restricted log-likelihood at one theta with what it was computed from: the factorization, Sigma^-1 X and
    Sigma^-1 y (X the flat-prior columns), X^T Sigma^-1 X's Cholesky factor, the GLS estimate, and the value (the
    noise's bound included)."""

    fz: _Factorized
    six: np.ndarray
    siy: np.ndarray
    chol_x: np.ndarray
    beta: np.ndarray
    value: float


class RestrictedGradient(NamedTuple):
    """`ExactGaussian.restricted` at one theta, and its derivative in every hyperparameter the model names (zero for
    one nothing reads: a merged factor's spread, an offsets' prior sd, an offset no observation reads)."""

    value: float
    gradient: Mapping[str, float]


class Curvature(NamedTuple):
    """A log density at one theta (`ExactGaussian.restricted_curvature`'s restricted log-likelihood,
    `log_prior_curvature`'s log prior), with its gradient and Hessian over `names` in the search's coordinates (each
    name `log_scale` holds on its log, every other on its own scale)."""

    names: tuple[str, ...]
    value: float
    gradient: Float[np.ndarray, "k"]
    hessian: Float[np.ndarray, "k k"]


class RestrictedPosterior(NamedTuple):
    """`ExactGaussian.restricted` and `posterior` at one theta, from one factorization."""

    value: float
    mean: Float[np.ndarray, "t"]
    cov: Float[np.ndarray, "t t"]


class PosteriorTangents(NamedTuple):
    """The latent predictor's posterior at some targets (`ExactGaussian.posterior`), and its first derivatives in
    `names` in the search's coordinates: `mean_jacobian[:, i]` the mean's, `cov_jacobian[i]` the covariance's."""

    names: tuple[str, ...]
    mean: Float[np.ndarray, "t"]
    cov: Float[np.ndarray, "t t"]
    mean_jacobian: Float[np.ndarray, "t k"]
    cov_jacobian: Float[np.ndarray, "k t t"]


class _Work(NamedTuple):
    """What the gradient and the curvature read off one factorization (`ExactGaussian._work`): P y; Sigma^-1 X's
    part P takes off, sx (P = Sigma^-1 - sx sx^T); T = R^-1 L^T (L B^-1 L^T = T^T T); T A's cells columns; U's
    cells part transposed times sx and times P y; and U's cells part itself."""

    py: np.ndarray
    sx: np.ndarray
    t: np.ndarray
    ta: np.ndarray
    zx: np.ndarray
    g: np.ndarray
    cells: Any


class _Adjoint(NamedTuple):
    """Q = -1/2 P + 1/2 (P y)(P y)^T where Sigma's derivative can be non-zero: U^T Q U's cells corner (`cells`), Q's
    diagonal (`diagonal`), and its entries within the noise blocks (between units `row` and `col`, observed positions
    `position_row` and `position_col`: `within`)."""

    cells: np.ndarray
    diagonal: np.ndarray
    row: np.ndarray
    col: np.ndarray
    position_row: np.ndarray
    position_col: np.ndarray
    within: np.ndarray


class _SigmaTangent(NamedTuple):
    """One hyperparameter's derivative of Sigma = N + U C U^T (in the search's coordinates): C's, between the latent
    cells (`cells`), and N's, the noise's diagonal and the folded factors' blocks over the observed positions
    (`noise`); None where it does not move that part."""

    cells: sp.csr_matrix | None
    noise: sp.csr_matrix | None


#: The step, in the search's coordinates, of the central differences that give Sigma's second derivative against a
#: fixed adjoint (`ExactGaussian._design_curvature`): a share of the hyperparameter's own size off the log scale (the
#: step itself at zero). Those differences read no factorization, only each piece's own exact first derivative, so
#: the step sets their error alone, about its square times the third derivative (1e-8 relative); the rest of the
#: Hessian is exact.
CURVATURE_STEP = 1e-4


class _ThroughLevels(NamedTuple):
    """One carried factor's part of C_i G read through its levels: with E the cells' levels (`level`, -1 where the
    factor does not apply), W its readings and D their derivative (`slope`), K its levels' correlation and dK its
    derivative, C_i G = D E (K E^T W G) + W E (K E^T D G + dK E^T W G), the two bracketed level-by-cell matrices
    `p` and `q`."""

    level: np.ndarray
    readings: np.ndarray
    slope: np.ndarray
    p: np.ndarray
    q: np.ndarray

    def rows(self, block: slice, g: np.ndarray) -> np.ndarray:
        level = self.level[block]
        out = self.slope[block, None] * self.p[level] + self.readings[block, None] * self.q[level]
        out[level < 0] = 0.0
        return out

    def cols(self, block: slice, g: np.ndarray) -> np.ndarray:
        out = self.slope[:, None] * self.p[self.level, block] + self.readings[:, None] * self.q[self.level, block]
        out[self.level < 0] = 0.0
        return out


class _ThroughPairs(NamedTuple):
    """One carried factor's part of C_i G read through its cell pairs: C_i itself, sparse."""

    cells: sp.csr_matrix

    def rows(self, block: slice, g: np.ndarray) -> np.ndarray:
        return np.asarray(self.cells[block] @ g)

    def cols(self, block: slice, g: np.ndarray) -> np.ndarray:
        return np.asarray(self.cells @ g[:, block])


#: How many entries of X_i the block of `_paired_traces` holds over all names at once: bounds its memory (two such
#: blocks, 8 bytes an entry) without changing a result, every block's products summing to the same traces.
TRACE_BLOCK_ENTRIES = 4_000_000


def _paired_traces(products: Sequence[Sequence[_ThroughLevels | _ThroughPairs]], g: np.ndarray) -> np.ndarray:
    """tr(X_i X_j) over every pair of names, X_i = C_i G the sum of `products[i]`: over blocks R of rows,
    sum_R <X_i[R, :], X_j[:, R]^T>, the blocks' rows of every X_i against their columns as one matrix product."""
    k, c = len(products), len(g)
    out = np.zeros((k, k))
    size = max(1, TRACE_BLOCK_ENTRIES // max(1, k * c))
    for start in range(0, c, size):
        block = slice(start, min(c, start + size))
        rows = np.zeros((k, block.stop - block.start, c))
        cols = np.zeros((k, block.stop - block.start, c))
        for i, terms in enumerate(products):
            for term in terms:
                rows[i] += term.rows(block, g)
                cols[i] += term.cols(block, g).T
        out += rows.reshape(k, -1) @ cols.reshape(k, -1).T
    return out


def _assembled(triplets: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], size: int) -> sp.csr_matrix | None:
    """A size-square sparse matrix from (rows, cols, values) triplets, repeated entries summed; None for none."""
    if not triplets:
        return None
    rows, cols, values = (np.concatenate(part) for part in zip(*triplets, strict=True))
    return sp.csr_matrix((values, (rows, cols)), shape=(size, size))


def _inner(a: sp.csr_matrix, b: np.ndarray) -> float:
    """The Frobenius inner product of a sparse matrix with a dense one, read at the sparse one's entries."""
    return float(a.multiply(b).sum())


def _noise_inverse(fz: _Factorized) -> sp.csr_matrix:
    """N^-1, sparse: the diagonal's inverse, and each noise block's inverse in its place."""
    from scipy.linalg import cho_solve

    m = len(fz.diagonal)
    rows, cols, values = [np.arange(m)], [np.arange(m)], [1.0 / fz.diagonal]
    keep = np.ones(m, dtype=bool)
    for block in fz.blocks:
        b = block.at
        keep[b] = False
        rows.append(np.repeat(b, len(b)))
        cols.append(np.tile(b, len(b)))
        values.append(cho_solve((block.chol, True), np.eye(len(b))).reshape(-1))
    rows[0], cols[0], values[0] = rows[0][keep], cols[0][keep], values[0][keep]
    return sp.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m))


def _differenced(out: np.ndarray, piece: Callable[[Mapping[str, float]], Mapping[str, float]],
                 at: Mapping[str, float], *, mine: tuple[str, ...], index: Mapping[str, int],
                 log_scale: frozenset[str]) -> None:
    """Add to `out` the central differences, in each of `mine` (search coordinates: `log_scale`'s on their log),
    of `piece`'s exact derivative in `mine` on the search's scale: the piece's block of the Hessian, at `at`. See
    `CURVATURE_STEP`."""
    for h in mine:
        v = at[h]
        on_log = h in log_scale
        step = CURVATURE_STEP if on_log or v == 0.0 else CURVATURE_STEP * abs(v)
        sides = []
        for d in (step, -step):
            moved = {**at, h: v * math.exp(d) if on_log else v + d}
            g = piece(moved)
            sides.append(np.array([g[j] * (moved[j] if j in log_scale else 1.0) for j in mine]))
        column = (sides[0] - sides[1]) / (2 * step)
        for j, d in zip(mine, column, strict=True):
            out[index[j], index[h]] += d


def _root(c: np.ndarray) -> np.ndarray:
    """L with L L^T = C: Cholesky, or for a singular C (a spread at zero) the symmetric square root."""
    try:
        return np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        lam, v = np.linalg.eigh(c)
        return v * np.sqrt(np.clip(lam, 0.0, None))


@dataclass(frozen=True, eq=False, kw_only=True)
class ExactGaussian:
    """The exact Gaussian Strategy: identity link, Gaussian sampling with a variance Strategy, over a
    compiled design whose `observed` units carry responses `y`. Its marginal covariance is
    Sigma = N + U C U^T: the carried factors as latent cells (U's one-hot part, C their covariance) and the normal-prior
    fixed columns as latent effects (U's other part, C their prior variance), and in N the noise and the folded factors,
    block-diagonal by the groups they relate. Every quantity is computed through Woodbury with the symmetric
    B = I + L^T U^T N^-1 U L (C = L L^T), the REML correction included; flat-prior columns are restricted out.
    Build it with `ExactGaussian.of`. Not comparable with `==`: it holds arrays."""

    design: Design
    observed: Int[np.ndarray, "m"]
    y: Float[np.ndarray, "m"]
    noise: NoiseVariance
    folded: frozenset[str]
    carried: tuple[CompiledFactor, ...]
    folding: tuple[CompiledFactor, ...]
    cell_of: Int[np.ndarray, "m"]                #: each observed unit's latent cell
    representative: Int[np.ndarray, "c"]         #: a unit standing for each cell
    cell_pairs: tuple[_CellPairs, ...]           #: each carried factor's, in `carried`'s order
    blocks: tuple[Int[np.ndarray, "_"], ...]     #: the folded factors' noise blocks, positions in `observed`
    flat: Int[np.ndarray, "p"]                   #: the flat-prior fixed columns
    normal: Int[np.ndarray, "q"]                 #: the normal-prior ones
    normal_sd: Float[np.ndarray, "q"]
    offsets: Mapping[str, str]                   #: each offset the observations read, sorted, and its prior sd
    hyperpriors: tuple[HyperPrior, ...]          #: priors over hyperparameters, beside the offsets'

    @classmethod
    def of(cls, *, design: Design, observed: Int[np.ndarray, "_"], y: Float[np.ndarray, "_"], noise: NoiseVariance,
           folding: Folding, hyperpriors: Sequence[HyperPrior]) -> ExactGaussian:
        """`hyperpriors` each state a prior over hyperparameters the design or the noise declares, no two over the
        same one, and none over an offset or an offsets' prior sd, which have theirs (() for none)."""
        composed = sorted(f.name for f in design.factors if not isinstance(f.composition, Own))
        if composed:
            raise ValueError(f"the exact Gaussian Strategy reads each observation's own row, and factors {composed} "
                             "are composed from several")
        observed = np.asarray(observed, dtype=np.int64)
        y = np.asarray(y, dtype=np.float64)
        if observed.ndim != 1 or len(set(observed.tolist())) != len(observed):
            raise ValueError("the observed units must be distinct units, one index each")
        if observed.size and (observed.min() < 0 or observed.max() >= design.units):
            raise ValueError(f"the observed units must be units of the design, 0 to {design.units - 1}")
        if y.shape != observed.shape:
            raise ValueError(f"one response per observed unit: {len(observed)} units, y of shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("every response must be finite")
        if noise.size != len(observed):
            raise ValueError(f"one noise variance per observed unit: {len(observed)} units, the noise covers "
                             f"{noise.size}")
        shared = sorted(set(noise.hyperparameters) & set(design.hyperparameters))
        if shared:
            raise ValueError(f"the noise names hyperparameters the design declares: {shared}")
        hyperpriors = tuple(hyperpriors)
        held = [h for hp in hyperpriors for h in hp.hyperparameters]
        twice = sorted({h for h in held if held.count(h) > 1})
        if twice:
            raise ValueError(f"two hyperpriors state a prior over {twice}")
        named = [hp.name for hp in hyperpriors]
        twice = sorted({n for n in named if named.count(n) > 1})
        if twice:
            raise ValueError(f"two hyperpriors are named {twice}")
        undeclared = sorted(set(held) - set(design.hyperparameters) - set(noise.hyperparameters))
        if undeclared:
            raise ValueError(f"a hyperprior names {undeclared}, which neither the design nor the noise declares")
        own = sorted(set(held) & {h for o, sd in design.offsets.items() for h in (o, sd)})
        if own:
            raise ValueError(f"a hyperprior names offsets or their prior sds {own}, which have their own prior")
        folded = folding.folded(design.factors, observed)
        unknown = sorted(folded - set(design.names))
        if unknown:
            raise ValueError(f"the folding names factors the design does not have: {unknown}")
        carried = tuple(f for f in design.factors if f.name not in folded)
        folding_factors = tuple(f for f in design.factors if f.name in folded)
        cell_of, representative = _cells(carried, observed)
        reference = _reference_theta(folding_factors)
        components = {f.name: _level_components(f, reference) for f in folding_factors}
        blocks = _blocks(folding_factors, observed, components)
        priors = design.fixed.priors
        flat = np.array([k for k, p in enumerate(priors) if isinstance(p, Flat)], dtype=np.int64)
        normal = np.array([k for k, p in enumerate(priors) if isinstance(p, Normal)], dtype=np.int64)
        normal_sd = np.array([p.sd for p in priors if isinstance(p, Normal)], dtype=np.float64)
        read: dict[str, str] = {}
        for f in design.factors:
            levels = f.level_of[observed]
            for s in f.shifts:
                read.update(s.priors(levels[levels >= 0]))
        return cls(design=design, observed=observed, y=y, noise=noise, folded=folded, carried=carried,
                   folding=folding_factors, cell_of=cell_of, representative=representative,
                   cell_pairs=tuple(_cell_pairs(f, representative) for f in carried), blocks=blocks,
                   flat=flat, normal=normal, normal_sd=normal_sd, offsets=MappingProxyType(dict(sorted(read.items()))),
                   hyperpriors=hyperpriors)

    def __getstate__(self) -> dict[str, object]:
        """Its fields, `offsets` as a plain dict (a mapping proxy does not pickle): how a consumer saves a model or
        ships one to a process of its own."""
        return {**self.__dict__, "offsets": dict(self.offsets)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update({**state, "offsets": MappingProxyType(state["offsets"])})

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """What theta names: the design's declared hyperparameters and the noise's, sorted."""
        return tuple(sorted({*self.design.hyperparameters, *self.noise.hyperparameters}))

    def _split(self, theta: Mapping[str, float]) -> tuple[Mapping[str, float], Mapping[str, float]]:
        missing = sorted(set(self.hyperparameters) - set(theta))
        extra = sorted(set(theta) - set(self.hyperparameters))
        if missing or extra:
            raise ValueError(f"theta must name exactly the model's hyperparameters: missing {missing}, "
                             f"not declared {extra}")
        design = self.design._theta({h: theta[h] for h in self.design.hyperparameters})
        return design, {h: theta[h] for h in self.noise.hyperparameters}

    def _factorize(self, theta: Mapping[str, float]) -> _Factorized:
        from scipy.linalg import cho_solve

        dt, nt = self._split(theta)
        o = self.observed
        diagonal = self.noise.variance(nt)
        folded = [(f, f.readings(dt)) for f in self.folding]
        blocks = []
        logdet_n = float(np.log(diagonal).sum())
        u = self._u()
        for b in self.blocks:
            nb = np.diag(diagonal[b])
            for f, w in folded:
                nb += f._cross(w, dt, o[b], o[b])
            chol = np.linalg.cholesky(nb)
            ub = u[b]
            cols = np.unique(ub.indices)
            blocks.append(_NoiseBlock(at=b, chol=chol, columns=cols, u=ub[:, cols].toarray()))
            logdet_n += 2.0 * float(np.log(np.diag(chol)).sum()) - float(np.log(diagonal[b]).sum())
        n_cells = len(self.representative)
        k_cells = self._cell_covariance(dt)
        q = len(self.normal)
        c = np.zeros((n_cells + q, n_cells + q))
        c[:n_cells, :n_cells] = k_cells
        c[n_cells:, n_cells:] = np.diag(self.normal_sd ** 2)
        # U^T N^-1 U: the diagonal noise's part through the sparse U, then each block's correction on the columns it
        # touches (N_b^-1 in place of its diagonal's inverse).
        a = (u.T @ u.multiply(1.0 / diagonal[:, None]).tocsr()).toarray()
        for block in blocks:
            dense = block.u
            a[np.ix_(block.columns, block.columns)] += (dense.T @ cho_solve((block.chol, True), dense)
                                                        - dense.T @ (dense / diagonal[block.at][:, None]))
        root = _root(c)
        b_mat = np.eye(n_cells + q) + root.T @ a @ root
        chol_b = np.linalg.cholesky((b_mat + b_mat.T) / 2)
        return _Factorized(diagonal=diagonal, blocks=tuple(blocks), u=u, a=a, root=root, chol_b=chol_b,
                           logdet=logdet_n + 2.0 * float(np.log(np.diag(chol_b)).sum()))

    def _cell_covariance(self, dt: Mapping[str, float]) -> Float[np.ndarray, "c c"]:
        """The carried factors' covariance between the latent cells: the sum, in `carried`'s order, of each factor's
        `cross` at the cells' representatives, each added at its cell pairs alone (`_CellPairs`), which is the same
        sum bit for bit at a fraction of the work (33 carried factors over 1848 cells relate 7% of the pairs, in one
        case)."""
        n_cells = len(self.representative)
        k_cells = np.zeros((n_cells, n_cells))
        entries = k_cells.reshape(-1)
        for f, p in zip(self.carried, self.cell_pairs, strict=True):
            w = f.readings(dt)[self.representative]
            k = f.pair_correlation(p.level_row, p.level_col, dt)
            entries[p.entry] += w[p.row] * k[p.level_pair] * w[p.col]
        return k_cells

    def _u(self) -> Any:
        """U over the observations, sparse: each one's cell (one-hot), then its normal-prior columns."""
        from scipy.sparse import csr_matrix, hstack

        m, n_cells = len(self.observed), len(self.representative)
        z = csr_matrix((np.ones(m), (np.arange(m), self.cell_of)), shape=(m, n_cells))
        if not len(self.normal):
            return z
        return hstack([z, csr_matrix(self.design.fixed.x[self.observed][:, self.normal])], format="csr")

    @staticmethod
    def _solve_noise(fz: _Factorized, v: np.ndarray) -> np.ndarray:
        """N^-1 v, block by block."""
        from scipy.linalg import cho_solve

        out = v / (fz.diagonal[:, None] if v.ndim == 2 else fz.diagonal)
        for block in fz.blocks:
            out[block.at] = cho_solve((block.chol, True), v[block.at])
        return out

    def _solve(self, fz: _Factorized, v: np.ndarray) -> np.ndarray:
        """Sigma^-1 v = N^-1 v - N^-1 U L B^-1 L^T U^T N^-1 v."""
        from scipy.linalg import cho_solve

        nv = self._solve_noise(fz, v)
        inner = fz.root @ cho_solve((fz.chol_b, True), fz.root.T @ np.asarray(fz.u.T @ nv))
        return nv - self._solve_noise(fz, np.asarray(fz.u @ inner))

    def _fixed(self, theta: Mapping[str, float]) -> tuple[_Factorized, np.ndarray, np.ndarray, np.ndarray]:
        fz = self._factorize(theta)
        x = self.design.fixed.x[self.observed][:, self.flat]
        return fz, x, self._solve(fz, x), self._solve(fz, self.y)

    def gls(self, theta: Mapping[str, float]) -> Float[np.ndarray, "p"]:
        """The flat-prior columns' generalized least-squares estimate at `theta`."""
        _, x, six, siy = self._fixed(theta)
        if not x.shape[1]:
            return np.zeros(0)
        return np.linalg.solve(x.T @ six, x.T @ siy)

    def restricted(self, theta: Mapping[str, float]) -> float:
        """The restricted log-likelihood with the flat-prior columns integrated out,
        -1/2 [(m - p) log 2 pi + log |Sigma| + log |X^T Sigma^-1 X| + r^T Sigma^-1 r] at the GLS estimate, plus the
        noise's `bound` (0 for Gaussian noise; a mixture's at its responsibilities, which makes the sum the restricted
        evidence lower bound)."""
        return self._restricted(theta).value

    def _restricted(self, theta: Mapping[str, float]) -> _Restricted:
        fz, x, six, siy = self._fixed(theta)
        m, p = len(self.observed), x.shape[1]
        if p:
            xsx = x.T @ six
            chol_x = np.linalg.cholesky((xsx + xsx.T) / 2)
            beta = np.linalg.solve(xsx, x.T @ siy)
            r_si_r = float((self.y - x @ beta) @ (siy - six @ beta))
            logdet_x = 2.0 * float(np.log(np.diag(chol_x)).sum())
        else:
            chol_x, beta = np.zeros((0, 0)), np.zeros(0)
            r_si_r, logdet_x = float(self.y @ siy), 0.0
        value = -0.5 * ((m - p) * math.log(2 * math.pi) + fz.logdet + logdet_x + r_si_r) + self._bound(theta)
        return _Restricted(fz=fz, six=six, siy=siy, chol_x=chol_x, beta=beta, value=value)

    def _bound(self, theta: Mapping[str, float]) -> float:
        _, nt = self._split(theta)
        return self.noise.bound(nt, y=self.y)

    def restricted_gradient(self, theta: Mapping[str, float]) -> RestrictedGradient:
        """`restricted` at `theta` and its exact derivative in every hyperparameter, from the one factorization the
        value makes (the module docstring's Q; the REML term for the flat-prior columns is P's second part).

        Once: T = R^-1 L^T (B = R R^T), so L B^-1 L^T = T^T T and U^T Sigma^-1 U = A - (T A)^T (T A); with
        Sigma^-1 X's part taken off, its cells' corner is G = Z^T P Z, and g = Z^T P y (`_work`, `_adjoint`). Then
        each carried factor's hyperparameters are sums over its cell pairs alone (`_CellPairs`) of Q's entries there
        against its own derivative (`CompiledFactor.pullback`); the noise's read P's diagonal, and each folded
        factor's P within the noise blocks, both through T's columns the observations read, never an
        observations-square matrix (`_pulled`). The noise's `bound` adds its own derivative (a mixture's at its held
        responsibilities)."""
        dt, nt = self._split(theta)
        r = self._restricted(theta)
        adjoint = self._adjoint(r, self._work(r))
        gradient = self._pulled(dt, nt, adjoint)
        for name, d in self.noise.bound_gradient(nt, y=self.y).items():
            gradient[name] += d
        return RestrictedGradient(value=r.value, gradient=gradient)

    def _work(self, r: _Restricted) -> _Work:
        from scipy.linalg import solve_triangular

        fz = r.fz
        n_cells = len(self.representative)
        py = r.siy - r.six @ r.beta                                  # P y
        sx = np.linalg.solve(r.chol_x, r.six.T).T                    # P = Sigma^-1 - sx sx^T
        t = solve_triangular(fz.chol_b, fz.root.T, lower=True)
        # A is sparse wherever the noise blocks join few cells, so T A costs no dense product.
        ta = np.ascontiguousarray(np.asarray(sp.csr_matrix(fz.a) @ t.T).T[:, :n_cells])
        return _Work(py=py, sx=sx, t=t, ta=ta, zx=np.asarray(fz.u.T @ sx)[:n_cells],
                     g=np.asarray(fz.u.T @ py)[:n_cells], cells=sp.csr_matrix(fz.u[:, :n_cells]))

    def _adjoint(self, r: _Restricted, work: _Work) -> _Adjoint:
        """Q where Sigma's derivative can be non-zero (`_Adjoint`): between the cells -1/2 G + 1/2 g g^T, and P on
        the diagonal and within the blocks, N^-1 - N^-1 U (T^T T) U^T N^-1 - sx sx^T there."""
        from scipy.linalg import cho_solve

        fz, o = r.fz, self.observed
        n_cells = len(self.representative)
        py, sx, t, ta, zx, g = work.py, work.sx, work.t, work.ta, work.zx, work.g
        q_cells = ta.T @ ta                                          # built in place
        q_cells -= fz.a[:n_cells, :n_cells]
        q_cells += zx @ zx.T
        q_cells += np.outer(g, g)
        q_cells *= 0.5
        tc, tq = t[:, :n_cells], t[:, n_cells:]
        xn = self.design.fixed.x[o][:, self.normal]
        cells = self.cell_of
        uhu = (np.einsum("ij,ij->j", tc, tc)[cells] + 2.0 * np.einsum("ij,ij->i", (tc.T @ tq)[cells], xn)
               + np.einsum("ij,jk,ik->i", xn, tq.T @ tq, xn))
        p_diagonal = 1.0 / fz.diagonal - uhu / fz.diagonal ** 2 - np.einsum("ij,ij->i", sx, sx)
        rows, cols, within = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
        for block in fz.blocks:
            b = block.at
            tun = cho_solve((block.chol, True), block.u @ t[:, block.columns].T).T        # T U_b^T N_b^-1
            p_block = cho_solve((block.chol, True), np.eye(len(b))) - tun.T @ tun - sx[b] @ sx[b].T
            p_diagonal[b] = np.diag(p_block)
            rows.append(np.repeat(b, len(b)))
            cols.append(np.tile(b, len(b)))
            within.append((0.5 * (np.outer(py[b], py[b]) - p_block)).reshape(-1))
        position_row, position_col = np.concatenate(rows), np.concatenate(cols)
        return _Adjoint(cells=q_cells, diagonal=0.5 * (py ** 2 - p_diagonal), row=o[position_row],
                        col=o[position_col], position_row=position_row, position_col=position_col,
                        within=np.concatenate(within))

    def _pulled(self, dt: Mapping[str, float], nt: Mapping[str, float], adjoint: _Adjoint) -> dict[str, float]:
        """<Q, dSigma/dtheta> in every hyperparameter: each carried factor's, each folded factor's and the noise
        variance's (`_carried_pulled`, `_folded_pulled`, `_noise_pulled`); the noise's bound is apart."""
        gradient = dict.fromkeys(self.hyperparameters, 0.0)
        entries = adjoint.cells.reshape(-1)
        for f, p in zip(self.carried, self.cell_pairs, strict=True):
            for name, d in self._carried_pulled(dt, f=f, p=p, entries=entries).items():
                gradient[name] += d
        for name, d in self._noise_pulled(nt, diagonal=adjoint.diagonal, bound=False).items():
            gradient[name] += d
        for f in self.folding:
            for name, d in self._folded_pulled(dt, f=f, adjoint=adjoint).items():
                gradient[name] += d
        return gradient

    def _carried_pulled(self, dt: Mapping[str, float], *, f: CompiledFactor, p: _CellPairs,
                        entries: np.ndarray) -> dict[str, float]:
        """<Q, d(the carried factor's cell covariance)/dtheta>, Q's cells corner flattened (`entries`), read at its
        cell pairs alone."""
        n_cells = len(self.representative)
        w = f.readings(dt)[self.representative]
        k = f.pair_correlation(p.level_row, p.level_col, dt)
        at_pair = entries[p.entry]
        # Q and the pairs are symmetric, so the row cell's side is half of a reading's derivative.
        read = 2.0 * _sums(p.row, at_pair * k[p.level_pair] * w[p.col], n_cells)
        readings = np.zeros(len(f.level_of))
        readings[self.representative] = read
        correlation = _sums(p.level_pair, at_pair * w[p.row] * w[p.col], len(p.level_row))
        return f.pullback(dt, readings=readings, level_a=p.level_row, level_b=p.level_col, correlation=correlation)

    def _folded_pulled(self, dt: Mapping[str, float], *, f: CompiledFactor, adjoint: _Adjoint) -> dict[str, float]:
        """<Q, d(the folded factor's noise blocks)/dtheta>, Q read within the blocks."""
        row, col = adjoint.row, adjoint.col
        both = (f.level_of[row] >= 0) & (f.level_of[col] >= 0)
        ra, rb, at_both = row[both], col[both], adjoint.within[both]
        la, lb = f.level_of[ra], f.level_of[rb]
        w = f.readings(dt)
        k = f.pair_correlation(la, lb, dt)
        readings = 2.0 * _sums(ra, at_both * k * w[rb], len(w))
        return f.pullback(dt, readings=readings, level_a=la, level_b=lb, correlation=at_both * w[ra] * w[rb])

    def _noise_pulled(self, nt: Mapping[str, float], *, diagonal: np.ndarray, bound: bool) -> dict[str, float]:
        """<Q, d(the noise's variances)/dtheta>, Q's diagonal (`diagonal`), with the bound's own derivative where
        `bound`."""
        out = {name: float(diagonal @ dv) for name, dv in self.noise.variance_gradient(nt).items()}
        if bound:
            for name, d in self.noise.bound_gradient(nt, y=self.y).items():
                out[name] += d
        return out

    def restricted_curvature(self, theta: Mapping[str, float], *, names: Sequence[str],
                             log_scale: frozenset[str]) -> Curvature:
        """`restricted` at `theta` with its gradient and Hessian in `names`, in the search's coordinates (those in
        `log_scale` on their log), from one factorization: what a Laplace approximation over the hyperparameters reads
        (`hyperposterior.LaplaceHyperposterior`), where central differences of `restricted_gradient` cost two
        factorizations per name.

        With Sigma_i = dSigma/dx_i and r = P y, the Hessian is
            <Q, Sigma_ij> + 1/2 tr(P Sigma_i P Sigma_j) - (Sigma_i r)^T P (Sigma_j r)
        (the second derivative of the noise's bound added to the first term). The last two read the factorization,
        and are exact: Sigma_i = U C_i U^T + N_i (C_i between the cells, N_i the noise's and the folded factors' part,
        `_sigma_tangents`), so tr(P Sigma_i P Sigma_j) = tr(G C_i G C_j) + tr(C_i W^T N_j W) + tr(C_j W^T N_i W) +
        tr(P N_i P N_j), with G = U^T P U, W = P U, and P = N^-1 - Z Z^T low rank beside N (`_factorized_curvature`).
        The first reads no factorization, only each piece's own second derivative at the fixed Q, and the pieces state
        first derivatives alone (a `VarianceFunction` is declared with its `jacobian` only), so it is the central
        difference of each piece's exact first derivative in its own hyperparameters (`_design_curvature`): a few
        pullbacks, no solve."""
        names = tuple(names)
        if len(set(names)) != len(names):
            raise ValueError(f"the curvature's names must be distinct, got {names}")
        unknown = sorted(set(names) - set(self.hyperparameters))
        if unknown:
            raise ValueError(f"the curvature names {unknown}, which are not the model's hyperparameters")
        bad = sorted(h for h in log_scale if h not in names or not theta[h] > 0)
        if bad:
            raise ValueError(f"a name on the log scale must be a positive one of the names: {bad}")
        dt, nt = self._split(theta)
        r = self._restricted(theta)
        work = self._work(r)
        adjoint = self._adjoint(r, work)
        chain = np.array([theta[h] if h in log_scale else 1.0 for h in names])
        pulled = self._pulled(dt, nt, adjoint)
        for name, d in self.noise.bound_gradient(nt, y=self.y).items():
            pulled[name] += d
        gradient = np.array([pulled[h] for h in names]) * chain
        tangents = self._sigma_tangents(dt, nt, names=names, chain=chain, fz=r.fz)
        hessian = (self._design_curvature(dt, nt, names=names, log_scale=log_scale, adjoint=adjoint)
                   + self._factorized_curvature(r, work, tangents, dt=dt, names=names, chain=chain))
        return Curvature(names=names, value=r.value, gradient=gradient, hessian=(hessian + hessian.T) / 2)

    def _sigma_tangents(self, dt: Mapping[str, float], nt: Mapping[str, float], *, names: tuple[str, ...],
                        chain: np.ndarray, fz: _Factorized) -> tuple[_SigmaTangent, ...]:
        """Each name's dSigma/dx (`_SigmaTangent`), x its search coordinate (`chain` its dtheta/dx): each carried
        factor's at its cell pairs (`CompiledFactor.tangents`), the noise's on the diagonal, and each folded factor's
        within the noise blocks."""
        index = {h: i for i, h in enumerate(names)}
        n_cells, m = len(self.representative), len(self.observed)
        cells: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in names]
        noise: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in names]
        for f, p in zip(self.carried, self.cell_pairs, strict=True):
            mine = [h for h in f.hyperparameters if h in index]
            if not mine:
                continue
            w = f.readings(dt)[self.representative]
            k = f.pair_correlation(p.level_row, p.level_col, dt)[p.level_pair]
            t = f.tangents(dt, level_a=p.level_row, level_b=p.level_col)
            ww = w[p.row] * w[p.col]
            for h in mine:
                dw = t.readings[h][self.representative]
                value = (dw[p.row] * w[p.col] + w[p.row] * dw[p.col]) * k + ww * t.correlation[h][p.level_pair]
                cells[index[h]].append((p.row, p.col, value * chain[index[h]]))
        diagonal = np.arange(m)
        for h, dv in self.noise.variance_gradient(nt).items():
            if h in index:
                noise[index[h]].append((diagonal, diagonal, dv * chain[index[h]]))
        rows = np.concatenate([np.repeat(b.at, len(b.at)) for b in fz.blocks] or [np.zeros(0, dtype=np.int64)])
        cols = np.concatenate([np.tile(b.at, len(b.at)) for b in fz.blocks] or [np.zeros(0, dtype=np.int64)])
        o = self.observed
        for f in self.folding:
            mine = [h for h in f.hyperparameters if h in index]
            if not mine:
                continue
            both = (f.level_of[o[rows]] >= 0) & (f.level_of[o[cols]] >= 0)
            pa, pb = rows[both], cols[both]
            ra, rb = o[pa], o[pb]
            la, lb = f.level_of[ra], f.level_of[rb]
            w = f.readings(dt)
            k = f.pair_correlation(la, lb, dt)
            t = f.tangents(dt, level_a=la, level_b=lb)
            for h in mine:
                dw = t.readings[h]
                value = (dw[ra] * w[rb] + w[ra] * dw[rb]) * k + w[ra] * w[rb] * t.correlation[h]
                noise[index[h]].append((pa, pb, value * chain[index[h]]))
        return tuple(_SigmaTangent(cells=_assembled(c, n_cells), noise=_assembled(nz, m))
                     for c, nz in zip(cells, noise, strict=True))

    def _cell_products(self, dt: Mapping[str, float], *, names: tuple[str, ...], chain: np.ndarray,
                       g: np.ndarray) -> list[list[_ThroughLevels | _ThroughPairs]]:
        """Each name's C_i G, as one term per carried factor that reads it: through the factor's levels where it has
        few enough that C = W E K E^T W (readings W, cells-to-levels E, the levels' correlation K) is cheaper read
        that way than pair by pair (`_ThroughLevels`), else through its cell pairs (`_ThroughPairs`). The choice is
        the cheaper one and moves nothing but the cost."""
        index = {h: i for i, h in enumerate(names)}
        n_cells = len(self.representative)
        out: list[list[_ThroughLevels | _ThroughPairs]] = [[] for _ in names]
        for f, p in zip(self.carried, self.cell_pairs, strict=True):
            mine = [h for h in f.hyperparameters if h in index]
            if not mine:
                continue
            w = f.readings(dt)[self.representative]
            levels = f.level_of[self.representative]
            on = np.flatnonzero(levels >= 0)
            present, at = np.unique(levels[on], return_inverse=True)
            n = len(present)
            if n * n + n_cells < len(p.row):
                la, lb = np.repeat(present, n), np.tile(present, n)
                k = f.pair_correlation(la, lb, dt).reshape(n, n)
                t = f.tangents(dt, level_a=la, level_b=lb)
                level = np.full(n_cells, -1, dtype=np.int64)
                level[on] = np.asarray(at).reshape(-1)
                spread = sp.csr_matrix((w[on], (level[on], on)), shape=(n, n_cells))
                bw = np.asarray(spread @ g)
                kbw = k @ bw
                for h in mine:
                    dw = t.readings[h][self.representative] * chain[index[h]]
                    bd = np.asarray(sp.csr_matrix((dw[on], (level[on], on)), shape=(n, n_cells)) @ g)
                    q = k @ bd + (t.correlation[h].reshape(n, n) * chain[index[h]]) @ bw
                    out[index[h]].append(_ThroughLevels(level=level, readings=w, slope=dw, p=kbw, q=q))
            else:
                kp = f.pair_correlation(p.level_row, p.level_col, dt)[p.level_pair]
                t = f.tangents(dt, level_a=p.level_row, level_b=p.level_col)
                for h in mine:
                    dw = t.readings[h][self.representative]
                    value = (dw[p.row] * w[p.col] + w[p.row] * dw[p.col]) * kp + w[p.row] * w[p.col] * t.correlation[
                        h][p.level_pair]
                    cells = sp.csr_matrix((value * chain[index[h]], (p.row, p.col)), shape=(n_cells, n_cells))
                    out[index[h]].append(_ThroughPairs(cells=cells))
        return out

    def _design_curvature(self, dt: Mapping[str, float], nt: Mapping[str, float], *, names: tuple[str, ...],
                          log_scale: frozenset[str], adjoint: _Adjoint) -> np.ndarray:
        """<Q, Sigma_ij> (and the bound's Hessian), Q held: piece by piece (each carried factor, each folded factor,
        the noise), the central difference of the piece's exact first derivative in each of its own names, so a
        piece moves only its own block. See `CURVATURE_STEP`."""
        index = {h: i for i, h in enumerate(names)}
        out = np.zeros((len(names), len(names)))
        entries = adjoint.cells.reshape(-1)
        for f, p in zip(self.carried, self.cell_pairs, strict=True):
            mine = tuple(h for h in f.hyperparameters if h in index)
            if mine:
                piece = functools.partial(self._carried_pulled, f=f, p=p, entries=entries)
                _differenced(out, piece, dt, mine=mine, index=index, log_scale=log_scale)
        for f in self.folding:
            mine = tuple(h for h in f.hyperparameters if h in index)
            if mine:
                piece = functools.partial(self._folded_pulled, f=f, adjoint=adjoint)
                _differenced(out, piece, dt, mine=mine, index=index, log_scale=log_scale)
        mine = tuple(h for h in self.noise.hyperparameters if h in index)
        if mine:
            piece = functools.partial(self._noise_pulled, diagonal=adjoint.diagonal, bound=True)
            _differenced(out, piece, nt, mine=mine, index=index, log_scale=log_scale)
        return out

    def _factorized_curvature(self, r: _Restricted, work: _Work, tangents: tuple[_SigmaTangent, ...], *,
                              dt: Mapping[str, float], names: tuple[str, ...], chain: np.ndarray) -> np.ndarray:
        """1/2 tr(P Sigma_i P Sigma_j) - (Sigma_i r)^T P (Sigma_j r) over every pair of names, exactly
        (`restricted_curvature`'s expansion of the trace). Its cells' part, tr(G C_i G C_j) = tr(X_i X_j) with
        X_i = C_i G, is read block of rows by block (`_paired_traces`), each X_i through the factors that read the
        name (`_cell_products`)."""
        fz = r.fz
        m, k = len(self.observed), len(tangents)
        n_cells = len(self.representative)
        u_cells = work.cells
        s = np.zeros((m, k))
        for i, tan in enumerate(tangents):
            if tan.cells is not None:
                s[:, i] += u_cells @ (tan.cells @ work.g)
            if tan.noise is not None:
                s[:, i] += tan.noise @ work.py
        ps = self._solve(fz, s) - work.sx @ (work.sx.T @ s)
        out = -s.T @ ps
        trace = np.zeros((k, k))
        carried = [(i, tan.cells) for i, tan in enumerate(tangents) if tan.cells is not None]
        noisy = [(i, tan.noise) for i, tan in enumerate(tangents) if tan.noise is not None]
        if carried:
            g_cells = fz.a[:n_cells, :n_cells] - work.ta.T @ work.ta - work.zx @ work.zx.T
            products = self._cell_products(dt, names=names, chain=chain, g=g_cells)
            at = [i for i, _ in carried]
            trace[np.ix_(at, at)] += _paired_traces([products[i] for i in at], g_cells)
        if noisy:
            w = self._solve(fz, u_cells.toarray()) - work.sx @ work.zx.T              # W = P U, its cells part
            y = self._solve_noise(fz, np.asarray(fz.u @ work.t.T))
            z = np.hstack([y, work.sx])                                                # P = N^-1 - Z Z^T
            inverse = _noise_inverse(fz)
            pieces = []
            for j, n_j in noisy:
                v = w.T @ np.asarray(n_j @ w)                                          # W^T N_j W
                for i, c_i in carried:
                    both = _inner(c_i, v)
                    trace[i, j] += both
                    trace[j, i] += both
                f = np.asarray(n_j @ z)
                pieces.append((j, sp.csr_matrix(inverse @ n_j), f, self._solve_noise(fz, f), z.T @ f))
            for i, e_i, _, nf_i, m_i in pieces:
                for j, e_j, f_j, _, m_j in pieces:
                    trace[i, j] += (float(e_i.multiply(e_j.T).sum()) - 2.0 * float(np.sum(f_j * nf_i))
                                    + float(np.sum(m_i * m_j)))
        return out + 0.5 * trace

    def restricted_posterior(self, theta: Mapping[str, float], *, beta: Float[np.ndarray, "p"],
                             targets: Int[np.ndarray, "t"]) -> RestrictedPosterior:
        """`restricted(theta)` and `posterior(theta, beta=, targets=)` from one factorization: the same numbers the
        two give apart, each of which factorizes Sigma. What a quadrature node over the hyperparameters reads."""
        beta = self._beta(beta)
        targets = self._targets(targets)
        r = self._restricted(theta)
        dt, _ = self._split(theta)
        mean, cov = self._posterior(r.fz, dt, beta=beta, targets=targets)
        return RestrictedPosterior(value=r.value, mean=mean, cov=cov)

    def posterior_tangents(self, theta: Mapping[str, float], *, beta: Float[np.ndarray, "p"],
                           targets: Int[np.ndarray, "t"], names: Sequence[str],
                           log_scale: frozenset[str]) -> PosteriorTangents:
        """`posterior(theta, beta=, targets=)` and its derivatives in `names` (search coordinates, those in
        `log_scale` on their log), the flat columns held at `beta`, from one factorization. With e = y - X beta,
        a = Sigma^-1 e and B = Sigma^-1 C_yt:
            d mean = dC_ty a - B^T Sigma_i a,    d cov = dC_tt - dC_ty B - (dC_ty B)^T + B^T Sigma_i B,
        each factor's dC (`CompiledFactor.cross_tangents`) and Sigma_i (`_sigma_tangents`) the design's own
        derivatives, where central differences of `posterior` cost two factorizations per name."""
        names = tuple(names)
        if len(set(names)) != len(names):
            raise ValueError(f"the tangents' names must be distinct, got {names}")
        unknown = sorted(set(names) - set(self.hyperparameters))
        if unknown:
            raise ValueError(f"the tangents name {unknown}, which are not the model's hyperparameters")
        bad = sorted(h for h in log_scale if h not in names or not theta[h] > 0)
        if bad:
            raise ValueError(f"a name on the log scale must be a positive one of the names: {bad}")
        beta = self._beta(beta)
        targets = self._targets(targets)
        dt, nt = self._split(theta)
        fz = self._factorize(theta)
        o = self.observed
        xf = self.design.fixed.x[:, self.flat]
        c_yt = self._cross(dt, o, targets)
        a = self._solve(fz, self.y - xf[o] @ beta)
        b = self._solve(fz, c_yt)
        mean = xf[targets] @ beta + c_yt.T @ a
        cov = self._cross(dt, targets, targets) - c_yt.T @ b
        chain = np.array([theta[h] if h in log_scale else 1.0 for h in names])
        index = {h: i for i, h in enumerate(names)}
        n = len(targets)
        x = np.hstack([a[:, None], b])
        applied = np.zeros((len(names), n, n + 1))
        within = np.zeros((len(names), n, n))
        for f in self.design.factors:
            if not any(h in index for h in f.hyperparameters):
                continue
            for h, d in f.cross_tangents(dt, targets, o, x).items():
                if h in index:
                    applied[index[h]] += d
            for h, d in f.cross_tangents(dt, targets, targets, np.eye(n)).items():
                if h in index:
                    within[index[h]] += d
        tangents = self._sigma_tangents(dt, nt, names=names, chain=chain, fz=fz)
        u_cells = sp.csr_matrix(fz.u[:, :len(self.representative)])
        ux = np.asarray(u_cells.T @ x)
        mean_jacobian = np.zeros((n, len(names)))
        cov_jacobian = np.zeros((len(names), n, n))
        for i, tan in enumerate(tangents):
            sx = np.zeros_like(x)
            if tan.cells is not None:
                sx += u_cells @ np.asarray(tan.cells @ ux)
            if tan.noise is not None:
                sx += np.asarray(tan.noise @ x)
            d_ty_b = chain[i] * applied[i][:, 1:]
            mean_jacobian[:, i] = chain[i] * applied[i][:, 0] - b.T @ sx[:, 0]
            d_cov = chain[i] * within[i] - d_ty_b - d_ty_b.T + b.T @ sx[:, 1:]
            cov_jacobian[i] = (d_cov + d_cov.T) / 2
        return PosteriorTangents(names=names, mean=mean, cov=(cov + cov.T) / 2, mean_jacobian=mean_jacobian,
                                 cov_jacobian=cov_jacobian)

    def log_prior(self, theta: Mapping[str, float]) -> LogPrior:
        """The log prior density at `theta` and its gradient, what `fit_reml` adds to the restricted log-likelihood:
        the offsets' and each of `hyperpriors`'. Each offset the observations read is N(0, sd^2) at its prior sd,
        independently, so each adds
        -1/2 (d / sd)^2 - log sd - 1/2 log 2 pi (0 for a design with no shifted part), whose derivative is -d / sd^2
        in the offset and d^2 / sd^3 - 1 / sd in the sd. An offset no observation reads (a group only targets hold, a
        factor the drop rule left out) leaves the likelihood as it is, so integrating it out is exact and leaves it
        out of the sum: its -log sd would pull the sd toward zero on no evidence."""
        dt, _ = self._split(theta)
        gradient = dict.fromkeys(self.hyperparameters, 0.0)
        for offset, sd in self.offsets.items():
            gradient[offset] += -dt[offset] / dt[sd] ** 2
            gradient[sd] += dt[offset] ** 2 / dt[sd] ** 3 - 1.0 / dt[sd]
        terms = [-0.5 * (dt[o] / dt[s]) ** 2 - math.log(dt[s]) - 0.5 * math.log(2 * math.pi)
                 for o, s in self.offsets.items()]
        for hp in self.hyperpriors:
            stated = hp.log_prior(theta)
            if set(stated.gradient) != set(hp.hyperparameters):
                raise ValueError(f"a hyperprior's gradient must name exactly its hyperparameters "
                                 f"{sorted(hp.hyperparameters)}, got {sorted(stated.gradient)}")
            terms.append(stated.value)
            for h, d in stated.gradient.items():
                gradient[h] += d
        return LogPrior(value=math.fsum(terms), gradient=gradient)

    def log_prior_curvature(self, theta: Mapping[str, float], *, names: Sequence[str],
                            log_scale: frozenset[str]) -> Curvature:
        """`log_prior` at `theta` with its gradient and Hessian over `names`, in the search's coordinates (those in
        `log_scale` on their log): each offset's term's, -1/s^2 in the offset d, 2 d / s^3 across, and
        1/s^2 - 3 d^2 / s^4 in its sd s, and each hyperprior's own (`HyperPrior.log_prior_hessian`). On the log scale
        a name's row and column are times its value and its diagonal gains its gradient times its value."""
        names = tuple(names)
        index = {h: i for i, h in enumerate(names)}
        unknown = sorted(set(names) - set(self.hyperparameters))
        if unknown or len(index) != len(names):
            raise ValueError(f"the curvature's names must be distinct hyperparameters of the model, got {names}")
        bad = sorted(h for h in log_scale if h not in index or not theta[h] > 0)
        if bad:
            raise ValueError(f"a name on the log scale must be a positive one of the names: {bad}")
        prior = self.log_prior(theta)
        dt, _ = self._split(theta)
        hessian = np.zeros((len(names), len(names)))
        for offset, sd in self.offsets.items():
            d, s = dt[offset], dt[sd]
            for a, b, v in ((offset, offset, -1.0 / s ** 2), (offset, sd, 2 * d / s ** 3), (sd, offset, 2 * d / s ** 3),
                            (sd, sd, 1.0 / s ** 2 - 3 * d ** 2 / s ** 4)):
                if a in index and b in index:
                    hessian[index[a], index[b]] += v
        for hp in self.hyperpriors:
            stated = hp.log_prior_hessian(theta)
            at = [(k, index[h]) for k, h in enumerate(hp.hyperparameters) if h in index]
            if at:
                mine, ours = (np.array(part) for part in zip(*at, strict=True))
                hessian[np.ix_(ours, ours)] += stated[np.ix_(mine, mine)]
        gradient = np.array([prior.gradient[h] for h in names])
        on_log = np.array([h in log_scale for h in names], dtype=bool)
        chain = np.where(on_log, [theta[h] for h in names], 1.0)
        hessian = hessian * np.outer(chain, chain) + np.diag(np.where(on_log, gradient * chain, 0.0))
        return Curvature(names=names, value=prior.value, gradient=gradient * chain, hessian=(hessian + hessian.T) / 2)

    def placed(self, theta: Mapping[str, float], *, fitted: Sequence[HyperPrior]) -> dict[str, float]:
        """This model's hyperparameters from a fit's `theta`, made under a model whose hyperpriors were `fitted`: each
        one theta holds at its value, and each it does not, a member of one of this model's hyperpriors, placed by the
        fit's hyperprior of the same name (`HyperPrior.placed`) from every member the fit holds, those this model does
        not declare included. Theta may name what this model declares and what a fitted hyperprior reads, nothing
        else; a hyperparameter no hyperprior places has no value to take."""
        names = [hp.name for hp in fitted]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"two fitted hyperpriors are named {twice}")
        by_name = {hp.name: hp for hp in fitted}
        extra = sorted(set(theta) - set(self.hyperparameters) - {h for hp in fitted for h in hp.hyperparameters})
        if extra:
            raise ValueError(f"theta names {extra}, which neither this model declares nor a fitted hyperprior reads")
        out = {h: theta[h] for h in self.hyperparameters if h in theta}
        for hp in self.hyperpriors:
            members = [h for h in hp.hyperparameters if h not in theta]
            if not members:
                continue
            if hp.name not in by_name:
                raise ValueError(f"no fitted hyperprior is named {hp.name!r}, to place {members} by")
            out |= by_name[hp.name].placed(theta, members=members)
        missing = sorted(set(self.hyperparameters) - set(out))
        if missing:
            raise ValueError(f"theta does not hold {missing}, and no hyperprior places them")
        return out

    def _beta(self, beta: Float[np.ndarray, "p"]) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        if beta.shape != (len(self.flat),):
            raise ValueError(f"beta needs one value per flat-prior column, {len(self.flat)}; got shape {beta.shape}")
        return beta

    def log_likelihood(self, theta: Mapping[str, float], *, beta: Float[np.ndarray, "p"]) -> float:
        """The observations' log density at `theta` and the flat-prior columns at `beta`: the Gaussian one at the
        noise's variance plus its `bound` (for a mixture, the evidence lower bound at its responsibilities)."""
        beta = self._beta(beta)
        fz = self._factorize(theta)
        r = self.y - self.design.fixed.x[self.observed][:, self.flat] @ beta
        return -0.5 * (len(r) * math.log(2 * math.pi) + fz.logdet + float(r @ self._solve(fz, r))) + self._bound(theta)

    def _cross(self, dt: Mapping[str, float], a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The latent predictor's covariance between units `a` and units `b`: every factor's, carried or folded, and
        the normal-prior columns'."""
        out = np.zeros((len(a), len(b)))
        for f in self.design.factors:
            out += f.cross(dt, a, b)
        xn = self.design.fixed.x[:, self.normal]
        return out + (xn[a] * self.normal_sd ** 2) @ xn[b].T

    def posterior(self, theta: Mapping[str, float], *, beta: Float[np.ndarray, "p"],
                  targets: Int[np.ndarray, "t"]) -> tuple[Float[np.ndarray, "t"], Float[np.ndarray, "t t"]]:
        """The latent predictor's posterior mean and covariance at `targets` (units of the design), the flat-prior
        columns held at `beta`: X_t beta + C_ty Sigma^-1 (y - X beta), and C_tt - C_ty Sigma^-1 C_yt."""
        beta = self._beta(beta)
        targets = self._targets(targets)
        dt, _ = self._split(theta)
        return self._posterior(self._factorize(theta), dt, beta=beta, targets=targets)

    def _targets(self, targets: Int[np.ndarray, "t"]) -> np.ndarray:
        targets = np.asarray(targets, dtype=np.int64)
        if targets.ndim != 1 or (targets.size and (targets.min() < 0 or targets.max() >= self.design.units)):
            raise ValueError(f"the targets must be units of the design, 0 to {self.design.units - 1}")
        return targets

    def _posterior(self, fz: _Factorized, dt: Mapping[str, float], *, beta: np.ndarray,
                   targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xf = self.design.fixed.x[:, self.flat]
        c_ty = self._cross(dt, targets, self.observed)
        mean = xf[targets] @ beta + c_ty @ self._solve(fz, self.y - xf[self.observed] @ beta)
        cov = self._cross(dt, targets, targets) - c_ty @ self._solve(fz, c_ty.T)
        return mean, (cov + cov.T) / 2

    def digest(self) -> str:
        """A digest of everything the model computes from: its responses and their units, its compiled design, its
        noise, its folding and its hyperpriors (each as pickled: a model that ships to a process digests). Equal
        digests are one model, so a consumer asks "is this the history I expanded" by comparing two strings
        (`hyperposterior.LaplaceHyperposterior.digest`)."""
        import hashlib
        import pickle

        h = hashlib.sha256()
        for part in (self.y.tobytes(), self.observed.tobytes(), pickle.dumps(self.design), pickle.dumps(self.noise),
                     pickle.dumps(sorted(self.folded)), pickle.dumps(self.hyperpriors)):
            h.update(hashlib.sha256(part).digest())
        return h.hexdigest()


@dataclass(frozen=True, eq=False, kw_only=True)
class RemlFit:
    """A REML fit: the hyperparameters, the restricted log-likelihood and the log prior there (the search
    maximized their sum), the flat columns' GLS estimate, and the optimizer's record. Not comparable with `==`: it
    holds an array."""

    theta: Mapping[str, float]
    reml: float
    log_prior: float                             #: `ExactGaussian.log_prior`'s value at theta
    beta: Float[np.ndarray, "p"]
    evaluations: int                             #: of the objective, each with its gradient
    converged: bool
    message: str


@runtime_checkable
class Progress(Protocol):
    """What a REML search tells as it climbs (`fit_reml`'s `progress`): a long fit's only sign of life between its start
    and its result. Told in the fitting process after each L-BFGS-B iteration, with the objective the optimizer already
    holds, so it costs what it does and nothing more; it cannot change the fit."""

    def step(self, *, iteration: int, objective: float, elapsed: float) -> None:
        """Iteration `iteration` (from 1) is complete: the objective (restricted log-likelihood plus the log
        prior) at its iterate, and the seconds since the search began."""
        ...


@dataclass(frozen=True, kw_only=True)
class Quiet:
    """Tells nothing."""

    def step(self, *, iteration: int, objective: float, elapsed: float) -> None:
        return None


#: The default progress. What a search tells cannot change it, so it is not a parameter of a result.
QUIET = Quiet()


class _Negative:
    """What `fit_reml`'s L-BFGS-B minimizes at the search's coordinates x: -(restricted log-likelihood + log prior)
    at the theta x stands for, with its exact gradient in x (a name searched on the log scale: its derivative times
    its value); infinite, with no slope, where Sigma is not positive definite."""

    def __init__(self, model: ExactGaussian, *, names: tuple[str, ...], log_scale: frozenset[str]) -> None:
        self.model, self.names, self.log_scale = model, names, log_scale

    def theta(self, x: np.ndarray) -> dict[str, float]:
        return {h: math.exp(v) if h in self.log_scale else float(v) for h, v in zip(self.names, x, strict=True)}

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        theta = self.theta(x)
        try:
            likelihood = self.model.restricted_gradient(theta)
        except np.linalg.LinAlgError:
            return math.inf, np.zeros(len(x))
        prior = self.model.log_prior(theta)
        slope = np.array([(likelihood.gradient[h] + prior.gradient[h]) * (theta[h] if h in self.log_scale else 1.0)
                          for h in self.names], dtype=np.float64)
        return -(likelihood.value + prior.value), -slope


def _search_point(theta: Mapping[str, float], *, names: Sequence[str], log_scale: frozenset[str]) -> np.ndarray:
    """Hyperparameters as the point L-BFGS-B searches: in `names`' order, each in `log_scale` on the log scale."""
    return np.array([math.log(theta[h]) if h in log_scale else theta[h] for h in names], dtype=np.float64)


@dataclass(frozen=True, kw_only=True)
class _Told:
    """`fit_reml`'s callback after each L-BFGS-B iteration: tells `progress`. A callable with one parameter named
    `intermediate_result`, which is how scipy knows to pass it the iterate's objective."""

    progress: Progress
    began: float
    iterations: Iterator[int]

    def __call__(self, intermediate_result: Any) -> None:
        import time

        self.progress.step(iteration=next(self.iterations), objective=-float(intermediate_result.fun),
                           elapsed=time.monotonic() - self.began)


@one_blas_thread
def fit_reml(model: ExactGaussian, *, start: Mapping[str, float], lower: Mapping[str, float],
             upper: Mapping[str, float], log_scale: frozenset[str], max_iterations: int,
             progress: Progress = QUIET) -> RemlFit:
    """Maximize the restricted log-likelihood plus the log prior (`ExactGaussian.log_prior`: the offsets' and the
    hyperpriors') over every hyperparameter, by L-BFGS-B within [lower, upper] with the exact gradient
    (`ExactGaussian.restricted_gradient`, and the prior's own), the names in `log_scale` searched on the log of their
    value. The start is clipped into the bounds. A hyperprior that states its density on the log of a hyperparameter
    (`HyperPrior.log_scale`) needs it in `log_scale`, so the density is in the coordinates the search maximizes over.

    The offsets' prior sds need a positive lower bound. Their mode is a joint one with the offsets, not a marginal
    one: with every offset at 0 the log prior is -G log sd + const over G offsets, unbounded as the sd falls, so the
    sd the data support is a local maximum, the box's own only while G log(sd / floor) stays short of what the
    offsets gain in REML: the floor must sit well below it. An offset no observation reads is flat in the objective
    and stays where it starts.

    `progress` is told each L-BFGS-B iteration as it completes (`Progress.step`), in this process, with the
    objective the optimizer already holds: nothing is evaluated for it, and the path and the fit are the same bit for
    bit whatever it does but raise. It cannot change a result, so it defaults to telling nothing (`QUIET`)."""
    import time

    from scipy.optimize import minimize

    names = model.hyperparameters
    for given in (start, lower, upper):
        if set(given) != set(names):
            raise ValueError(f"start, lower and upper must each name exactly the model's hyperparameters {names}")
    unknown = sorted(log_scale - set(names))
    if unknown:
        raise ValueError(f"the log scale names {unknown}, which are not the model's hyperparameters")
    bad = sorted(h for h in log_scale if not lower[h] > 0)
    if bad:
        raise ValueError(f"a hyperparameter searched on the log scale needs a positive lower bound: {bad}")
    linear = sorted({h for hp in model.hyperpriors for h in hp.log_scale} - log_scale)
    if linear:
        raise ValueError(f"a hyperprior states its density in the log of {linear}, so the search must move them on "
                         "the log scale")
    bad = sorted(s for s in set(model.design.offsets.values()) if not lower[s] > 0)
    if bad:
        raise ValueError(f"an offsets' prior sd needs a positive lower bound, since their log prior grows without "
                         f"bound as it falls to zero with them: {bad}")
    if not max_iterations > 0:
        raise ValueError(f"max_iterations must be positive, got {max_iterations}")

    to_x = functools.partial(_search_point, names=names, log_scale=log_scale)

    negative = _Negative(model, names=names, log_scale=log_scale)
    lo, hi = to_x(lower), to_x(upper)
    x0 = np.clip(to_x(start), lo, hi)
    told = _Told(progress=progress, began=time.monotonic(), iterations=itertools.count(1))
    res = minimize(negative, x0, method="L-BFGS-B", jac=True, bounds=list(zip(lo, hi, strict=True)),
                   options={"maxiter": max_iterations}, callback=told)
    theta = negative.theta(np.clip(res.x, lo, hi))
    return RemlFit(theta=theta, reml=model.restricted(theta), log_prior=model.log_prior(theta).value,
                   beta=model.gls(theta), evaluations=int(res.nfev), converged=bool(res.success),
                   message=str(res.message))
