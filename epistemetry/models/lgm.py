"""The design declarations compile to over a caller's units, and its aliasing readout (the latent-model spec, §1,
§2.3, §2.4, §2.6).

A unit is one observation (a run, a verdict). A factor reads rows: a plain factor its observation's own row, a
composed one (`declarations.Composed`) the rows it names, each a member's levels joined with the observation's own or
the observation's own, each weighted (a Bradley-Terry verdict reads its two items at +1 and -1). A row reads the
factor at one level, scaled by the spread its group names, or not at all where the factor does not apply (an attribute
absent under `NotApplicable`); the observation's reading is its rows' readings summed with their weights
(`CompiledFactor.observed`). The exact Gaussian Strategy reads plain factors only.

**Centering** (E10): a factor declared `Orthogonal` has its effects constrained to average to zero over each of its
constituents' levels, its correlation over its levels gain times Pi (`declarations.Projection`), set once the factors
are compiled; a `Raw` one has none.

**The drop rule** (§2.3), applied once per compilation:
- an ordered part at one level among the units the factor applies to drops out of the factor's tuple, not the
  factor (on a design at one V, consumer's factors keep their curves over size); a shifted part's level is its
  coordinate in its group, since the groups' offsets move them apart;
- a factor whose units fall into fewer than two classes is left out, a unit the factor does not apply to counting as
  a class of its own (a depth of the arm tree with one applicable arm still adds its shift to that arm), and so is an
  orthogonal factor whose Pi has rank 0, as adding no direction beyond its constituents;
- factors with one structure (the partition, kernels, spread grouping and correlation, `_signature`) whose sum is again a factor
  of that structure (`_sums_to_one`: no covariance between spread groups) are merged into one compiled factor, the first main factor among them or else the first declared, which carries the others' names
  (`CompiledFactor.merged`): the comparisons see only their sum, so kept apart they would take a share of the spread
  each and leave the sampler a ridge between them (consumer's `concept.draws:topic`, which was `topic`). One share per
  merged factor, not one per name, so a field recording the same split again moves nothing. The merge is computed
  per compilation, so factors that split later units differently are separate there. `Design.structure` names what
  was kept, merged and left out; the aliasing readout still reads every merged main factor.

**Aliasing** (§2.4, consumer's decision 37) is read from the compiled design alone, before any data are spent, over
its main categorical factors: complete aliases are the null space of an intercept and the level indicators, one per
free column of its reduced row echelon form; partial ones are indicators of different factors correlating beyond a
threshold the caller states.

**The exact Gaussian Strategy** (§5, step 2): identity link and Gaussian sampling, its variance a Strategy
(`likelihoods`). The marginal covariance over the observations is N + U C U^T: the carried factors as latent cells
(units reading every carried factor at one level and spread share a cell), the normal-prior fixed columns as latent
effects, and in N the noise and the factors a `Folding` Strategy folds, block-diagonal by the groups they relate.
Everything goes through Woodbury with the symmetric B = I + L^T U^T N^-1 U L (C = L L^T), the REML correction
-1/2 log |X^T Sigma^-1 X| included; folding changes no number, only the cost. A shifted part's offsets are
hyperparameters under a normal prior, and the model's `hyperpriors` (`hyperpriors.HyperPrior`, a Strategy: a group of
spreads' exchangeable log-normal) state priors over others; their log density with the offsets'
(`ExactGaussian.log_prior`) is what the fit adds to the restricted log-likelihood and reports apart from it.

**The exact gradient** (docs/superpowers/specs/2026-11-09-reml-exact-gradient.md). With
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
    scale: Scale | Unscaled                      #: the spread's weight per unit (spec §1)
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
        # constituents (Pi of rank 0, E10).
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


# -- the exact Gaussian Strategy (§5) ---------------------------------------------------------------------------------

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
    row-unique sorts the rows as structured records, which made `FoldCheapest`'s search most of a round of consumer's
    grid executor (16 s of 20, over 963 foldings of 5523 observations)."""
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
        either way (spec §5), so this is cost alone."""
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


def _root(c: np.ndarray) -> np.ndarray:
    """L with L L^T = C: Cholesky, or for a singular C (a spread at zero) the symmetric square root."""
    try:
        return np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        lam, v = np.linalg.eigh(c)
        return v * np.sqrt(np.clip(lam, 0.0, None))


@dataclass(frozen=True, eq=False, kw_only=True)
class ExactGaussian:
    """The exact Gaussian Strategy (spec §5): identity link, Gaussian sampling with a variance Strategy (§3), over a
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
        sum bit for bit at a fraction of the work (consumer's 33 carried factors over 1848 cells relate 7% of the
        pairs)."""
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
        evidence lower bound). (consumer's `_reml` omits the (p/2) log 2 pi.)"""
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
        Sigma^-1 X's part taken off, its cells' corner is G = Z^T P Z, and g = Z^T P y. Then each carried factor's
        hyperparameters are sums over its cell pairs alone (`_CellPairs`) of Q's entries there against its own
        derivative (`CompiledFactor.pullback`); the noise's read P's diagonal, and each folded factor's P within the
        noise blocks, both through T's columns the observations read, never an observations-square matrix. The
        noise's `bound` adds its own derivative (a mixture's at its held responsibilities)."""
        from scipy.linalg import cho_solve, solve_triangular
        from scipy.sparse import csr_matrix

        dt, nt = self._split(theta)
        r = self._restricted(theta)
        fz, o = r.fz, self.observed
        n_cells = len(self.representative)
        gradient = dict.fromkeys(self.hyperparameters, 0.0)
        py = r.siy - r.six @ r.beta                                  # P y
        sx = np.linalg.solve(r.chol_x, r.six.T).T                    # P = Sigma^-1 - sx sx^T
        t = solve_triangular(fz.chol_b, fz.root.T, lower=True)
        # A is sparse wherever the noise blocks join few cells, so T A costs no dense product.
        ta = np.ascontiguousarray(np.asarray(csr_matrix(fz.a) @ t.T).T[:, :n_cells])
        zx = np.asarray(fz.u.T @ sx)[:n_cells]
        g = np.asarray(fz.u.T @ py)[:n_cells]
        # Q between the cells, -1/2 G + 1/2 g g^T, built in place.
        q_cells = ta.T @ ta
        q_cells -= fz.a[:n_cells, :n_cells]
        q_cells += zx @ zx.T
        q_cells += np.outer(g, g)
        q_cells *= 0.5
        entries = q_cells.reshape(-1)
        for f, p in zip(self.carried, self.cell_pairs, strict=True):
            w = f.readings(dt)[self.representative]
            k = f.pair_correlation(p.level_row, p.level_col, dt)
            at_pair = entries[p.entry]
            # Q and the pairs are symmetric, so the row cell's side is half of a reading's derivative.
            read = 2.0 * _sums(p.row, at_pair * k[p.level_pair] * w[p.col], n_cells)
            readings = np.zeros(len(f.level_of))
            readings[self.representative] = read
            correlation = _sums(p.level_pair, at_pair * w[p.row] * w[p.col], len(p.level_row))
            for name, d in f.pullback(dt, readings=readings, level_a=p.level_row, level_b=p.level_col,
                                      correlation=correlation).items():
                gradient[name] += d

        # P on the diagonal and within the blocks: N^-1 - N^-1 U (T^T T) U^T N^-1 - sx sx^T there.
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
        q_diagonal = 0.5 * (py ** 2 - p_diagonal)
        for name, dv in self.noise.variance_gradient(nt).items():
            gradient[name] += float(q_diagonal @ dv)
        for name, d in self.noise.bound_gradient(nt, y=self.y).items():
            gradient[name] += d
        row, col, at_pair = o[np.concatenate(rows)], o[np.concatenate(cols)], np.concatenate(within)
        for f in self.folding:
            both = (f.level_of[row] >= 0) & (f.level_of[col] >= 0)
            ra, rb, at_both = row[both], col[both], at_pair[both]
            la, lb = f.level_of[ra], f.level_of[rb]
            w = f.readings(dt)
            k = f.pair_correlation(la, lb, dt)
            readings = 2.0 * _sums(ra, at_both * k * w[rb], len(w))
            for name, d in f.pullback(dt, readings=readings, level_a=la, level_b=lb,
                                      correlation=at_both * w[ra] * w[rb]).items():
                gradient[name] += d
        return RestrictedGradient(value=r.value, gradient=gradient)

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
        targets = np.asarray(targets, dtype=np.int64)
        if targets.ndim != 1 or (targets.size and (targets.min() < 0 or targets.max() >= self.design.units)):
            raise ValueError(f"the targets must be units of the design, 0 to {self.design.units - 1}")
        dt, _ = self._split(theta)
        fz = self._factorize(theta)
        xf = self.design.fixed.x[:, self.flat]
        c_ty = self._cross(dt, targets, self.observed)
        mean = xf[targets] @ beta + c_ty @ self._solve(fz, self.y - xf[self.observed] @ beta)
        cov = self._cross(dt, targets, targets) - c_ty @ self._solve(fz, c_ty.T)
        return mean, (cov + cov.T) / 2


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
