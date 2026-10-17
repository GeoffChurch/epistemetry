"""The design declarations compile to over a caller's units, and its aliasing readout (the latent-model spec, §1,
§2.3, §2.4, §2.6).

A unit is one observation's attributes (a run, an item): it reads each factor at one level, scaled by the spread its
group names, or not at all where the factor does not apply (an attribute absent under `NotApplicable`). Observations
that read several units with weights (a Bradley-Terry verdict: two items, +1 and -1) are composed from unit rows by
their likelihood, as `ratings.pairwise` composes items into verdicts today.

**The drop rule** (§2.3), applied once per compilation:
- an ordered part at one level among the units the factor applies to drops out of the factor's tuple, not the
  factor (on a design at one V, consumer's factors keep their curves over size);
- a factor whose units fall into fewer than two classes is left out, a unit the factor does not apply to counting as
  a class of its own (a depth of the arm tree with one applicable arm still adds its shift to that arm);
- a joint factor with the partition, kernels and spread grouping of a main factor, or of a joint factor declared
  before it, is left out: it would separate nothing and take a share of the spread for nothing (consumer's
  `concept.draws:topic`). Two main factors with one partition both stay, so the aliasing readout can say so.

**Aliasing** (§2.4, consumer's decision 37) is read from the compiled design alone, before any data are spent, over
its main categorical factors: complete aliases are the null space of an intercept and the level indicators, one per
free column of its reduced row echelon form; partial ones are indicators of different factors correlating beyond a
threshold the caller states.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from epistemetry._shape import Float, Int
from epistemetry.models.declarations import (
    ABSENT, Declarations, Factor, Flat, Nesting, Normal, Observation,
)
from epistemetry.models.kernels import Kernel

#: How a joint level's parts are joined in a label.
LEVEL_JOIN = " | "


def level_label(factor: str, level: str) -> str:
    """How a level is named beside its factor's: `factor=level`, in aliases and in readouts."""
    return f"{factor}={level}"


@dataclass(frozen=True, eq=False)
class CompiledFactor:
    """One factor over the units. Not comparable with `==`: it holds arrays."""

    name: str
    main: bool                                   #: declared as a tuple of one
    parts: tuple[str, ...]                       #: its attributes, less ordered ones at one level
    kernels: tuple[Kernel, ...]                  #: each part's kernel
    ordered: tuple[bool, ...]                    #: whether each part's attribute is ordered
    levels: tuple[tuple[str, ...], ...]          #: each level's part labels, sorted
    values: tuple[Float[np.ndarray, "L"], ...]   #: per part, what its kernel reads at each level
    level_of: Int[np.ndarray, "n"]               #: each unit's level, -1 where the factor does not apply
    spreads: tuple[str, ...]                     #: the spreads its units are scaled by
    spread_of: Int[np.ndarray, "n"]              #: each unit's spread in `spreads`, -1 where it does not apply

    def label(self, level: int) -> str:
        return LEVEL_JOIN.join(self.levels[level])

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The hyperparameters its covariance reads."""
        return tuple(dict.fromkeys((*self.spreads, *(h for k in self.kernels for h in k.hyperparameters))))

    def correlation(self, theta: Mapping[str, float]) -> Float[np.ndarray, "L L"]:
        """The product of its parts' kernels over its levels."""
        k = np.ones((len(self.levels), len(self.levels)))
        for kernel, v in zip(self.kernels, self.values, strict=True):
            k = k * kernel.matrix(v, v, theta=theta)
        return k

    def incidence(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n L"]:
        """A_F: which level each unit reads, weighted by its spread (zero rows where it does not apply)."""
        a = np.zeros((len(self.level_of), len(self.levels)))
        on = self.level_of >= 0
        sd = np.array([theta[s] for s in self.spreads], dtype=np.float64)
        a[np.flatnonzero(on), self.level_of[on]] = sd[self.spread_of[on]]
        return a


@dataclass(frozen=True, eq=False)
class FixedColumns:
    """The fixed effects' design columns over the units, each with its effect's prior. Not comparable with `==`."""

    labels: tuple[str, ...]                      #: `effect[column]`
    x: Float[np.ndarray, "n p"]
    priors: tuple[Flat | Normal, ...]


@dataclass(frozen=True)
class Alias:
    levels: tuple[str, ...]        #: `factor=level` labels one null-space direction involves
    expected: bool                 #: every attribute it involves is in one declared nesting


@dataclass(frozen=True)
class PartialAlias:
    a: str
    b: str
    correlation: float
    expected: bool                 #: both levels' attributes are in one declared nesting


@dataclass(frozen=True)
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
    """`codes` relabelled by first appearance, -1 (does not apply) kept: equal for two equal partitions."""
    first: dict[int, int] = {}
    return tuple(-1 if c < 0 else first.setdefault(c, len(first)) for c in codes)


def _structure(f: CompiledFactor) -> Hashable:
    """What makes two factors the same random effect over these units: the partition, each part's kernel and what it
    reads at each level (in the partition's order; a part constant over the levels multiplies by 1, so a tuple with
    a constant part is its other parts' factor), and the spreads' grouping."""
    order = list(dict.fromkeys(int(k) for k in f.level_of if k >= 0))
    parts = []
    for kernel, v, ordered in zip(f.kernels, f.values, f.ordered, strict=True):
        at = [float(v[k]) for k in order]
        if ordered:                              # coordinates, a held-apart level (NaN) spelled None
            pattern: tuple[object, ...] = tuple(None if math.isnan(x) else x for x in at)
        else:                                    # codes, by first appearance
            code: dict[float, int] = {}
            pattern = tuple(code.setdefault(x, len(code)) for x in at)
        if len(set(pattern)) > 1:                # a part constant over the levels multiplies by 1 throughout
            parts.append((kernel, pattern))
    return (_canonical([int(k) for k in f.level_of]), frozenset(parts),
            _canonical([int(s) for s in f.spread_of]))


def _compile_factor(f: Factor, declarations: Declarations, rows: Sequence[Mapping[str, str]]) -> CompiledFactor:
    attributes = [declarations.attribute(p.attribute) for p in f.parts]
    applies = [all(r[a.name] != ABSENT or a.absent.applies for a in attributes) for r in rows]
    on = [r for r, ok in zip(rows, applies, strict=True) if ok]
    keep = [p for p, a in zip(f.parts, attributes, strict=True)
            if a.coordinate is None or len({r[a.name] for r in on}) >= 2]
    kept = [declarations.attribute(p.attribute) for p in keep]
    levels = sorted({tuple(r[a.name] for a in kept) for r in on})
    index = {lv: k for k, lv in enumerate(levels)}
    level_of = np.array([index[tuple(r[a.name] for a in kept)] if ok else -1
                         for r, ok in zip(rows, applies, strict=True)], dtype=np.int64)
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
    return CompiledFactor(
        name=f.name, main=f.main, parts=tuple(p.attribute for p in keep), kernels=tuple(p.kernel for p in keep),
        ordered=tuple(a.coordinate is not None for a in kept),
        levels=tuple(levels), values=tuple(a.values([lv[k] for lv in levels]) for k, a in enumerate(kept)),
        level_of=level_of, spreads=tuple(spreads), spread_of=np.array(spread_of, dtype=np.int64))


@dataclass(frozen=True, eq=False)
class Design:
    """The compiled design over `units` units: its factors (declaration order, less those the drop rule leaves out),
    its fixed columns, the declared nestings, and the hyperparameters. Not comparable with `==`: it holds arrays."""

    units: int
    factors: tuple[CompiledFactor, ...]
    fixed: FixedColumns
    nestings: tuple[Nesting, ...]
    hyperparameters: tuple[str, ...]             #: every declared one, sorted: what theta names
    used: tuple[str, ...]                        #: those this design's factors read, sorted

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.factors)

    @classmethod
    def of(cls, declarations: Declarations, observations: Sequence[Observation]) -> Design:
        rows = declarations.resolve(observations)
        n = len(rows)
        separating = [c for c in (_compile_factor(f, declarations, rows) for f in declarations.factors)
                      if len(set(_canonical([int(k) for k in c.level_of]))) >= 2]
        of_mains = {_structure(c) for c in separating if c.main}
        of_joints: set[Hashable] = set()
        factors: list[CompiledFactor] = []
        for c in separating:
            if not c.main:
                key = _structure(c)
                if key in of_mains or key in of_joints:
                    continue
                of_joints.add(key)
            factors.append(c)
        labels: list[str] = []
        columns: list[np.ndarray] = []
        priors: list[Flat | Normal] = []
        for e in declarations.fixed:
            names, x = e.columns.build(rows, [o.covariates for o in observations],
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
        declared = sorted({h for f in declarations.factors for h in f.hyperparameters})
        used = sorted({h for c in factors for h in c.hyperparameters})
        return cls(units=n, factors=tuple(factors), fixed=FixedColumns(labels=tuple(labels), x=x,
                                                                       priors=tuple(priors)),
                   nestings=declarations.nestings, hyperparameters=tuple(declared), used=tuple(used))

    def _theta(self, theta: Mapping[str, float]) -> Mapping[str, float]:
        missing = sorted(set(self.hyperparameters) - set(theta))
        extra = sorted(set(theta) - set(self.hyperparameters))
        if missing or extra:
            raise ValueError(f"theta must name exactly the declared hyperparameters: missing {missing}, "
                             f"not declared {extra}")
        spreads = {s for c in self.factors for s in c.spreads}
        bad = sorted(s for s in spreads if not (math.isfinite(theta[s]) and theta[s] >= 0))
        if bad:
            raise ValueError(f"spreads {bad} must be finite and non-negative")
        return theta

    def covariance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n n"]:
        """The latent field's covariance over the units, the sum over factors of A_F K_F A_F^T."""
        theta = self._theta(theta)
        out = np.zeros((self.units, self.units))
        for f in self.factors:
            a = f.incidence(theta)
            out += a @ f.correlation(theta) @ a.T
        return out

    def aliasing(self, *, threshold: float) -> Aliasing:
        """Which levels the design cannot separate, over its main categorical factors (a joint factor is aliased
        with its parts by construction; an ordered one's separability is a matter of degree). Complete: each
        null-space direction of an intercept plus each factor's level indicators (all but the first where the
        factor applies to every unit), one per free column of its reduced row echelon form, as the `factor=level`
        labels it involves. Partial: levels of different factors whose indicators correlate beyond `threshold`."""
        if not 0 < threshold < 1:
            raise ValueError(f"the partial-alias threshold is a correlation in (0, 1), got {threshold}")
        mains = [f for f in self.factors if f.main and f.ordered == (False,)]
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
            complete.append(Alias(involved, any(attrs <= n for n in nests)))
        partial = []
        if all_cols:
            corr = np.corrcoef(np.column_stack(all_cols), rowvar=False)
            for i, j in itertools.combinations(range(len(all_cols)), 2):
                if all_attribute[i] != all_attribute[j] and abs(corr[i, j]) > threshold:
                    pair = {all_attribute[i], all_attribute[j]}
                    partial.append(PartialAlias(all_labels[i], all_labels[j], float(corr[i, j]),
                                                any(pair <= n for n in nests)))
        return Aliasing(tuple(complete), tuple(partial))
