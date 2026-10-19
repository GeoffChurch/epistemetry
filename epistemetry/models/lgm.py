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

**The exact Gaussian Strategy** (§5, step 2): identity link and Gaussian sampling, its variance a Strategy
(`likelihoods`). The marginal covariance over the observations is N + U C U^T: the carried factors as latent cells
(units reading every carried factor at one level and spread share a cell), the normal-prior fixed columns as latent
effects, and in N the noise and the factors a `Folding` Strategy folds, block-diagonal by the groups they relate.
Everything goes through Woodbury with the symmetric B = I + L^T U^T N^-1 U L (C = L L^T), the REML correction
-1/2 log |X^T Sigma^-1 X| included; folding changes no number, only the cost.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float, Int
from epistemetry.models.declarations import (
    ABSENT, Declarations, Factor, Flat, Nesting, Normal, Observation, Scale, ScaledSpread,
)
from epistemetry.models._threads import one_blas_thread
from epistemetry.models.kernels import Identity, Kernel
from epistemetry.models.likelihoods import NoiseVariance

#: How a joint level's parts are joined in a label.
LEVEL_JOIN = " | "


def level_label(factor: str, level: str) -> str:
    """How a level is named beside its factor's: `factor=level`, in aliases and in readouts."""
    return f"{factor}={level}"


@dataclass(frozen=True, kw_only=True)
class Unscaled:
    """A spread with no scale: every reading weighted 1 (a factor declared with a plain or grouped spread)."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def weight(self, values: Float[np.ndarray, "k"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "k"]:
        return np.ones(len(values))


@dataclass(frozen=True, eq=False, kw_only=True)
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
    scale: Scale | Unscaled                      #: the spread's weight per unit (spec §1)
    scale_at: Float[np.ndarray, "S"]             #: the distinct coordinates the scale reads
    scale_of: Int[np.ndarray, "n"]               #: each unit's in `scale_at`, -1 where it does not apply

    def label(self, level: int) -> str:
        return LEVEL_JOIN.join(self.levels[level])

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The hyperparameters its covariance reads."""
        return tuple(dict.fromkeys((*self.spreads, *self.scale.hyperparameters,
                                    *(h for k in self.kernels for h in k.hyperparameters))))

    def correlation(self, theta: Mapping[str, float]) -> Float[np.ndarray, "L L"]:
        """The product of its parts' kernels over its levels."""
        return self._correlation(np.arange(len(self.levels)), np.arange(len(self.levels)), theta)

    def _correlation(self, a: Int[np.ndarray, "i"], b: Int[np.ndarray, "j"],
                     theta: Mapping[str, float]) -> Float[np.ndarray, "i j"]:
        """The product of its parts' kernels between levels `a` and levels `b` (a kernel is a function of each pair
        of values, so this is the full correlation's block)."""
        k = np.ones((len(a), len(b)))
        for kernel, v in zip(self.kernels, self.values, strict=True):
            k = k * kernel.matrix(v[a], v[b], theta=theta)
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

    def incidence(self, theta: Mapping[str, float]) -> Float[np.ndarray, "n L"]:
        """A_F: which level each unit reads, weighted by its spread and scale (zero rows where it does not apply)."""
        a = np.zeros((len(self.level_of), len(self.levels)))
        on = self.level_of >= 0
        a[np.flatnonzero(on), self.level_of[on]] = self.readings(theta)[on]
        return a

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
    """`codes` relabelled by first appearance, -1 (does not apply) kept: equal for two equal partitions."""
    first: dict[int, int] = {}
    return tuple(-1 if c < 0 else first.setdefault(c, len(first)) for c in codes)


def _structure(f: CompiledFactor) -> Hashable:
    """What makes two factors the same random effect over these units: the partition, each part's kernel and what it
    reads at each level (in the partition's order; a part constant over the levels multiplies by 1, so a tuple with
    a constant part is its other parts' factor), the spreads' grouping, and the scale with what it reads."""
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
            _canonical([int(s) for s in f.spread_of]), f.scale,
            tuple(None if k < 0 else float(f.scale_at[k]) for k in f.scale_of))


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
        level_of=level_of, spreads=tuple(spreads), spread_of=np.array(spread_of, dtype=np.int64), scale=scale,
        scale_at=np.array(list(at), dtype=np.float64), scale_of=np.array(scale_of, dtype=np.int64))


@dataclass(frozen=True, eq=False, kw_only=True)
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
        every = np.arange(self.units)
        for f in self.factors:
            out += f.cross(theta, every, every)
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
    """Every hyperparameter at 1: where a kernel's zeros, and so a factor's structure, are read."""
    return {h: 1.0 for f in factors for h in f.hyperparameters}


def _cells(factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> tuple[Int[np.ndarray, "m"],
                                                                                       Int[np.ndarray, "c"]]:
    """Each observed unit's latent cell, and one unit standing for each cell: units reading every one of `factors` at
    one level, one spread and one scale share a cell, so their latent field is one value."""
    if factors:
        key = np.column_stack([a for f in factors
                               for a in (f.level_of[observed], f.spread_of[observed], f.scale_of[observed])])
    else:
        key = np.zeros((len(observed), 1), dtype=np.int64)
    _, first, cell_of = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return np.asarray(cell_of, dtype=np.int64).reshape(-1), np.asarray(observed[first], dtype=np.int64)


def _level_components(f: CompiledFactor, reference: Mapping[str, float]) -> Int[np.ndarray, "L"]:
    """Which of `f`'s levels its kernel ever relates: the connected components of its correlation's non-zeros. An
    identity part relates equal levels only, so the levels are split by their identity parts first and each group's
    other kernels read within it: a seed draw's thousands of levels never form one correlation."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(f.levels)
    identity = [k for k, kernel in enumerate(f.kernels) if isinstance(kernel, Identity)]
    other = [k for k in range(len(f.kernels)) if k not in identity]
    if identity:
        _, group = np.unique(np.column_stack([f.values[k] for k in identity]), axis=0, return_inverse=True)
        group = np.asarray(group, dtype=np.int64).reshape(-1)
    else:
        group = np.zeros(n, dtype=np.int64)
    comp = np.empty(n, dtype=np.int64)
    labels = 0
    order = np.argsort(group, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if not idx.size:
            continue
        if other:
            k = np.ones((len(idx), len(idx)))
            for j in other:
                k = k * f.kernels[j].matrix(f.values[j][idx], f.values[j][idx], theta=reference)
            count, within = connected_components(csr_matrix(k != 0), directed=False)
        else:
            count, within = 1, np.zeros(len(idx), dtype=np.int64)
        comp[idx] = labels + np.asarray(within, dtype=np.int64)
        labels += int(count)
    return comp


def _blocks(factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"],
            components: Mapping[str, np.ndarray]) -> tuple[Int[np.ndarray, "_"], ...]:
    """The groups of observed positions (indices into `observed`) that `factors`, folded into the noise, correlate:
    the connected components of observations linked through a related pair of levels. Singletons are left out (their
    noise is diagonal)."""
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
    return tuple(np.sort(g) for g in np.split(order, cut) if len(g) > 1)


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
    """The folding the design's structure makes cheapest, by the cubic cost of the factorisations it needs (the
    latent cells' and each noise block's): a factor that splits cells the others share, such as a seed draw, is
    folded; one constant within every cell is carried. Greedy, over single factors and pairs at each step, so two
    draws that each mask the other's split (two seed draws over one seed) fold together."""

    @staticmethod
    def _coster(factors: Sequence[CompiledFactor], observed: Int[np.ndarray, "m"]) -> Callable[[frozenset[str]], int]:
        reference = _reference_theta(factors)
        components = {f.name: _level_components(f, reference) for f in factors}
        by_name = {f.name: f for f in factors}

        def cost(fold: frozenset[str]) -> int:
            carried = [f for f in factors if f.name not in fold]
            _, representative = _cells(carried, observed)
            blocks = _blocks([by_name[n] for n in sorted(fold)], observed, components)
            return len(representative) ** 3 + sum(len(b) ** 3 for b in blocks)

        return cost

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


class _Factorised(NamedTuple):
    """Sigma = N + U C U^T over the observations, factorised: N's diagonal and its blocks' Cholesky factors, U (sparse:
    one-hot over the cells, then the normal-prior columns), C's root L, the symmetric B = I + L^T U^T N^-1 U L's
    Cholesky factor, and log |Sigma|."""

    diagonal: np.ndarray
    blocks: tuple[tuple[np.ndarray, np.ndarray], ...]
    u: Any
    root: np.ndarray
    chol_b: np.ndarray
    logdet: float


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
    blocks: tuple[Int[np.ndarray, "_"], ...]     #: the folded factors' noise blocks, positions in `observed`
    flat: Int[np.ndarray, "p"]                   #: the flat-prior fixed columns
    normal: Int[np.ndarray, "q"]                 #: the normal-prior ones
    normal_sd: Float[np.ndarray, "q"]

    @classmethod
    def of(cls, *, design: Design, observed: Int[np.ndarray, "_"], y: Float[np.ndarray, "_"], noise: NoiseVariance,
           folding: Folding) -> ExactGaussian:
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
        return cls(design=design, observed=observed, y=y, noise=noise, folded=folded, carried=carried,
                   folding=folding_factors, cell_of=cell_of, representative=representative, blocks=blocks,
                   flat=flat, normal=normal, normal_sd=normal_sd)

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

    def _factorise(self, theta: Mapping[str, float]) -> _Factorised:
        from scipy.linalg import cho_solve

        dt, nt = self._split(theta)
        o = self.observed
        diagonal = self.noise.variance(nt)
        folded = [(f, f.readings(dt)) for f in self.folding]
        blocks = []
        logdet_n = float(np.log(diagonal).sum())
        for b in self.blocks:
            nb = np.diag(diagonal[b])
            for f, w in folded:
                nb += f._cross(w, dt, o[b], o[b])
            chol = np.linalg.cholesky(nb)
            blocks.append((b, chol))
            logdet_n += 2.0 * float(np.log(np.diag(chol)).sum()) - float(np.log(diagonal[b]).sum())
        n_cells = len(self.representative)
        k_cells = np.zeros((n_cells, n_cells))
        for f in self.carried:
            k_cells += f.cross(dt, self.representative, self.representative)
        q = len(self.normal)
        c = np.zeros((n_cells + q, n_cells + q))
        c[:n_cells, :n_cells] = k_cells
        c[n_cells:, n_cells:] = np.diag(self.normal_sd ** 2)
        u = self._u()
        # U^T N^-1 U: the diagonal noise's part through the sparse U, then each block's correction on the columns it
        # touches (N_b^-1 in place of its diagonal's inverse).
        a = (u.T @ u.multiply(1.0 / diagonal[:, None]).tocsr()).toarray()
        for b, chol in blocks:
            ub = u[b]
            cols = np.unique(ub.indices)
            dense = ub[:, cols].toarray()
            a[np.ix_(cols, cols)] += (dense.T @ cho_solve((chol, True), dense)
                                      - dense.T @ (dense / diagonal[b][:, None]))
        root = _root(c)
        b_mat = np.eye(n_cells + q) + root.T @ a @ root
        chol_b = np.linalg.cholesky((b_mat + b_mat.T) / 2)
        return _Factorised(diagonal=diagonal, blocks=tuple(blocks), u=u, root=root, chol_b=chol_b,
                           logdet=logdet_n + 2.0 * float(np.log(np.diag(chol_b)).sum()))

    def _u(self) -> Any:
        """U over the observations, sparse: each one's cell (one-hot), then its normal-prior columns."""
        from scipy.sparse import csr_matrix, hstack

        m, n_cells = len(self.observed), len(self.representative)
        z = csr_matrix((np.ones(m), (np.arange(m), self.cell_of)), shape=(m, n_cells))
        if not len(self.normal):
            return z
        return hstack([z, csr_matrix(self.design.fixed.x[self.observed][:, self.normal])], format="csr")

    @staticmethod
    def _solve_noise(fz: _Factorised, v: np.ndarray) -> np.ndarray:
        """N^-1 v, block by block."""
        from scipy.linalg import cho_solve

        out = v / (fz.diagonal[:, None] if v.ndim == 2 else fz.diagonal)
        for b, chol in fz.blocks:
            out[b] = cho_solve((chol, True), v[b])
        return out

    def _solve(self, fz: _Factorised, v: np.ndarray) -> np.ndarray:
        """Sigma^-1 v = N^-1 v - N^-1 U L B^-1 L^T U^T N^-1 v."""
        from scipy.linalg import cho_solve

        nv = self._solve_noise(fz, v)
        inner = fz.root @ cho_solve((fz.chol_b, True), fz.root.T @ np.asarray(fz.u.T @ nv))
        return nv - self._solve_noise(fz, np.asarray(fz.u @ inner))

    def _fixed(self, theta: Mapping[str, float]) -> tuple[_Factorised, np.ndarray, np.ndarray, np.ndarray]:
        fz = self._factorise(theta)
        x = self.design.fixed.x[self.observed][:, self.flat]
        return fz, x, self._solve(fz, x), self._solve(fz, self.y)

    def gls(self, theta: Mapping[str, float]) -> Float[np.ndarray, "p"]:
        """The flat-prior columns' generalised least-squares estimate at `theta`."""
        _, x, six, siy = self._fixed(theta)
        if not x.shape[1]:
            return np.zeros(0)
        return np.linalg.solve(x.T @ six, x.T @ siy)

    def restricted(self, theta: Mapping[str, float]) -> float:
        """The restricted log-likelihood with the flat-prior columns integrated out,
        -1/2 [(m - p) log 2 pi + log |Sigma| + log |X^T Sigma^-1 X| + r^T Sigma^-1 r] at the GLS estimate. (consumer's
        `_reml` omits the (p/2) log 2 pi.)"""
        fz, x, six, siy = self._fixed(theta)
        m, p = len(self.observed), x.shape[1]
        if p:
            xsx = x.T @ six
            chol_x = np.linalg.cholesky((xsx + xsx.T) / 2)
            beta = np.linalg.solve(xsx, x.T @ siy)
            r_si_r = float((self.y - x @ beta) @ (siy - six @ beta))
            logdet_x = 2.0 * float(np.log(np.diag(chol_x)).sum())
        else:
            r_si_r, logdet_x = float(self.y @ siy), 0.0
        return -0.5 * ((m - p) * math.log(2 * math.pi) + fz.logdet + logdet_x + r_si_r)

    def _beta(self, beta: Float[np.ndarray, "p"]) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        if beta.shape != (len(self.flat),):
            raise ValueError(f"beta needs one value per flat-prior column, {len(self.flat)}; got shape {beta.shape}")
        return beta

    def log_likelihood(self, theta: Mapping[str, float], *, beta: Float[np.ndarray, "p"]) -> float:
        """The observations' Gaussian log density at `theta` and the flat-prior columns at `beta`."""
        beta = self._beta(beta)
        fz = self._factorise(theta)
        r = self.y - self.design.fixed.x[self.observed][:, self.flat] @ beta
        return -0.5 * (len(r) * math.log(2 * math.pi) + fz.logdet + float(r @ self._solve(fz, r)))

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
        fz = self._factorise(theta)
        xf = self.design.fixed.x[:, self.flat]
        c_ty = self._cross(dt, targets, self.observed)
        mean = xf[targets] @ beta + c_ty @ self._solve(fz, self.y - xf[self.observed] @ beta)
        cov = self._cross(dt, targets, targets) - c_ty @ self._solve(fz, c_ty.T)
        return mean, (cov + cov.T) / 2


@dataclass(frozen=True, eq=False, kw_only=True)
class RemlFit:
    """A REML fit: the hyperparameters, the restricted log-likelihood there, the flat columns' GLS estimate, and the
    optimiser's record. Not comparable with `==`: it holds an array."""

    theta: Mapping[str, float]
    reml: float
    beta: Float[np.ndarray, "p"]
    evaluations: int
    converged: bool
    message: str


@one_blas_thread
def fit_reml(model: ExactGaussian, *, start: Mapping[str, float], lower: Mapping[str, float],
             upper: Mapping[str, float], log_scale: frozenset[str], max_iterations: int) -> RemlFit:
    """Maximise the restricted log-likelihood over every hyperparameter, by L-BFGS-B within [lower, upper] (finite
    differences, as consumer's fit does), the names in `log_scale` searched on the log of their value. The start is
    clipped into the bounds."""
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
    if not max_iterations > 0:
        raise ValueError(f"max_iterations must be positive, got {max_iterations}")

    def to_x(theta: Mapping[str, float]) -> np.ndarray:
        return np.array([math.log(theta[h]) if h in log_scale else theta[h] for h in names], dtype=np.float64)

    def from_x(x: np.ndarray) -> dict[str, float]:
        return {h: math.exp(v) if h in log_scale else float(v) for h, v in zip(names, x, strict=True)}

    lo, hi = to_x(lower), to_x(upper)
    x0 = np.clip(to_x(start), lo, hi)
    count = 0

    def negative(x: np.ndarray) -> float:
        nonlocal count
        count += 1
        try:
            return -model.restricted(from_x(x))
        except np.linalg.LinAlgError:
            return math.inf

    res = minimize(negative, x0, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)),
                   options={"maxiter": max_iterations})
    theta = from_x(np.clip(res.x, lo, hi))
    return RemlFit(theta=theta, reml=model.restricted(theta), beta=model.gls(theta), evaluations=count,
                   converged=bool(res.success), message=str(res.message))
