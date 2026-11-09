"""What a model is built from, declared once (the latent-model spec, §2): attributes, implications and nesting,
factors with a kernel per (factor, attribute) and a spread, and fixed effects.

Moved from a consumer's factor layer (`consumer/eval/factors.py`: `Implied`, `Nesting`, tuples, absent as
a level) and generalized:

- **Attributes** are categorical or ordered (levels at declared coordinates), and each declares what `absent` means
  (§2.1): a level of its own, related to no other under any kernel (consumer's rule for a categorical attribute, held
  apart for an ordered one), or not applicable, so a factor reading it contributes nothing for that observation.
- **Implications** are Strategies applied in dependency order: a mapping from one or more sources, total through
  `Otherwise` (consumer's `Implied`) or partial through `Undefined`; and a tree declared child -> parent, compiled to
  one attribute per depth counted from the root (§2.2), not applicable past an arm's own depth.
- **Factors** are declared tuples with no constituents added for them (§2.3); a spread is one named hyperparameter or
  grouped by an attribute of the observation, either weighted per observation by a scale over an ordered attribute
  (§1, §2.5: a seed draw's spread shrinking with size), and a name shared by two declarations is one hyperparameter
  (tying). A loading is a grouped spread that may be negative: each group's signed weight on a shared factor (the
  panel-evaluation spec's instruments, each with its loading on the items' quality). An ordered part may be shifted: each group of units reads its coordinate moved by the group's own offset,
  a hyperparameter under a normal prior (consumer's venues along shared size curves).
- **Centering** is declared per factor (E10): `Raw`, centered at zero and free to overlap its constituents, or
  `Orthogonal`, its effects averaging to zero over each constituent's levels under stated weights (a level's rows,
  or its distinct units of an attribute), the functional ANOVA's decomposition.
- **Fixed effects** are design columns with a required prior (§2.6).
- **Reads**: an observation may read several units (a Bradley-Terry verdict reads its two items, with weights +1 and
  -1), declared per factor as which rows it reads and with what weight (brms's `mm()`). A plain `Factor` reads its
  observation's own row with weight 1; a `Composed` one reads the rows it names, each a member's levels joined with the
  observation's own (`Member`) or the observation's own (`Itself`), each weighted by a constant or by a covariate of
  the observation. A `Composite` observation carries its members' levels by name.

Nothing here knows a item, a run or a word: attribute names and levels are the caller's labels. The design these
compile to over a caller's units, and its aliasing readout, are `epistemetry.models.lgm`'s.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
import functools
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry.models.kernels import Coordinate, Identity, Kernel, Log2

#: The level an observation without an attribute has; no recorded or implied level may spell it.
ABSENT = "absent"


# -- attributes -------------------------------------------------------------------------------------------------------

@runtime_checkable
class AbsentRule(Protocol):
    @property
    def applies(self) -> bool:
        """Whether a factor reading an absent attribute reads it as a level (True) or contributes nothing (False)."""
        ...


@dataclass(frozen=True, kw_only=True)
class AbsentLevel:
    """`absent` is a level of its own, related to no other level under any kernel: consumer's rule for an attribute a
    record lacks, and "held apart" for an ordered one (spec §2.1)."""

    @property
    def applies(self) -> bool:
        return True


@dataclass(frozen=True, kw_only=True)
class NotApplicable:
    """A factor reading the attribute contributes nothing where it is absent: an external method has no softening,
    and an arm has no ancestor past its own depth."""

    @property
    def applies(self) -> bool:
        return False


@runtime_checkable
class Attribute(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def absent(self) -> AbsentRule: ...

    @property
    def coordinate(self) -> Coordinate | None:
        """Where an ordered attribute's levels sit; None for a categorical one."""
        ...

    def values(self, labels: Sequence[str]) -> Float[np.ndarray, "n"]:
        """What a kernel reads for each of `labels`: a code per distinct label, or a coordinate (NaN for absent)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Categorical:
    """Levels are labels."""

    name: str
    absent: AbsentRule

    @property
    def coordinate(self) -> Coordinate | None:
        return None

    def values(self, labels: Sequence[str]) -> Float[np.ndarray, "n"]:
        code: dict[str, int] = {}
        return np.array([code.setdefault(label, len(code)) for label in labels], dtype=np.float64)


@dataclass(frozen=True, kw_only=True)
class Ordered:
    """Levels sit at declared coordinates (`log2(size)`, a kernel's quantile)."""

    name: str
    coordinate: Coordinate
    absent: AbsentRule

    def values(self, labels: Sequence[str]) -> Float[np.ndarray, "n"]:
        return np.array([math.nan if label == ABSENT else self.coordinate.of(label) for label in labels],
                        dtype=np.float64)


# -- implications -----------------------------------------------------------------------------------------------------

@runtime_checkable
class Implication(Protocol):
    @property
    def outputs(self) -> tuple[str, ...]:
        """The attributes it gives each observation."""
        ...

    @property
    def sources(self) -> tuple[str, ...]:
        """The attributes it reads."""
        ...

    def apply(self, levels: Mapping[str, str]) -> dict[str, str]:
        """Each output's level, from the observation's levels so far (`ABSENT` where it is undefined)."""
        ...


@runtime_checkable
class Elsewhere(Protocol):
    def implied(self) -> str:
        """The implied level of a source combination the table does not name."""
        ...


@dataclass(frozen=True, kw_only=True)
class Otherwise:
    """Every combination the table does not name implies `level`: the mapping is total (consumer's `otherwise`)."""

    level: str

    def __post_init__(self) -> None:
        if self.level == ABSENT:
            raise ValueError(f"an implied level may not spell {ABSENT!r}; a partial mapping is `Undefined()`")

    def implied(self) -> str:
        return self.level


@dataclass(frozen=True, kw_only=True)
class Undefined:
    """The mapping is partial: a combination the table does not name leaves the attribute absent."""

    def implied(self) -> str:
        return ABSENT


@dataclass(frozen=True, kw_only=True)
class Implied:
    """An attribute whose level is a declared function of `sources`' levels: `family = f(arm)`, `kind = f(venue)`,
    `training_code = f(commit, family)`. `table` maps a tuple of source levels (`ABSENT` among them where a source is
    absent) to the implied level; `elsewhere` says what the rest imply."""

    name: str
    sources: tuple[str, ...]
    table: tuple[tuple[tuple[str, ...], str], ...]
    elsewhere: Otherwise | Undefined
    _lookup: Mapping[tuple[str, ...], str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError(f"implied attribute {self.name!r} needs distinct sources, got {self.sources}")
        keys = [k for k, _ in self.table]
        if len(set(keys)) != len(keys):
            raise ValueError(f"implied attribute {self.name!r} maps a source combination twice")
        for k, v in self.table:
            if len(k) != len(self.sources):
                raise ValueError(f"implied attribute {self.name!r}: {k} does not name one level per source "
                                 f"{self.sources}")
            if v == ABSENT:
                raise ValueError(f"implied attribute {self.name!r} may not imply {ABSENT!r}; leave the combination "
                                 "out of a partial mapping")
        object.__setattr__(self, "_lookup", MappingProxyType(dict(self.table)))

    @property
    def outputs(self) -> tuple[str, ...]:
        return (self.name,)

    def apply(self, levels: Mapping[str, str]) -> dict[str, str]:
        key = tuple(levels[s] for s in self.sources)
        return {self.name: self._lookup[key] if key in self._lookup else self.elsewhere.implied()}


@dataclass(frozen=True, kw_only=True)
class Tree:
    """A hierarchy over `source`'s levels, declared child -> parent and counted from the root (spec §2.2): one
    attribute per depth, `{name}@{d}`, each level's ancestor at depth d, not applicable past its own depth. A level
    the tree does not name is its own root. With one spread at depth 0 and one tied across the deeper depths, the
    depth factors reproduce consumer's tree covariance, arm_sd^2 + shift_sd^2 * (common depth - 1)."""

    name: str
    source: str
    parent: tuple[tuple[str, str], ...]
    _parent: Mapping[str, str] = field(init=False, repr=False, compare=False)
    _depths: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        children = [c for c, _ in self.parent]
        twice = sorted({c for c in children if children.count(c) > 1})
        if twice:
            raise ValueError(f"tree {self.name!r} gives {twice} two parents")
        parent = dict(self.parent)
        object.__setattr__(self, "_parent", MappingProxyType(parent))
        deepest = 0
        for node in {*parent, *parent.values()}:
            deepest = max(deepest, len(self.path(node)) - 1)
        object.__setattr__(self, "_depths", tuple(f"{self.name}@{d}" for d in range(deepest + 1)))

    def path(self, level: str) -> tuple[str, ...]:
        """`level`'s ancestry from its root down to itself."""
        out = [level]
        while out[-1] in self._parent:
            out.append(self._parent[out[-1]])
            if out[-1] in out[:-1]:
                raise ValueError(f"tree {self.name!r} has a cycle through {out[-1]!r}")
        return tuple(reversed(out))

    @property
    def depths(self) -> tuple[str, ...]:
        """The attribute of each depth, the root's first."""
        return self._depths

    @property
    def attributes(self) -> tuple[Categorical, ...]:
        """The depth attributes it declares: categorical, not applicable past a level's own depth."""
        return tuple(Categorical(name=d, absent=NotApplicable()) for d in self._depths)

    @property
    def outputs(self) -> tuple[str, ...]:
        return self._depths

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.source,)

    def apply(self, levels: Mapping[str, str]) -> dict[str, str]:
        level = levels[self.source]
        path = () if level == ABSENT else self.path(level)
        return {d: path[k] if k < len(path) else ABSENT for k, d in enumerate(self._depths)}


@dataclass(frozen=True, kw_only=True)
class Nesting:
    """`inner`'s every level belongs to one `outer` level (a digest fixes the weights, and belongs to one model
    name): checked against the observations, and the aliasing readout's expected aliases."""

    outer: str
    inner: str


# -- factors ----------------------------------------------------------------------------------------------------------

@runtime_checkable
class SpreadRule(Protocol):
    @property
    def hyperparameters(self) -> tuple[str, ...]: ...

    @property
    def reads(self) -> tuple[str, ...]:
        """The attributes it reads from an observation."""
        ...

    def of(self, levels: Mapping[str, str]) -> str:
        """The spread an observation's reading of the factor is scaled by."""
        ...


@dataclass(frozen=True, kw_only=True)
class Spread:
    """One spread for every observation: the hyperparameter `name`, shared with every declaration naming it."""

    name: str

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.name,)

    @property
    def reads(self) -> tuple[str, ...]:
        return ()

    def of(self, levels: Mapping[str, str]) -> str:
        return self.name


@dataclass(frozen=True, kw_only=True)
class GroupedSpread:
    """A spread per group of observations, the group the observation's level of `by` (spec §2.3): consumer's
    interaction scale for its own arms and for the baselines. Between two groups the covariance is
    sigma_g(i) * sigma_g(j) * k, so a draw one group feels more strongly is a grouped spread too. `names` maps each
    group to its spread; an observation whose group it does not name is refused, `ABSENT` included."""

    by: str
    names: tuple[tuple[str, str], ...]
    _lookup: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        groups = [g for g, _ in self.names]
        twice = sorted({g for g in groups if groups.count(g) > 1})
        if twice:
            raise ValueError(f"a grouped spread by {self.by!r} names group(s) {twice} twice")
        object.__setattr__(self, "_lookup", MappingProxyType(dict(self.names)))

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(n for _, n in self.names))

    @property
    def reads(self) -> tuple[str, ...]:
        return (self.by,)

    def of(self, levels: Mapping[str, str]) -> str:
        group = levels[self.by]
        if group not in self._lookup:
            raise ValueError(f"the spread grouped by {self.by!r} names no spread for group {group!r}")
        return self._lookup[group]


@dataclass(frozen=True, kw_only=True)
class Loading:
    """A signed weight per group of observations, the group the observation's level of `by`: the factor-analytic
    covariance lambda_g(i) * lambda_g(j) * k between two observations' readings of one shared factor (the
    panel-evaluation spec, §6: each instrument's loading on the items' latent quality). A `GroupedSpread` whose values
    may be negative, since an instrument whose scale runs against the factor (an error count) reads it with a negative
    weight; with every value positive the two are the same factor. `names` maps each group to its loading's
    hyperparameter; an observation whose group it does not name is refused, `ABSENT` included. A name is a loading or
    a spread, never both (`Declarations` refuses it)."""

    by: str
    names: tuple[tuple[str, str], ...]
    _lookup: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        groups = [g for g, _ in self.names]
        twice = sorted({g for g in groups if groups.count(g) > 1})
        if twice:
            raise ValueError(f"a loading by {self.by!r} names group(s) {twice} twice")
        object.__setattr__(self, "_lookup", MappingProxyType(dict(self.names)))

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(n for _, n in self.names))

    @property
    def reads(self) -> tuple[str, ...]:
        return (self.by,)

    def of(self, levels: Mapping[str, str]) -> str:
        group = levels[self.by]
        if group not in self._lookup:
            raise ValueError(f"the loading by {self.by!r} names no loading for group {group!r}")
        return self._lookup[group]


@runtime_checkable
class Scale(Protocol):
    """A spread that varies with an ordered attribute of the observation (spec §1, §2.5): each observation's reading
    of the factor is weighted by `weight` at its level's coordinate, a weight in A_F, so the factor's variance there is
    the spread squared times the weight squared. Not a kernel: the kernel stays a correlation."""

    @property
    def attribute(self) -> str:
        """The ordered attribute whose coordinate the weight reads."""
        ...

    @property
    def hyperparameters(self) -> tuple[str, ...]: ...

    def check(self, coordinate: Coordinate | None) -> None:
        """Refuse an attribute this scale cannot read: `None` is a categorical attribute's."""
        ...

    def weight(self, values: Float[np.ndarray, "k"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "k"]:
        """The weight at each coordinate in `values` (none NaN: a scale reads recorded levels only)."""
        ...

    def weight_gradient(self, values: Float[np.ndarray, "k"], *,
                        theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "k"]]:
        """`weight`'s derivative at each coordinate, in each of its hyperparameters."""
        ...


@dataclass(frozen=True, kw_only=True)
class FinitePoolScale:
    """sqrt(1/z - 1/Z): a mean over the first z of one shuffled pool of `pool` (in the levels' own units), whose
    variance is proportional to 1/z - 1/Z by the finite-population correction (spec §2.5: consumer's line draw, a seed's
    first z MiB of a 200 MiB pool). The spread is then the sd of one unit's worth of the pool. It fixes the form from
    the mechanism, so it has no hyperparameter; the finite-pool nesting kernel is its correlation. Reads a log2
    coordinate."""

    attribute: str
    pool: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.pool) and self.pool > 0):
            raise ValueError(f"the pool must be positive and finite, got {self.pool}")

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def check(self, coordinate: Coordinate | None) -> None:
        if not isinstance(coordinate, Log2):
            raise ValueError("the finite-pool scale reads sizes, so its attribute's coordinate must be Log2")

    def weight(self, values: Float[np.ndarray, "k"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "k"]:
        z = np.exp2(np.asarray(values, dtype=np.float64))
        if np.any(z >= self.pool):
            raise ValueError(f"size {float(z[z >= self.pool][0])} is at or past the pool of {self.pool}: no share of "
                             "the pool is left to vary")
        return np.asarray(np.sqrt(1 / z - 1 / self.pool))

    def weight_gradient(self, values: Float[np.ndarray, "k"], *,
                        theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "k"]]:
        return {}


@dataclass(frozen=True, kw_only=True)
class PowerScale:
    """2^(-g (c - at) / 2) at coordinate c, g the hyperparameter `exponent`: on a log2 coordinate the variance is
    (z / 2^at)^-g, a power of the size fitted rather than fixed (spec §2.5's exponential seed kernel, "a fitted
    size-dependent spread"; g = 1 is infinite nesting's 1/z). The weight is 1 at `at`, so the spread is the sd
    there."""

    attribute: str
    exponent: str
    at: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.at):
            raise ValueError(f"the reference coordinate must be finite, got {self.at}")

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return (self.exponent,)

    def check(self, coordinate: Coordinate | None) -> None:
        if coordinate is None:
            raise ValueError("the power scale reads a coordinate, and this attribute is categorical")

    def weight(self, values: Float[np.ndarray, "k"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "k"]:
        g = float(theta[self.exponent])
        if not math.isfinite(g):
            raise ValueError(f"exponent {self.exponent!r} must be finite, got {g}")
        return np.asarray(np.exp2(-g * (np.asarray(values, dtype=np.float64) - self.at) / 2))

    def weight_gradient(self, values: Float[np.ndarray, "k"], *,
                        theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "k"]]:
        past = np.asarray(values, dtype=np.float64) - self.at
        return {self.exponent: np.asarray(-math.log(2.0) * past / 2 * self.weight(values, theta=theta))}


@dataclass(frozen=True, kw_only=True)
class ScaledSpread:
    """`spread` (one, or grouped) weighted per observation by `scale` at its level of an ordered attribute (spec §1:
    sigma_F varying with the observation, a function of log size, entering as a weight in A_F). Between two
    observations the covariance is sigma_g(i) w(i) sigma_g(j) w(j) k. An observation the factor applies to must
    record the scale's attribute."""

    spread: Spread | GroupedSpread
    scale: FinitePoolScale | PowerScale

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.spread.hyperparameters, *self.scale.hyperparameters)))

    @property
    def reads(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.spread.reads, self.scale.attribute)))

    def of(self, levels: Mapping[str, str]) -> str:
        return self.spread.of(levels)


@dataclass(frozen=True, kw_only=True)
class Part:
    """One attribute of a factor, with the kernel this factor places on it."""

    attribute: str
    kernel: Kernel

    @property
    def reads(self) -> tuple[str, ...]:
        """The attributes whose levels make this part's level: its own."""
        return (self.attribute,)

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return self.kernel.hyperparameters


@dataclass(frozen=True, kw_only=True)
class ShiftedPart:
    """An ordered attribute of a factor whose coordinate each group of units reads moved by the group's own offset: a
    unit in group g (its level of the categorical attribute `by`) reads the kernel at coordinate(level) + offset_g
    (consumer's venues, each at its own place along the size curves its factors share). With every offset at 0 the
    factor's covariance is the one a `Part` gives.

    The offsets are hyperparameters fitted with the rest, one per group among the units the factor applies to, each
    N(0, theta[prior]^2) independently (`ExactGaussian.log_prior`). Group g's is named `offsets[by=g]` (`offset`): a
    family's name holds no `[`, so the name before the first `[` is the family, the family fixes `by`, and the rest is
    the group, and no two offsets share a name (`Design.of` refuses one another hyperparameter spells). A family named
    by two parts is one set of offsets (tying), so the parts must agree on `attribute`, `by` and `prior`. Under a
    stationary kernel the offsets move the groups only relative to each other, so their common shift is pinned by the
    prior alone.

    Two units in different groups are different levels of the factor even at one coordinate label, and a unit the
    factor applies to must record its group, as one must record a scale's attribute (`ScaledSpread`)."""

    attribute: str
    kernel: Kernel
    by: str
    offsets: str
    prior: str

    def __post_init__(self) -> None:
        if not self.offsets or "[" in self.offsets:
            raise ValueError(f"an offset family's name must be non-empty and hold no '[' (its offsets are named "
                             f"family[by=group]), got {self.offsets!r}")

    @property
    def reads(self) -> tuple[str, ...]:
        """The attributes whose levels make this part's level: its own and its group's."""
        return (self.attribute, self.by)

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """Its kernel's and its offsets' prior sd. The offsets themselves are a design's, one per group it holds."""
        return (*self.kernel.hyperparameters, self.prior)

    def offset(self, group: str) -> str:
        """Group `group`'s offset: `offsets[by=group]`."""
        return f"{self.offsets}[{self.by}={group}]"


@runtime_checkable
class UnitWeight(Protocol):
    """How much a level's rows weigh in an orthogonal factor's averages (`Orthogonal`)."""

    def of(self, rows: Sequence[Mapping[str, str]]) -> float:
        """The weight of a level read by `rows` (each a resolved row's levels)."""
        ...


@dataclass(frozen=True, kw_only=True)
class PerRow:
    """Each row the factor reads counts once: a level weighs its count of rows."""

    def of(self, rows: Sequence[Mapping[str, str]]) -> float:
        return float(len(rows))


@dataclass(frozen=True, kw_only=True)
class PerDistinct:
    """A level weighs its count of distinct values of `attribute` among its rows: an item read by many verdicts
    counts once (E10 amended: the average is over the rated items, not the comparisons)."""

    attribute: str

    def of(self, rows: Sequence[Mapping[str, str]]) -> float:
        held = {r[self.attribute] for r in rows}
        if ABSENT in held:
            raise ValueError(f"a level is weighed per distinct {self.attribute!r}, which a row it reads does not "
                             "record")
        return float(len(held))


class Projection(NamedTuple):
    """An orthogonal factor's correlation over its levels, `gain` times `projector` Pi, the projector onto the
    directions its constituents leave. The gain is 1 / tr(W Pi), W the levels' weights normalized to sum to 1, so the
    spread's square is the prior's expected weighted mean square of the effects (their weighted variance: the constant
    is a constituent), as a raw factor's is to within its levels' weights' sum of squares. Without it the spread
    overstates the effects' variance by about L / rank, which inflates the total the prior divides and with it every
    other factor's spread (measured on consumer's store, 2026-11-05: up to 24 times). At rank 0 the gain is 0."""

    projector: Float[np.ndarray, "L L"]
    gain: float

    @property
    def correlation(self) -> Float[np.ndarray, "L L"]:
        return self.gain * self.projector

    @property
    def root(self) -> Float[np.ndarray, "L L"]:
        """M with M M^T the correlation: sqrt(gain) Pi, Pi being symmetric and idempotent."""
        return math.sqrt(self.gain) * self.projector

    @property
    def rank(self) -> float:
        return float(np.trace(self.projector))


@runtime_checkable
class Centering(Protocol):
    def projection(self, *, level_of: np.ndarray, rows: Sequence[Mapping[str, str]],
                   constituents: Sequence[np.ndarray]) -> Projection | None:
        """The factor's correlation over its levels in place of the kernels' (None for none): `level_of` each
        row's level (-1 where the factor does not apply), `rows` their levels, `constituents` each constituent
        factor's level per row, over the same rows."""
        ...


@dataclass(frozen=True, kw_only=True)
class Raw:
    """Centered at zero with no constraint: a joint factor overlaps its constituents' span, the levels exchangeable
    draws whose average is the constituents' to explain."""

    def projection(self, *, level_of: np.ndarray, rows: Sequence[Mapping[str, str]],
                   constituents: Sequence[np.ndarray]) -> Projection | None:
        return None


@dataclass(frozen=True, kw_only=True)
class Orthogonal:
    """The factor's effects average to zero over every level of each constituent, the averages weighted by `weights`
    (the functional ANOVA's decomposition; Durrande et al. 2013, Lu, Boukouvalas and Hensman 2022): conditioning on
    B^T W beta = 0, B the constant and each constituent's level indicators over its levels, W each level's weight,
    gives a covariance proportional to Pi, the projector onto null(B^T W) (at an identity kernel), scaled so sigma^2
    is the effects' expected weighted variance (`Projection`). The constituents
    are the constant and every declared factor whose attributes are a proper subset of its own, read over the same
    rows (`models.lgm.Design.of`). A level no unit holds is not a level, so a combination nobody made is not
    constrained. Its parts are categorical identities, unshifted, at one plain spread: what makes Pi the whole
    covariance's correlation."""

    weights: PerRow | PerDistinct

    def projection(self, *, level_of: np.ndarray, rows: Sequence[Mapping[str, str]],
                   constituents: Sequence[np.ndarray]) -> Projection | None:
        levels = int(level_of.max()) + 1 if level_of.size else 0
        if not levels:
            return Projection(projector=np.zeros((0, 0)), gain=0.0)
        at: list[list[Mapping[str, str]]] = [[] for _ in range(levels)]
        for r, lv in zip(rows, level_of.tolist(), strict=True):
            if lv >= 0:
                at[lv].append(r)
        w = np.array([self.weights.of(a) for a in at], dtype=np.float64)
        columns = [np.ones((levels, 1))]
        on = level_of >= 0
        for g in constituents:
            both = on & (g >= 0)
            pairs = np.unique(np.column_stack([level_of[both], g[both]]), axis=0)
            if len(np.unique(pairs[:, 0])) != len(pairs):
                raise AssertionError("a constituent's level is not a function of the factor's: its attributes are "
                                     "not a subset of the factor's")
            held, column = np.unique(pairs[:, 1], return_inverse=True)
            b = np.zeros((levels, len(held)))
            b[pairs[:, 0], np.asarray(column).reshape(-1)] = 1.0
            columns.append(b)
        a = (np.hstack(columns) * w[:, None]).T             # B^T W
        _, s, vt = np.linalg.svd(a, full_matrices=True)
        rank = int(np.sum(s > max(a.shape) * np.finfo(np.float64).eps * (s.max() if s.size else 0.0)))
        null = vt[rank:].T
        pi = np.asarray(null @ null.T)
        weighted = float(np.diag(pi) @ (w / w.sum()))
        return Projection(projector=pi, gain=1.0 / weighted if null.shape[1] else 0.0)


@dataclass(frozen=True, kw_only=True)
class Factor:
    """A declared tuple of attributes (spec §2.3): a main factor is a tuple of one, a joint factor of several, centered
    at zero with its own spread and no constituents added for it. Its covariance over its levels is the product of
    its parts' kernels, scaled by its spread, and constrained by its centering (`Raw` or `Orthogonal`)."""

    name: str
    parts: tuple[Part | ShiftedPart, ...]
    spread: Spread | GroupedSpread | ScaledSpread | Loading
    centering: Raw | Orthogonal

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError(f"factor {self.name!r} needs at least one part")
        names = [p.attribute for p in self.parts]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"factor {self.name!r} names attribute(s) {twice} twice among its parts")
        if isinstance(self.centering, Orthogonal):
            # Pi is the correlation only where the kernels' product is the identity over the levels and one spread
            # scales every reading; anything else would need Pi K Pi and a spread per group.
            shifted = [p.attribute for p in self.parts if isinstance(p, ShiftedPart)]
            if shifted:
                raise ValueError(f"factor {self.name!r} is orthogonal, and shifts {shifted}: its parts must be "
                                 "unshifted categorical identities")
            kernels = [p.attribute for p in self.parts if not isinstance(p.kernel, Identity)]
            if kernels:
                raise ValueError(f"factor {self.name!r} is orthogonal, and places a kernel other than Identity on "
                                 f"{kernels}")
            if not isinstance(self.spread, Spread):
                raise ValueError(f"factor {self.name!r} is orthogonal, and its spread is a "
                                 f"{type(self.spread).__name__}: it needs one plain Spread")

    @property
    def main(self) -> bool:
        """A tuple of one."""
        return len(self.parts) == 1

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """Its spread's and its parts' (a shifted part's prior sd included; its offsets are a design's, since they are
        named per group the design holds)."""
        return tuple(dict.fromkeys((*self.spread.hyperparameters, *(h for p in self.parts for h in p.hyperparameters))))

    @property
    def reads(self) -> tuple[Read, ...]:
        """What a plain factor reads: its observation's own row, with weight 1."""
        return (Read(of=Itself(), weight=Constant(value=1.0)),)


# -- reads: an observation of several units ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Itself:
    """The observation's own row: its own levels, none of its members'."""


@dataclass(frozen=True, kw_only=True)
class Member:
    """The row of the observation's member `name` (a verdict's `first` or `second` item): the member's levels joined
    with the observation's own, so a factor may read a member's attribute and the observation's together (an item's
    offset under one instrument)."""

    name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a member needs a name")


@runtime_checkable
class Weight(Protocol):
    @property
    def covariates(self) -> tuple[str, ...]:
        """The observation's covariates it reads."""
        ...

    def at(self, covariates: Mapping[str, float]) -> float:
        """The weight for an observation with these covariates."""
        ...


@dataclass(frozen=True, kw_only=True)
class Constant:
    """The same weight for every observation (+1 for the first item, -1 for the second)."""

    value: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.value) and self.value != 0):
            raise ValueError(f"a constant weight must be finite and non-zero, got {self.value}")

    @property
    def covariates(self) -> tuple[str, ...]:
        return ()

    def at(self, covariates: Mapping[str, float]) -> float:
        return self.value


@dataclass(frozen=True, kw_only=True)
class ByCovariate:
    """The observation's covariate `name` as the weight (a pair's intransitivity, read with the sign of the order the
    pair was shown in)."""

    name: str

    @property
    def covariates(self) -> tuple[str, ...]:
        return (self.name,)

    def at(self, covariates: Mapping[str, float]) -> float:
        return float(covariates[self.name])


@dataclass(frozen=True, kw_only=True)
class Read:
    """One row a factor reads for an observation, and its weight there."""

    of: Itself | Member
    weight: Constant | ByCovariate


@dataclass(frozen=True, kw_only=True)
class Composed:
    """`factor` read at the rows `reads` names, each weighted: an observation's reading of it is the sum over its reads
    of the weight times the factor's effect at that row's level (spec §1; brms's `mm()`, lme4's multi-membership).
    Bradley-Terry's item quality reads `Member("first")` at +1 and `Member("second")` at -1. A row the factor does not
    apply to (an attribute absent under `NotApplicable`) contributes nothing, as for a plain factor."""

    factor: Factor
    reads: tuple[Read, ...]

    def __post_init__(self) -> None:
        if not self.reads:
            raise ValueError(f"composed factor {self.factor.name!r} needs at least one read")
        rows = [r.of for r in self.reads]
        twice = sorted({repr(o) for o in rows if rows.count(o) > 1})
        if twice:
            raise ValueError(f"composed factor {self.factor.name!r} reads {twice} twice: one read per row, its weight "
                             "the sum")

    @property
    def name(self) -> str:
        return self.factor.name

    @property
    def parts(self) -> tuple[Part | ShiftedPart, ...]:
        return self.factor.parts

    @property
    def spread(self) -> Spread | GroupedSpread | ScaledSpread | Loading:
        return self.factor.spread

    @property
    def main(self) -> bool:
        return self.factor.main

    @property
    def centering(self) -> Raw | Orthogonal:
        return self.factor.centering

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return self.factor.hyperparameters


# -- fixed effects (§2.6) ---------------------------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Flat:
    """An improper flat prior: REML restricts the column out (consumer's constant mean)."""


@dataclass(frozen=True, kw_only=True)
class Normal:
    """A normal prior centered at zero with a stated sd (consumer's per-instrument order advantage, N(0, BIAS_SD^2))."""

    sd: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sd) and self.sd > 0):
            raise ValueError(f"a normal prior's sd must be positive and finite, got {self.sd}")


@runtime_checkable
class Columns(Protocol):
    @property
    def attributes(self) -> tuple[str, ...]: ...

    @property
    def covariates(self) -> tuple[str, ...]: ...

    def build(self, levels: Sequence[Mapping[str, str]], covariates: Sequence[Mapping[str, float]],
              attributes: Mapping[str, Attribute]) -> tuple[tuple[str, ...], Float[np.ndarray, "n p"]]:
        """The columns' labels and values over the units."""
        ...


def _indicators(attribute: Attribute, levels: Sequence[Mapping[str, str]]) -> tuple[tuple[str, ...], np.ndarray]:
    """One indicator column per level the units hold (an absent unit reads none if the attribute does not apply)."""
    name = attribute.name
    held = [r[name] for r in levels]
    labels = sorted({v for v in held if v != ABSENT or attribute.absent.applies})
    x = np.array([[float(v == label) for label in labels] for v in held], dtype=np.float64).reshape(len(held), -1)
    return tuple(labels), x


@dataclass(frozen=True, kw_only=True)
class Intercept:
    """A column of ones."""

    @property
    def attributes(self) -> tuple[str, ...]:
        return ()

    @property
    def covariates(self) -> tuple[str, ...]:
        return ()

    def build(self, levels: Sequence[Mapping[str, str]], covariates: Sequence[Mapping[str, float]],
              attributes: Mapping[str, Attribute]) -> tuple[tuple[str, ...], Float[np.ndarray, "n p"]]:
        return ("(intercept)",), np.ones((len(levels), 1))


@dataclass(frozen=True, kw_only=True)
class PerLevel:
    """One column per level of a categorical attribute (consumer's per-instrument order advantage)."""

    attribute: str

    @property
    def attributes(self) -> tuple[str, ...]:
        return (self.attribute,)

    @property
    def covariates(self) -> tuple[str, ...]:
        return ()

    def build(self, levels: Sequence[Mapping[str, str]], covariates: Sequence[Mapping[str, float]],
              attributes: Mapping[str, Attribute]) -> tuple[tuple[str, ...], Float[np.ndarray, "n p"]]:
        labels, x = _indicators(attributes[self.attribute], levels)
        return tuple(f"{self.attribute}={label}" for label in labels), x


@dataclass(frozen=True, kw_only=True)
class Covariate:
    """A covariate's value as one column."""

    name: str

    @property
    def attributes(self) -> tuple[str, ...]:
        return ()

    @property
    def covariates(self) -> tuple[str, ...]:
        return (self.name,)

    def build(self, levels: Sequence[Mapping[str, str]], covariates: Sequence[Mapping[str, float]],
              attributes: Mapping[str, Attribute]) -> tuple[tuple[str, ...], Float[np.ndarray, "n p"]]:
        return (self.name,), np.array([[c[self.name]] for c in covariates], dtype=np.float64).reshape(len(levels), 1)


@dataclass(frozen=True, kw_only=True)
class PerLevelTimes:
    """A covariate's slope per level of a categorical attribute (consumer's per-instrument affinity coefficient)."""

    attribute: str
    covariate: str

    @property
    def attributes(self) -> tuple[str, ...]:
        return (self.attribute,)

    @property
    def covariates(self) -> tuple[str, ...]:
        return (self.covariate,)

    def build(self, levels: Sequence[Mapping[str, str]], covariates: Sequence[Mapping[str, float]],
              attributes: Mapping[str, Attribute]) -> tuple[tuple[str, ...], Float[np.ndarray, "n p"]]:
        labels, x = _indicators(attributes[self.attribute], levels)
        c = np.array([cv[self.covariate] for cv in covariates], dtype=np.float64)
        return tuple(f"{self.attribute}={label}*{self.covariate}" for label in labels), x * c[:, None]


@dataclass(frozen=True, kw_only=True)
class FixedEffect:
    """Design columns with a declared prior (spec §2.6). Declared as a factor instead, an effect would become a random
    effect with a fitted spread."""

    name: str
    columns: Intercept | PerLevel | Covariate | PerLevelTimes
    prior: Flat | Normal


# -- observations and the declarations --------------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Observation:
    """One unit's recorded levels (attributes it lacks are absent) and its covariates (every declared one)."""

    levels: Mapping[str, str]
    covariates: Mapping[str, float]


@dataclass(frozen=True, kw_only=True)
class Composite:
    """An observation of several units (a verdict between two items): its own recorded levels and covariates, and each
    member's recorded levels by name. A member's row is its levels joined with the observation's own, so an attribute
    both record is refused when the row is joined; a member carries no covariates (a weight reads the observation's)."""

    levels: Mapping[str, str]
    covariates: Mapping[str, float]
    members: Mapping[str, Mapping[str, str]]

    def own(self) -> Observation:
        """The observation's own row."""
        return Observation(levels=self.levels, covariates=self.covariates)

    def member(self, name: str) -> Observation:
        """Member `name`'s row: its levels joined with the observation's own."""
        if name not in self.members:
            raise ValueError(f"the observation has no member {name!r}, only {sorted(self.members)}")
        mine = self.members[name]
        both = sorted(set(mine) & set(self.levels))
        if both:
            raise ValueError(f"member {name!r} and its observation both record {both}")
        return Observation(levels={**self.levels, **mine}, covariates=self.covariates)


def _ordered_implications(implications: Sequence[Implication],
                          implied_by: Mapping[str, Implication]) -> tuple[Implication, ...]:
    """The implications, each after every one it reads from; a cycle is refused."""
    done: list[Implication] = []
    state: dict[int, str] = {}
    for i in implications:
        _visit(i, implied_by=implied_by, state=state, done=done)
    return tuple(done)


def _visit(i: Implication, *, implied_by: Mapping[str, Implication], state: dict[int, str], done: list[Implication]
           ) -> None:
    """Depth first from `i`: each implication it reads from appended to `done` before it; one met again while still
    open is a cycle."""
    if state.get(id(i)) == "done":
        return
    if state.get(id(i)) == "open":
        raise ValueError(f"implications form a cycle through {i.outputs}")
    state[id(i)] = "open"
    for s in i.sources:
        if s in implied_by:
            _visit(implied_by[s], implied_by=implied_by, state=state, done=done)
    state[id(i)] = "done"
    done.append(i)


def _require_declared(name: str, where: str, *, attribute: Mapping[str, Attribute]) -> None:
    if name not in attribute:
        raise ValueError(f"{where} names {name!r}, which is not a declared attribute")


@dataclass(frozen=True, kw_only=True)
class Declarations:
    """A model's declarations, validated once: every name they use is declared, implications are acyclic and each
    attribute implied once, kernels suit their attributes, a shift moves an ordered attribute by a categorical one,
    each family of offsets is one shift, and an orthogonal factor's weights read a declared attribute."""

    attributes: tuple[Categorical | Ordered, ...]
    implications: tuple[Implied | Tree, ...]
    nestings: tuple[Nesting, ...]
    factors: tuple[Factor | Composed, ...]
    fixed: tuple[FixedEffect, ...]
    covariates: tuple[str, ...]
    _attribute: Mapping[str, Attribute] = field(init=False, repr=False, compare=False)
    _order: tuple[Implication, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        declared: list[Attribute] = [*self.attributes, *(a for t in self.implications if isinstance(t, Tree)
                                                         for a in t.attributes)]
        names = [a.name for a in declared]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"attribute(s) {twice} are declared twice")
        attribute = {a.name: a for a in declared}
        known = functools.partial(_require_declared, attribute=attribute)
        implied_by: dict[str, Implication] = {}
        for imp in self.implications:
            for s in imp.sources:
                known(s, f"implication {imp.outputs}")
            for o in imp.outputs:
                known(o, "an implication")
                if o in implied_by:
                    raise ValueError(f"attribute {o!r} is implied twice")
                implied_by[o] = imp
        order = _ordered_implications(self.implications, implied_by)
        for n in self.nestings:
            known(n.outer, "a nesting")
            known(n.inner, "a nesting")
        factor_names = [f.name for f in self.factors]
        twice = sorted({n for n in factor_names if factor_names.count(n) > 1})
        if twice:
            raise ValueError(f"factor(s) {twice} are declared twice")
        family: dict[str, tuple[str, str, str]] = {}
        for f in self.factors:
            for p in f.parts:
                known(p.attribute, f"factor {f.name!r}")
                try:
                    p.kernel.check(attribute[p.attribute].coordinate)
                except ValueError as unsuited:
                    raise ValueError(f"factor {f.name!r}, attribute {p.attribute!r}: {unsuited}") from None
                if isinstance(p, ShiftedPart):
                    known(p.by, f"factor {f.name!r}'s shift of {p.attribute!r}")
                    if attribute[p.attribute].coordinate is None:
                        raise ValueError(f"factor {f.name!r} shifts {p.attribute!r}, which is categorical: a shift "
                                         "moves a coordinate")
                    if attribute[p.by].coordinate is not None:
                        raise ValueError(f"factor {f.name!r} groups its shift of {p.attribute!r} by {p.by!r}, which "
                                         "is ordered: the groups are a categorical attribute's levels")
                    stated = family.setdefault(p.offsets, (p.attribute, p.by, p.prior))
                    if stated != (p.attribute, p.by, p.prior):
                        raise ValueError(f"offsets {p.offsets!r} shift (attribute, by, prior) {stated} in one part "
                                         f"and {(p.attribute, p.by, p.prior)} in factor {f.name!r}")
            for a in f.spread.reads:
                known(a, f"factor {f.name!r}'s spread")
            # An orthogonal factor's parts are categorical already: it places only Identity, which refuses an ordered
            # attribute above.
            if isinstance(f.centering, Orthogonal) and isinstance(f.centering.weights, PerDistinct):
                known(f.centering.weights.attribute, f"factor {f.name!r}'s weights")
            if isinstance(f.spread, ScaledSpread):
                try:
                    f.spread.scale.check(attribute[f.spread.scale.attribute].coordinate)
                except ValueError as unsuited:
                    raise ValueError(f"factor {f.name!r}'s scale on {f.spread.scale.attribute!r}: {unsuited}") from None
        loadings = {h for f in self.factors if isinstance(f.spread, Loading) for h in f.spread.hyperparameters}
        spreads = {h for f in self.factors if not isinstance(f.spread, Loading) for h in f.spread.hyperparameters}
        both = sorted(loadings & spreads)
        if both:
            raise ValueError(f"hyperparameter(s) {both} are named both a loading and a spread: a spread is "
                             "non-negative, a loading signed")
        if len(set(self.covariates)) != len(self.covariates):
            raise ValueError(f"covariates are declared twice: {self.covariates}")
        for f in self.factors:
            for r in f.reads:
                for c in r.weight.covariates:
                    if c not in self.covariates:
                        raise ValueError(f"factor {f.name!r} weights a read by covariate {c!r}, which is not "
                                         "declared")
        effects = [e.name for e in self.fixed]
        twice = sorted({n for n in effects if effects.count(n) > 1})
        if twice:
            raise ValueError(f"fixed effect(s) {twice} are declared twice")
        for e in self.fixed:
            for a in e.columns.attributes:
                known(a, f"fixed effect {e.name!r}")
            for c in e.columns.covariates:
                if c not in self.covariates:
                    raise ValueError(f"fixed effect {e.name!r} reads covariate {c!r}, which is not declared")
        object.__setattr__(self, "_attribute", MappingProxyType(attribute))
        object.__setattr__(self, "_order", order)

    def attribute(self, name: str) -> Attribute:
        """The declared attribute `name` (a tree's depth attributes included)."""
        return self._attribute[name]

    @property
    def attribute_names(self) -> tuple[str, ...]:
        return tuple(self._attribute)

    def resolve(self, observations: Sequence[Observation]) -> tuple[Mapping[str, str], ...]:
        """Every declared attribute's level for each observation: recorded, absent, or implied (and an implied level
        a unit records must agree), with every declared nesting checked against the units."""
        implied = {o for imp in self._order for o in imp.outputs}
        out: list[Mapping[str, str]] = []
        for u, ob in enumerate(observations):
            unknown = sorted(set(ob.levels) - set(self._attribute))
            if unknown:
                raise ValueError(f"unit {u} records {unknown}, which are not declared attributes")
            spelled = sorted(k for k, v in ob.levels.items() if v == ABSENT)
            if spelled:
                raise ValueError(f"unit {u} records {spelled} as {ABSENT!r}, the level that means unrecorded")
            if set(ob.covariates) != set(self.covariates):
                raise ValueError(f"unit {u} carries covariates {sorted(ob.covariates)}, not the declared "
                                 f"{sorted(self.covariates)}")
            bad = sorted(k for k, v in ob.covariates.items() if not math.isfinite(v))
            if bad:
                raise ValueError(f"unit {u}'s covariate(s) {bad} are not finite")
            levels = {a: ob.levels.get(a, ABSENT) for a in self._attribute if a not in implied}
            for imp in self._order:
                for name, value in imp.apply(levels).items():
                    stated = ob.levels.get(name)
                    if stated is not None and stated != value:
                        raise ValueError(f"unit {u} records {name}={stated}, but its "
                                         + ", ".join(f"{s}={levels[s]}" for s in imp.sources)
                                         + f" implies {name}={value}")
                    levels[name] = value
            out.append(MappingProxyType(levels))
        for n in self.nestings:
            owner: dict[str, set[str]] = {}
            for lv in out:
                inner, outer = lv[n.inner], lv[n.outer]
                if inner != ABSENT and outer != ABSENT:
                    owner.setdefault(inner, set()).add(outer)
            split = {k: sorted(v) for k, v in owner.items() if len(v) > 1}
            if split:
                raise ValueError(f"{n.inner} is declared nested in {n.outer}, but "
                                 + "; ".join(f"{k} occurs under {v}" for k, v in sorted(split.items())))
        return tuple(out)
