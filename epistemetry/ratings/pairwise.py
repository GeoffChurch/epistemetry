"""The joint pairwise model: one fit over every comparison a panel of instruments made, stated as declarations of the
latent-model grammar (`epistemetry.models`) and fitted by its Strategies. What an item and an instrument are is the
caller's: generated documents rated by LLM judges, or questions rated by graders.

For a comparison by instrument s with item a shown first against item b, the log-odds that a wins is

    eta = (q_a + u_as) - (q_b + u_bs)          quality, and this instrument's offset from it
        + alpha_s + v_as                        its order advantage, and a's own sensitivity
        + o_ab * w_abs + z_abs                  this pair's intransitivity and order effect
        + gamma_s * (aff_as - aff_bs)           the affinity bonus
        + sum over slopes c of b_cs * (x_ca - x_cb)    each declared item covariate's slope

    where q_t = sum_f beta_f[level_f(t)] + epsilon_t
          alpha_s = sum over order terms k of x_k[level_k(s)],  gamma_s likewise over the affinity terms
          b_cs = b_c + sum over slope c's terms k of y_k[level_k(s)]

where o_ab = +1 when a sorts before b, and -1 otherwise, so w is one number per unordered pair. An item's quality is
its factors' level effects (`Decomposition`) plus its own residual: epsilon ~ N(0, sigma_epsilon^2) and each factor's
beta_f ~ N(0, sigma_f^2); each random effect ~ N(0, spread^2), one spread per term per instrument.

**An instrument's terms decompose** as an item's quality does (`InstrumentDecomposition`): its order advantage and its
affinity bonus are each a sum of terms over the instruments' attributes, each term `Fixed` (a fixed effect per level,
N(0, bias_sd^2)) or `Learned` (a random factor whose spread is learned, so the data decide how much its levels pool).
`InstrumentDecomposition.independent` is one fixed term per instrument for each, the model as it was first stated;
`InstrumentDecomposition.pooled_by` adds a judge's term and lets its instruments' deviations from it pool.

**As declarations** (`BradleyTerry.of`): a comparison is a `Composite` observation whose members are the item shown
first and the item shown second. epsilon, each quality factor and u read first minus second; v reads the first only;
w reads the pair's own level weighted by the orientation; z reads the pair. A fixed instrument term is a fixed column
per level, times the affinity difference on the affinity's side; a learned one reads the comparison's own row, at
weight 1 or the affinity difference. The likelihood is `BernoulliContrast`. A level both items hold cancels in J.

**Affinity** is whatever relation the consumer declares between an instrument and an item that might bias its
verdict: "the judge's own model family wrote this document", "this grader wrote this question". The model does not
know which.

**An item covariate's slope** (`Slope`) is an instrument's response to a number every item carries (`ItemCovariate`:
a document's log length, standardized as the caller chose): a common slope b_c, N(0, `Slope.sd`^2), plus terms over
the instruments' attributes that decompose it as the order advantage's do (`Fixed`, or `Learned` so the instruments'
slopes pool), read at the two items' difference. The slope multiplies a number the data give, never an effect, so eta
stays linear in the effects. It is the instrument's, like the affinity bonus: an item's quality is what is left once
it is read, and `Posterior.percentiles` leaves it out as it leaves the affinity bonus out. Every item in the data
carries every declared covariate (`ItemCovariate.values`), and a forecast of an item the data do not hold is given
its values (`predict`'s `covariates`): a value is never imputed here, since what an unmeasured item's length is is
the caller's question.

**Decisiveness is not a term.** It multiplies quality, its scale is not identified across items no two instruments
share, and on stored judgments it made the fit non-convex. Without it, eta is LINEAR in
the effects: the latent mode is a convex problem and Newton's Hessian J^T W J + Q is exact. A covariate's slope keeps
that: it multiplies observed numbers, not effects.

**Every prior is stated by the caller** (`Priors`), since each changes a fit where the data are thin.
The quality's spreads share one prior (`QualityPrior`, `models.spread_priors.JointDivision`): the total W has a
Gamma(2) prior whose mode is stated, so its density vanishes at zero and a mode-based estimate never lands there (Chung
et al., 2013), and W^2 divides among the residual and the factors.
Without that, sparse data sent the quality spread toward zero, and every interval conditional on it went with it.
Each instrument's four spreads take the prior `InstrumentSpreads` builds: penalized-complexity (exponential at a
stated rate, Simpson et al., 2017), which shrinks a term to zero -- plain Bradley-Terry -- unless the data demand it,
or pooled across instruments. Where a pair is judged about once the pair-level likelihood is nearly flat; without a
prior the estimates sat wherever the optimizer started. The instrument terms'
priors are `InstrumentPriors`: a fixed term's sd, and a learned term's spread under a penalized-complexity prior.

**The fit at the mode** (`fit`) maximizes the Laplace evidence plus the spreads' prior over the spreads, by
L-BFGS-B with the exact gradient (`models.laplace`), the latent mode found by Newton at each evaluation. Its settings
are stated too (`Fitting`).

**This fit ranks and chooses; it states no interval.** Its spreads are plugged in at their mode, which where the data
are thin is the floor, and its curvature intervals then cover the truth well below their nominal rate. Intervals are
the posterior's (`epistemetry.ratings.posterior`). Its forecast (`PairwiseFit.predict`) integrates every effect it
holds no column for over its prior, so a new instrument's verdict is not read as if its terms were known to be zero.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import functools
from functools import cached_property
from types import MappingProxyType
from typing import Generic, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.special import expit, log_ndtr

from epistemetry._shape import Float, Int
from epistemetry.models._threads import one_blas_thread
from epistemetry.models.declarations import (
    ABSENT, AbsentLevel, ByCovariate, Categorical, Composed, Composite, Constant, Covariate, Declarations, Factor,
    FixedEffect,
    GroupedSpread, Implied, Itself, Member, Nesting, Normal, NotApplicable, Observation, Ordered, Orthogonal, Part,
    PerDistinct, PerLevel, PerLevelTimes, Raw, Read, ShiftedPart, Tree,
)
from epistemetry.models.declarations import Spread as SpreadName
from epistemetry.models.kernels import Identity
from epistemetry.models.laplace import Centering, Curvature, Fitting, LatentModel, Mode
from epistemetry.models.laplace import fit as laplace_fit
from epistemetry.models.lgm import LEVEL_JOIN, Aliasing, Design, Structure
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.spread_priors import (
    JointDivision, PenalizedComplexity, Pooled, SpreadGroup, Treatment, Treatments,
)
from epistemetry.ratings.candidate import Candidate
from epistemetry.stats.records import Recordable

Z95 = 1.959963984540054

#: Gauss-Hermite nodes `PairwiseFit.predict` integrates E[expit(m + sd Z)] with. Exempt from the required-parameter
#: rule: it changes a forecast only by the quadrature's error, measured 2026-11-08 against a trapezoid rule of 400,001
#: points over means in [-5, 5]: at most 2e-12 for sd <= 2, 1.4e-10 for sd <= 3, 3.1e-8 for sd <= 4 and 6.5e-6 for
#: sd <= 6 (64 nodes: 8.9e-11, 1.3e-7, 5.4e-6 and 2.0e-4).
GAUSS_HERMITE_NODES = 128
_NODES, _WEIGHTS = np.polynomial.hermite.hermgauss(GAUSS_HERMITE_NODES)

#: An item's label and an instrument's: whatever hashable the caller chose, handed back as given.
#: Old-style TypeVars, not PEP 695's `class C[T]`: under `from __future__ import annotations`,
#: beartype 0.22 silently skips checking a parameter annotated with a PEP 695 generic, and
#: checks one annotated with these (measured 2026-09-25: `fit("nope")` passed under the new
#: syntax and raised under this one). `ComparisonData` only holds its labels, so it is covariant
#: in them; `PairwiseFit` also takes them as arguments, so it is invariant.
Item = TypeVar("Item", bound=Hashable)
Instrument = TypeVar("Instrument", bound=Hashable)
Item_co = TypeVar("Item_co", bound=Hashable, covariant=True)
Instrument_co = TypeVar("Instrument_co", bound=Hashable, covariant=True)

# The declarations' names. Items, instruments and pairs are leveled by index (a pair by its items' indices, low
# first), so a label the caller chose never has to be a string.
_ITEM, _INSTRUMENT, _PAIR = "item", "instrument", "pair"
_ORIENTATION, _AFFINITY = "orientation", "affinity"
#: The model's own instrument attribute, each instrument its own level: always available as an instrument term's part.
INSTRUMENT = _INSTRUMENT
#: A comparison's members: the item shown first, and the item shown second.
FIRST, SECOND = Member(name="first"), Member(name="second")
_CONTRAST = (Read(of=FIRST, weight=Constant(value=1.0)), Read(of=SECOND, weight=Constant(value=-1.0)))
_EPSILON = "epsilon"
#: The four random-effect factors, in the order of `TERMS`.
_TERM_FACTORS = ("u", "v", "w", "z")
#: Names a quality factor, an instrument term or an attribute may not take: the model's own factors and attributes.
_RESERVED = frozenset({_EPSILON, *_TERM_FACTORS, _ITEM, _INSTRUMENT, _PAIR})

#: An orthogonal quality factor's weights over the rated items, each counted once however often it was compared:
#: `Orthogonal(weights=PER_ITEM)`.
PER_ITEM = PerDistinct(attribute=_ITEM)

#: The residual's spread, and the total W the quality's spreads divide.
RESIDUAL = "residual"
TOTAL = "W"


def factor_spread(factor: str) -> str:
    """The name of a quality factor's spread."""
    return f"beta[{factor}]"


def term_spread(term: str) -> str:
    """The name of a learned instrument term's spread (`Learned`)."""
    return f"tau[{term}]"


def instrument_spread(term: int, instrument: int) -> str:
    """The name of instrument `instrument`'s spread of term `term` (an index into `TERMS`)."""
    return f"{_TERM_FACTORS[term]}[{instrument}]"


def covariate_difference(covariate: str) -> str:
    """The name of the comparison covariate a slope on item covariate `covariate` reads: first's value less second's."""
    return f"{covariate} difference"


def slope_effect(covariate: str) -> str:
    """The name of item covariate `covariate`'s common slope, a fixed effect."""
    return f"slope[{covariate}]"


def new_instrument_level(k: int) -> str:
    """The level of the model's own `instrument` attribute that the k-th declared new instrument holds: no held
    instrument's (those are indices), so a term over `instrument` draws it anew."""
    return f"new {k}"


@dataclass(frozen=True, order=True, kw_only=True)
class Comparison:
    """One decided comparison, in indices: `first` was shown first. Ordered field by field, which is the order
    `ComparisonData` keeps; equal only to another `Comparison`."""

    instrument: int
    first: int
    second: int
    first_won: float
    first_affine: float     #: 1.0 when `first` is affine to the instrument
    second_affine: float


def _twice(names: Sequence[str]) -> list[str]:
    return sorted({n for n in names if names.count(n) > 1})


@dataclass(frozen=True, kw_only=True)
class ItemCovariate:
    """A number every item carries, `values[t]` item t's, on whatever scale the caller chose (a slope reads it as given:
    any log or standardization is the caller's, stated where it is configured). Each value is finite: an item without
    one is not in the data, since imputing it is a modeling choice this model does not make."""

    name: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("an item covariate's name must be non-empty")
        bad = [t for t, x in enumerate(self.values) if not math.isfinite(x)]
        if bad:
            raise ValueError(f"item covariate {self.name!r} is not finite at item(s) {bad[:5]}: an item without a value "
                             "is left out of the data, never imputed here")

    def at(self, items: Sequence[int]) -> ItemCovariate:
        """The covariate over `items` (indices into `values`), in their order."""
        return ItemCovariate(name=self.name, values=tuple(self.values[t] for t in items))


@dataclass(frozen=True, kw_only=True)
class QualityFactor:
    """One factor an item's quality decomposes over: a tuple of the item's attributes (`parts`, one for a main factor,
    several for a joint factor, which the model shrinks toward additivity), its spread `factor_spread(name)`, read as
    the first item's level minus the second's, centered as `centering` states (`Raw`, or `Orthogonal` over its
    constituents, weighted `PER_ITEM` for an average over the rated items). The model names the spread, so a caller
    cannot misname it."""

    name: str
    parts: tuple[Part | ShiftedPart, ...]
    centering: Raw | Orthogonal

    def declared(self) -> Composed:
        return Composed(factor=Factor(name=self.name, parts=self.parts, spread=SpreadName(name=factor_spread(self.name)),
                                      centering=self.centering),
                        reads=_CONTRAST)


@dataclass(frozen=True, kw_only=True)
class Decomposition:
    """What each item's quality decomposes over,
    q_t = sum over factors f of beta_f[level_f(t)] + epsilon_t, in the latent-model grammar (`models.declarations`):
    the attributes items record, the implications and nestings over them, the quality factors declared over them, and
    each item's recorded levels (`levels[t]`). An attribute an item does not record is at its absent rule's level, or
    implied. Factors of one structure among the compared items merge into one (`models.lgm`), under all their names.
    The model does not know what an attribute means: a document's topic, or the settings it was generated with."""

    attributes: tuple[Categorical | Ordered, ...]
    implications: tuple[Implied | Tree, ...]
    nestings: tuple[Nesting, ...]
    factors: tuple[QualityFactor, ...]
    levels: tuple[Mapping[str, str], ...]
    #: Numbers every item carries, for the instruments' slopes (`Slope`); not part of the quality.
    covariates: tuple[ItemCovariate, ...]

    def __post_init__(self) -> None:
        names = [a.name for a in self.attributes] + [f.name for f in self.factors] + [k for r in self.levels for k in r]
        reserved = sorted(_RESERVED & set(names))
        if reserved:
            raise ValueError(f"name(s) {reserved} are the model's own")
        twice = _twice([c.name for c in self.covariates])
        if twice:
            raise ValueError(f"item covariate(s) {twice} are declared twice")
        short = [c.name for c in self.covariates if len(c.values) != len(self.levels)]
        if short:
            raise ValueError(f"item covariate(s) {short} do not have one value per item ({len(self.levels)})")
        free = sorted(a.name for a in self.attributes if not isinstance(a.absent, AbsentLevel))
        if free:
            raise ValueError(f"attribute(s) {free} may not apply to an item, but every item has a quality: an item "
                             "that does not record one is at its level `absent` (`AbsentLevel`)")
        try:
            self.declarations().resolve(self._items())
        except ValueError as e:
            raise ValueError(f"the decomposition: {e}") from None

    def _attributes(self) -> tuple[Categorical | Ordered, ...]:
        """The items' attributes, and the item itself (what `PER_ITEM` counts)."""
        return Categorical(name=_ITEM, absent=NotApplicable()), *self.attributes

    def _items(self) -> list[Observation]:
        """One row per item, its own level of the item as the comparison model's members record it."""
        return [Observation(levels={_ITEM: str(t), **r}, covariates={}) for t, r in enumerate(self.levels)]

    def resolved(self) -> tuple[Mapping[str, str], ...]:
        """Each item's level of every declared attribute: recorded, absent or implied."""
        return self.declarations().resolve(self._items())

    def declarations(self) -> Declarations:
        """The items' attributes and the quality factors as declarations, without the model's own terms."""
        return Declarations(attributes=self._attributes(), implications=self.implications, nestings=self.nestings,
                            factors=tuple(f.declared() for f in self.factors), fixed=(), covariates=())

    def _per_item(self) -> Design:
        """The quality factors compiled plain over one row per item (a comparison reads two items): an orthogonal
        factor's Pi is the comparison model's where it weighs `PER_ITEM`, since each item is one row here."""
        plain = Declarations(attributes=self._attributes(), implications=self.implications, nestings=self.nestings,
                             factors=tuple(f.declared().factor for f in self.factors), fixed=(), covariates=())
        return Design.of(plain, self._items())

    def aliasing(self, *, threshold: float) -> Aliasing:
        """Which levels these items cannot separate, read from their levels alone before any comparison is spent
        (`models.lgm.Design.aliasing`, one row per item)."""
        return self._per_item().aliasing(threshold=threshold)

    def structure(self) -> Structure:
        """Which quality factors these items' levels keep, merge and leave out, read before any comparison: the
        comparison model's (`BradleyTerry.structure`) less its own terms, except that there a factor splitting the
        items as they split themselves merges into the residual, which this design does not hold."""
        return self._per_item().structure

    @property
    def declared(self) -> tuple[object, ...]:
        """Everything but the items' levels and values: what two decompositions of different items share. The
        covariates' names are among it where any is declared; a decomposition declaring none is the tuple it was
        before covariates existed, so its digests (`canonical`) are too."""
        head = (self.attributes, self.implications, self.nestings, self.factors)
        return (*head, tuple(c.name for c in self.covariates)) if self.covariates else head

    def canonical(self) -> tuple[object, ...]:
        """The decomposition as plain data in a fixed order, for a digest: the covariates' values among it where any
        is declared (`declared`)."""
        head = (repr(self.declared), tuple(tuple(sorted(r.items())) for r in self.levels))
        return (*head, tuple(c.values for c in self.covariates)) if self.covariates else head

    def covariate(self, name: str) -> ItemCovariate:
        """Item covariate `name`; raises if none is declared under it."""
        for c in self.covariates:
            if c.name == name:
                return c
        raise ValueError(f"no item covariate {name!r}; declared: {[c.name for c in self.covariates]}")

    def at(self, items: Sequence[int]) -> Decomposition:
        """The decomposition over `items` (indices), in their order: their levels and values."""
        return replace(self, levels=tuple(self.levels[t] for t in items),
                       covariates=tuple(c.at(items) for c in self.covariates))

    @property
    def attribute_names(self) -> tuple[str, ...]:
        """Every attribute an item's row may carry, a tree's depths included, but the item itself."""
        return tuple(a for a in self.declarations().attribute_names if a != _ITEM)

    @classmethod
    def none(cls, n_items: int) -> Decomposition:
        """No factors: each item's quality is its own."""
        return cls(attributes=(), implications=(), nestings=(), factors=(),
                   levels=tuple(MappingProxyType({}) for _ in range(n_items)), covariates=())

    @classmethod
    def categorical(cls, names: Sequence[str], levels: Sequence[Mapping[str, str]]) -> Decomposition:
        """Each name a categorical attribute, absent where an item does not record it, and a main factor of its own."""
        return cls(attributes=tuple(Categorical(name=n, absent=AbsentLevel()) for n in names), implications=(),
                   nestings=(),
                   factors=tuple(QualityFactor(name=n, parts=(Part(attribute=n, kernel=Identity()),), centering=Raw())
                                 for n in names),
                   levels=tuple(MappingProxyType(dict(sorted(r.items()))) for r in levels), covariates=())


# -- the instruments' terms -------------------------------------------------------------------------------------------

@runtime_checkable
class _Side(Protocol):
    """Which of an instrument's two terms a term adds to: the order advantage (read at weight 1) or the affinity bonus
    (read weighted by the comparison's affinity difference)."""

    @property
    def weight(self) -> Constant | ByCovariate: ...

    def columns(self, attribute: str) -> PerLevel | PerLevelTimes:
        """A fixed term's columns over `attribute`'s levels."""
        ...

    def label(self, attribute: str, level: str) -> str:
        """The label `columns` gives `level`'s column."""
        ...


@dataclass(frozen=True, kw_only=True)
class _Order:
    @property
    def weight(self) -> Constant:
        return Constant(value=1.0)

    def columns(self, attribute: str) -> PerLevel:
        return PerLevel(attribute=attribute)

    def label(self, attribute: str, level: str) -> str:
        return f"{attribute}={level}"


@dataclass(frozen=True, kw_only=True)
class _Affine:
    @property
    def weight(self) -> ByCovariate:
        return ByCovariate(name=_AFFINITY)

    def columns(self, attribute: str) -> PerLevelTimes:
        return PerLevelTimes(attribute=attribute, covariate=_AFFINITY)

    def label(self, attribute: str, level: str) -> str:
        return f"{attribute}={level}*{_AFFINITY}"


@dataclass(frozen=True, kw_only=True)
class _SlopeSide:
    """A slope's terms: read weighted by the comparison's difference in the slope's item covariate."""

    covariate: str          #: the comparison covariate, `covariate_difference` of the item covariate

    @property
    def weight(self) -> ByCovariate:
        return ByCovariate(name=self.covariate)

    def columns(self, attribute: str) -> PerLevelTimes:
        return PerLevelTimes(attribute=attribute, covariate=self.covariate)

    def label(self, attribute: str, level: str) -> str:
        return f"{attribute}={level}*{self.covariate}"


_ORDER, _AFFINE = _Order(), _Affine()


@dataclass(frozen=True, kw_only=True)
class AtSd:
    """A fixed term's level the data do not hold: N(0, sd^2) at the stated sd."""

    sd: float

    def sd_of(self, spread: Callable[[str], np.ndarray]) -> np.ndarray:
        return np.asarray(self.sd)


@dataclass(frozen=True, kw_only=True)
class AtSpread:
    """A learned term's level the data do not hold: N(0, spread^2) at its spread, `spread` (one value at the mode, one
    per draw in the posterior)."""

    spread: str

    def sd_of(self, spread: Callable[[str], np.ndarray]) -> np.ndarray:
        return spread(self.spread)


@dataclass(frozen=True, kw_only=True)
class KeptTerm:
    """An instrument term as an instrument's sum reads it: its levels' columns by label (`InstrumentDecomposition.
    level_of`), and how a level the data do not hold is drawn (`new_level`)."""

    term: InstrumentTerm
    columns: Mapping[str, int]
    new_level: AtSd | AtSpread


@dataclass(frozen=True, eq=False, kw_only=True)
class KeptSlope:
    """A slope as the model reads it (`Slope`): its common slope's column, the terms an instrument's slope sums, each
    held instrument's columns of them, and the items' values of its covariate."""

    slope: Slope
    common: int
    terms: tuple[KeptTerm, ...]
    instruments: tuple[tuple[int, ...], ...]
    values: Float[np.ndarray, "items"]

    def columns(self, i: int) -> tuple[int, ...]:
        """Held instrument i's slope: its columns, the common one first."""
        return self.common, *self.instruments[i]


def difference(slope: KeptSlope, items: Mapping[Item, int], covariates: Mapping[Item, Mapping[str, float]],
               first: Item, second: Item) -> float:
    """`first`'s value of the slope's covariate less `second`'s: an item the data hold reads its own, one they do not
    reads `covariates` (raising where it gives none: a value is never imputed)."""

    def value(item: Item) -> float:
        t = items.get(item)                 # open: an item the data do not hold
        if t is not None:
            return float(slope.values[t])
        given = covariates.get(item, {}).get(slope.slope.covariate)
        if given is None or not math.isfinite(given):
            raise ValueError(f"item {item!r} is not in the data and is given no finite value of "
                             f"{slope.slope.covariate!r}, which an instrument's slope reads")
        return float(given)

    return value(first) - value(second)


class _TermRead(NamedTuple):
    """What a compiled design holds of one instrument term: its levels' columns by label (None where the drop rule left
    it out), the spread its levels are drawn at (None for a fixed term), and what an instrument's sum reads of it
    (None where it is left out or merged into another, whose own entry reads the columns)."""

    levels: Mapping[str, int] | None
    spread: str | None
    kept: KeptTerm | None


class _Compiled(NamedTuple):
    """What a term reads its columns off: the design, its latent model, the fixed columns by label, the
    decomposition, each instrument's resolved levels, the fixed terms' sd and every learned term's name."""

    design: Design
    latent: LatentModel
    fixed: Mapping[str, int]
    instruments: InstrumentDecomposition
    held: tuple[Mapping[str, str], ...]
    bias_sd: float
    learned: frozenset[str]


@dataclass(frozen=True, kw_only=True)
class Fixed:
    """A fixed effect per level of the term's one categorical part (`PerLevel`, or `PerLevelTimes` over the affinity),
    each N(0, bias_sd^2): for a structure with too few levels to learn a population (three judges)."""

    def check(self, term: InstrumentTerm) -> None:
        if len(term.parts) != 1:
            raise ValueError(f"fixed instrument term {term.name!r} has parts {term.parts}: a fixed term is a column "
                             "per level of one attribute")

    def spreads(self, term: InstrumentTerm) -> tuple[str, ...]:
        return ()

    def factors(self, term: InstrumentTerm, side: _Side) -> tuple[Composed, ...]:
        return ()

    def fixed(self, term: InstrumentTerm, side: _Side, *, bias_sd: float) -> tuple[FixedEffect, ...]:
        return (FixedEffect(name=term.name, columns=side.columns(term.parts[0]), prior=Normal(sd=bias_sd)),)

    def read(self, term: InstrumentTerm, side: _Side, compiled: _Compiled) -> _TermRead:
        columns: dict[str, int] = {}
        for r in compiled.held:
            level = compiled.instruments.level_of(term, r)
            if level is not None:
                columns[level] = compiled.fixed[f"{term.name}[{side.label(term.parts[0], level)}]"]
        levels = MappingProxyType(columns)
        return _TermRead(levels=levels, spread=None,
                         kept=KeptTerm(term=term, columns=levels, new_level=AtSd(sd=compiled.bias_sd)))


@dataclass(frozen=True, kw_only=True)
class Learned:
    """A random factor over the term's parts (one, or several for a joint term), read off the comparison's own row
    (`Itself`, at weight 1 or the affinity difference), N(0, spread^2) with its spread `term_spread(name)` learned
    under a penalized-complexity prior (`InstrumentPriors`), so the data decide how much its levels pool."""

    def check(self, term: InstrumentTerm) -> None:
        if not term.parts:
            raise ValueError(f"learned instrument term {term.name!r} needs at least one part")

    def spreads(self, term: InstrumentTerm) -> tuple[str, ...]:
        return (term_spread(term.name),)

    def factors(self, term: InstrumentTerm, side: _Side) -> tuple[Composed, ...]:
        return (Composed(factor=Factor(name=term.name, parts=tuple(Part(attribute=p, kernel=Identity())
                                                                   for p in term.parts),
                                       spread=SpreadName(name=term_spread(term.name)), centering=Raw()),
                         reads=(Read(of=Itself(), weight=side.weight),)),)

    def fixed(self, term: InstrumentTerm, side: _Side, *, bias_sd: float) -> tuple[FixedEffect, ...]:
        return ()

    def read(self, term: InstrumentTerm, side: _Side, compiled: _Compiled) -> _TermRead:
        design = compiled.design
        if term.name in design.left_out:
            return _TermRead(levels=None, spread=None, kept=None)
        head = design.factor(term.name)
        if head.name not in compiled.learned:
            raise ValueError(f"instrument term {term.name!r} merged into the model's own {head.name!r}, whose spread "
                             "is not a term's")
        k = design.factors.index(head)
        own = next(g for g in (head, *head.merged) if g.name == term.name)
        on = np.flatnonzero(own.level_of >= 0)
        levels = MappingProxyType({own.label(int(a)): compiled.latent.offsets[k] + int(b)
                                   for a, b in zip(own.level_of[on], head.level_of[on], strict=True)})
        spread = term_spread(head.name)
        return _TermRead(levels=levels, spread=spread,
                         kept=KeptTerm(term=term, columns=levels, new_level=AtSpread(spread=spread))
                         if own is head else None)


@dataclass(frozen=True, kw_only=True)
class InstrumentTerm:
    """One term of an instrument's order advantage or affinity bonus: its `name`, the instrument attributes it is over
    (`parts`; the model's own `INSTRUMENT` among them if it likes), and how it is declared (`effect`, a Strategy)."""

    name: str
    parts: tuple[str, ...]
    effect: Fixed | Learned

    def __post_init__(self) -> None:
        if not self.name or "[" in self.name:
            raise ValueError(f"an instrument term's name must be non-empty and hold no '[', got {self.name!r}")
        twice = _twice(self.parts)
        if twice:
            raise ValueError(f"instrument term {self.name!r} names part(s) {twice} twice")
        self.effect.check(self)


@dataclass(frozen=True, kw_only=True)
class Slope:
    """Each instrument's slope on item covariate `covariate` (`ItemCovariate`), read at the compared items' difference:
    b_s = b + the sum of `terms` at the instrument's levels. The common slope b is a fixed effect, N(0, `sd`^2) on the
    logit per unit of the covariate as the items carry it; `terms` decompose the instruments' deviations from it as an
    order advantage's terms do (`Fixed` per level at the instrument priors' `bias_sd`, or `Learned`, pooled under their
    penalized-complexity prior). No terms: one slope, every instrument's."""

    covariate: str
    sd: float
    terms: tuple[InstrumentTerm, ...]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError(f"slope on {self.covariate!r}: its sd must be positive and finite, got {self.sd}")

    @property
    def side(self) -> _SlopeSide:
        return _SlopeSide(covariate=covariate_difference(self.covariate))


@dataclass(frozen=True, kw_only=True)
class InstrumentDecomposition:
    """What each instrument's order advantage and affinity bonus decompose over, as `Decomposition` is for an item's
    quality: the attributes instruments record (a judge, its backend, its prompt version), the
    implications and nestings over them, the terms the order advantage is the sum of (`order`) and those the affinity
    bonus is (`affinity`), and each instrument's recorded levels (`levels[s]`, aligned with
    `ComparisonData.instruments`). The model's own attribute `INSTRUMENT`, each instrument its own level, is always
    available as a part. Term names are distinct, and none is the model's own."""

    attributes: tuple[Categorical | Ordered, ...]
    implications: tuple[Implied | Tree, ...]
    nestings: tuple[Nesting, ...]
    order: tuple[InstrumentTerm, ...]
    affinity: tuple[InstrumentTerm, ...]
    #: Each item covariate an instrument responds to, and how its slope decomposes over the instruments.
    slopes: tuple[Slope, ...]
    levels: tuple[Mapping[str, str], ...]
    _declarations: Declarations = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = [a.name for a in self.attributes] + [k for r in self.levels for k in r]
        reserved = sorted(_RESERVED & set(names))
        if reserved:
            raise ValueError(f"name(s) {reserved} are the model's own")
        object.__setattr__(self, "_declarations", Declarations(
            attributes=self._attributes(), implications=self.implications, nestings=self.nestings, factors=(),
            fixed=(), covariates=()))
        terms = [t.name for t in self.terms]
        twice = _twice(terms)
        if twice:
            raise ValueError(f"instrument term(s) {twice} are named twice")
        twice = _twice([sl.covariate for sl in self.slopes])
        if twice:
            raise ValueError(f"item covariate(s) {twice} have two slopes")
        reserved = sorted(_RESERVED & set(terms))
        if reserved:
            raise ValueError(f"instrument term name(s) {reserved} are the model's own")
        declarations = self.declarations()
        for t in self.terms:
            for p in t.parts:
                if p not in declarations.attribute_names:
                    raise ValueError(f"instrument term {t.name!r} names {p!r}, which is not a declared attribute")
                if declarations.attribute(p).coordinate is not None:
                    raise ValueError(f"instrument term {t.name!r} names {p!r}, which is ordered: a term's parts are "
                                     "categorical")
        try:
            self.resolved()
        except ValueError as e:
            raise ValueError(f"the instrument decomposition: {e}") from None

    @property
    def terms(self) -> tuple[InstrumentTerm, ...]:
        """The order advantage's terms, then the affinity bonus's, then each slope's."""
        return *self.order, *self.affinity, *(t for sl in self.slopes for t in sl.terms)

    @property
    def spreads(self) -> tuple[str, ...]:
        """Every learned term's spread, in the terms' order."""
        return tuple(s for t in self.terms for s in t.effect.spreads(t))

    @property
    def attribute_names(self) -> tuple[str, ...]:
        """Every attribute a comparison's own row may carry of its instrument, a tree's depths included, but the
        model's own `INSTRUMENT`."""
        return tuple(a for a in self.declarations().attribute_names if a != _INSTRUMENT)

    def _attributes(self) -> tuple[Categorical | Ordered, ...]:
        return Categorical(name=_INSTRUMENT, absent=NotApplicable()), *self.attributes

    def declarations(self) -> Declarations:
        """The instruments' attributes and the model's own `INSTRUMENT`, without the terms."""
        return self._declarations

    def _rows(self, new: Sequence[Mapping[str, str]]) -> list[Observation]:
        held = [Observation(levels={_INSTRUMENT: str(s), **r}, covariates={}) for s, r in enumerate(self.levels)]
        return held + [Observation(levels={_INSTRUMENT: new_instrument_level(k), **r}, covariates={})
                       for k, r in enumerate(new)]

    def resolved(self) -> tuple[Mapping[str, str], ...]:
        """Each instrument's level of every declared attribute, `INSTRUMENT` included: recorded, absent or implied."""
        return self.declarations().resolve(self._rows(()))

    def resolve_new(self, new: Sequence[Mapping[str, str]]) -> tuple[Mapping[str, str], ...]:
        """Each of `new`'s instruments' levels, resolved beside the held instruments' (so a nesting holds across
        both), the k-th at `INSTRUMENT` level `new_instrument_level(k)`. Levels the attributes reject are refused."""
        own = sorted({k for r in new for k in r} & _RESERVED)
        if own:
            raise ValueError(f"a new instrument records {own}, which are the model's own")
        try:
            return self.declarations().resolve(self._rows(new))[len(self.levels):]
        except ValueError as e:
            raise ValueError(f"a new instrument's levels: {e}") from None

    def level_of(self, term: InstrumentTerm, levels: Mapping[str, str]) -> str | None:
        """The level of `term` an instrument with resolved `levels` holds, labeled as the design labels it (its parts'
        levels joined); None where the term does not apply to it (a part absent under `NotApplicable`)."""
        declarations = self.declarations()
        held = [levels[p] for p in term.parts]
        if any(v == ABSENT and not declarations.attribute(p).absent.applies
               for p, v in zip(term.parts, held, strict=True)):
            return None
        return LEVEL_JOIN.join(held)

    @property
    def declared(self) -> tuple[object, ...]:
        """Everything but the instruments' levels: what two decompositions of different instruments share. The slopes
        are among it where any is declared; one declaring none is the tuple it was before slopes existed, so its
        digests (`canonical`) are too."""
        head = (self.attributes, self.implications, self.nestings, self.order, self.affinity)
        return (*head, self.slopes) if self.slopes else head

    def canonical(self) -> tuple[str, tuple[tuple[tuple[str, str], ...], ...]]:
        """The decomposition as plain data in a fixed order, for a digest."""
        return repr(self.declared), tuple(tuple(sorted(r.items())) for r in self.levels)

    @classmethod
    def independent(cls, n_instruments: int) -> InstrumentDecomposition:
        """Each instrument's order advantage and affinity bonus its own: one `Fixed` term over `INSTRUMENT` for each,
        named `alpha` and `gamma`, their columns labeled `alpha[instrument=s]` and `gamma[instrument=s*affinity]`."""
        return cls(attributes=(), implications=(), nestings=(),
                   order=(InstrumentTerm(name="alpha", parts=(_INSTRUMENT,), effect=Fixed()),),
                   affinity=(InstrumentTerm(name="gamma", parts=(_INSTRUMENT,), effect=Fixed()),), slopes=(),
                   levels=tuple(MappingProxyType({}) for _ in range(n_instruments)))

    @classmethod
    def pooled_by(cls, attribute: str, levels: Sequence[str]) -> InstrumentDecomposition:
        """An instrument's order advantage and affinity bonus each its level of `attribute`'s (`levels[s]`, a `Fixed`
        term named `alpha_{attribute}` or `gamma_{attribute}`) plus its own deviation (a `Learned` term over
        `INSTRUMENT`, `alpha_instrument` or `gamma_instrument`), whose spread is learned: alpha_s = a_judge(s) + d_s,
        gamma_s = c_judge(s) + e_s."""
        return cls(attributes=(Categorical(name=attribute, absent=AbsentLevel()),), implications=(), nestings=(),
                   order=(InstrumentTerm(name=f"alpha_{attribute}", parts=(attribute,), effect=Fixed()),
                          InstrumentTerm(name="alpha_instrument", parts=(_INSTRUMENT,), effect=Learned())),
                   affinity=(InstrumentTerm(name=f"gamma_{attribute}", parts=(attribute,), effect=Fixed()),
                             InstrumentTerm(name="gamma_instrument", parts=(_INSTRUMENT,), effect=Learned())),
                   slopes=(), levels=tuple(MappingProxyType({attribute: lv}) for lv in levels))


@dataclass(frozen=True, kw_only=True)
class ComparisonData(Generic[Item_co, Instrument_co]):
    """Items and instruments are opaque labels the caller chooses; a comparison refers to them by index. Every item
    and every instrument is in some comparison: one in none has nothing the model could say about it. `decomposition`
    declares what each item's quality decomposes over, `instrument_decomposition` what each instrument's terms do."""

    items: tuple[Item_co, ...]
    instruments: tuple[Instrument_co, ...]
    comparisons: tuple[Comparison, ...]            #: sorted
    decomposition: Decomposition
    instrument_decomposition: InstrumentDecomposition

    def __post_init__(self) -> None:
        if len(self.decomposition.levels) != len(self.items):
            raise ValueError(f"the decomposition has levels for {len(self.decomposition.levels)} items, not the "
                             f"{len(self.items)} items")
        if len(self.instrument_decomposition.levels) != len(self.instruments):
            raise ValueError(f"the instrument decomposition has levels for {len(self.instrument_decomposition.levels)} "
                             f"instruments, not the {len(self.instruments)} instruments")
        both = sorted(set(self.decomposition.attribute_names) & set(self.instrument_decomposition.attribute_names))
        if both:
            raise ValueError(f"attribute(s) {both} are declared both of the items and of the instruments")
        both = sorted({f.name for f in self.decomposition.factors}
                      & {t.name for t in self.instrument_decomposition.terms})
        if both:
            raise ValueError(f"name(s) {both} are both a quality factor and an instrument term")
        carried = {c.name for c in self.decomposition.covariates}
        missing = sorted(sl.covariate for sl in self.instrument_decomposition.slopes if sl.covariate not in carried)
        if missing:
            raise ValueError(f"the instruments have slopes on {missing}, which the items do not carry")
        n, s = len(self.items), len(self.instruments)
        for c in self.comparisons:
            if not (0 <= c.instrument < s and 0 <= c.first < n and 0 <= c.second < n) or c.first == c.second:
                raise ValueError(f"{c} does not compare two of the {n} items under one of the {s} instruments")
        seen_items = {t for c in self.comparisons for t in (c.first, c.second)}
        seen_inst = {c.instrument for c in self.comparisons}
        idle = [self.items[t] for t in range(n) if t not in seen_items]
        if idle:
            raise ValueError(f"item(s) {idle[:5]} are in no comparison")
        idle_inst = [self.instruments[i] for i in range(s) if i not in seen_inst]
        if idle_inst:
            raise ValueError(f"instrument(s) {idle_inst[:5]} made no comparison")

    def restricted(self, comparisons: Iterable[Comparison]) -> ComparisonData[Item_co, Instrument_co]:
        """The data over some of its comparisons: the items and instruments they involve, renumbered in order, each
        item's and instrument's levels carried. An item none of them compares has no effect in a fit of them, and a
        prediction reads it from its prior, as an item the data have not seen (a held-out split's training data)."""
        cs = list(comparisons)
        spare = Counter(self.comparisons)
        spare.subtract(cs)
        extra = sorted(c for c, k in spare.items() if k < 0)
        if extra:
            raise ValueError(f"{extra[:3]} are not among the data's comparisons (as often as given)")
        items = sorted({t for c in cs for t in (c.first, c.second)})
        instruments = sorted({c.instrument for c in cs})
        item_at = {t: k for k, t in enumerate(items)}
        instrument_at = {s: k for k, s in enumerate(instruments)}
        d, di = self.decomposition, self.instrument_decomposition
        return ComparisonData.of(
            [self.items[t] for t in items], [self.instruments[s] for s in instruments],
            [replace(c, instrument=instrument_at[c.instrument], first=item_at[c.first], second=item_at[c.second])
             for c in cs],
            d.at(items),
            instrument_decomposition=replace(di, levels=tuple(di.levels[s] for s in instruments)))

    @classmethod
    def of(cls, items: Sequence[Item_co], instruments: Sequence[Instrument_co],
           comparisons: Iterable[Comparison], decomposition: Decomposition, *,
           instrument_decomposition: InstrumentDecomposition) -> ComparisonData[Item_co, Instrument_co]:
        """The comparisons sorted, so a fit is a function of the set, not the order."""
        return cls(items=tuple(items), instruments=tuple(instruments), comparisons=tuple(sorted(comparisons)),
                   decomposition=decomposition, instrument_decomposition=instrument_decomposition)


def declared_new(data: ComparisonData[Hashable, Instrument], new: Mapping[Instrument, Mapping[str, str]]
                 ) -> dict[Instrument, Mapping[str, str]]:
    """Each declared new instrument's resolved levels (`InstrumentDecomposition.resolve_new`). One in the data is
    refused, and so are levels the attributes reject."""
    held = set(data.instruments)
    clash = [k for k in new if k in held]
    if clash:
        raise ValueError(f"instrument(s) {clash[:5]} are declared new, but are in the data")
    resolved = data.instrument_decomposition.resolve_new(list(new.values()))
    return dict(zip(new, resolved, strict=True))


def check_candidates(data: ComparisonData[Item, Instrument], candidates: Sequence[Candidate[Item, Instrument]],
                     new: Mapping[Instrument, Mapping[str, str]]) -> None:
    """Refuse a candidate whose instrument is neither in the data nor declared new: a misspelled instrument would
    otherwise come back as a confident-looking 0.5."""
    held = set(data.instruments)
    unknown = sorted({repr(c.instrument) for c in candidates if c.instrument not in held and c.instrument not in new})
    if unknown:
        raise ValueError(f"instrument(s) {', '.join(unknown[:5])} are neither in the data nor declared new")


# -- the stated priors ------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False, kw_only=True)
class Coordinates:
    """The spread treatments' coordinates under every draw (`models.spread_priors.Treatment.coordinates`), by name: what
    `PooledSpreads.new_member` reads a group's population off."""

    names: tuple[str, ...]
    draws: Float[np.ndarray, "D c"]

    @cached_property
    def _index(self) -> Mapping[str, int]:
        return MappingProxyType({n: k for k, n in enumerate(self.names)})

    def holds(self, name: str) -> bool:
        """Whether coordinate `name` is among them: a population the data do not hold has none."""
        return name in self._index

    def column(self, name: str) -> Float[np.ndarray, "D"]:
        if name not in self._index:
            raise ValueError(f"no coordinate {name!r}")
        return self.draws[:, self._index[name]]


#: A batch's draws of N(0, 1), one array per key, the same array however often a key is asked for.
Normals = Callable[[tuple[object, ...]], np.ndarray]


@runtime_checkable
class InstrumentSpreads(Protocol):
    """The prior over every instrument's four random-effect spreads, as a Strategy chosen once where the caller is
    configured: it builds the treatment that claims them, and draws a new instrument's."""

    def treatment(self, instruments: tuple[Mapping[str, str], ...]) -> Treatment:
        """The treatment over every instrument's spreads (`instrument_spread`), given each instrument's resolved levels
        (`InstrumentDecomposition.resolved`)."""
        ...

    @property
    def start_spread(self) -> float:
        """Where an instrument's spreads start: what a fit holds for an instrument it has not seen."""
        ...

    def new_member(self, levels: Mapping[str, str], *, name: Hashable, coordinates: Coordinates,
                   normal: Normals) -> Float[np.ndarray, "D 4"]:
        """A new instrument's four spreads (`TERMS`' order) under each of the posterior's draws, given its resolved
        `levels`, the treatments' `coordinates` and the batch's `normal` draws (an instrument's own keyed by `name`)."""
        ...

    def record(self) -> dict[str, object]: ...


@dataclass(frozen=True, kw_only=True)
class PenalizedComplexitySpreads(Recordable, namespace="epistemetry"):
    """Independent exponential priors on the spreads at `rate` (`models.spread_priors.PenalizedComplexity`); its
    mode is zero, so a term is off unless the data demand it. At the rate that makes P(spread > 1) = 0.05 it is
    `epistemetry.stats.priors.PC_RATE`."""

    rate: float
    floor: float
    cap: float
    start_spread: float

    def treatment(self, instruments: tuple[Mapping[str, str], ...]) -> Treatment:
        return PenalizedComplexity(spreads=tuple(instrument_spread(g, s) for g in range(len(_TERM_FACTORS))
                                                 for s in range(len(instruments))),
                                   rate=self.rate, floor=self.floor, cap=self.cap, start_spread=self.start_spread)

    def new_member(self, levels: Mapping[str, str], *, name: Hashable, coordinates: Coordinates,
                   normal: Normals) -> Float[np.ndarray, "D 4"]:
        """Each from its exponential prior, by inversion: -log Phi(Z) / rate."""
        return np.column_stack([-log_ndtr(normal(("spread", name, t))) / self.rate for t in _TERM_FACTORS])


@dataclass(frozen=True, kw_only=True)
class PooledSpreads(Recordable, namespace="epistemetry"):
    """Each term's log spreads drawn from a population whose mean and scale are learned
    (`models.spread_priors.Pooled`), so an instrument with little data has a spread like its peers'. Each term is
    pooled separately, and within a term each group of instruments sharing their levels of the attributes `by` (`()`:
    one population per term over every instrument; `("judge",)`: one per term and judge). A group is named by its term
    and levels (`group`). A weakly informative choice is mean log 0.25, mean_sd 1.5 and scale 1."""

    by: tuple[str, ...]
    mean: float
    mean_sd: float
    scale: float
    start_spread: float
    start_scale: float

    def __post_init__(self) -> None:
        twice = _twice(self.by)
        if twice:
            raise ValueError(f"the pooled spreads group by {twice} twice")

    def group(self, term: str, levels: Mapping[str, str]) -> str:
        """The name of the population term `term`'s spread is drawn from for an instrument with resolved `levels`:
        `u` with no grouping, `u[judge=j0]` by a judge."""
        missing = [a for a in self.by if a not in levels]
        if missing:
            raise ValueError(f"the pooled spreads group by {missing}, which the instruments do not declare")
        return term if not self.by else f"{term}[{', '.join(f'{a}={levels[a]}' for a in self.by)}]"

    def treatment(self, instruments: tuple[Mapping[str, str], ...]) -> Treatment:
        groups: dict[str, list[str]] = {}
        for g, t in enumerate(_TERM_FACTORS):
            for s, levels in enumerate(instruments):
                groups.setdefault(self.group(t, levels), []).append(instrument_spread(g, s))
        return Pooled(groups=tuple(SpreadGroup(name=k, spreads=tuple(v)) for k, v in groups.items()), mean=self.mean,
                      mean_sd=self.mean_sd, scale=self.scale, start_spread=self.start_spread,
                      start_scale=self.start_scale)

    def new_member(self, levels: Mapping[str, str], *, name: Hashable, coordinates: Coordinates,
                   normal: Normals) -> Float[np.ndarray, "D 4"]:
        """exp(m_g + s_g eps) at each draw's coordinates of the instrument's group g; for a group the data do not
        hold (a new judge's), m_g and s_g drawn from their hyperprior first, once per group in a batch."""
        out = []
        for t in _TERM_FACTORS:
            group = self.group(t, levels)
            mean, scale = Pooled.mean_coordinate(group), Pooled.scale_coordinate(group)
            if coordinates.holds(mean):
                m, s = coordinates.column(mean), np.exp(coordinates.column(scale))
            else:
                m = self.mean + self.mean_sd * normal(("pooled mean", group))
                s = self.scale * np.abs(normal(("pooled scale", group)))
            out.append(np.exp(m + s * normal(("spread", name, t))))
        return np.column_stack(out)


@dataclass(frozen=True, kw_only=True)
class QualityPrior(Recordable, namespace="epistemetry"):
    """The quality's spreads under one prior (`models.spread_priors.JointDivision`): the total W, Gamma(2) with mode
    `total_mode`, divided among the residual and the factors; each spread within [floor, cap]."""

    total_mode: float
    floor: float
    cap: float
    start_total: float

    def treatment(self, factors: tuple[str, ...]) -> JointDivision:
        return JointDivision(total=TOTAL, residual=RESIDUAL, factors=tuple(factor_spread(f) for f in factors),
                             total_mode=self.total_mode, floor=self.floor, cap=self.cap, start_total=self.start_total)


@dataclass(frozen=True, kw_only=True)
class InstrumentPriors(Recordable, namespace="epistemetry"):
    """The instrument terms' priors (`InstrumentDecomposition`): every `Fixed` term's sd (on the logit scale), and
    every `Learned` term's spread exponential at `rate`, in a mode fit within [floor, cap] and starting at
    `start_spread` (`models.spread_priors.PenalizedComplexity`). Every number is stated, under a decomposition with no
    learned term too, as `QualityPrior` is with no factors."""

    bias_sd: float
    rate: float
    floor: float
    cap: float
    start_spread: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.bias_sd) and self.bias_sd > 0.0):
            raise ValueError(f"bias_sd must be positive and finite, got {self.bias_sd}")
        self.treatment(())                       # the rest checked as the treatment checks them

    def treatment(self, spreads: tuple[str, ...]) -> PenalizedComplexity:
        return PenalizedComplexity(spreads=spreads, rate=self.rate, floor=self.floor, cap=self.cap,
                                   start_spread=self.start_spread)


@dataclass(frozen=True, kw_only=True)
class Priors(Recordable, namespace="epistemetry"):
    """Every prior the model holds: the instrument terms', the quality's spreads' and the instruments' four spreads'.
    Each changes a fit where the data are thin, so the caller states each where it is configured."""

    instruments: InstrumentPriors
    quality: QualityPrior
    spreads: InstrumentSpreads


# -- the model over one store -----------------------------------------------------------------------------------------

def _per_instrument_spread(term: int, *, n_inst: int) -> GroupedSpread:
    """A term's spread, one for each of `n_inst` instruments."""
    return GroupedSpread(by=_INSTRUMENT, names=tuple((str(s), instrument_spread(term, s)) for s in range(n_inst)))


def _sides(instruments: InstrumentDecomposition) -> tuple[tuple[InstrumentTerm, _Side], ...]:
    """Each instrument term with the side it adds to: the order advantage's, then the affinity bonus's, then each
    slope's."""
    return (*((t, _ORDER) for t in instruments.order), *((t, _AFFINE) for t in instruments.affinity),
            *((t, sl.side) for sl in instruments.slopes for t in sl.terms))


def declarations(decomposition: Decomposition, instruments: InstrumentDecomposition, *,
                 bias_sd: float) -> Declarations:
    """The model's terms as declarations, over `decomposition` and `instruments` (leveled by index)."""
    item = Part(attribute=_ITEM, kernel=Identity())
    instrument = Part(attribute=_INSTRUMENT, kernel=Identity())
    pair = Part(attribute=_PAIR, kernel=Identity())
    per_instrument = functools.partial(_per_instrument_spread, n_inst=len(instruments.levels))
    quality = tuple(f.declared() for f in decomposition.factors)
    sides = _sides(instruments)
    return Declarations(
        attributes=(Categorical(name=_ITEM, absent=NotApplicable()), *decomposition.attributes,
                    Categorical(name=_INSTRUMENT, absent=NotApplicable()), *instruments.attributes,
                    Categorical(name=_PAIR, absent=NotApplicable())),
        implications=(*decomposition.implications, *instruments.implications),
        nestings=(*decomposition.nestings, *instruments.nestings),
        factors=(
            Composed(factor=Factor(name=_EPSILON, parts=(item,), spread=SpreadName(name=RESIDUAL), centering=Raw()),
                     reads=_CONTRAST),
            *quality,
            Composed(factor=Factor(name="u", parts=(item, instrument), spread=per_instrument(0), centering=Raw()),
                     reads=_CONTRAST),
            Composed(factor=Factor(name="v", parts=(item, instrument), spread=per_instrument(1), centering=Raw()),
                     reads=(Read(of=FIRST, weight=Constant(value=1.0)),)),
            Composed(factor=Factor(name="w", parts=(pair, instrument), spread=per_instrument(2), centering=Raw()),
                     reads=(Read(of=Itself(), weight=ByCovariate(name=_ORIENTATION)),)),
            Factor(name="z", parts=(pair, instrument), spread=per_instrument(3), centering=Raw()),
            *(f for t, side in sides for f in t.effect.factors(t, side)),
        ),
        fixed=(*(e for t, side in sides for e in t.effect.fixed(t, side, bias_sd=bias_sd)),
               *(FixedEffect(name=slope_effect(sl.covariate), columns=Covariate(name=sl.side.covariate),
                             prior=Normal(sd=sl.sd)) for sl in instruments.slopes)),
        covariates=(_ORIENTATION, _AFFINITY, *(sl.side.covariate for sl in instruments.slopes)))


def _by_item_instrument(columns: Mapping[tuple[str, ...], int]) -> dict[tuple[int, int], int]:
    """An (item, instrument) term's columns, keyed by the two indices."""
    return {(int(t), int(s)): col for (t, s), col in columns.items()}


def _by_pair(columns: Mapping[tuple[str, ...], int]) -> dict[tuple[int, int, int], int]:
    """A (pair, instrument) term's columns, keyed by the pair's lower and higher item and the instrument."""
    out = {}
    for (p, s), col in columns.items():
        lo, hi = (int(x) for x in p.split("|"))
        out[(lo, hi, int(s))] = col
    return out


def _pair_label(a: int, b: int) -> str:
    return f"{min(a, b)}|{max(a, b)}"


def observations(data: ComparisonData[Hashable, Hashable]) -> list[Composite]:
    """Each comparison as a composite observation: its instrument, the instrument's recorded levels and the pair, the
    orientation and affinity, and its two members' items and recorded levels."""
    levels = data.decomposition.levels
    instruments = data.instrument_decomposition.levels
    x = [(sl.side.covariate, data.decomposition.covariate(sl.covariate).values)
         for sl in data.instrument_decomposition.slopes]
    return [Composite(levels={_INSTRUMENT: str(c.instrument), **instruments[c.instrument],
                              _PAIR: _pair_label(c.first, c.second)},
                      covariates={_ORIENTATION: 1.0 if c.first < c.second else -1.0,
                                  _AFFINITY: c.first_affine - c.second_affine,
                                  **{name: v[c.first] - v[c.second] for name, v in x}},
                      members={FIRST.name: {_ITEM: str(c.first), **levels[c.first]},
                               SECOND.name: {_ITEM: str(c.second), **levels[c.second]}})
            for c in data.comparisons]


def _instrument_columns(terms: tuple[KeptTerm, ...], instruments: InstrumentDecomposition,
                        held: tuple[Mapping[str, str], ...]) -> tuple[tuple[int, ...], ...]:
    """Each held instrument's columns of `terms`: its level's of each term that applies to it."""
    out = []
    for r in held:
        levels = [instruments.level_of(k.term, r) for k in terms]
        out.append(tuple(k.columns[lv] for k, lv in zip(terms, levels, strict=True) if lv is not None))
    return tuple(out)


@dataclass(frozen=True, eq=False, kw_only=True)
class BradleyTerry:
    """The model over one store: the latent model its declarations compile to, the priors it was stated with, and
    where each labeled effect sits among the latent columns, by item and instrument index. Read by label, never by
    block offset: a column's place is the compiled design's business."""

    latent: LatentModel
    priors: Priors
    factors: tuple[str, ...]                               #: the quality factors the design kept, in order
    #: Every quality factor that reads columns, by declared name: the kept factor it reads, its own or the one it was
    #: merged into (`models.lgm`), which is the residual `epsilon` where it splits the items as they split themselves.
    kept_as: Mapping[str, str]
    structure: Structure                                   #: the whole design's, the model's own terms included
    epsilon: Int[np.ndarray, "items"]                      #: each item's residual
    #: Each factor of `kept_as`' levels, by its own label: a merged factor's labels read its kept factor's columns.
    levels: Mapping[str, Mapping[str, int]]
    item_levels: tuple[tuple[int, ...], ...]               #: each item's level of each kept factor
    #: Each instrument's order advantage, the sum of these columns: its level's of each order term it reads.
    alpha: tuple[tuple[int, ...], ...]
    gamma: tuple[tuple[int, ...], ...]                     #: each instrument's affinity bonus, likewise
    #: The order advantage's terms an instrument's sum reads: each fixed one, and each learned one the design kept as
    #: itself (a merged one's columns are its kept term's; a left-out one adds nothing).
    order_terms: tuple[KeptTerm, ...]
    affinity_terms: tuple[KeptTerm, ...]                   #: the affinity bonus's, likewise
    slopes: tuple[KeptSlope, ...]                          #: each declared slope, in the decomposition's order
    #: Every instrument term that reads columns, by declared name: its levels' columns by label (`InstrumentDecomposition
    #: .level_of`), a merged one's reading its kept term's.
    term_levels: Mapping[str, Mapping[str, int]]
    #: Every learned instrument term that reads columns, by declared name: the spread it reads, its kept term's.
    term_spreads: Mapping[str, str]
    rated: frozenset[tuple[int, int]]                      #: (item, instrument): every item each instrument rated
    #: The terms (indices into `TERMS`) the design left out by its drop rule (`models.lgm`), as separating nothing:
    #: with one instrument u reads the residual's rows, and a term at one level (every comparison showing one item
    #: first, or comparing one pair) is the order advantage's. A left-out term's effects are zero, as at spread zero,
    #: and it has no spreads in the latent model.
    left_out: frozenset[int]
    u: Mapping[tuple[int, int], int]                       #: (item, instrument), every item it rated
    v: Mapping[tuple[int, int], int]                       #: (item, instrument), every item it showed first
    w: Mapping[tuple[int, int, int], int]                  #: (lo, hi, instrument), every pair it compared
    z: Mapping[tuple[int, int, int], int]
    instrument: Int[np.ndarray, "comparisons"]             #: each comparison's instrument
    affinity: Float[np.ndarray, "comparisons"]             #: each comparison's first_affine - second_affine

    @classmethod
    def of(cls, data: ComparisonData[Hashable, Hashable], priors: Priors) -> BradleyTerry:
        idec = data.instrument_decomposition
        held = idec.resolved()
        design = Design.of(declarations(data.decomposition, idec, bias_sd=priors.instruments.bias_sd),
                           observations(data))
        quality = {f.name for f in data.decomposition.factors}
        kept = tuple(f.name for f in design.factors if f.name in quality)
        treatments = Treatments(treatments=(priors.quality.treatment(kept), priors.spreads.treatment(held),
                                            priors.instruments.treatment(idec.spreads)))
        latent = LatentModel.of(design=design, likelihood=BernoulliContrast(
            y=np.array([c.first_won for c in data.comparisons], dtype=np.float64)), treatments=treatments)
        fixed = {label: j for j, label in enumerate(design.fixed.labels)}
        columns: dict[str, dict[tuple[str, ...], int]] = {
            f.name: {lv: latent.offsets[k] + j for j, lv in enumerate(f.levels)}
            for k, f in enumerate(design.factors)}
        # A composed factor's rows read each comparison's first item, then each one's second.
        item_of = np.array([c.first for c in data.comparisons] + [c.second for c in data.comparisons], dtype=np.int64)
        kept_as: dict[str, str] = {}
        levels: dict[str, dict[str, int]] = {}
        for k, head in enumerate(design.factors):
            for g in (head, *head.merged):
                if g.name not in quality:
                    continue
                kept_as[g.name] = head.name
                on = np.flatnonzero(g.level_of >= 0)
                levels[g.name] = {g.label(int(a)): latent.offsets[k] + int(b)
                                  for a, b in zip(g.level_of[on], head.level_of[on], strict=True)}
        item_levels: list[list[int]] = [[] for _ in data.items]
        for name in kept:
            head = design.factor(name)
            at = dict(zip(item_of.tolist(), head.level_of.tolist(), strict=True))
            for t in range(len(data.items)):
                item_levels[t].append(levels[name][head.label(at[t])])
        compiled = _Compiled(design=design, latent=latent, fixed=MappingProxyType(fixed), instruments=idec, held=held,
                             bias_sd=priors.instruments.bias_sd,
                             learned=frozenset(t.name for t in idec.terms if t.effect.spreads(t)))
        reads = {t.name: t.effect.read(t, side, compiled) for t, side in _sides(idec)}
        term_levels = {name: r.levels for name, r in reads.items() if r.levels is not None}
        term_spreads = {name: r.spread for name, r in reads.items() if r.spread is not None}
        order = tuple(kt for t in idec.order if (kt := reads[t.name].kept) is not None)
        affine = tuple(kt for t in idec.affinity if (kt := reads[t.name].kept) is not None)
        slopes = []
        for sl in idec.slopes:
            label = f"{slope_effect(sl.covariate)}[{sl.side.covariate}]"
            if label not in fixed:
                raise ValueError(f"the design holds no column for the common slope on {sl.covariate!r}")
            kept_terms = tuple(kt for t in sl.terms if (kt := reads[t.name].kept) is not None)
            slopes.append(KeptSlope(slope=sl, common=fixed[label], terms=kept_terms,
                                    instruments=_instrument_columns(kept_terms, idec, held),
                                    values=np.array(data.decomposition.covariate(sl.covariate).values,
                                                    dtype=np.float64)))
        left_out = frozenset(g for g, name in enumerate(_TERM_FACTORS) if name not in columns)
        return cls(
            latent=latent, priors=priors, factors=kept, kept_as=MappingProxyType(kept_as), structure=design.structure,
            epsilon=np.array([columns[_EPSILON][(str(t),)] for t in range(len(data.items))], dtype=np.int64),
            levels=MappingProxyType({f: MappingProxyType(m) for f, m in levels.items()}),
            item_levels=tuple(tuple(r) for r in item_levels),
            alpha=_instrument_columns(order, idec, held), gamma=_instrument_columns(affine, idec, held),
            order_terms=order, affinity_terms=affine, slopes=tuple(slopes), term_levels=MappingProxyType(term_levels),
            term_spreads=MappingProxyType(term_spreads),
            rated=frozenset((t, c.instrument) for c in data.comparisons for t in (c.first, c.second)),
            left_out=left_out,
            u=MappingProxyType(_by_item_instrument(columns.get("u", {}))),
            v=MappingProxyType(_by_item_instrument(columns.get("v", {}))),
            w=MappingProxyType(_by_pair(columns.get("w", {}))), z=MappingProxyType(_by_pair(columns.get("z", {}))),
            instrument=np.array([c.instrument for c in data.comparisons], dtype=np.int64),
            affinity=np.array([c.first_affine - c.second_affine for c in data.comparisons], dtype=np.float64))

    def spread_index(self, name: str) -> int:
        return self.latent.spreads.index(name)

    def factor_spread(self, factor: str) -> str:
        """The spread quality factor `factor` reads, by any of its names: its kept factor's, or the residual's."""
        if factor not in self.kept_as:
            raise ValueError(f"no quality factor {factor!r} reads columns here; kept: {self.factors}, left out: "
                             f"{self.structure.left_out}")
        kept = self.kept_as[factor]
        return RESIDUAL if kept == _EPSILON else factor_spread(kept)

    def term_columns(self, term: str) -> Mapping[str, int]:
        """Instrument term `term`'s levels' columns by label, by any of its names."""
        if term not in self.term_levels:
            raise ValueError(f"no instrument term {term!r} reads columns here; reading: {sorted(self.term_levels)}, "
                             f"left out: {self.structure.left_out}")
        return self.term_levels[term]

    def term_spread(self, term: str) -> str:
        """The spread learned instrument term `term` reads, by any of its names: its kept term's."""
        if term not in self.term_spreads:
            raise ValueError(f"no learned instrument term {term!r} reads columns here; learned and reading: "
                             f"{sorted(self.term_spreads)}")
        return self.term_spreads[term]

    def offset(self, t: int, i: int) -> int | None:
        """u_ti's column; None where the design left u out. Raises if instrument i did not rate item t."""
        if (t, i) not in self.rated:
            raise ValueError(f"instrument {i} did not rate item {t}")
        return None if 0 in self.left_out else self.u[(t, i)]

    def rated_by(self, i: int) -> tuple[int, ...]:
        """The items instrument i rated, in index order."""
        return tuple(sorted(t for (t, s) in self.rated if s == i))

    def quality_columns(self, t: int) -> tuple[int, ...]:
        """The columns item t's quality is the sum of: its residual, then its level of each kept factor."""
        return (int(self.epsilon[t]), *self.item_levels[t])


# -- readouts ---------------------------------------------------------------------------------------------------------

class Estimate(NamedTuple):
    """A value and its 95% interval."""

    value: float
    lo: float
    hi: float


class Spread(NamedTuple):
    """A spread and its 95% interval."""

    value: float
    lo: float
    hi: float


class Spreads(NamedTuple):
    """An instrument's random-effect spreads; None for a term the design left out (`BradleyTerry.left_out`), which is
    not in the model and so has no spread to report."""

    quality_offset: Spread | None
    order_sensitivity: Spread | None
    intransitivity: Spread | None
    pair_order: Spread | None


#: The random-effect terms, in the order of `PairwiseFit.spreads`' rows and of `Spreads`' fields.
TERMS: tuple[str, ...] = Spreads._fields


class InstrumentTerms(NamedTuple):
    order_advantage: Estimate
    affinity_bonus: Estimate | None    #: None: it never compared an affine item with a non-affine one
    spreads: Spreads


def expected_win(mean: float, variance: float) -> float:
    """E[expit(mean + sd Z)], Z ~ N(0, 1) and sd^2 = `variance`, by Gauss-Hermite quadrature (`GAUSS_HERMITE_NODES`)."""
    x = mean + math.sqrt(2.0 * variance) * _NODES
    return float(_WEIGHTS @ expit(x)) / math.sqrt(math.pi)


@dataclass(frozen=True, eq=False, kw_only=True)
class CenteredCurvature:
    """The curvature of the centered effects M D x at the mode, with D each column's scale (its spread; 1 for a fixed
    column), M the centering map (`models.laplace.Centering`) and H the latent field's (`models.laplace.Curvature`):
    their covariance is M D H^-1 D M^T, which `solve`, `leverages` and `inverse_diagonal` read."""

    curvature: Curvature
    scale: Float[np.ndarray, "n"]
    centering: Centering

    def solve(self, rhs: Float[np.ndarray, "n *k"]) -> Float[np.ndarray, "n *k"]:
        """M D H^-1 D M^T rhs."""
        d = self.scale.reshape(-1, *([1] * (rhs.ndim - 1)))
        return self.centering.times(d * self.curvature.solve(d * self.centering.transpose(rhs)))

    def leverages(self, rows: sp.csr_matrix) -> Float[np.ndarray, "m"]:
        """x M D H^-1 D M^T x^T for each row x."""
        return self.curvature.leverages(sp.csr_matrix(rows @ (self.centering.matrix @ sp.diags(self.scale))))

    @cached_property
    def inverse_diagonal(self) -> Float[np.ndarray, "n"]:
        """The covariance's diagonal: scale^2 times H^-1's on an identity column, and on an orthogonal factor's
        columns C exactly, M_C D_C (H^-1)_CC D_C M_C."""
        out = np.asarray(self.scale ** 2 * self.curvature.inverse_diagonal)
        for cols in self.centering.blocks:
            unit = np.zeros((len(self.scale), len(cols)))
            unit[cols, np.arange(len(cols))] = 1.0
            d = self.scale[cols]
            inner = d[:, None] * self.curvature.solve(unit)[cols] * d[None, :]
            pi = self.centering.matrix[cols][:, cols].toarray()
            out[cols] = np.einsum("ij,jk,ik->i", pi, inner, pi)
        return out


class _Linear(NamedTuple):
    """A linear predictor at the mode: the effects with columns at their values, the rest a Gaussian's variance."""

    mean: float
    variance: float


@dataclass(frozen=True, eq=False, kw_only=True)
class PairwiseFit(Generic[Item, Instrument]):
    """The fit at the most plausible spreads: the centered effects at the mode (`theta`), their curvature, and the
    spreads, read by label."""

    data: ComparisonData[Item, Instrument]
    model: BradleyTerry
    sigma: Float[np.ndarray, "s"]               #: the spreads, in `model.latent.spreads`' order
    mode: Mode
    evaluations: int                            #: of the Laplace evidence, by L-BFGS-B

    @cached_property
    def scale(self) -> Float[np.ndarray, "n"]:
        return self.model.latent.scale(self.sigma)

    @cached_property
    def theta(self) -> Float[np.ndarray, "n"]:
        """The centered effects at the mode, in the latent model's columns."""
        return self.model.latent.effects(self.sigma, self.mode.latent)

    @cached_property
    def curvature(self) -> CenteredCurvature:
        return CenteredCurvature(curvature=self.mode.curvature, scale=self.scale, centering=self.model.latent.centering)

    @cached_property
    def _item_index(self) -> Mapping[Item, int]:
        return MappingProxyType({t: k for k, t in enumerate(self.data.items)})

    def spread(self, name: str) -> float:
        return float(self.sigma[self.model.spread_index(name)])

    def _spread_array(self, name: str) -> np.ndarray:
        return np.asarray(self.spread(name))

    @property
    def residual(self) -> float:
        return self.spread(RESIDUAL)

    @property
    def total(self) -> float:
        """W: the quality's spreads' root sum of squares."""
        return math.sqrt(self.residual ** 2 + sum(self.factor(f) ** 2 for f in self.model.factors))

    def factor(self, name: str) -> float:
        """A quality factor's spread, by any of its names (`BradleyTerry.factor_spread`)."""
        return self.spread(self.model.factor_spread(name))

    def term_effects(self, term: str) -> dict[str, float]:
        """An instrument term's level effects at the mode, by label, by any of its names."""
        return {label: float(self.theta[col]) for label, col in self.model.term_columns(term).items()}

    def term_spread(self, term: str) -> float:
        """A learned instrument term's spread at the mode, by any of its names (`BradleyTerry.term_spread`)."""
        return self.spread(self.model.term_spread(term))

    def new_level_sd(self, term: KeptTerm) -> float:
        """The sd a level of `term` the data do not hold is drawn at: a fixed term's stated sd, a learned one's spread
        at the mode."""
        return float(term.new_level.sd_of(self._spread_array))

    @cached_property
    def spreads(self) -> Float[np.ndarray, "4 S"]:
        """(len(TERMS), instruments); 0 for a term the design left out (`BradleyTerry.left_out`)."""
        n_inst = len(self.data.instruments)
        return np.array([[0.0 if g in self.model.left_out else self.spread(instrument_spread(g, s))
                          for s in range(n_inst)] for g in range(len(TERMS))])

    def order_advantage(self, i: int) -> float:
        """Instrument i's order advantage at the mode: its order terms' sum."""
        return float(sum(self.theta[c] for c in self.model.alpha[i]))

    def affinity_bonus(self, i: int) -> float:
        """Instrument i's affinity bonus at the mode: its affinity terms' sum."""
        return float(sum(self.theta[c] for c in self.model.gamma[i]))

    def kept_slope(self, covariate: str) -> KeptSlope:
        """The slope on item covariate `covariate`; raises if none is declared."""
        for k in self.model.slopes:
            if k.slope.covariate == covariate:
                return k
        raise ValueError(f"no slope on {covariate!r}; declared: {[k.slope.covariate for k in self.model.slopes]}")

    def slope(self, i: int, covariate: str) -> float:
        """Instrument i's slope on item covariate `covariate` at the mode: the common slope plus its terms."""
        return float(sum(self.theta[c] for c in self.kept_slope(covariate).columns(i)))

    def index(self, instrument: Instrument) -> int:
        return self.data.instruments.index(instrument)

    def count(self, i: int) -> int:
        """How many comparisons instrument i made."""
        return int(np.count_nonzero(self.model.instrument == i))

    def rated(self, i: int) -> tuple[Item, ...]:
        """Every item instrument i rated: its reference set, in item order."""
        return tuple(self.data.items[t] for t in self.model.rated_by(i))

    def quality(self, t: int) -> float:
        """Item t's quality at the mode: its residual plus its levels' effects."""
        return float(sum(self.theta[c] for c in self.model.quality_columns(t)))

    def _new_side(self, terms: tuple[KeptTerm, ...], levels: Mapping[str, str]) -> _Linear:
        """A new instrument's order advantage or affinity bonus, term by term: a level the data hold at its value, a
        new one N(0, sd^2) at its term's sd (`new_level_sd`)."""
        mean, variance = 0.0, 0.0
        for k in terms:
            label = self.data.instrument_decomposition.level_of(k.term, levels)
            if label is None:
                continue
            col = k.columns.get(label)          # an open set: a level the data do not hold has no column
            if col is None:
                variance += self.new_level_sd(k) ** 2
            else:
                mean += float(self.theta[col])
        return _Linear(mean=mean, variance=variance)

    def _linear(self, c: Candidate[Item, Instrument], new: Mapping[Instrument, Mapping[str, str]],
                covariates: Mapping[Item, Mapping[str, float]]) -> _Linear:
        """The candidate's linear predictor at the mode: every effect with a column at its value, every other one
        N(0, its prior variance at the mode's spreads), together one Gaussian. An item the data do not hold reads its
        covariates' values from `covariates`."""
        m, th = self.model, self.theta
        s = None if c.instrument in new else self.data.instruments.index(c.instrument)
        aff = c.first_affine - c.second_affine
        if s is None:
            alpha = self._new_side(m.order_terms, new[c.instrument])
            gamma = self._new_side(m.affinity_terms, new[c.instrument])
            slopes = [self._new_side(k.terms, new[c.instrument]) for k in m.slopes]
            sig = np.array([0.0 if g in m.left_out else m.priors.spreads.start_spread for g in range(len(TERMS))])
        else:
            alpha = _Linear(mean=self.order_advantage(s), variance=0.0)
            gamma = _Linear(mean=self.affinity_bonus(s), variance=0.0)
            slopes = [_Linear(mean=float(sum(th[col] for col in k.instruments[s])), variance=0.0) for k in m.slopes]
            sig = self.spreads[:, s]
        mean = alpha.mean + gamma.mean * aff
        variance = alpha.variance + gamma.variance * aff ** 2
        for k, side in zip(m.slopes, slopes, strict=True):
            d = difference(k, self._item_index, covariates, c.first, c.second)
            mean += (float(th[k.common]) + side.mean) * d
            variance += side.variance * d ** 2
        ti, tj = self._item_index.get(c.first), self._item_index.get(c.second)    # open: an unseen item
        for t, sign in ((ti, 1.0), (tj, -1.0)):
            if t is None:
                variance += self.total ** 2
            else:
                mean += sign * self.quality(t)
            col = None if t is None or s is None else m.u.get((t, s))     # open: an item it never rated has none
            if col is None:
                variance += float(sig[0]) ** 2
            else:
                mean += sign * float(th[col])
        col = None if ti is None or s is None else m.v.get((ti, s))       # open: an item it never showed first
        if col is None:
            variance += float(sig[1]) ** 2
        else:
            mean += float(th[col])
        pair: float | None = None
        if ti is not None and tj is not None and s is not None:
            lo, hi = min(ti, tj), max(ti, tj)
            kw, kz = m.w.get((lo, hi, s)), m.z.get((lo, hi, s))          # open: a pair it never compared
            if kw is not None and kz is not None:
                pair = (1.0 if ti == lo else -1.0) * float(th[kw]) + float(th[kz])
        if pair is None:
            variance += float(sig[2]) ** 2 + float(sig[3]) ** 2
        else:
            mean += pair
        return _Linear(mean=mean, variance=variance)

    @one_blas_thread
    def predict(self, candidates: Sequence[Candidate[Item, Instrument]], *,
                new: Mapping[Instrument, Mapping[str, str]],
                covariates: Mapping[Item, Mapping[str, float]]) -> Float[np.ndarray, "c"]:
        """P(the first item wins) for each candidate at the mode. Every effect with a column is at its value; every
        other one -- a new instrument's terms (`new`, each declared instrument's levels, resolved through the
        decomposition) and its spreads at the instruments' prior's `start_spread`, an unseen item's quality at the
        total W, an item under an instrument that never rated it, an uncompared pair -- is integrated over its prior
        at the mode's spreads: together they are one Gaussian, and E[expit(eta)] is taken by Gauss-Hermite quadrature
        (`expected_win`). A candidate's instrument must be in the data or in `new`. Under a slope, an item the data do
        not hold reads its covariate's value from `covariates` (item -> covariate -> value; `{}` where no slope is
        declared or every item is held)."""
        declared = declared_new(self.data, new)
        check_candidates(self.data, candidates, declared)
        out = np.empty(len(candidates))
        for n, c in enumerate(candidates):
            eta = self._linear(c, declared, covariates)
            out[n] = expected_win(eta.mean, eta.variance)
        return out

    def win_probability(self, i: int, a: Item, b: Item) -> float:
        """P(a beats b) under instrument i: `predict`'s two presentation orders averaged, with no affinity, so a pair
        the instrument never compared, or an item it never showed first, is integrated over its prior. Its slopes are
        in it, as `predict` reads them: this is the verdict's probability, not the quality's."""
        s = self.data.instruments[i]
        p = self.predict([Candidate(instrument=s, first=a, second=b, first_affine=0.0, second_affine=0.0),
                          Candidate(instrument=s, first=b, second=a, first_affine=0.0, second_affine=0.0)], new={},
                         covariates={})
        return 0.5 * (float(p[0]) + 1.0 - float(p[1]))


@one_blas_thread
def fit(data: ComparisonData[Item, Instrument], *, priors: Priors,
        fitting: Fitting) -> PairwiseFit[Item, Instrument]:
    """The mode at the spreads that maximize the Laplace evidence plus their prior (`models.laplace.fit`), from the
    treatments' start and the latent field at zero. Deterministic: a function of `data`, whose comparisons
    `ComparisonData.of` sorts, and the settings. A spread at its floor is a local optimum of the penalized evidence
    -- near zero the likelihood gains in proportion to the spread squared while a penalized-complexity prior costs its
    rate times the spread -- so a fit always starts cold: a warm chain can keep a spread at its floor that a cold fit
    puts well above it, at much better evidence. Between cold fits, `refit_parameters` holds the
    spreads."""
    model = BradleyTerry.of(data, priors)
    lf = laplace_fit(model.latent, newton=fitting.newton, optimizer=fitting.optimizer,
                     elimination=fitting.elimination, start=model.latent.zeros())
    return PairwiseFit(data=data, model=model, sigma=lf.sigma, mode=lf.mode, evaluations=lf.evaluations)


@one_blas_thread
def refit_parameters(data: ComparisonData[Item, Instrument], held: PairwiseFit[Item, Instrument], *,
                     fitting: Fitting) -> PairwiseFit[Item, Instrument]:
    """The mode and its curvature on `data` at `held`'s spreads, for choosing comparisons between cold fits: exact
    given those spreads, which it does not re-estimate, under `held`'s priors. The quality's spreads are held whole,
    so `data` must have `held`'s factors, and the instrument terms must be declared as `held`'s were. Each
    instrument's spreads are its own in `held`, looked up by label; an instrument `held` never saw begins at the
    instrument spreads' stated start, as a cold fit does. A learned instrument term's spread is `held`'s where `held`
    read it, and begins at the instrument terms' stated start where it did not (one instrument has no deviation to
    learn, two do). No outer evaluations."""
    if data.decomposition.declared != held.data.decomposition.declared:
        raise ValueError("refit_parameters holds the factors' spreads, so the decomposition must be declared as the "
                         "held fit's was")
    if data.instrument_decomposition.declared != held.data.instrument_decomposition.declared:
        raise ValueError("refit_parameters holds the instrument terms' spreads, so the instrument decomposition must "
                         "be declared as the held fit's was")
    model = BradleyTerry.of(data, held.model.priors)
    if model.kept_as != held.model.kept_as:
        raise ValueError(f"the design keeps quality factors {dict(model.kept_as)}, the held fit kept "
                         f"{dict(held.model.kept_as)}")
    spreads = {RESIDUAL: held.residual, **{factor_spread(f): held.factor(f) for f in model.factors}}
    for name, spread in model.term_spreads.items():
        if spread == term_spread(name):          # a kept term: one merged into another names its spread
            spreads[spread] = (held.term_spread(name) if name in held.model.term_spreads
                               else held.model.priors.instruments.start_spread)
    old = {label: j for j, label in enumerate(held.data.instruments)}
    for s, label in enumerate(data.instruments):
        j = old.get(label)          # an open set: a new instrument has no spreads in `held`
        for g in range(len(TERMS)):
            if g not in model.left_out:
                spreads[instrument_spread(g, s)] = (held.model.priors.spreads.start_spread if j is None
                                                    else float(held.spreads[g, j]))
    latent = model.latent
    sigma = latent.named(spreads)
    m = latent.mode(sigma, start=latent.zeros(), newton=fitting.newton, blocks=latent.blocks(fitting.elimination))
    return PairwiseFit(data=data, model=model, sigma=sigma, mode=m, evaluations=0)
