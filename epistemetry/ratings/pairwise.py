"""The joint pairwise model: one fit over every comparison a panel of instruments made, stated as declarations of the
latent-model grammar (`epistemetry.models`) and fitted by its Strategies.

docs/superpowers/specs/2026-09-25-pairwise-priors-checks-design.md §1 is the model's account; the latent-model spec
(2026-10-15) §8 and step 3's plan (2026-11-04, D1 and D6) are how it is stated now. It was ported from the prototype
a consumer wrote for its joint rating model, with its items renamed items and its own-family bonus renamed
affinity. consumer keeps its match-log adapter and what an instrument is; a consumer will use the same model with
questions as the items.

For a comparison by instrument s with item a shown first against item b, the log-odds that a wins is

    eta = (q_a + u_as) - (q_b + u_bs)          quality, and this instrument's offset from it
        + alpha_s + v_as                        its order advantage, and a's own sensitivity
        + o_ab * w_abs + z_abs                  this pair's intransitivity and order effect
        + gamma_s * (aff_as - aff_bs)           the affinity bonus

    where q_t = sum_f beta_f[level_f(t)] + epsilon_t

where o_ab = +1 when a sorts before b, and -1 otherwise, so w is one number per unordered pair. An item's quality is
its factors' level effects (`Decomposition`) plus its own residual: epsilon ~ N(0, sigma_epsilon^2) and each factor's
beta_f ~ N(0, sigma_f^2); alpha, gamma ~ N(0, bias_sd^2); each random effect ~ N(0, spread^2), one spread per term per
instrument.

**As declarations** (`BradleyTerry.of`): a comparison is a `Composite` observation whose members are the item shown
first and the item shown second. epsilon, each quality factor and u read first minus second; v reads the first only;
w reads the pair's own level weighted by the orientation; z reads the pair. alpha is a fixed column per instrument and
gamma one per instrument times the affinity difference. The likelihood is `BernoulliContrast`. A level both items hold
cancels in J, as it did when the design was built by hand; `tests/data/pairwise_reference/` records that design, and
the models tests hold the compiled one to it column for column.

**Affinity** is whatever relation the consumer declares between an instrument and an item that might bias its
verdict: consumer's "the judge's own model family wrote this item", a consumer's "this grader wrote this question". The model
does not know which.

**Decisiveness is not a term.** It multiplies quality, its scale is not identified across items no two instruments
share, and on consumer's stored judgments it made the fit non-convex (deferred 2026-09-25). Without it, eta is LINEAR in
the effects: the latent mode is a convex problem and Newton's Hessian J^T W J + Q is exact.

**Every prior is stated by the caller** (`Priors`), since each changes a fit where the data are thin.
The quality's spreads share one prior (`QualityPrior`, `models.spread_priors.JointDivision`; decision 36 of consumer's
benchmark spec): the total W has a Gamma(2) prior whose mode is stated, so its density vanishes at zero and a
mode-based estimate never lands there (Chung et al., 2013), and W^2 divides among the residual and the factors.
Without that, sparse data sent the quality spread toward zero, and every interval conditional on it went with it.
Each instrument's four spreads take the prior `InstrumentSpreads` builds: penalized-complexity (exponential at a
stated rate, Simpson et al., 2017), which shrinks a term to zero -- plain Bradley-Terry -- unless the data demand it,
or pooled across instruments. On consumer's store a pair is judged about once and the pair-level likelihood is nearly
flat; without a prior the estimates sat wherever the optimizer started (prototype, 2026-09-25).

**The fit at the mode** (`fit`) maximises the Laplace evidence plus the spreads' prior over the spreads, by
L-BFGS-B with the exact gradient (`models.laplace`), the latent mode found by Newton at each evaluation. Its settings
are stated too (`Fitting`).

**This fit ranks and chooses; it states no interval.** Its spreads are plugged in at their mode, which where the data
are thin is the floor, and its curvature intervals covered x of true percentiles where the posterior's covered
y (a consumer's benchmark spec §5, decision 40). Intervals are the posterior's
(`epistemetry.ratings.posterior`).
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import functools
from functools import cached_property
from types import MappingProxyType
from typing import Generic, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

from epistemetry._shape import Float, Int
from epistemetry.models._threads import one_blas_thread
from epistemetry.models.declarations import (
    AbsentLevel, ByCovariate, Categorical, Composed, Composite, Constant, Declarations, Factor, FixedEffect,
    GroupedSpread, Implied, Itself, Member, Nesting, Normal, NotApplicable, Observation, Ordered, Orthogonal, Part,
    PerDistinct, PerLevel, PerLevelTimes, Raw, Read, ShiftedPart, Tree,
)
from epistemetry.models.declarations import Spread as SpreadName
from epistemetry.models.kernels import Identity
from epistemetry.models.laplace import Centring, Curvature, Elimination, LatentModel, Mode, Newton, Optimiser
from epistemetry.models.laplace import fit as laplace_fit
from epistemetry.models.lgm import Aliasing, Design, Structure
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.spread_priors import JointDivision, PenalizedComplexity, Pooled, Treatment, Treatments
from epistemetry.stats.records import Recordable

Z95 = 1.959963984540054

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

# The declarations' names. Items, instruments and pairs are levelled by index (a pair by its items' indices, low
# first), so a label the caller chose never has to be a string.
_ITEM, _INSTRUMENT, _PAIR = "item", "instrument", "pair"
_ORIENTATION, _AFFINITY = "orientation", "affinity"
#: A comparison's members: the item shown first, and the item shown second.
FIRST, SECOND = Member(name="first"), Member(name="second")
_CONTRAST = (Read(of=FIRST, weight=Constant(value=1.0)), Read(of=SECOND, weight=Constant(value=-1.0)))
_EPSILON = "epsilon"
#: The four random-effect factors, in the order of `TERMS`.
_TERM_FACTORS = ("u", "v", "w", "z")
#: Names a quality factor may not take: the model's own factors and attributes.
_RESERVED = frozenset({_EPSILON, *_TERM_FACTORS, _ITEM, _INSTRUMENT, _PAIR})

#: An orthogonal quality factor's weights over the rated items, each counted once however often it was compared (E10
#: amended): `Orthogonal(weights=PER_ITEM)`.
PER_ITEM = PerDistinct(attribute=_ITEM)

#: The residual's spread, and the total W the quality's spreads divide.
RESIDUAL = "residual"
TOTAL = "W"


def factor_spread(factor: str) -> str:
    """The name of a quality factor's spread."""
    return f"beta[{factor}]"


def instrument_spread(term: int, instrument: int) -> str:
    """The name of instrument `instrument`'s spread of term `term` (an index into `TERMS`)."""
    return f"{_TERM_FACTORS[term]}[{instrument}]"


class Comparison(NamedTuple):
    """One decided comparison, in indices: `first` was shown first."""

    instrument: int
    first: int
    second: int
    first_won: float
    first_affine: float     #: 1.0 when `first` is affine to the instrument
    second_affine: float


@dataclass(frozen=True, kw_only=True)
class QualityFactor:
    """One factor an item's quality decomposes over: a tuple of the item's attributes (`parts`, one for a main factor,
    several for a joint factor, which the model shrinks toward additivity), its spread `factor_spread(name)`, read as
    the first item's level minus the second's, centred as `centring` states (`Raw`, or `Orthogonal` over its
    constituents, weighted `PER_ITEM` for an average over the rated items). The model names the spread, so a caller
    cannot misname it."""

    name: str
    parts: tuple[Part | ShiftedPart, ...]
    centring: Raw | Orthogonal

    def declared(self) -> Composed:
        return Composed(factor=Factor(name=self.name, parts=self.parts, spread=SpreadName(name=factor_spread(self.name)),
                                      centring=self.centring),
                        reads=_CONTRAST)


@dataclass(frozen=True, kw_only=True)
class Decomposition:
    """What each item's quality decomposes over (a consumer's benchmark spec §5),
    q_t = sum over factors f of beta_f[level_f(t)] + epsilon_t, in the latent-model grammar (`models.declarations`):
    the attributes items record, the implications and nestings over them, the quality factors declared over them, and
    each item's recorded levels (`levels[t]`). An attribute an item does not record is at its absent rule's level, or
    implied. Factors of one structure among the compared items merge into one (`models.lgm`), under all their names.
    The model does not know what an attribute means: consumer's are a item's topic and recorded settings."""

    attributes: tuple[Categorical | Ordered, ...]
    implications: tuple[Implied | Tree, ...]
    nestings: tuple[Nesting, ...]
    factors: tuple[QualityFactor, ...]
    levels: tuple[Mapping[str, str], ...]

    def __post_init__(self) -> None:
        names = [a.name for a in self.attributes] + [f.name for f in self.factors] + [k for r in self.levels for k in r]
        reserved = sorted(_RESERVED & set(names))
        if reserved:
            raise ValueError(f"name(s) {reserved} are the model's own")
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
        """Everything but the items' levels: what two decompositions of different items share."""
        return self.attributes, self.implications, self.nestings, self.factors

    @classmethod
    def none(cls, n_items: int) -> Decomposition:
        """No factors: each item's quality is its own."""
        return cls(attributes=(), implications=(), nestings=(), factors=(),
                   levels=tuple(MappingProxyType({}) for _ in range(n_items)))

    @classmethod
    def categorical(cls, names: Sequence[str], levels: Sequence[Mapping[str, str]]) -> Decomposition:
        """Each name a categorical attribute, absent where an item does not record it, and a main factor of its own."""
        return cls(attributes=tuple(Categorical(name=n, absent=AbsentLevel()) for n in names), implications=(),
                   nestings=(),
                   factors=tuple(QualityFactor(name=n, parts=(Part(attribute=n, kernel=Identity()),), centring=Raw())
                                 for n in names),
                   levels=tuple(MappingProxyType(dict(sorted(r.items()))) for r in levels))

    def canonical(self) -> tuple[str, tuple[tuple[tuple[str, str], ...], ...]]:
        """The decomposition as plain data in a fixed order, for a digest."""
        return repr(self.declared), tuple(tuple(sorted(r.items())) for r in self.levels)


@dataclass(frozen=True, kw_only=True)
class ComparisonData(Generic[Item_co, Instrument_co]):
    """Items and instruments are opaque labels the caller chooses; a comparison refers to them by index. Every item
    and every instrument is in some comparison: one in none has nothing the model could say about it. `factors`
    declares what each item's quality decomposes over."""

    items: tuple[Item_co, ...]
    instruments: tuple[Instrument_co, ...]
    comparisons: tuple[Comparison, ...]            #: sorted
    decomposition: Decomposition

    def __post_init__(self) -> None:
        if len(self.decomposition.levels) != len(self.items):
            raise ValueError(f"the decomposition has levels for {len(self.decomposition.levels)} items, not the "
                             f"{len(self.items)} items")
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
        item's levels carried. An item none of them compares has no effect in a fit of them, and a prediction reads it
        from its prior, as an item the data have not seen (a held-out split's training data)."""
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
        d = self.decomposition
        return ComparisonData.of(
            [self.items[t] for t in items], [self.instruments[s] for s in instruments],
            [c._replace(instrument=instrument_at[c.instrument], first=item_at[c.first], second=item_at[c.second])
             for c in cs],
            replace(d, levels=tuple(d.levels[t] for t in items)))

    @classmethod
    def of(cls, items: Sequence[Item_co], instruments: Sequence[Instrument_co],
           comparisons: Iterable[Comparison],
           decomposition: Decomposition) -> ComparisonData[Item_co, Instrument_co]:
        """The comparisons sorted, so a fit is a function of the set, not the order."""
        return cls(items=tuple(items), instruments=tuple(instruments), comparisons=tuple(sorted(comparisons)),
                   decomposition=decomposition)


# -- the stated priors ------------------------------------------------------------------------------------------------

@runtime_checkable
class InstrumentSpreads(Protocol):
    """The prior over every instrument's four random-effect spreads, as a Strategy chosen once where the caller is
    configured: it builds the treatment that claims them."""

    def treatment(self, groups: tuple[tuple[str, ...], ...]) -> Treatment:
        """The treatment over the spreads, given one group per term (`TERMS`' order) of its instruments' spreads."""
        ...

    @property
    def start_spread(self) -> float:
        """Where an instrument's spreads start: what a fit holds for an instrument it has not seen."""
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

    def treatment(self, groups: tuple[tuple[str, ...], ...]) -> Treatment:
        return PenalizedComplexity(spreads=tuple(s for g in groups for s in g), rate=self.rate, floor=self.floor,
                                   cap=self.cap, start_spread=self.start_spread)


@dataclass(frozen=True, kw_only=True)
class PooledSpreads(Recordable, namespace="epistemetry"):
    """Each term's log spreads drawn from a population whose mean and scale are learned
    (`models.spread_priors.Pooled`), so an instrument with little data has a spread like its peers'. The four terms
    are pooled separately. consumer's weakly informative choice is mean log 0.25, mean_sd 1.5 and scale 1, and how
    much the answer depends on them is measured by its `research/measure_spread_prior.py`."""

    mean: float
    mean_sd: float
    scale: float
    start_spread: float
    start_scale: float

    def treatment(self, groups: tuple[tuple[str, ...], ...]) -> Treatment:
        return Pooled(groups=groups, mean=self.mean, mean_sd=self.mean_sd, scale=self.scale,
                      start_spread=self.start_spread, start_scale=self.start_scale)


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
class Priors(Recordable, namespace="epistemetry"):
    """Every prior the model holds: the order advantage's and the affinity bonus's sd (on the logit scale), the
    quality's spreads' and the instruments'. Each changes a fit where the data are thin, so the caller states each
    where it is configured."""

    bias_sd: float
    quality: QualityPrior
    spreads: InstrumentSpreads

    def __post_init__(self) -> None:
        if not (math.isfinite(self.bias_sd) and self.bias_sd > 0.0):
            raise ValueError(f"bias_sd must be positive and finite, got {self.bias_sd}")


@dataclass(frozen=True, kw_only=True)
class Fitting:
    """How the fit at the mode is found: Newton's tolerance for the latent mode, L-BFGS-B's for the spreads, and what
    the curvature eliminates (`models.laplace`). Each but the elimination moves a fit within its tolerance, so the
    caller states them; the elimination changes it only by rounding."""

    newton: Newton
    optimiser: Optimiser
    elimination: Elimination


# -- the model over one store -----------------------------------------------------------------------------------------

def _per_instrument_spread(term: int, *, n_inst: int) -> GroupedSpread:
    """A term's spread, one for each of `n_inst` instruments."""
    return GroupedSpread(by=_INSTRUMENT, names=tuple((str(s), instrument_spread(term, s)) for s in range(n_inst)))


def declarations(decomposition: Decomposition, n_inst: int, *, bias_sd: float) -> Declarations:
    """The model's terms as declarations, over `decomposition` and `n_inst` instruments (levelled by index)."""
    item = Part(attribute=_ITEM, kernel=Identity())
    instrument = Part(attribute=_INSTRUMENT, kernel=Identity())
    pair = Part(attribute=_PAIR, kernel=Identity())
    per_instrument = functools.partial(_per_instrument_spread, n_inst=n_inst)
    quality = tuple(f.declared() for f in decomposition.factors)
    return Declarations(
        attributes=(Categorical(name=_ITEM, absent=NotApplicable()), *decomposition.attributes,
                    Categorical(name=_INSTRUMENT, absent=NotApplicable()),
                    Categorical(name=_PAIR, absent=NotApplicable())),
        implications=decomposition.implications, nestings=decomposition.nestings,
        factors=(
            Composed(factor=Factor(name=_EPSILON, parts=(item,), spread=SpreadName(name=RESIDUAL), centring=Raw()),
                     reads=_CONTRAST),
            *quality,
            Composed(factor=Factor(name="u", parts=(item, instrument), spread=per_instrument(0), centring=Raw()),
                     reads=_CONTRAST),
            Composed(factor=Factor(name="v", parts=(item, instrument), spread=per_instrument(1), centring=Raw()),
                     reads=(Read(of=FIRST, weight=Constant(value=1.0)),)),
            Composed(factor=Factor(name="w", parts=(pair, instrument), spread=per_instrument(2), centring=Raw()),
                     reads=(Read(of=Itself(), weight=ByCovariate(name=_ORIENTATION)),)),
            Factor(name="z", parts=(pair, instrument), spread=per_instrument(3), centring=Raw()),
        ),
        fixed=(FixedEffect(name="alpha", columns=PerLevel(attribute=_INSTRUMENT), prior=Normal(sd=bias_sd)),
               FixedEffect(name="gamma", columns=PerLevelTimes(attribute=_INSTRUMENT, covariate=_AFFINITY),
                           prior=Normal(sd=bias_sd))),
        covariates=(_ORIENTATION, _AFFINITY))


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
    """Each comparison as a composite observation: its instrument and pair, the orientation and affinity, and its two
    members' items and recorded levels."""
    levels = data.decomposition.levels
    return [Composite(levels={_INSTRUMENT: str(c.instrument), _PAIR: _pair_label(c.first, c.second)},
                      covariates={_ORIENTATION: 1.0 if c.first < c.second else -1.0,
                                  _AFFINITY: c.first_affine - c.second_affine},
                      members={FIRST.name: {_ITEM: str(c.first), **levels[c.first]},
                               SECOND.name: {_ITEM: str(c.second), **levels[c.second]}})
            for c in data.comparisons]


@dataclass(frozen=True, eq=False, kw_only=True)
class BradleyTerry:
    """The model over one store: the latent model its declarations compile to, the priors it was stated with, and
    where each labelled effect sits among the latent columns, by item and instrument index. Read by label, never by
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
    alpha: Int[np.ndarray, "instruments"]
    gamma: Int[np.ndarray, "instruments"]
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
        n_inst = len(data.instruments)
        design = Design.of(declarations(data.decomposition, n_inst, bias_sd=priors.bias_sd), observations(data))
        quality = {f.name for f in data.decomposition.factors}
        kept = tuple(f.name for f in design.factors if f.name in quality)
        treatments = Treatments(treatments=(
            priors.quality.treatment(kept),
            priors.spreads.treatment(tuple(tuple(instrument_spread(g, s) for s in range(n_inst))
                                           for g in range(len(_TERM_FACTORS))))))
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
        left_out = frozenset(g for g, name in enumerate(_TERM_FACTORS) if name not in columns)
        return cls(
            latent=latent, priors=priors, factors=kept, kept_as=MappingProxyType(kept_as), structure=design.structure,
            epsilon=np.array([columns[_EPSILON][(str(t),)] for t in range(len(data.items))], dtype=np.int64),
            levels=MappingProxyType({f: MappingProxyType(m) for f, m in levels.items()}),
            item_levels=tuple(tuple(r) for r in item_levels),
            alpha=np.array([fixed[f"alpha[{_INSTRUMENT}={s}]"] for s in range(n_inst)], dtype=np.int64),
            gamma=np.array([fixed[f"gamma[{_INSTRUMENT}={s}*{_AFFINITY}]"] for s in range(n_inst)], dtype=np.int64),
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


@dataclass(frozen=True, eq=False, kw_only=True)
class CentredCurvature:
    """The curvature of the centred effects M D x at the mode, with D each column's scale (its spread; 1 for a fixed
    column), M the centring map (`models.laplace.Centring`) and H the latent field's (`models.laplace.Curvature`):
    their covariance is M D H^-1 D M^T, which `solve`, `leverages` and `inverse_diagonal` read."""

    curvature: Curvature
    scale: Float[np.ndarray, "n"]
    centring: Centring

    def solve(self, rhs: Float[np.ndarray, "n *k"]) -> Float[np.ndarray, "n *k"]:
        """M D H^-1 D M^T rhs."""
        d = self.scale.reshape(-1, *([1] * (rhs.ndim - 1)))
        return self.centring.times(d * self.curvature.solve(d * self.centring.transpose(rhs)))

    def leverages(self, rows: sp.csr_matrix) -> Float[np.ndarray, "m"]:
        """x M D H^-1 D M^T x^T for each row x."""
        return self.curvature.leverages(sp.csr_matrix(rows @ (self.centring.matrix @ sp.diags(self.scale))))

    @cached_property
    def inverse_diagonal(self) -> Float[np.ndarray, "n"]:
        """The covariance's diagonal: scale^2 times H^-1's on an identity column, and on an orthogonal factor's
        columns C exactly, M_C D_C (H^-1)_CC D_C M_C."""
        out = np.asarray(self.scale ** 2 * self.curvature.inverse_diagonal)
        for cols in self.centring.blocks:
            unit = np.zeros((len(self.scale), len(cols)))
            unit[cols, np.arange(len(cols))] = 1.0
            d = self.scale[cols]
            inner = d[:, None] * self.curvature.solve(unit)[cols] * d[None, :]
            pi = self.centring.matrix[cols][:, cols].toarray()
            out[cols] = np.einsum("ij,jk,ik->i", pi, inner, pi)
        return out


@dataclass(frozen=True, eq=False, kw_only=True)
class PairwiseFit(Generic[Item, Instrument]):
    """The fit at the most plausible spreads: the centred effects at the mode (`theta`), their curvature, and the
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
        """The centred effects at the mode, in the latent model's columns."""
        return self.model.latent.effects(self.sigma, self.mode.latent)

    @cached_property
    def curvature(self) -> CentredCurvature:
        return CentredCurvature(curvature=self.mode.curvature, scale=self.scale, centring=self.model.latent.centring)

    def spread(self, name: str) -> float:
        return float(self.sigma[self.model.spread_index(name)])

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

    @cached_property
    def spreads(self) -> Float[np.ndarray, "4 S"]:
        """(len(TERMS), instruments); 0 for a term the design left out (`BradleyTerry.left_out`)."""
        n_inst = len(self.data.instruments)
        return np.array([[0.0 if g in self.model.left_out else self.spread(instrument_spread(g, s))
                          for s in range(n_inst)] for g in range(len(TERMS))])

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

    @one_blas_thread
    def win_probability(self, i: int, a: Item, b: Item) -> float:
        """P(a beats b) under instrument i: both presentation orders averaged, the affinity bonus removed. A pair the
        instrument never compared contributes no pair effects, and an item it never showed first no sensitivity."""
        m, th = self.model, self.theta
        t, r = self.data.items.index(a), self.data.items.index(b)
        lo, hi = min(t, r), max(t, r)
        o = 1.0 if t == lo else -1.0
        # open sets: a pair i never compared has no w or z, an item it never showed first no v
        w, z = m.w.get((lo, hi, i)), m.z.get((lo, hi, i))
        pair_w = 0.0 if w is None else th[w]
        pair_z = 0.0 if z is None else th[z]
        vt, vr = m.v.get((t, i)), m.v.get((r, i))
        ut, ur = m.offset(t, i), m.offset(r, i)
        delta = (self.quality(t) + (0.0 if ut is None else th[ut])
                 - self.quality(r) - (0.0 if ur is None else th[ur]))
        alpha = th[m.alpha[i]]
        first = delta + alpha + (0.0 if vt is None else th[vt]) + o * pair_w + pair_z
        second = -delta + alpha + (0.0 if vr is None else th[vr]) - o * pair_w + pair_z
        return 0.5 * (float(expit(first)) + 1.0 - float(expit(second)))


@one_blas_thread
def fit(data: ComparisonData[Item, Instrument], *, priors: Priors,
        fitting: Fitting) -> PairwiseFit[Item, Instrument]:
    """The mode at the spreads that maximize the Laplace evidence plus their prior (`models.laplace.fit`), from the
    treatments' start and the latent field at zero. Deterministic: a function of `data`, whose comparisons
    `ComparisonData.of` sorts, and the settings. A spread at its floor is a local optimum of the penalized evidence
    -- near zero the likelihood gains in proportion to the spread squared while a penalized-complexity prior costs its
    rate times the spread -- so a fit always starts cold: on consumer's store a warm chain kept a u spread at 0.001
    that a cold fit put at 2.06, 15 nats of evidence worse. Between cold fits, `refit_parameters` holds the
    spreads."""
    model = BradleyTerry.of(data, priors)
    lf = laplace_fit(model.latent, newton=fitting.newton, optimiser=fitting.optimiser,
                     elimination=fitting.elimination, start=model.latent.zeros())
    return PairwiseFit(data=data, model=model, sigma=lf.sigma, mode=lf.mode, evaluations=lf.evaluations)


@one_blas_thread
def refit_parameters(data: ComparisonData[Item, Instrument], held: PairwiseFit[Item, Instrument], *,
                     fitting: Fitting) -> PairwiseFit[Item, Instrument]:
    """The mode and its curvature on `data` at `held`'s spreads, for choosing comparisons between cold fits: exact
    given those spreads, which it does not re-estimate, under `held`'s priors. The quality's spreads are held whole,
    so `data` must have `held`'s factors. Each instrument's spreads are its own in `held`, looked up by label; an
    instrument `held` never saw begins at the instrument spreads' stated start, as a cold fit does. No outer evaluations."""
    if data.decomposition.declared != held.data.decomposition.declared:
        raise ValueError("refit_parameters holds the factors' spreads, so the decomposition must be declared as the "
                         "held fit's was")
    model = BradleyTerry.of(data, held.model.priors)
    if model.kept_as != held.model.kept_as:
        raise ValueError(f"the design keeps quality factors {dict(model.kept_as)}, the held fit kept "
                         f"{dict(held.model.kept_as)}")
    spreads = {RESIDUAL: held.residual, **{factor_spread(f): held.factor(f) for f in model.factors}}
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
