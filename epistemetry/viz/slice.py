"""A belief's slice: a source's units, cut by a spec into one table of lines with intervals and the observations as
points (docs/superpowers/specs/2026-11-01-belief-slices-and-plots.md §1.1-§4; categorical x and estimates,
docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §1). numpy and the standard library only.

A source (`SliceSource`, which a consumer implements, or the plain `Source`) gives its units, each a mapping from
attribute name to level; its belief over them (`UnitBelief`: `Moments` for a Gaussian, read through
`epistemetry.stats.belief.Belief.moments`, or `Draws`, its draws' quantiles), or each unit's estimate and its
standard error (`Estimates`, a Monte Carlo value's), or none for data only; and its observations, each a unit, a value
and its own attributes (the seed). A spec (`Slice`) names the x attribute and its coordinate (`Log2`, `Linear` for a
number; `Ordinal`, `Nominal` for levels in an order or none; `Sorted`, levels in the order of their own centres), the
series attribute, the facets (one panel per combination of their levels), the filters, the interval (`Credible`,
`Predictive`, `Observed`, `Estimated`: a Strategy, never defaulted, since each answers its own question, each reading
only its own kind of source), the display transform, and the series to draw in palette order. `take` reads the table
(`SliceTable`): one line row per (panel, series, x), and each observation of a drawn unit as a point.

The source decides which units exist and the slice never invents one: a unit no observation names is read from the
belief like any other (`moments` on its row) and marked unmeasured (`Line.measured`), so a renderer can draw the
model's extrapolation apart from what was measured (the spec's §6.3). A cell two units share (an attribute neither
faceted nor filtered that varies) is refused, naming the attribute, rather than drawn twice.

The display transform is applied last, to the centre, the interval's ends and the points. It must be monotone over
the values it carries, or an interval's ends would not map to an interval's (a decreasing one swaps them); the line is
then the transform of the centre on the model's scale, a Gaussian's median rather than its mean, and the table
records both the transform's name and what its centre is. A categorical x is placed after it, so `Sorted` orders the
levels by the centres the table holds, and the table records the order its levels were placed in.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.stats.belief import Belief
from epistemetry.viz.readings import Marginal, t_quantile
from epistemetry.viz.tabular import Text, number_text

#: How many series the palette tells apart (`epistemetry.viz.html.PALETTE`); a ninth is refused.
MAX_SERIES = 8


# ---------------------------------------------------------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------------------------------------------------------

class UnitBelief(Protocol):
    """A belief read unit by unit: each unit's marginal quantiles, of its latent or of one more draw of it."""

    def quantiles(self, probs: tuple[float, ...], *, predictive: bool) -> Float[np.ndarray, "u q"]:
        """Every unit's quantiles at `probs` (each in (0, 1)): of its latent (`predictive` False), or of one more
        draw of it, the latent plus the unit's noise."""
        ...


@dataclass(frozen=True, eq=False, kw_only=True)
class Moments(ByValue):
    """A Gaussian belief's quantiles from its moments: each unit's functional `rows[u]` over the belief's parameters
    has mean m and variance s^2, and one more draw adds `noise[u]`; the quantile at p is m + z_p s."""

    belief: Belief[Any]
    rows: Float[np.ndarray, "u n"]
    #: Each unit's noise variance: one more draw's, which only a predictive interval reads.
    noise: Float[np.ndarray, "u"]

    def __post_init__(self) -> None:
        _check_noise(self.rows, self.noise)

    def quantiles(self, probs: tuple[float, ...], *, predictive: bool) -> Float[np.ndarray, "u q"]:
        mean, cov = self.belief.moments(self.rows)
        var = np.clip(np.diag(cov), 0.0, None) + (self.noise if predictive else 0.0)
        z = np.array([NormalDist().inv_cdf(p) for p in probs])
        return np.asarray(mean[:, None] + np.sqrt(var)[:, None] * z[None, :])


@dataclass(frozen=True, eq=False, kw_only=True)
class Draws(ByValue):
    """A belief's quantiles from its joint draws (`Belief.draw`), for a belief that is not Gaussian (a sampled
    posterior, an urn): `draws` of every unit's functional from `seed`, one more draw adding Gaussian noise of variance
    `noise[u]`. Every unit is drawn whichever the spec keeps, so a unit's numbers do not move with the filters."""

    belief: Belief[Any]
    rows: Float[np.ndarray, "u n"]
    noise: Float[np.ndarray, "u"]
    draws: int
    seed: int

    def __post_init__(self) -> None:
        _check_noise(self.rows, self.noise)
        if self.draws < 2:
            raise ValueError(f"draws must be at least 2, got {self.draws}")

    def quantiles(self, probs: tuple[float, ...], *, predictive: bool) -> Float[np.ndarray, "u q"]:
        rng = np.random.default_rng(self.seed)
        d = self.belief.draw(self.rows, rng, draws=self.draws)
        if predictive:
            d = d + np.sqrt(self.noise) * rng.standard_normal(d.shape)
        return np.asarray(np.quantile(d, probs, axis=0).T)


def _check_noise(rows: np.ndarray, noise: np.ndarray) -> None:
    if rows.ndim != 2 or noise.shape != rows.shape[:1]:
        raise ValueError(f"one noise variance per unit's row: rows {rows.shape}, noise {noise.shape}")
    if not np.all(np.isfinite(noise) & (noise >= 0)):
        raise ValueError("every noise variance must be finite and non-negative")


@dataclass(frozen=True, eq=False, kw_only=True)
class Estimates(ByValue):
    """What a source gives in place of a belief when each unit's number is an estimate (the categories spec §1.3): one
    estimate and its standard error per unit, a Monte Carlo value's (`design.kg_star`'s `Valuation`, value and
    standard error), read by `Estimated` and by no belief's interval."""

    centre: Float[np.ndarray, "u"]
    se: Float[np.ndarray, "u"]

    def __post_init__(self) -> None:
        if self.centre.ndim != 1 or self.se.shape != self.centre.shape:
            raise ValueError(f"one estimate and one standard error per unit: centre {self.centre.shape}, se "
                             f"{self.se.shape}")
        if not (np.all(np.isfinite(self.centre)) and np.all(np.isfinite(self.se) & (self.se >= 0))):
            raise ValueError("every estimate is finite and every standard error finite and non-negative")


@dataclass(frozen=True, kw_only=True)
class Observation:
    """One measurement of a unit (its index in the source's units): its value on the belief's scale, and its own
    attributes (the seed), which label its point."""

    unit: int
    value: float
    attributes: Mapping[str, str]


@runtime_checkable
class SliceSource(Protocol):
    """What a slice reads: the units, each a mapping from attribute name to level; the belief over them, or each
    one's estimate and its standard error (`Estimates`), or None for a source of data only; and the observations."""

    @property
    def units(self) -> Sequence[Mapping[str, str]]: ...

    @property
    def belief(self) -> UnitBelief | Estimates | None: ...

    @property
    def observations(self) -> Sequence[Observation]: ...


@dataclass(frozen=True, kw_only=True)
class Source:
    """A `SliceSource` as plain data."""

    units: Sequence[Mapping[str, str]]
    belief: UnitBelief | Estimates | None
    observations: Sequence[Observation]


# ---------------------------------------------------------------------------------------------------------------------
# The spec's parts
# ---------------------------------------------------------------------------------------------------------------------

class Placed(NamedTuple):
    """A kept unit as its x level is placed: the level, its panel and series, and its centre on the display scale."""

    level: str
    facet: tuple[str, ...]
    series: str
    centre: float


@dataclass(frozen=True, kw_only=True)
class Placement:
    """Where each x level sits (`at`), and the levels' order when the coordinate placed them one apart (None for a
    number's coordinate), which the table records."""

    at: Mapping[str, float]
    order: tuple[str, ...] | None


@runtime_checkable
class Coordinate(Protocol):
    """Where each level of the x attribute sits on the x axis, and whether the axis is nominal: no line between its
    levels, drawn down the page as a forest."""

    @property
    def attribute(self) -> str: ...

    @property
    def spelled(self) -> str:
        """`<attribute>:<name>`, as the verb's `--x` spells it."""
        ...

    @property
    def nominal(self) -> bool: ...

    def place(self, cells: Sequence[Placed]) -> Placement:
        """Each level of `cells` placed, the cells being every kept unit's (or forecast's) with its centre."""
        ...


@dataclass(frozen=True, kw_only=True)
class Log2:
    """A level's number on a log2 axis (sizes that double)."""

    attribute: str

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:log2"

    @property
    def nominal(self) -> bool:
        return False

    def place(self, cells: Sequence[Placed]) -> Placement:
        at = {}
        for level in {c.level for c in cells}:
            v = _number(self.attribute, level)
            if v <= 0:
                raise ValueError(f"{self.attribute}={level!r} is not positive, so it has no log2 coordinate")
            at[level] = math.log2(v)
        return Placement(at=at, order=None)


@dataclass(frozen=True, kw_only=True)
class Linear:
    """A level's number on a linear axis."""

    attribute: str

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:linear"

    @property
    def nominal(self) -> bool:
        return False

    def place(self, cells: Sequence[Placed]) -> Placement:
        return Placement(at={level: _number(self.attribute, level) for level in {c.level for c in cells}}, order=None)


def _number(attribute: str, level: str) -> float:
    try:
        v = float(level)
    except ValueError:
        raise ValueError(f"{attribute}={level!r} is not a number, so it has no coordinate") from None
    if not math.isfinite(v):
        raise ValueError(f"{attribute}={level!r} is not finite, so it has no coordinate")
    return v


def _check_order(attribute: str, order: tuple[str, ...] | None) -> None:
    if order is not None and (not order or len(set(order)) != len(order)):
        raise ValueError(f"{attribute}'s order names each level once, got {order}")


def _in_order(attribute: str, order: tuple[str, ...] | None, cells: Sequence[Placed]) -> Placement:
    """Each level at its place in `order`, one apart, or in the levels' natural order when it is None; a level outside
    a given order refused, naming it, so a filter that adds a level is not drawn off the axis."""
    levels = {c.level for c in cells}
    placed = tuple(natural(levels)) if order is None else order
    outside = natural(levels - set(placed))
    if outside:
        raise ValueError(f"{attribute}'s order {list(placed)} does not place {outside}")
    return Placement(at={level: float(i) for i, level in enumerate(placed)}, order=placed)


@dataclass(frozen=True, kw_only=True)
class Ordinal:
    """Levels in an order (model sizes small, medium, large): each at its place in `order`, one apart, the line drawn
    through them as for a number; `order` None for the levels' natural order. The order changes no number, only where
    a level sits."""

    attribute: str
    order: tuple[str, ...] | None

    def __post_init__(self) -> None:
        _check_order(self.attribute, self.order)

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:ordinal" + ("" if self.order is None else ":" + ",".join(self.order))

    @property
    def nominal(self) -> bool:
        return False

    def place(self, cells: Sequence[Placed]) -> Placement:
        return _in_order(self.attribute, self.order, cells)


@dataclass(frozen=True, kw_only=True)
class Nominal:
    """Levels with no order between them (items, presets, venues): placed as `Ordinal`'s, and no line between them,
    since a line implies a level between two; drawn down the page as a forest, the series side by side."""

    attribute: str
    order: tuple[str, ...] | None

    def __post_init__(self) -> None:
        _check_order(self.attribute, self.order)

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:nominal" + ("" if self.order is None else ":" + ",".join(self.order))

    @property
    def nominal(self) -> bool:
        return True

    def place(self, cells: Sequence[Placed]) -> Placement:
        return _in_order(self.attribute, self.order, cells)


@dataclass(frozen=True, kw_only=True)
class Sorted:
    """A nominal coordinate in the order of the table's own centres (on the display scale), `descending` from the
    largest or not: which end is best is the reader's, so it is required. Refused unless the slice has one panel and
    each level one line, since otherwise a level's centre names several numbers."""

    attribute: str
    descending: bool

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:sorted-{'descending' if self.descending else 'ascending'}"

    @property
    def nominal(self) -> bool:
        return True

    def place(self, cells: Sequence[Placed]) -> Placement:
        missing = natural(c.level for c in cells if not math.isfinite(c.centre))
        if missing:
            raise ValueError(f"{self.spelled} orders the levels by their centres, and {missing} have none")
        panels = {c.facet for c in cells}
        if len(panels) > 1:
            raise ValueError(f"{self.spelled} orders the levels by their centres, and with {len(panels)} panels a "
                             f"level's centre is several numbers: filter to one panel")
        counts: dict[str, int] = {}
        for c in cells:
            counts[c.level] = counts.get(c.level, 0) + 1
        shared = natural(level for level, n in counts.items() if n > 1)
        if shared:
            raise ValueError(f"{self.spelled} orders the levels by their centres, and {shared} each have several "
                             f"lines (series or references): filter to one line per level")
        centre = {c.level: c.centre for c in cells}
        placed = tuple(sorted(natural(centre), key=lambda level: -centre[level] if self.descending else
                              centre[level]))
        return Placement(at={level: float(i) for i, level in enumerate(placed)}, order=placed)


class Interval(Protocol):
    """Which interval a figure draws, and how a source's units are read for it (§2)."""

    @property
    def spelled(self) -> str:
        """`<name>:<level>`, as the verb's `--interval` spells it."""
        ...

    @property
    def centre(self) -> str:
        """What the line is, in words, for the table's header."""
        ...

    @property
    def extrapolates(self) -> bool:
        """Whether a unit no observation names is read by extrapolation (a belief's, or data's absence), and so marked
        unmeasured (`Line.measured`) and drawn apart; an estimate stands on its own, and is never marked."""
        ...

    def read(self, source: SliceSource, units: np.ndarray) -> Marginal: ...


def check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"an interval's level is in (0, 1), got {level}")


def _believed(source: SliceSource, units: np.ndarray, *, level: float, predictive: bool, spelled: str) -> Marginal:
    belief = source.belief
    if belief is None:
        raise ValueError(f"{spelled} reads the source's belief, and this source has no belief: a source of data "
                         f"only is drawn with observed:<level>")
    if isinstance(belief, Estimates):
        raise ValueError(f"{spelled} reads a belief (Moments or Draws), and this source gives Estimates (an estimate "
                         f"and its standard error per unit): draw it with estimated:<level>")
    q = belief.quantiles((0.5, (1 - level) / 2, (1 + level) / 2), predictive=predictive)[units]
    return Marginal(centre=q[:, 0], lo=q[:, 1], hi=q[:, 2], notes=("",) * len(units))


@dataclass(frozen=True, kw_only=True)
class Credible:
    """The posterior of the unit's latent: where the cell's value is. It narrows as observations accumulate."""

    level: float

    def __post_init__(self) -> None:
        check_level(self.level)

    @property
    def spelled(self) -> str:
        return f"credible:{self.level:g}"

    @property
    def centre(self) -> str:
        return "posterior median"

    @property
    def extrapolates(self) -> bool:
        return True

    def read(self, source: SliceSource, units: np.ndarray) -> Marginal:
        return _believed(source, units, level=self.level, predictive=False, spelled=self.spelled)


@dataclass(frozen=True, kw_only=True)
class Predictive:
    """The posterior of one more draw of the unit: where a new seed would land. It never narrows below the noise."""

    level: float

    def __post_init__(self) -> None:
        check_level(self.level)

    @property
    def spelled(self) -> str:
        return f"predictive:{self.level:g}"

    @property
    def centre(self) -> str:
        return "posterior median"

    @property
    def extrapolates(self) -> bool:
        return True

    def read(self, source: SliceSource, units: np.ndarray) -> Marginal:
        return _believed(source, units, level=self.level, predictive=True, spelled=self.spelled)


@dataclass(frozen=True, kw_only=True)
class Estimated:
    """Each unit's estimate with its standard error (a source's `Estimates`): centre +- q se, q the standard normal's
    quantile at (1 + level) / 2. An interval of Monte Carlo error, not of a belief, so it reads no belief."""

    level: float

    def __post_init__(self) -> None:
        check_level(self.level)

    @property
    def spelled(self) -> str:
        return f"estimated:{self.level:g}"

    @property
    def centre(self) -> str:
        return "estimate"

    @property
    def extrapolates(self) -> bool:
        return False

    def read(self, source: SliceSource, units: np.ndarray) -> Marginal:
        estimates = source.belief
        if not isinstance(estimates, Estimates):
            gives = "nothing" if estimates is None else f"a belief ({type(estimates).__name__})"
            raise ValueError(f"{self.spelled} reads Estimates (an estimate and its standard error per unit), and this "
                             f"source gives {gives}: draw a belief with credible:<level> or predictive:<level>, data "
                             f"with observed:<level>")
        if len(estimates.centre) != len(source.units):
            raise ValueError(f"the source has {len(source.units)} units and {len(estimates.centre)} estimates")
        q = NormalDist().inv_cdf((1 + self.level) / 2)
        centre, se = estimates.centre[units], estimates.se[units]
        return Marginal(centre=centre, lo=centre - q * se, hi=centre + q * se, notes=("",) * len(units))


@dataclass(frozen=True, kw_only=True)
class Observed:
    """A t interval over each unit's observations, for a source of data only: their mean, and none with one
    observation (the table says so)."""

    level: float

    def __post_init__(self) -> None:
        check_level(self.level)

    @property
    def spelled(self) -> str:
        return f"observed:{self.level:g}"

    @property
    def centre(self) -> str:
        return "mean of the observations"

    @property
    def extrapolates(self) -> bool:
        return True

    def read(self, source: SliceSource, units: np.ndarray) -> Marginal:
        by_unit: dict[int, list[float]] = {int(u): [] for u in units}
        for o in source.observations:
            if o.unit in by_unit:
                by_unit[o.unit].append(o.value)
        read = [self._of(np.array(by_unit[int(u)])) for u in units]
        return Marginal(centre=np.array([r[0] for r in read]), lo=np.array([r[1] for r in read]),
                    hi=np.array([r[2] for r in read]), notes=tuple(r[3] for r in read))

    def _of(self, v: np.ndarray) -> tuple[float, float, float, str]:
        """One unit's centre, ends and note from its observations' values."""
        if len(v) == 0:
            return math.nan, math.nan, math.nan, "no observation"
        m = float(v.mean())
        if len(v) == 1:
            return m, math.nan, math.nan, "one observation: no interval"
        half = t_quantile((1 + self.level) / 2, dof=len(v) - 1) * float(v.std(ddof=1)) / math.sqrt(len(v))
        return m, m - half, m + half, ""


def _identity(v: np.ndarray) -> np.ndarray:
    return v


@dataclass(frozen=True, kw_only=True)
class Display:
    """A monotone transform from the model's scale to the reader's (an arcsine square root's inverse to a percent),
    named for the table's header. `IDENTITY` names none."""

    name: str
    transform: Callable[[np.ndarray], np.ndarray]


IDENTITY = Display(name="identity", transform=_identity)


#: The table's own columns, after one column per facet, the series and the x attribute.
_COLUMNS = ("kind", "coordinate", "centre", "lo", "hi", "value", "measured", "note", "observation")


@dataclass(frozen=True, kw_only=True)
class Slice:
    """What a figure draws (§1.1): `x`'s attribute along the axis, one line per level of `series`, one panel per
    combination of the `facets`' levels, the units whose levels `where` keeps (attribute to the levels kept), the
    `interval`, the `display` transform, and the series drawn, `order` (the palette's order; None for every level
    `where` keeps of the series attribute, or else every level among the source's units, sorted) and `references`
    (drawn dashed and grey, outside the palette)."""

    x: Coordinate
    series: str
    facets: tuple[str, ...]
    where: Mapping[str, tuple[str, ...]]
    interval: Interval
    display: Display
    order: tuple[str, ...] | None
    references: tuple[str, ...]

    def __post_init__(self) -> None:
        check_cut(named=(self.x.attribute, self.series, *self.facets), columns=_COLUMNS, order=self.order,
                  references=self.references)


def check_cut(*, named: tuple[str, ...], columns: tuple[str, ...], order: tuple[str, ...] | None,
              references: tuple[str, ...]) -> None:
    """What a figure's spec cuts by, checked: the attributes it `named` (x's, the series', each facet's) different and
    none a column of its table, and the series `order` and `references` each without a repeat, apart, and the order
    within the palette. The slice's and the calibration view's (`epistemetry.viz.forecast`) alike."""
    if len(set(named)) != len(named):
        raise ValueError(f"the x attribute, the series and each facet must be different attributes, got {named}")
    clash = set(named) & set(columns)
    if clash:
        raise ValueError(f"an attribute may not be named as a table column: {sorted(clash)}")
    if order is not None:
        if len(set(order)) != len(order):
            raise ValueError(f"order names a level twice: {order}")
        check_palette(order)
        both = set(order) & set(references)
        if both:
            raise ValueError(f"a level is a series or a reference, not both: {sorted(both)}")
    if len(set(references)) != len(references):
        raise ValueError(f"references names a level twice: {references}")


def check_palette(levels: Sequence[str]) -> None:
    if len(levels) > MAX_SERIES:
        raise ValueError(f"{len(levels)} series, and the palette tells {MAX_SERIES} apart: facet or filter, so each "
                         f"panel draws at most {MAX_SERIES} ({', '.join(levels)})")


# ---------------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Line:
    """One unit's cell of a series: its panel (the facets' levels), series level, x level and coordinate, the
    centre and the interval's ends on the display scale (NaN where there is none), whether any observation measured
    it, and a note."""

    facet: tuple[str, ...]
    series: str
    level: str
    x: float
    centre: float
    lo: float
    hi: float
    measured: bool
    note: str


@dataclass(frozen=True, kw_only=True)
class Point:
    """One observation of a drawn unit, on the display scale, labelled by its own attributes."""

    facet: tuple[str, ...]
    series: str
    level: str
    x: float
    value: float
    label: str


@dataclass(frozen=True, kw_only=True)
class SliceTable:
    """A slice's numbers and what they are: the x attribute, its coordinate as spelled, whether it is nominal (drawn
    down the page, no line between levels) and the order its levels were placed in (None for a number's), the
    attributes it was cut by, the panels in order, the series levels in palette order and the references, the
    interval and display as spelled, what the centre is, and the rows (lines by panel, series and x; points
    likewise)."""

    x: str
    coordinate: str
    nominal: bool
    levels: tuple[str, ...] | None
    series: str
    facets: tuple[str, ...]
    panels: tuple[tuple[str, ...], ...]
    order: tuple[str, ...]
    references: tuple[str, ...]
    interval: str
    display: str
    centre: str
    lines: tuple[Line, ...]
    points: tuple[Point, ...]

    def __post_init__(self) -> None:
        check_palette(self.order)
        if set(self.order) & set(self.references):
            raise ValueError(f"a level is a series or a reference, not both: "
                             f"{sorted(set(self.order) & set(self.references))}")
        drawn = {*self.order, *self.references}
        stray = sorted(({ln.series for ln in self.lines} | {p.series for p in self.points}) - drawn)
        if stray:
            raise ValueError(f"rows of series the table does not draw: {stray}")

    def header(self) -> tuple[str, ...]:
        """What the table's numbers are, one line each: the CSV's comment lines, and the HTML page's caption."""
        refs = f"; references: {', '.join(self.references)}" if self.references else ""
        order = "" if self.levels is None else f" (order: {', '.join(self.levels)})"
        return (f"interval: {self.interval}",
                f"display: {self.display} (the centre is the {self.centre}, carried through it)",
                f"x: {self.coordinate}{order}",
                f"series: {self.series} (order: {', '.join(self.order)}{refs})",
                f"facets: {', '.join(self.facets) or 'none'}")

    def text(self) -> Text:
        """The table as text cells: its columns, then a row per line and per point. What the CSV holds and the HTML
        page's table view shows, so the two cannot differ."""
        out = []
        for ln in self.lines:
            out.append((*ln.facet, ln.series, ln.level, "line", repr(ln.x), number_text(ln.centre),
                        number_text(ln.lo), number_text(ln.hi), "", str(ln.measured), ln.note, ""))
        for p in self.points:
            out.append((*p.facet, p.series, p.level, "point", repr(p.x), "", "", "", number_text(p.value), "", "",
                        p.label))
        return Text(columns=(*self.facets, self.series, self.x, *_COLUMNS), rows=tuple(out))


def natural(levels: Iterable[str]) -> list[str]:
    """Levels in their natural order: by number when every one is a number, else as strings."""
    unique = sorted(set(levels))
    try:
        return sorted(unique, key=float)
    except ValueError:
        return unique


def keeps(unit: Mapping[str, str], where: Mapping[str, tuple[str, ...]]) -> bool:
    """Whether every filter keeps the unit; a unit without a filtered attribute has none of the levels kept."""
    return all(a in unit and unit[a] in levels for a, levels in where.items())


def series_order(levels: Iterable[str], *, series: str, where: Mapping[str, tuple[str, ...]],
                 order: tuple[str, ...] | None, references: tuple[str, ...]) -> tuple[str, ...]:
    """The series drawn in the palette, in its order: `order` when given, else the levels `where` keeps of the
    `series` attribute, as listed, or else every level among `levels` (the source's), sorted; references apart. By
    the series attribute alone, so a level keeps its colour whatever the other filters keep."""
    if order is not None:
        return order
    if series in where:
        kept = [lv for lv in where[series] if lv not in references]
    else:
        kept = natural(lv for lv in levels if lv not in references)
    check_palette(kept)
    return tuple(kept)


def sort_panels(facets: Iterable[tuple[str, ...]], *, width: int) -> tuple[tuple[str, ...], ...]:
    """The panels, each a combination of `width` facets' levels, in order: each facet's levels in their natural order,
    the first facet's slowest."""
    unique = set(facets)
    keys = [natural(f[i] for f in unique) for i in range(width)]
    return tuple(sorted(unique, key=lambda f: tuple(keys[i].index(level) for i, level in enumerate(f))))


class Carried(NamedTuple):
    """Arrays carried to a display scale, each as given (NaN where it had no number), and whether the transform
    decreases over them, which swaps an interval's ends."""

    arrays: tuple[np.ndarray, ...]
    decreasing: bool


def carry(display: Display, arrays: Sequence[np.ndarray]) -> Carried:
    """`arrays` carried to the display scale, refused unless the transform is monotone over every finite value they
    hold (an interval's ends would not map to an interval's); a non-finite value stays NaN."""
    every = np.concatenate([np.ravel(a) for a in arrays]) if arrays else np.zeros(0)
    every = np.unique(every[np.isfinite(every)])
    shown = np.asarray(display.transform(every), dtype=float)
    if shown.shape != every.shape or not np.all(np.isfinite(shown)):
        raise ValueError(f"display {display.name!r} must map each finite value to one finite value")
    steps = np.diff(shown)
    if not (np.all(steps >= 0) or np.all(steps <= 0)):
        raise ValueError(f"display {display.name!r} is not monotone over the values it would carry, so an interval's "
                         f"ends would not map to an interval's")
    out = []
    for v in arrays:
        c = np.full(v.shape, np.nan)
        ok = np.isfinite(v)
        c[ok] = np.asarray(display.transform(v[ok]), dtype=float)
        out.append(c)
    return Carried(arrays=tuple(out), decreasing=bool(len(steps) and np.all(steps <= 0) and np.any(steps < 0)))


def _display(spec: Display, band: Marginal, points: np.ndarray) -> tuple[Marginal, np.ndarray]:
    """The band and points carried to the display scale (`carry`), a decreasing transform's ends swapped."""
    (centre, lo, hi, shown), decreasing = carry(spec, [band.centre, band.lo, band.hi, points])
    if decreasing:
        lo, hi = hi, lo
    return Marginal(centre=centre, lo=lo, hi=hi, notes=band.notes), shown


def take(source: SliceSource, spec: Slice) -> SliceTable:
    """The slice's table: every unit the spec keeps, read by its interval and shown on its display scale, with each
    observation of a kept unit."""
    order = series_order((u[spec.series] for u in source.units if spec.series in u), series=spec.series,
                         where=spec.where, order=spec.order, references=spec.references)
    drawn = set(order) | set(spec.references)
    units = source.units
    keep = []
    for k, u in enumerate(units):
        if not keeps(u, spec.where):
            continue
        missing = [a for a in (spec.series, spec.x.attribute, *spec.facets) if a not in u]
        if missing:
            raise ValueError(f"unit {k} ({dict(u)}) has no level of {missing}")
        if u[spec.series] in drawn:
            keep.append(k)
    if not keep:
        raise ValueError("the spec keeps no unit of the source")
    cells: dict[tuple[tuple[str, ...], str, str], int] = {}
    for k in keep:
        u = units[k]
        cell = (tuple(u[a] for a in spec.facets), u[spec.series], u[spec.x.attribute])
        if cell in cells:
            other = units[cells[cell]]
            varies = sorted(a for a in set(u) | set(other) if u.get(a) != other.get(a))
            raise ValueError(f"units {cells[cell]} and {k} share a cell ({cell}); they differ in {varies}: facet or "
                             f"filter on it")
        cells[cell] = k

    for o in source.observations:
        if not 0 <= o.unit < len(units):
            raise ValueError(f"an observation names unit {o.unit}, and the source has {len(units)}")
    band = spec.interval.read(source, np.array(keep))
    kept = set(keep)
    observed = [o for o in source.observations if o.unit in kept]
    band, values = _display(spec.display, band, np.array([o.value for o in observed], dtype=float))

    measured = {o.unit for o in source.observations}
    rank = {lv: i for i, lv in enumerate((*order, *spec.references))}
    panels = sort_panels((cell[0] for cell in cells), width=len(spec.facets))
    panel_rank = {f: i for i, f in enumerate(panels)}
    position = {k: i for i, k in enumerate(keep)}
    placement = spec.x.place([Placed(level=units[k][spec.x.attribute], facet=tuple(units[k][a] for a in spec.facets),
                                     series=units[k][spec.series], centre=float(band.centre[position[k]]))
                              for k in keep])

    def where_in(k: int) -> tuple[tuple[str, ...], str, str, float]:
        u = units[k]
        level = u[spec.x.attribute]
        return tuple(u[a] for a in spec.facets), u[spec.series], level, placement.at[level]

    def sort_key(k: int) -> tuple[int, int, float]:
        facet, series, _, x = where_in(k)
        return panel_rank[facet], rank[series], x

    lines = []
    for k in sorted(keep, key=sort_key):
        facet, series, level, x = where_in(k)
        i = position[k]
        lines.append(Line(facet=facet, series=series, level=level, x=x, centre=float(band.centre[i]),
                          lo=float(band.lo[i]), hi=float(band.hi[i]),
                          measured=k in measured or not spec.interval.extrapolates, note=band.notes[i]))
    points = []
    for j in sorted(range(len(observed)), key=lambda j: sort_key(observed[j].unit)):
        facet, series, level, x = where_in(observed[j].unit)
        label = ", ".join(f"{a}={v}" for a, v in observed[j].attributes.items())
        points.append(Point(facet=facet, series=series, level=level, x=x, value=float(values[j]), label=label))
    return SliceTable(x=spec.x.attribute, coordinate=spec.x.spelled, nominal=spec.x.nominal, levels=placement.order,
                      series=spec.series, facets=spec.facets, panels=tuple(panels), order=order,
                      references=spec.references, interval=spec.interval.spelled, display=spec.display.name,
                      centre=spec.interval.centre, lines=tuple(lines), points=tuple(points))
