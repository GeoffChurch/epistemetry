"""A belief's slice: a source's units, cut by a spec into one table of lines with intervals and the observations as
points (docs/superpowers/specs/2026-11-01-belief-slices-and-plots.md §1.1-§4). numpy and the standard library only.

A source (`SliceSource`, which a consumer implements, or the plain `Source`) gives its units, each a mapping from
attribute name to level; its belief over them (`UnitBelief`: `Moments` for a Gaussian, read through
`epistemetry.stats.belief.Belief.moments`, or `Draws`, its draws' quantiles), or none for data only; and its
observations, each a unit, a value and its own attributes (the seed). A spec (`Slice`) names the x attribute and its
coordinate (`Log2`, `Linear`), the series attribute, the facets (one panel per combination of their levels), the
filters, the interval (`Credible`, `Predictive`, `Observed`: a Strategy, never defaulted, since the two belief
intervals answer different questions), the display transform, and the series to draw in palette order. `take` reads
the table (`SliceTable`): one line row per (panel, series, x), and each observation of a drawn unit as a point.

The source decides which units exist and the slice never invents one: a unit no observation names is read from the
belief like any other (`moments` on its row) and marked unmeasured (`Line.measured`), so a renderer can draw the
model's extrapolation apart from what was measured (the spec's §6.3). A cell two units share (an attribute neither
faceted nor filtered that varies) is refused, naming the attribute, rather than drawn twice.

The display transform is applied last, to the centre, the interval's ends and the points. It must be monotone over
the values it carries, or an interval's ends would not map to an interval's (a decreasing one swaps them); the line is
then the transform of the centre on the model's scale, a Gaussian's median rather than its mean, and the table
records both the transform's name and what its centre is.
"""
from __future__ import annotations

import csv
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.stats.belief import Belief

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


@dataclass(frozen=True, kw_only=True)
class Observation:
    """One measurement of a unit (its index in the source's units): its value on the belief's scale, and its own
    attributes (the seed), which label its point."""

    unit: int
    value: float
    attributes: Mapping[str, str]


@runtime_checkable
class SliceSource(Protocol):
    """What a slice reads: the units, each a mapping from attribute name to level; the belief over them, or None for
    a source of data only; and the observations."""

    @property
    def units(self) -> Sequence[Mapping[str, str]]: ...

    @property
    def belief(self) -> UnitBelief | None: ...

    @property
    def observations(self) -> Sequence[Observation]: ...


@dataclass(frozen=True, kw_only=True)
class Source:
    """A `SliceSource` as plain data."""

    units: Sequence[Mapping[str, str]]
    belief: UnitBelief | None
    observations: Sequence[Observation]


# ---------------------------------------------------------------------------------------------------------------------
# The spec's parts
# ---------------------------------------------------------------------------------------------------------------------

@runtime_checkable
class Coordinate(Protocol):
    """Where a level of the x attribute sits on the x axis."""

    @property
    def attribute(self) -> str: ...

    @property
    def spelled(self) -> str:
        """`<attribute>:<name>`, as the verb's `--x` spells it."""
        ...

    def at(self, level: str) -> float: ...


@dataclass(frozen=True, kw_only=True)
class Log2:
    """A level's number on a log2 axis (sizes that double)."""

    attribute: str

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:log2"

    def at(self, level: str) -> float:
        v = _number(self.attribute, level)
        if v <= 0:
            raise ValueError(f"{self.attribute}={level!r} is not positive, so it has no log2 coordinate")
        return math.log2(v)


@dataclass(frozen=True, kw_only=True)
class Linear:
    """A level's number on a linear axis."""

    attribute: str

    @property
    def spelled(self) -> str:
        return f"{self.attribute}:linear"

    def at(self, level: str) -> float:
        return _number(self.attribute, level)


def _number(attribute: str, level: str) -> float:
    try:
        v = float(level)
    except ValueError:
        raise ValueError(f"{attribute}={level!r} is not a number, so it has no coordinate") from None
    if not math.isfinite(v):
        raise ValueError(f"{attribute}={level!r} is not finite, so it has no coordinate")
    return v


@dataclass(frozen=True, eq=False, kw_only=True)
class Band(ByValue):
    """An interval's reading of some units, on the model's scale: each one's centre and ends (NaN where there is
    none), and a note where the table should say why."""

    centre: Float[np.ndarray, "k"]
    lo: Float[np.ndarray, "k"]
    hi: Float[np.ndarray, "k"]
    notes: tuple[str, ...]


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

    def read(self, source: SliceSource, units: np.ndarray) -> Band: ...


def check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"an interval's level is in (0, 1), got {level}")


def _believed(source: SliceSource, units: np.ndarray, *, level: float, predictive: bool, spelled: str) -> Band:
    if source.belief is None:
        raise ValueError(f"{spelled} reads the source's belief, and this source has no belief: a source of data "
                         f"only is drawn with observed:<level>")
    q = source.belief.quantiles((0.5, (1 - level) / 2, (1 + level) / 2), predictive=predictive)[units]
    return Band(centre=q[:, 0], lo=q[:, 1], hi=q[:, 2], notes=("",) * len(units))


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

    def read(self, source: SliceSource, units: np.ndarray) -> Band:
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

    def read(self, source: SliceSource, units: np.ndarray) -> Band:
        return _believed(source, units, level=self.level, predictive=True, spelled=self.spelled)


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

    def read(self, source: SliceSource, units: np.ndarray) -> Band:
        by_unit: dict[int, list[float]] = {int(u): [] for u in units}
        for o in source.observations:
            if o.unit in by_unit:
                by_unit[o.unit].append(o.value)
        read = [self._of(np.array(by_unit[int(u)])) for u in units]
        return Band(centre=np.array([r[0] for r in read]), lo=np.array([r[1] for r in read]),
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


def t_quantile(p: float, *, dof: int) -> float:
    """Student's t quantile at `p` with `dof` degrees of freedom, without scipy: the upper tail is half a regularized
    incomplete beta function, I_{dof/(dof+t^2)}(dof/2, 1/2), inverted by bisection to the last bit."""
    if not 0.0 < p < 1.0 or dof < 1:
        raise ValueError(f"a t quantile needs p in (0, 1) and at least one degree of freedom, got p={p}, dof={dof}")
    if p < 0.5:
        return -t_quantile(1.0 - p, dof=dof)
    tail = 1.0 - p
    lo, hi = 0.0, 1.0
    while _t_upper(hi, dof) > tail:
        lo, hi = hi, 2.0 * hi
    while True:
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            return mid
        if _t_upper(mid, dof) > tail:
            lo = mid
        else:
            hi = mid


def _t_upper(t: float, dof: int) -> float:
    """P(T > t) for t >= 0."""
    return 0.5 * _beta_regularized(dof / 2, 0.5, dof / (dof + t * t))


def _beta_regularized(a: float, b: float, x: float) -> float:
    """I_x(a, b) by its continued fraction (Numerical Recipes' betacf, Lentz's method), on the side where it
    converges fast."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1.0 - x) / b


def _beta_fraction(a: float, b: float, x: float) -> float:
    tiny = 1e-300

    def nonzero(v: float) -> float:
        return tiny if abs(v) < tiny else v

    c, d = 1.0, 1.0 / nonzero(1.0 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, 1000):
        for aa in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                   -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 / nonzero(1.0 + aa * d)
            c = nonzero(1.0 + aa / c)
            h *= d * c
        if abs(d * c - 1.0) < 1e-16:
            return h
    raise ArithmeticError(f"the incomplete beta fraction did not converge (a={a}, b={b}, x={x})")


def _identity(v: np.ndarray) -> np.ndarray:
    return v


@dataclass(frozen=True, kw_only=True)
class Display:
    """A monotone transform from the model's scale to the reader's (an arcsine square root's inverse to a percent),
    named for the table's header. `IDENTITY` names none."""

    name: str
    transform: Callable[[np.ndarray], np.ndarray]


IDENTITY = Display(name="identity", transform=_identity)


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
    """A slice's numbers and what they are: the attributes it was cut by, the panels in order, the series levels in
    palette order and the references, the interval and display as spelled, what the centre is, and the rows (lines
    by panel, series and x; points likewise)."""

    x: str
    coordinate: str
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


def _display(spec: Display, band: Band, points: np.ndarray) -> tuple[Band, np.ndarray]:
    """The band and points carried to the display scale (`carry`), a decreasing transform's ends swapped."""
    (centre, lo, hi, shown), decreasing = carry(spec, [band.centre, band.lo, band.hi, points])
    if decreasing:
        lo, hi = hi, lo
    return Band(centre=centre, lo=lo, hi=hi, notes=band.notes), shown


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

    def where_in(k: int) -> tuple[tuple[str, ...], str, str, float]:
        u = units[k]
        return tuple(u[a] for a in spec.facets), u[spec.series], u[spec.x.attribute], spec.x.at(u[spec.x.attribute])

    def sort_key(k: int) -> tuple[int, int, float]:
        facet, series, _, x = where_in(k)
        return panel_rank[facet], rank[series], x

    lines = []
    for k in sorted(keep, key=sort_key):
        facet, series, level, x = where_in(k)
        i = position[k]
        lines.append(Line(facet=facet, series=series, level=level, x=x, centre=float(band.centre[i]),
                          lo=float(band.lo[i]), hi=float(band.hi[i]), measured=k in measured, note=band.notes[i]))
    points = []
    for j in sorted(range(len(observed)), key=lambda j: sort_key(observed[j].unit)):
        facet, series, level, x = where_in(observed[j].unit)
        label = ", ".join(f"{a}={v}" for a, v in observed[j].attributes.items())
        points.append(Point(facet=facet, series=series, level=level, x=x, value=float(values[j]), label=label))
    return SliceTable(x=spec.x.attribute, coordinate=spec.x.spelled, series=spec.series, facets=spec.facets,
                      panels=tuple(panels), order=order, references=spec.references, interval=spec.interval.spelled,
                      display=spec.display.name, centre=spec.interval.centre, lines=tuple(lines),
                      points=tuple(points))


# ---------------------------------------------------------------------------------------------------------------------
# The table as CSV
# ---------------------------------------------------------------------------------------------------------------------

#: The table's own columns, after one column per facet, the series and the x attribute.
_COLUMNS = ("kind", "coordinate", "centre", "lo", "hi", "value", "measured", "note", "observation")


def number_text(v: float) -> str:
    return "" if math.isnan(v) else repr(v)


def header(table: SliceTable) -> list[str]:
    """What the table's numbers are, one line each: the CSV's comment lines, and the HTML page's caption."""
    refs = f"; references: {', '.join(table.references)}" if table.references else ""
    return [f"interval: {table.interval}",
            f"display: {table.display} (the centre is the {table.centre}, carried through it)",
            f"x: {table.coordinate}",
            f"series: {table.series} (order: {', '.join(table.order)}{refs})",
            f"facets: {', '.join(table.facets) or 'none'}"]


def rows(table: SliceTable) -> tuple[list[str], list[list[str]]]:
    """The table as text cells: its columns, then a row per line and per point. What the CSV holds and the HTML
    page's table view shows, so the two cannot differ."""
    out = []
    for ln in table.lines:
        out.append([*ln.facet, ln.series, ln.level, "line", repr(ln.x), number_text(ln.centre),
                    number_text(ln.lo), number_text(ln.hi), "", str(ln.measured), ln.note, ""])
    for p in table.points:
        out.append([*p.facet, p.series, p.level, "point", repr(p.x), "", "", "", number_text(p.value), "", "",
                    p.label])
    return [*table.facets, table.series, table.x, *_COLUMNS], out


def write_csv(table: SliceTable, path: Path) -> None:
    """The table, its header as `# ` comment lines first, then the rows (`rows`); numbers by their repr, so they read
    back exactly, and an absent number empty."""
    columns, body = rows(table)
    with open(path, "w", newline="") as f:
        for line in header(table):
            f.write(f"# {line}\n")
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(body)
