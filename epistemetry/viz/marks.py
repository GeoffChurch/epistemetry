"""Marks: what a renderer draws (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §0). Internal: the
interface stays the named figures; a figure is composed of these once, from its table (`epistemetry.viz.compose`),
and each renderer (`epistemetry.viz.html`, `epistemetry.viz.mpl`) implements them once, so a new figure costs no
renderer code and a new renderer costs the marks alone.

A `Drawing` is a heading, what its numbers are, a legend, a grid of `Panel`s and the table's cells. A panel is a main
`Plot` and, under it, an optional strip. A plot is two axes (`Axis`: an extent, ticks, and whether grid lines follow
them; numeric, log2, ordinal and nominal axes are all axes of placed ticks) and its marks, in the order they are
drawn:

- `Points`: a dot per item;
- `ErrorBars`: an interval per item, upright or across, with a centre tick where it has one;
- `Band`: an interval along x, a run of one unit drawn as a bar;
- `Line`: a line along x, through runs of vertices, a segment dotted where either end is, a run of one a square;
- `Levels` and `Spans`: reference lines and bands across the plot; `Diagonal`: the line y = x;
- `Bars`: rectangles from a base (a histogram's bins);
- `Tiles`: rectangles shaded on a colour scale, or empty;
- `Texts`: short text at a place.

A mark's `style` is a closed set (a `Literal`, checked), which each renderer maps to its own drawing. Marks of a series
are grouped in a `Series`, which colours them by its place in the palette (None: a reference, grey); a rule's own
marks in a `Trace`. An item's `tags` are what a reader can inspect of it (its hover text, its arrival order), which the
page keeps as data attributes and a paper's figure drops.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple


class Tick(NamedTuple):
    """A tick's position and its label."""

    at: float
    text: str


@dataclass(frozen=True, kw_only=True)
class Axis:
    """An axis's extent and its ticks, and whether grid lines follow them (the value axis's do; a level axis's
    labels are enough)."""

    lo: float
    hi: float
    ticks: tuple[Tick, ...]
    grid: bool


#: How a point is drawn: an observation of a slice's unit; a forecast's observation; a ring round one a rule is met
#: on; a hover target (the page's alone); a rule's own reading (its marked points hollow); an estimate's centre, and
#: one no observation measured.
PointStyle = Literal["observation", "forecast", "ring", "hover", "trace", "estimate", "extrapolated"]
#: How an interval is drawn: a series' interval (wide and faint, a tick at its centre); a value's own error (thin ink).
BarStyle = Literal["interval", "error"]
#: How a line is drawn: a series' line (segment by segment, dotted where a unit was not measured); a rule's reading.
LineStyle = Literal["series", "trace"]
#: How a reference line is drawn: a fixed guide (dashed); the level 1 of a running rms; a rule's bound (labelled).
LevelStyle = Literal["guide", "unit", "bound"]
Orientation = Literal["upright", "across"]


@dataclass(frozen=True, kw_only=True)
class Dot:
    """A point at (x, y), hollow-marked or not (only a trace's points use it), and what a reader can inspect of it."""

    x: float
    y: float
    marked: bool
    tags: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class Points:
    style: PointStyle
    items: tuple[Dot, ...]


@dataclass(frozen=True, kw_only=True)
class Range:
    """An interval from `lo` to `hi` at `at` along the other axis, with its centre (NaN for no tick), drawn dotted or
    not."""

    at: float
    lo: float
    hi: float
    centre: float
    dotted: bool


@dataclass(frozen=True, kw_only=True)
class ErrorBars:
    style: BarStyle
    orientation: Orientation
    items: tuple[Range, ...]


@dataclass(frozen=True, kw_only=True)
class Across:
    """An interval's ends at x."""

    x: float
    lo: float
    hi: float


@dataclass(frozen=True, kw_only=True)
class Band:
    """An interval along x, in runs (a run broken where an end is missing): a run of one is drawn as a bar, since a
    band of one x has no width."""

    runs: tuple[tuple[Across, ...], ...]


@dataclass(frozen=True, kw_only=True)
class Vertex:
    x: float
    y: float
    dotted: bool


@dataclass(frozen=True, kw_only=True)
class Line:
    """A line through runs of vertices (a run broken where a value is missing): a segment is dotted when either end
    is, and a run of one is drawn as a square."""

    style: LineStyle
    runs: tuple[tuple[Vertex, ...], ...]


@dataclass(frozen=True, kw_only=True)
class Level:
    """A reference line at `at`, labelled (a rule's bound names its rule) or not (`label` empty)."""

    at: float
    label: str
    tags: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class Levels:
    """Reference lines across the plot, each at a y (`across`) or an x (`upright`)."""

    style: LevelStyle
    orientation: Orientation
    items: tuple[Level, ...]


@dataclass(frozen=True, kw_only=True)
class Span:
    lo: float
    hi: float


@dataclass(frozen=True, kw_only=True)
class Spans:
    """Fixed guide bands across the plot, from lo to hi in y."""

    items: tuple[Span, ...]


@dataclass(frozen=True, kw_only=True)
class Diagonal:
    """The line y = x across the plot: where a forecast's probability and its outcome's frequency agree."""


@dataclass(frozen=True, kw_only=True)
class Rect:
    """A rectangle from (x0, y0) to (x1, y1)."""

    x0: float
    x1: float
    y0: float
    y1: float
    tags: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class Bars:
    """Rectangles from a base, a series' colour (a histogram's bins)."""

    items: tuple[Rect, ...]


@dataclass(frozen=True, kw_only=True)
class Tile:
    """A cell: its rectangle, shaded in palette hue `hue` at `strength` in [0, 1], or empty (`hue` None: nothing to
    shade, drawn outlined and marked)."""

    rect: Rect
    hue: int | None
    strength: float


@dataclass(frozen=True, kw_only=True)
class Tiles:
    items: tuple[Tile, ...]


@dataclass(frozen=True, kw_only=True)
class Label:
    x: float
    y: float
    text: str


@dataclass(frozen=True, kw_only=True)
class Texts:
    """Short text, centred at each place (a cell's)."""

    items: tuple[Label, ...]


Mark = Points | ErrorBars | Band | Line | Levels | Spans | Diagonal | Bars | Tiles | Texts


@dataclass(frozen=True, kw_only=True)
class Series:
    """A series' marks, coloured by its place in the palette (`colour`), or grey and dashed for a reference (None)."""

    level: str
    colour: int | None
    marks: tuple[Mark, ...]


@dataclass(frozen=True, kw_only=True)
class Trace:
    """A rule's own reading (the running rms), named by its rule."""

    rule: str
    marks: tuple[Mark, ...]


Drawn = Mark | Series | Trace


@dataclass(frozen=True, kw_only=True)
class Plot:
    """One plotting area: its accessible name, its axes and their labels, its height (in a main panel's: 1 a panel,
    0.5 a strip under one), and its marks in drawing order."""

    label: str
    x: Axis
    y: Axis
    x_label: str
    y_label: str
    height: float
    marks: tuple[Drawn, ...]


@dataclass(frozen=True, kw_only=True)
class Panel:
    """One facet combination's levels and title (empty without facets), its plot and the strip under it, or None."""

    facet: tuple[str, ...]
    title: str
    main: Plot
    strip: Plot | None


@dataclass(frozen=True, kw_only=True)
class Entry:
    """A series in the legend, coloured as its `Series`."""

    level: str
    colour: int | None


#: A sample the paper's legend draws beside its words: a dotted line; an observation's point; a ring; a hollow
#: point.
KeySample = Literal["dotted", "observation", "ring", "hollow"]


@dataclass(frozen=True, kw_only=True)
class Key:
    sample: KeySample
    text: str


@dataclass(frozen=True, kw_only=True)
class Ramp:
    """A colour scale's key: from `lo` to `hi`, shaded in palette hues `hues` (one for a sequential scale, a negative
    and a positive one for a diverging one), with the ends' text."""

    hues: tuple[int, ...]
    lo: str
    hi: str
    text: str


@dataclass(frozen=True, kw_only=True)
class Legend:
    """The series, then what the marks mean: in words beside the legend for the page (`notes`, whose header already
    says what the numbers are), and as samples (`keys`) with a caption (`caption`, smaller when `caption_small`) for a
    paper's figure; and a colour scale's key, or None."""

    series: tuple[Entry, ...]
    notes: tuple[str, ...]
    keys: tuple[Key, ...]
    caption: str
    caption_small: bool
    ramp: Ramp | None


@dataclass(frozen=True, kw_only=True)
class Cells:
    """A table as text: its columns and its rows, what the CSV holds and the page's table view shows."""

    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, kw_only=True)
class Drawing:
    """A figure: its `heading` (the title, or a default for the page), the `title` a paper's figure carries (given,
    or none), what its numbers are (`meta`, the table's header), the legend, the panels with as many to a row as
    `columns` and each `width` main panels wide, and the table's cells."""

    heading: str
    title: str | None
    meta: tuple[str, ...]
    legend: Legend
    panels: tuple[Panel, ...]
    columns: int
    width: float
    cells: Cells
