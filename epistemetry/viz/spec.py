"""A figure as a spec (the slices spec §1.3-§1.4; the calibration views spec §7.5; the categories spec §1-§3): one
schema per figure, spelled three ways, read by one parser.

Every spec names its `figure`, required in every text spelling: `slice` (a belief's slice, `epistemetry.viz.slice`),
`calibration` (each observation against the forecast that chose it, `epistemetry.viz.forecast`) or `grid` (a matrix
of cells, `epistemetry.viz.grid`). `parse` resolves it once into the matching `Figure`, a `Plot`, a
`CalibrationPlot` or a `GridPlot`, whose fields it then reads, so nothing downstream asks which figure it has.

A slice's fields are `source`, `x`, `series`, `facets`, `where`, `interval`, `display`, `order`, `references`, `out`,
`title` and `y_label`; a calibration view's are `source`, `x`, `series`, `facets`, `where`, `view`, `display`,
`rules`, `order`, `references`, `out`, `title` and `y_label`; a grid's are `source`, `reading`, `out` and `title`. A
YAML spec (`epistemetry plot spec.yaml`) holds them as keys, the command line as flags (`epistemetry.viz.cli`), and
`plot(...)`, `calibration(...)` and `grid(...)` as keyword arguments; the first two are text, which `parse` turns into
the same typed fields the Python spellings take, and all three build their figure through one constructor
(`make_plot`, `make_calibration`, `make_grid`), so a spelling cannot drift from another. The source is `module:attr`,
resolved once (`resolve`), and the renderer is the output's suffix (`.html` the page, `.pdf` or `.svg` the paper's
figure), resolved once (`renderer_for`).

What a spelling may leave out is only what changes no number: the series' order (sorted levels, fixing only which
colour a level gets), the references, the cosmetics (`title`, `y_label`), and the facets and filters, whose absence
changes no row either (an attribute they would have split that varies makes two units share a cell, which the slice
refuses). A slice's x is `<attribute>:<log2|linear>`, `<attribute>:<ordinal|nominal>[:<level>,...]` (the levels'
order, their natural order when left out) or `<attribute>:sorted-<descending|ascending>`; its interval and display
are required in every spelling: `credible:0.95`, `predictive:0.9`, `observed:0.95`, `estimated:0.95`; `identity`, or
`module:attr` naming a `Display`. A calibration view's view is required: `standardized`, `on-scale:<level>` with its
display (required there, and refused elsewhere, since a transform of z means nothing), `pit:<bins>:<level>` or
`reliability:<bins>:<level>`; its x is the view's, required with `standardized` and `on-scale` (`arrival` or a slice's
coordinate) and refused with `pit` and `reliability`, which draw no forecast along x; its rules are the escalation
rules' records (`{type: epistemetry.Surprise, bound: 3.0}`, as a ledger holds them, revived by
`epistemetry.stats.records.revive`), none when left out. A grid's reading is required: `ranks:<item>:<descending|
ascending>` or `residuals:<rows>:<columns>:<mirror|no-mirror>`.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from epistemetry.stats.checks import BoundOnZ, DriftOfZ
from epistemetry.stats.records import revive
from epistemetry.viz import compose, forecast
from epistemetry.viz import grid as grids
from epistemetry.viz.forecast import (Along, Arrival, Calibration, CalibrationTable, ForecastSource, OnScale, Pit,
                                      Reliability, Standardized, View, XAxis)
from epistemetry.viz.grid import GridReading, GridTable, Ranks, Residuals
from epistemetry.viz.html import Html
from epistemetry.viz.slice import (IDENTITY, Coordinate, Credible, Display, Estimated, Interval, Linear, Log2,
                                   Nominal, Observed, Ordinal, Predictive, Slice, SliceSource, SliceTable, Sorted, take)
from epistemetry.viz.style import Renderer
from epistemetry.viz.tabular import write_csv

#: The figures a spec may name.
FIGURES = ("slice", "calibration", "grid")
#: Each figure's fields, and those every spelling must give.
SLICE_FIELDS = ("figure", "source", "x", "series", "facets", "where", "interval", "display", "order", "references",
                "out", "title", "y_label")
SLICE_REQUIRED = ("source", "x", "series", "interval", "display", "out")
CALIBRATION_FIELDS = ("figure", "source", "x", "series", "facets", "where", "view", "display", "rules", "order",
                      "references", "out", "title", "y_label")
CALIBRATION_REQUIRED = ("source", "series", "view", "out")
GRID_FIELDS = ("figure", "source", "reading", "out", "title")
GRID_REQUIRED = ("source", "reading", "out")


class Figure(Protocol):
    """A parsed spec: a figure to draw from a source named `module:attr`."""

    @property
    def out(self) -> Path: ...

    def run(self, source: str) -> str:
        """Resolve `source`, draw the figure and its table's CSV beside it, and say what was written."""
        ...


@dataclass(frozen=True, kw_only=True)
class Plot:
    """A slice's figure: its slice, the file it is drawn to (its table's CSV beside it, `<stem>.csv`), and the
    cosmetics."""

    slice: Slice
    out: Path
    title: str | None
    y_label: str | None

    def run(self, source: str) -> str:
        table = draw(resolve_source(source), self)
        return (f"{self.out} ({len(table.lines)} lines, {len(table.points)} points; table "
                f"{self.out.with_suffix('.csv')})")


@dataclass(frozen=True, kw_only=True)
class CalibrationPlot:
    """A calibration view's figure: its spec, the file it is drawn to (its table's CSV beside it, `<stem>.csv`), and
    the cosmetics."""

    calibration: Calibration
    out: Path
    title: str | None
    y_label: str | None

    def run(self, source: str) -> str:
        table = draw_calibration(resolve_forecasts(source), self)
        marked = sum(1 for r in table.rows if r.marks)
        return (f"{self.out} ({len(table.rows)} forecasts in {len(table.panels)} panels, {marked} marked; table "
                f"{self.out.with_suffix('.csv')})")


@dataclass(frozen=True, kw_only=True)
class GridPlot:
    """A grid's figure: its reading, the file it is drawn to (its table's CSV beside it, `<stem>.csv`), and the
    title."""

    reading: GridReading
    out: Path
    title: str | None

    def run(self, source: str) -> str:
        table = draw_grid(resolve(source), self)
        return (f"{self.out} ({len(table.row_levels)} rows by {len(table.column_levels)} columns; table "
                f"{self.out.with_suffix('.csv')})")


def _levels(name: str, v: object) -> tuple[str, ...]:
    """A sequence of levels as a tuple, a bare string refused (it would read as its characters)."""
    if isinstance(v, str) or not isinstance(v, Sequence) or not all(isinstance(x, str) for x in v):
        raise TypeError(f"{name} is a sequence of strings, got {v!r}")
    return tuple(v)


def make_plot(*, x: Coordinate, series: str, facets: Sequence[str], where: Mapping[str, Sequence[str]],
              interval: Interval, display: Display, order: Sequence[str] | None, references: Sequence[str],
              out: str | Path, title: str | None, y_label: str | None) -> Plot:
    """The one constructor every spelling's `Plot` goes through."""
    return Plot(slice=Slice(x=x, series=series, facets=_levels("facets", facets),
                            where={a: _levels(f"where[{a!r}]", v) for a, v in where.items()}, interval=interval,
                            display=display, order=None if order is None else _levels("order", order),
                            references=_levels("references", references)),
                out=Path(out), title=title, y_label=y_label)


def make_calibration(*, series: str, facets: Sequence[str], where: Mapping[str, Sequence[str]], view: View,
                     rules: Sequence[BoundOnZ | DriftOfZ], order: Sequence[str] | None, references: Sequence[str],
                     out: str | Path, title: str | None, y_label: str | None) -> CalibrationPlot:
    """The one constructor every spelling's `CalibrationPlot` goes through."""
    return CalibrationPlot(
        calibration=Calibration(series=series, facets=_levels("facets", facets),
                                where={a: _levels(f"where[{a!r}]", v) for a, v in where.items()},
                                order=None if order is None else _levels("order", order),
                                references=_levels("references", references), view=view, rules=tuple(rules)),
        out=Path(out), title=title, y_label=y_label)


def make_grid(*, reading: GridReading, out: str | Path, title: str | None) -> GridPlot:
    """The one constructor every spelling's `GridPlot` goes through."""
    return GridPlot(reading=reading, out=Path(out), title=title)


def resolve(spelled: str) -> object:
    """`module:attr`'s object, imported once."""
    module, sep, attr = spelled.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"expected module:attr, got {spelled!r}")
    return getattr(importlib.import_module(module), attr)


def resolve_source(spelled: str) -> SliceSource:
    obj = resolve(spelled)
    if not isinstance(obj, SliceSource):
        raise TypeError(f"{spelled} is a {type(obj).__name__}, not a slice source (units, belief, observations)")
    return obj


def resolve_forecasts(spelled: str) -> ForecastSource:
    obj = resolve(spelled)
    if not isinstance(obj, ForecastSource):
        raise TypeError(f"{spelled} is a {type(obj).__name__}, not a forecast source (forecasts)")
    return obj


#: How a coordinate is spelled, for a refusal.
COORDINATES = ("<attribute>:log2, <attribute>:linear, <attribute>:ordinal[:<level>,...], "
               "<attribute>:nominal[:<level>,...] or <attribute>:sorted-<descending|ascending>")


def _coordinate(spelled: str) -> Coordinate:
    attribute, _, rest = spelled.partition(":")
    kind, has_order, levels = rest.partition(":")
    if not attribute or not kind:
        raise ValueError(f"x is {COORDINATES}, got {spelled!r}")
    order = tuple(levels.split(",")) if has_order else None
    if order is not None and kind not in ("ordinal", "nominal"):
        raise ValueError(f"only an ordinal or nominal x takes an order, got {spelled!r}")
    match kind:
        case "log2":
            return Log2(attribute=attribute)
        case "linear":
            return Linear(attribute=attribute)
        case "ordinal":
            return Ordinal(attribute=attribute, order=order)
        case "nominal":
            return Nominal(attribute=attribute, order=order)
        case "sorted-descending":
            return Sorted(attribute=attribute, descending=True)
        case "sorted-ascending":
            return Sorted(attribute=attribute, descending=False)
    raise ValueError(f"x is {COORDINATES}, got {kind!r} in {spelled!r}")


def _x_axis(spelled: str) -> XAxis:
    return Arrival() if spelled == "arrival" else Along(coordinate=_coordinate(spelled))


def _interval(spelled: str) -> Interval:
    kind, _, level_text = spelled.partition(":")
    try:
        level = float(level_text)
    except ValueError:
        raise ValueError(f"an interval is <credible|predictive|observed|estimated>:<level>, got {spelled!r}") \
            from None
    match kind:
        case "credible":
            return Credible(level=level)
        case "predictive":
            return Predictive(level=level)
        case "observed":
            return Observed(level=level)
        case "estimated":
            return Estimated(level=level)
    raise ValueError(f"an interval is credible, predictive, observed or estimated, got {kind!r} in {spelled!r}")


def _display(spelled: str) -> Display:
    if spelled == "identity":
        return IDENTITY
    obj = resolve(spelled)
    if not isinstance(obj, Display):
        raise TypeError(f"{spelled} is a {type(obj).__name__}, not a Display (a name and a monotone transform)")
    return obj


#: How a view is spelled, for a refusal.
VIEWS = "standardized, on-scale:<level>, pit:<bins>:<level> or reliability:<bins>:<level>"


def _number(spelled: str, text: str, kind: type[int] | type[float]) -> float:
    try:
        return kind(text)
    except ValueError:
        raise ValueError(f"a view is {VIEWS}, got {spelled!r}") from None


def _no_display(kind: str, display: str | None) -> None:
    if display is not None:
        raise ValueError(f"view {kind} draws no value on its own scale, and a display would mean nothing: give no "
                         f"display")


def _no_x(kind: str, x: str | None) -> None:
    if x is not None:
        raise ValueError(f"view {kind} draws no forecast along x (its x is the {'PIT' if kind == 'pit' else 'p'}): "
                         f"give no x")


def _given_x(kind: str, x: str | None) -> XAxis:
    if x is None:
        raise ValueError(f"view {kind} draws each forecast along x, and its x is never defaulted: give one (arrival, "
                         f"or {COORDINATES})")
    return _x_axis(x)


def _view(spelled: str, *, display: str | None, x: str | None) -> View:
    """The view `spelled` names, with its x and display: each required where the view draws them, and refused where
    it does not. The spelling is read first, so a misspelled view is refused as one."""
    kind, _, rest = spelled.partition(":")
    match kind, rest.split(":") if rest else []:
        case "standardized", []:
            _no_display(kind, display)
            return Standardized(x=_given_x(kind, x))
        case "on-scale", [level_text]:
            level = _number(spelled, level_text, float)
            if display is None:
                raise ValueError("view on-scale draws the values, and its display is never defaulted: give one "
                                 "(identity, or module:attr naming a Display)")
            return OnScale(x=_given_x(kind, x), level=level, display=_display(display))
        case "pit", [bins, level_text]:
            n, level = int(_number(spelled, bins, int)), _number(spelled, level_text, float)
            _no_x(kind, x)
            _no_display(kind, display)
            return Pit(bins=n, level=level)
        case "reliability", [bins, level_text]:
            n, level = int(_number(spelled, bins, int)), _number(spelled, level_text, float)
            _no_x(kind, x)
            _no_display(kind, display)
            return Reliability(bins=n, level=level)
    raise ValueError(f"a view is {VIEWS}, got {spelled!r}")


#: How a grid's reading is spelled, for a refusal.
READINGS = "ranks:<item>:<descending|ascending> or residuals:<rows>:<columns>:<mirror|no-mirror>"


def _reading(spelled: str) -> GridReading:
    match spelled.split(":"):
        case ["ranks", item, "descending" | "ascending" as end] if item:
            return Ranks(item=item, descending=end == "descending")
        case ["residuals", rows, columns, "mirror" | "no-mirror" as mirror] if rows and columns:
            return Residuals(rows=rows, columns=columns, mirror=mirror == "mirror")
    raise ValueError(f"a grid's reading is {READINGS}, got {spelled!r}")


def _rule(record: object) -> BoundOnZ | DriftOfZ:
    """A rule from its record, as a ledger holds it; refused unless it is one the figure draws."""
    if not isinstance(record, Mapping):
        raise TypeError(f"a rule is its record, a mapping naming its type (type: epistemetry.Surprise), got "
                        f"{record!r}")
    return forecast.as_rule(revive(record))


def _text(name: str, v: object) -> str:
    """A scalar of a spec as text: YAML reads `V: 5000` as a number, and a level is its spelling."""
    if isinstance(v, (str, int, float)) and not isinstance(v, bool):
        return str(v)
    raise TypeError(f"{name} is a string or a number, got {v!r}")


def _text_list(name: str, v: object) -> list[str]:
    """One level or a list of them, as text."""
    return [_text(name, x) for x in v] if isinstance(v, list) else [_text(name, v)]


def _checked(raw: Mapping[str, object], *, figure: str, fields: tuple[str, ...], required: tuple[str, ...]) -> None:
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ValueError(f"unknown fields {unknown}; a {figure} spec's fields are {list(fields)}")
    missing = [k for k in required if raw.get(k) is None]
    if missing:
        raise ValueError(f"a {figure} spec must give {missing}: what changes what the figure says is never "
                         f"defaulted")


def _where(raw: Mapping[str, object]) -> dict[str, list[str]]:
    where = raw.get("where") or {}
    if not isinstance(where, Mapping):
        raise TypeError(f"where maps an attribute to its levels kept, got {where!r}")
    return {_text("where", a): _text_list(f"where[{a!r}]", v) for a, v in where.items()}


def _optional(raw: Mapping[str, object], name: str) -> str | None:
    v = raw.get(name)
    return None if v is None else _text(name, v)


def _slice_plot(raw: Mapping[str, object]) -> Plot:
    _checked(raw, figure="slice", fields=SLICE_FIELDS, required=SLICE_REQUIRED)
    order = raw.get("order")
    return make_plot(x=_coordinate(_text("x", raw["x"])), series=_text("series", raw["series"]),
                     facets=_text_list("facets", raw.get("facets") or []), where=_where(raw),
                     interval=_interval(_text("interval", raw["interval"])),
                     display=_display(_text("display", raw["display"])),
                     order=None if order is None else _text_list("order", order),
                     references=_text_list("references", raw.get("references") or []),
                     out=_text("out", raw["out"]), title=_optional(raw, "title"), y_label=_optional(raw, "y_label"))


def _calibration_plot(raw: Mapping[str, object]) -> CalibrationPlot:
    _checked(raw, figure="calibration", fields=CALIBRATION_FIELDS, required=CALIBRATION_REQUIRED)
    order, rules = raw.get("order"), raw.get("rules") or []
    if not isinstance(rules, list):
        raise TypeError(f"rules is a list of rules' records, got {rules!r}")
    return make_calibration(series=_text("series", raw["series"]),
                            facets=_text_list("facets", raw.get("facets") or []), where=_where(raw),
                            view=_view(_text("view", raw["view"]), display=_optional(raw, "display"),
                                       x=_optional(raw, "x")),
                            rules=[_rule(r) for r in rules],
                            order=None if order is None else _text_list("order", order),
                            references=_text_list("references", raw.get("references") or []),
                            out=_text("out", raw["out"]), title=_optional(raw, "title"),
                            y_label=_optional(raw, "y_label"))


def _grid_plot(raw: Mapping[str, object]) -> GridPlot:
    _checked(raw, figure="grid", fields=GRID_FIELDS, required=GRID_REQUIRED)
    return make_grid(reading=_reading(_text("reading", raw["reading"])), out=_text("out", raw["out"]),
                     title=_optional(raw, "title"))


def parse(raw: Mapping[str, object]) -> tuple[str, Figure]:
    """A spec's text (a YAML document's mapping, or the flags as one) as the source's `module:attr` and the figure
    its `figure` field names, read by that figure's fields."""
    figure = raw.get("figure")
    if figure == "slice":
        plot: Figure = _slice_plot(raw)
    elif figure == "calibration":
        plot = _calibration_plot(raw)
    elif figure == "grid":
        plot = _grid_plot(raw)
    else:
        raise ValueError(f"a spec names its figure, one of {list(FIGURES)}; got {figure!r}")
    return _text("source", raw["source"]), plot


def overlay(spec: Mapping[str, object], flags: Mapping[str, object]) -> dict[str, object]:
    """A saved spec with the fields its flags give replaced; `where` is replaced attribute by attribute, so
    `--where V=10000` changes V's levels and keeps the spec's other filters."""
    out = dict(spec)
    for k, v in flags.items():
        if k == "where":
            base = out.get("where") or {}
            if not isinstance(base, Mapping) or not isinstance(v, Mapping):
                raise TypeError(f"where maps an attribute to its levels kept, got {base!r} and {v!r}")
            out["where"] = {**base, **v}
        else:
            out[k] = v
    return out


def renderer_for(out: Path) -> Renderer:
    """The renderer the output's suffix names: `.html` the page, `.pdf` or `.svg` the paper's figure (the `viz`
    extra's matplotlib, imported only here)."""
    suffix = out.suffix.lower()
    if suffix == ".html":
        return Html()
    if suffix in (".pdf", ".svg"):
        from epistemetry.viz.mpl import Mpl
        return Mpl()
    raise ValueError(f"{out.name}: a figure is .html, .pdf or .svg")


def draw(source: SliceSource, plot: Plot) -> SliceTable:
    """A slice's figure and its table's CSV beside it (`<stem>.csv`); the table returned."""
    renderer = renderer_for(plot.out)
    table = take(source, plot.slice)
    plot.out.parent.mkdir(parents=True, exist_ok=True)
    renderer.draw(compose.slice(table, title=plot.title, y_label=plot.y_label), plot.out)
    write_csv(table, plot.out.with_suffix(".csv"))
    return table


def draw_calibration(source: ForecastSource, plot: CalibrationPlot) -> CalibrationTable:
    """A calibration view's figure and its table's CSV beside it (`<stem>.csv`); the table returned."""
    renderer = renderer_for(plot.out)
    table = forecast.take(source, plot.calibration)
    plot.out.parent.mkdir(parents=True, exist_ok=True)
    renderer.draw(compose.calibration(table, title=plot.title, y_label=plot.y_label), plot.out)
    write_csv(table, plot.out.with_suffix(".csv"))
    return table


def draw_grid(source: object, plot: GridPlot) -> GridTable:
    """A grid's figure and its table's CSV beside it (`<stem>.csv`); the table returned. The reading refuses a source
    of a kind it does not read."""
    renderer = renderer_for(plot.out)
    table = grids.take(source, plot.reading)
    plot.out.parent.mkdir(parents=True, exist_ok=True)
    renderer.draw(compose.grid(table, title=plot.title), plot.out)
    write_csv(table, plot.out.with_suffix(".csv"))
    return table


def plot(source: SliceSource, *, x: Coordinate, series: str, facets: Sequence[str] = (),
         where: Mapping[str, Sequence[str]] | None = None, interval: Interval, display: Display,
         order: Sequence[str] | None = None, references: Sequence[str] = (), out: str | Path,
         title: str | None = None, y_label: str | None = None) -> SliceTable:
    """Draw a slice of `source` to `out`, its table's CSV beside it, from Python (a notebook, a script). The edge of
    the schema: what it leaves out is only what changes no number (the module's doc); the interval and the display
    have no default."""
    return draw(source, make_plot(x=x, series=series, facets=facets, where={} if where is None else where,
                                  interval=interval, display=display, order=order, references=references, out=out,
                                  title=title, y_label=y_label))


def calibration(source: ForecastSource, *, series: str, facets: Sequence[str] = (),
                where: Mapping[str, Sequence[str]] | None = None, view: View,
                rules: Sequence[BoundOnZ | DriftOfZ] = (), order: Sequence[str] | None = None,
                references: Sequence[str] = (), out: str | Path, title: str | None = None,
                y_label: str | None = None) -> CalibrationTable:
    """Draw each forecast of `source` against its observation to `out`, its table's CSV beside it, from Python. The
    edge of the schema: what it leaves out is only what changes no number (the module's doc), and the rules, which
    draw none when left out; the view (with its x) has no default."""
    return draw_calibration(source, make_calibration(series=series, facets=facets,
                                                     where={} if where is None else where, view=view, rules=rules,
                                                     order=order, references=references, out=out, title=title,
                                                     y_label=y_label))


def grid(source: object, *, reading: GridReading, out: str | Path, title: str | None = None) -> GridTable:
    """Draw `reading` of `source` as a grid to `out`, its table's CSV beside it, from Python. The reading has no
    default; the title changes no number."""
    return draw_grid(source, make_grid(reading=reading, out=out, title=title))
