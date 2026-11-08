"""A figure as a spec (the slices spec §1.3-§1.4; the calibration views spec §7.5): one schema per figure, spelled
three ways, read by one parser.

Every spec names its `figure`, required in every text spelling: `slice` (a belief's slice,
`epistemetry.viz.slice`) or `calibration` (each observation against the forecast that chose it,
`epistemetry.viz.forecast`). `parse` resolves it once into the matching `Figure`, a `Plot` or a `CalibrationPlot`,
whose fields it then reads, so nothing downstream asks which figure it has.

A slice's fields are `source`, `x`, `series`, `facets`, `where`, `interval`, `display`, `order`, `references`, `out`,
`title` and `y_label`; a calibration view's are `source`, `x`, `series`, `facets`, `where`, `view`, `display`,
`rules`, `order`, `references`, `out`, `title` and `y_label`. A YAML spec (`epistemetry plot spec.yaml`) holds them as
keys, the command line as flags (`epistemetry.viz.cli`), and `plot(...)` and `calibration(...)` as keyword arguments;
the first two are text, which `parse` turns into the same typed fields the Python spellings take, and all three build
their figure through one constructor (`make_plot`, `make_calibration`), so a spelling cannot drift from another. The
source is `module:attr`, resolved once (`resolve`), and the renderer is the output's suffix (`.html` the page, `.pdf`
or `.svg` the paper's figure), resolved once (`renderer_for`).

What a spelling may leave out is only what changes no number: the series' order (sorted levels, fixing only which
colour a level gets), the references, the cosmetics (`title`, `y_label`), and the facets and filters, whose absence
changes no row either (an attribute they would have split that varies makes two units share a cell, which the slice
refuses). A slice's interval and display are required in every spelling: `credible:0.95`, `predictive:0.9`,
`observed:0.95`; `identity`, or `module:attr` naming a `Display`. A calibration view's view is required:
`standardized`, or `on-scale:<level>` with its display (required there, and refused with `standardized`, since a
transform of z means nothing); its x is `arrival` or `<attribute>:<log2|linear>`; its rules are the escalation rules'
records (`{type: epistemetry.Surprise, bound: 3.0}`, as a ledger holds them, revived by
`epistemetry.stats.records.revive`), none when left out.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from epistemetry.stats.checks import BoundOnZ, DriftOfZ
from epistemetry.stats.records import revive
from epistemetry.viz import forecast
from epistemetry.viz.forecast import (Along, Arrival, Calibration, CalibrationTable, ForecastSource, OnScale,
                                      Standardized, View, XAxis)
from epistemetry.viz.html import Html
from epistemetry.viz.slice import (IDENTITY, Coordinate, Credible, Display, Interval, Linear, Log2, Observed,
                                   Predictive, Slice, SliceSource, SliceTable, take, write_csv)
from epistemetry.viz.style import Renderer

#: The figures a spec may name.
FIGURES = ("slice", "calibration")
#: Each figure's fields, and those every spelling must give.
SLICE_FIELDS = ("figure", "source", "x", "series", "facets", "where", "interval", "display", "order", "references",
                "out", "title", "y_label")
SLICE_REQUIRED = ("source", "x", "series", "interval", "display", "out")
CALIBRATION_FIELDS = ("figure", "source", "x", "series", "facets", "where", "view", "display", "rules", "order",
                      "references", "out", "title", "y_label")
CALIBRATION_REQUIRED = ("source", "x", "series", "view", "out")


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


def make_calibration(*, x: XAxis, series: str, facets: Sequence[str], where: Mapping[str, Sequence[str]],
                     view: View, rules: Sequence[BoundOnZ | DriftOfZ], order: Sequence[str] | None,
                     references: Sequence[str], out: str | Path, title: str | None,
                     y_label: str | None) -> CalibrationPlot:
    """The one constructor every spelling's `CalibrationPlot` goes through."""
    return CalibrationPlot(
        calibration=Calibration(x=x, series=series, facets=_levels("facets", facets),
                                where={a: _levels(f"where[{a!r}]", v) for a, v in where.items()},
                                order=None if order is None else _levels("order", order),
                                references=_levels("references", references), view=view, rules=tuple(rules)),
        out=Path(out), title=title, y_label=y_label)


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


def _coordinate(spelled: str) -> Coordinate:
    attribute, _, kind = spelled.rpartition(":")
    if not attribute:
        raise ValueError(f"x is <attribute>:log2 or <attribute>:linear, got {spelled!r}")
    match kind:
        case "log2":
            return Log2(attribute=attribute)
        case "linear":
            return Linear(attribute=attribute)
    raise ValueError(f"x's coordinate is log2 or linear, got {kind!r} in {spelled!r}")


def _x_axis(spelled: str) -> XAxis:
    return Arrival() if spelled == "arrival" else Along(coordinate=_coordinate(spelled))


def _interval(spelled: str) -> Interval:
    kind, _, level_text = spelled.partition(":")
    try:
        level = float(level_text)
    except ValueError:
        raise ValueError(f"an interval is <credible|predictive|observed>:<level>, got {spelled!r}") from None
    match kind:
        case "credible":
            return Credible(level=level)
        case "predictive":
            return Predictive(level=level)
        case "observed":
            return Observed(level=level)
    raise ValueError(f"an interval is credible, predictive or observed, got {kind!r} in {spelled!r}")


def _display(spelled: str) -> Display:
    if spelled == "identity":
        return IDENTITY
    obj = resolve(spelled)
    if not isinstance(obj, Display):
        raise TypeError(f"{spelled} is a {type(obj).__name__}, not a Display (a name and a monotone transform)")
    return obj


def _view(spelled: str, display: str | None) -> View:
    """`standardized` (no display), or `on-scale:<level>` with its display."""
    if spelled == "standardized":
        if display is not None:
            raise ValueError("view standardized draws z, and a transform of z means nothing: give no display")
        return Standardized()
    kind, _, level_text = spelled.partition(":")
    if kind != "on-scale":
        raise ValueError(f"a view is standardized or on-scale:<level>, got {spelled!r}")
    try:
        level = float(level_text)
    except ValueError:
        raise ValueError(f"a view is standardized or on-scale:<level>, got {spelled!r}") from None
    if display is None:
        raise ValueError("view on-scale draws the values, and its display is never defaulted: give one (identity, or "
                         "module:attr naming a Display)")
    return OnScale(level=level, display=_display(display))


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
    return make_calibration(x=_x_axis(_text("x", raw["x"])), series=_text("series", raw["series"]),
                            facets=_text_list("facets", raw.get("facets") or []), where=_where(raw),
                            view=_view(_text("view", raw["view"]), _optional(raw, "display")),
                            rules=[_rule(r) for r in rules],
                            order=None if order is None else _text_list("order", order),
                            references=_text_list("references", raw.get("references") or []),
                            out=_text("out", raw["out"]), title=_optional(raw, "title"),
                            y_label=_optional(raw, "y_label"))


def parse(raw: Mapping[str, object]) -> tuple[str, Figure]:
    """A spec's text (a YAML document's mapping, or the flags as one) as the source's `module:attr` and the figure
    its `figure` field names, read by that figure's fields."""
    figure = raw.get("figure")
    if figure == "slice":
        plot: Figure = _slice_plot(raw)
    elif figure == "calibration":
        plot = _calibration_plot(raw)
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


def renderer_for(out: Path, *, title: str | None, y_label: str | None) -> Renderer:
    """The renderer the output's suffix names: `.html` the page, `.pdf` or `.svg` the paper's figure (the `viz`
    extra's matplotlib, imported only here)."""
    suffix = out.suffix.lower()
    if suffix == ".html":
        return Html(title=title, y_label=y_label)
    if suffix in (".pdf", ".svg"):
        from epistemetry.viz.mpl import Mpl
        return Mpl(title=title, y_label=y_label)
    raise ValueError(f"{out.name}: a figure is .html, .pdf or .svg")


def draw(source: SliceSource, plot: Plot) -> SliceTable:
    """A slice's figure and its table's CSV beside it (`<stem>.csv`); the table returned."""
    renderer = renderer_for(plot.out, title=plot.title, y_label=plot.y_label)
    table = take(source, plot.slice)
    plot.out.parent.mkdir(parents=True, exist_ok=True)
    renderer.slice(table, plot.out)
    write_csv(table, plot.out.with_suffix(".csv"))
    return table


def draw_calibration(source: ForecastSource, plot: CalibrationPlot) -> CalibrationTable:
    """A calibration view's figure and its table's CSV beside it (`<stem>.csv`); the table returned."""
    renderer = renderer_for(plot.out, title=plot.title, y_label=plot.y_label)
    table = forecast.take(source, plot.calibration)
    plot.out.parent.mkdir(parents=True, exist_ok=True)
    renderer.calibration(table, plot.out)
    forecast.write_csv(table, plot.out.with_suffix(".csv"))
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


def calibration(source: ForecastSource, *, x: XAxis, series: str, facets: Sequence[str] = (),
                where: Mapping[str, Sequence[str]] | None = None, view: View,
                rules: Sequence[BoundOnZ | DriftOfZ] = (), order: Sequence[str] | None = None,
                references: Sequence[str] = (), out: str | Path, title: str | None = None,
                y_label: str | None = None) -> CalibrationTable:
    """Draw each forecast of `source` against its observation to `out`, its table's CSV beside it, from Python. The
    edge of the schema: what it leaves out is only what changes no number (the module's doc), and the rules, which
    draw none when left out; the view and the x axis have no default."""
    return draw_calibration(source, make_calibration(x=x, series=series, facets=facets,
                                                     where={} if where is None else where, view=view, rules=rules,
                                                     order=order, references=references, out=out, title=title,
                                                     y_label=y_label))
