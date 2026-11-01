"""A figure as a spec (spec §1.3-§1.4): one schema, spelled three ways, read by one parser.

The schema's fields are `source`, `x`, `series`, `facets`, `where`, `interval`, `display`, `order`, `references`,
`out`, `title` and `y_label`. A YAML spec (`epistemetry plot spec.yaml`) holds them as keys, the command line as flags
(`epistemetry.viz.cli`), and `plot(...)` as keyword arguments; the first two are text, which `parse` turns into the
same typed fields `plot` takes, and all three build their `Plot` through `make_plot`, so a spelling cannot drift from
another. The source is `module:attr`, resolved once (`resolve`), and the renderer is the output's suffix (`.html` the
page, `.pdf` or `.svg` the paper's figure), resolved once (`renderer_for`).

What a spelling may leave out is only what changes no number: the series' order (sorted levels, fixing only which
colour a level gets), the references, the cosmetics (`title`, `y_label`), and the facets and filters, whose absence
changes no row either (an attribute they would have split that varies makes two units share a cell, which the slice
refuses). The interval and the display are required in every spelling: `credible:0.95`, `predictive:0.9`,
`observed:0.95`; `identity`, or `module:attr` naming a `Display`.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from epistemetry.viz.html import Html
from epistemetry.viz.slice import (IDENTITY, Coordinate, Credible, Display, Interval, Linear, Log2, Observed,
                                   Predictive, Slice, SliceSource, SliceTable, take, write_csv)
from epistemetry.viz.style import Renderer

#: Every field of the schema, and those every spelling must give.
FIELDS = ("source", "x", "series", "facets", "where", "interval", "display", "order", "references", "out", "title",
          "y_label")
REQUIRED = ("source", "x", "series", "interval", "display", "out")


@dataclass(frozen=True, kw_only=True)
class Plot:
    """A figure: its slice, the file it is drawn to (its table's CSV beside it, `<stem>.csv`), and the cosmetics."""

    slice: Slice
    out: Path
    title: str | None
    y_label: str | None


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


def _text(name: str, v: object) -> str:
    """A scalar of a spec as text: YAML reads `V: 5000` as a number, and a level is its spelling."""
    if isinstance(v, (str, int, float)) and not isinstance(v, bool):
        return str(v)
    raise TypeError(f"{name} is a string or a number, got {v!r}")


def _text_list(name: str, v: object) -> list[str]:
    """One level or a list of them, as text."""
    return [_text(name, x) for x in v] if isinstance(v, list) else [_text(name, v)]


def parse(raw: Mapping[str, object]) -> tuple[str, Plot]:
    """A spec's text (a YAML document's mapping, or the flags as one) as the source's `module:attr` and the `Plot`."""
    unknown = sorted(set(raw) - set(FIELDS))
    if unknown:
        raise ValueError(f"unknown fields {unknown}; a spec's fields are {list(FIELDS)}")
    missing = [k for k in REQUIRED if raw.get(k) is None]
    if missing:
        raise ValueError(f"a spec must give {missing}: the interval and the display are never defaulted, since each "
                         f"changes what the figure says")
    where = raw.get("where") or {}
    if not isinstance(where, Mapping):
        raise TypeError(f"where maps an attribute to its levels kept, got {where!r}")
    order = raw.get("order")
    title, y_label = raw.get("title"), raw.get("y_label")
    plot = make_plot(x=_coordinate(_text("x", raw["x"])), series=_text("series", raw["series"]),
                     facets=_text_list("facets", raw.get("facets") or []),
                     where={_text("where", a): _text_list(f"where[{a!r}]", v) for a, v in where.items()},
                     interval=_interval(_text("interval", raw["interval"])),
                     display=_display(_text("display", raw["display"])),
                     order=None if order is None else _text_list("order", order),
                     references=_text_list("references", raw.get("references") or []),
                     out=_text("out", raw["out"]), title=None if title is None else _text("title", title),
                     y_label=None if y_label is None else _text("y_label", y_label))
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


def renderer_for(plot: Plot) -> Renderer:
    """The renderer the output's suffix names: `.html` the page, `.pdf` or `.svg` the paper's figure (the `viz`
    extra's matplotlib, imported only here)."""
    suffix = plot.out.suffix.lower()
    if suffix == ".html":
        return Html(title=plot.title, y_label=plot.y_label)
    if suffix in (".pdf", ".svg"):
        from epistemetry.viz.mpl import Mpl
        return Mpl(title=plot.title, y_label=plot.y_label)
    raise ValueError(f"{plot.out.name}: a figure is .html, .pdf or .svg")


def draw(source: SliceSource, plot: Plot) -> SliceTable:
    """The figure and its table's CSV beside it (`<stem>.csv`); the table returned."""
    renderer = renderer_for(plot)
    table = take(source, plot.slice)
    plot.out.parent.mkdir(parents=True, exist_ok=True)
    renderer.render(table, plot.out)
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
