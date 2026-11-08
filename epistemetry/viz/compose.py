"""Each figure as a composition of marks, built once from its table (docs/superpowers/specs/
2026-11-08-categories-pit-and-grids.md §0), which every renderer draws: so a page and a paper's figure cannot draw one
table differently, and a new figure costs no renderer code.

A slice (`slice`): small multiples, one panel per facet combination on shared axes; each series its interval as a band
and its centre as a line, dotted across a unit no observation measured, a lone unit's interval as a bar; the
observations as points; references grey and dashed.

A calibration view (`calibration`): the same grid; each observation a point coloured by its series, over the view's
fixed band (+-1) and dashed lines (+-2) on z, or over its predictive interval with its own error bar on the value's
scale; the rules' lines, and each observation a rule is met on ringed; under each panel, the running rms with its lines
and the points past them marked, and beside it the note that observations chosen together are correlated.

Hovering a unit, a point or an observation says its numbers (an observation's attributes among them); the tables'
cells are the CSV's rows.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from epistemetry.viz.forecast import CORRELATED, CalibrationTable, ForecastRow, drift_note
from epistemetry.viz.forecast import header as calibration_header
from epistemetry.viz.forecast import rows as calibration_rows
from epistemetry.viz.marks import (Across, Axis, Band, Cells, Dot, Drawing, Drawn, Entry, ErrorBars, Key, Legend,
                                   Level, Levels, Line, Mark, Panel, Plot, Points, Range, Series, Span, Spans, Trace,
                                   Vertex)
from epistemetry.viz.slice import Line as UnitLine
from epistemetry.viz.slice import SliceTable
from epistemetry.viz.slice import header as slice_header
from epistemetry.viz.slice import rows as slice_rows
from epistemetry.viz.style import COLUMNS, LEVEL_TICKS, level_axis, round_axis


class Cut(Protocol):
    """What the tables cut by series and facets share, which the palette, the grid and the panels' titles read."""

    @property
    def series(self) -> str: ...

    @property
    def facets(self) -> tuple[str, ...]: ...

    @property
    def panels(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def order(self) -> tuple[str, ...]: ...

    @property
    def references(self) -> tuple[str, ...]: ...


def colour(table: Cut, level: str) -> int | None:
    """A series level's place in the palette, or None for a reference."""
    return None if level in table.references else table.order.index(level)


def columns(table: Cut) -> int:
    """How many panels a row of the grid holds."""
    return min(len(table.panels), COLUMNS)


def drawn(table: Cut) -> tuple[str, ...]:
    """The series drawn, in the table's order, references last."""
    return (*table.order, *table.references)


def panel_title(table: Cut, facet: tuple[str, ...]) -> str:
    return ", ".join(f"{a}={v}" for a, v in zip(table.facets, facet, strict=True))


def entries(table: Cut) -> tuple[Entry, ...]:
    return tuple(Entry(level=s, colour=colour(table, s)) for s in drawn(table))


def cells(text: tuple[Sequence[str], Sequence[Sequence[str]]]) -> Cells:
    columns_, body = text
    return Cells(columns=tuple(columns_), rows=tuple(tuple(r) for r in body))


def fmt(v: float) -> str:
    """A number for a reader: four significant figures, `none` where there is none."""
    return "none" if math.isnan(v) else f"{v:.4g}"


# ---------------------------------------------------------------------------------------------------------------------
# The slice
# ---------------------------------------------------------------------------------------------------------------------


def x_axis(table: SliceTable) -> Axis:
    """Every x level the table holds, at its coordinate, shared by every panel."""
    return level_axis(((ln.x, ln.level) for ln in table.lines), grid=False)


def y_axis(table: SliceTable) -> Axis:
    """Every finite number the table draws, padded, shared by every panel, with round ticks."""
    return round_axis([*(v for ln in table.lines for v in (ln.centre, ln.lo, ln.hi)),
                       *(p.value for p in table.points)], grid=True)


def series_lines(table: SliceTable, facet: tuple[str, ...]) -> list[tuple[str, list[UnitLine]]]:
    """A panel's lines, by series in the table's order (references last), each sorted along x."""
    by: dict[str, list[UnitLine]] = {}
    for ln in table.lines:
        if ln.facet == facet:
            by.setdefault(ln.series, []).append(ln)
    return [(s, sorted(by[s], key=lambda ln: ln.x)) for s in drawn(table) if s in by]


def runs(lines: Sequence[UnitLine], *, band: bool) -> list[list[UnitLine]]:
    """Consecutive lines with a centre (and both ends, for a `band`): a line or band is drawn through each run and
    broken where a unit has none."""
    out: list[list[UnitLine]] = [[]]
    for ln in lines:
        ok = math.isfinite(ln.centre) and (not band or (math.isfinite(ln.lo) and math.isfinite(ln.hi)))
        if ok:
            out[-1].append(ln)
        elif out[-1]:
            out.append([])
    return [r for r in out if r]


def _tip(table: SliceTable, ln: UnitLine) -> str:
    where = ", ".join(x for x in (panel_title(table, ln.facet), f"{table.series}={ln.series}",
                                  f"{table.x}={ln.level}") if x)
    ends = f" [{fmt(ln.lo)}, {fmt(ln.hi)}]" if math.isfinite(ln.lo) else ""
    notes = [n for n in (ln.note, "" if ln.measured else "no observation measured it") if n]
    return f"{where}: {fmt(ln.centre)}{ends}" + (f" ({'; '.join(dict.fromkeys(notes))})" if notes else "")


def _observations(table: SliceTable, facet: tuple[str, ...], series: str) -> Points:
    """The panel's observations of a series, each labelled by its own attributes."""
    items = []
    for p in table.points:
        if p.facet == facet and p.series == series and math.isfinite(p.value):
            tip = f"{table.series}={p.series}, {table.x}={p.level}: {fmt(p.value)}" + (
                f" ({p.label})" if p.label else "")
            items.append(Dot(x=p.x, y=p.value, marked=False, tags={"tip": tip}))
    return Points(style="observation", items=tuple(items))


def _slice_marks(table: SliceTable, facet: tuple[str, ...]) -> tuple[Drawn, ...]:
    out: list[Drawn] = []
    for series, lines in series_lines(table, facet):
        band = Band(runs=tuple(tuple(Across(x=ln.x, lo=ln.lo, hi=ln.hi) for ln in run)
                               for run in runs(lines, band=True)))
        line = Line(style="series", runs=tuple(tuple(Vertex(x=ln.x, y=ln.centre, dotted=not ln.measured) for ln in run)
                                               for run in runs(lines, band=False)))
        hover = Points(style="hover", items=tuple(Dot(x=ln.x, y=ln.centre, marked=False, tags={"tip": _tip(table, ln)})
                                                  for ln in lines if math.isfinite(ln.centre)))
        out.append(Series(level=series, colour=colour(table, series),
                          marks=(band, line, hover, _observations(table, facet, series))))
    return tuple(out)


def legend_note() -> str:
    return "dotted: a unit no observation measured (the model's extrapolation); points: the observations"


def slice(table: SliceTable, *, title: str | None, y_label: str | None) -> Drawing:
    """A slice's figure. `title` and `y_label` are cosmetic: None for a heading of the series (the page's; a paper's
    figure has none), and for the display's name."""
    y_text = y_label if y_label is not None else ("value" if table.display == "identity" else table.display)
    x, y = x_axis(table), y_axis(table)
    panels = tuple(Panel(facet=facet, title=panel_title(table, facet),
                         main=Plot(label=panel_title(table, facet), x=x, y=y, x_label=table.x, y_label=y_text,
                                   height=1.0, marks=_slice_marks(table, facet)),
                         strip=None)
                   for facet in table.panels)
    legend = Legend(series=entries(table), notes=(legend_note(),),
                    keys=(Key(sample="dotted", text="no observation (the model's)"),
                          Key(sample="observation", text="observation")),
                    caption=f"{table.interval} interval, centre the {table.centre}", caption_small=False, ramp=None)
    return Drawing(heading=title if title is not None else f"{table.series} by {table.x}", title=title,
                   meta=tuple(slice_header(table)), legend=legend, panels=panels, columns=columns(table), width=1.0,
                   cells=cells(slice_rows(table)))


# ---------------------------------------------------------------------------------------------------------------------
# The calibration view
# ---------------------------------------------------------------------------------------------------------------------


def calibration_x_axis(table: CalibrationTable) -> Axis:
    """Every forecast's place on x, shared by every panel: a tick per level when there are few, else round ticks."""
    at = {(r.x, r.level) for r in table.rows}
    return level_axis(at, grid=False) if len(at) <= LEVEL_TICKS else round_axis((r.x for r in table.rows), grid=False)


def calibration_y_axis(table: CalibrationTable) -> Axis:
    """Every point, centre, end and bar the table draws, its band, dashed lines and rules' lines, shared by every
    panel, with round ticks."""
    values = [v for r in table.rows for v in (r.y, r.centre, r.lo, r.hi, r.bar_lo, r.bar_hi)]
    values += [*table.dashed, *(b.at for b in table.bounds), *(table.band or ())]
    return round_axis(values, grid=True)


def rms_axis(table: CalibrationTable) -> Axis:
    """The running rms's values, 1 and the drift's lines, with round ticks."""
    lines = () if table.drift is None else (table.drift.lower, table.drift.upper)
    return round_axis([*(q.rms for q in table.running), 1.0, *lines], grid=True)


def calibration_note(table: CalibrationTable) -> str:
    """What the calibration figure's marks are."""
    notes = ["points: each observation against the forecast that chose it"]
    if table.bounds:
        notes.append("ringed: a surprise rule is met on it")
    if table.drift is not None:
        notes.append("hollow on the running rms: the drift rule is met there")
    return "; ".join(notes)


def _forecast_tip(table: CalibrationTable, r: ForecastRow) -> str:
    where = ", ".join(x for x in (panel_title(table, r.facet), f"{table.series}={r.series}", f"order {r.order}",
                                  f"batch {r.batch}") if x)
    numbers = (f"value {fmt(r.value)}, predictive mean {fmt(r.mean)}, variance {fmt(r.var)}, measurement "
               f"variance {fmt(r.measurement_var)}, z {fmt(r.z)}")
    marks = f"; met: {', '.join(r.marks)}" if r.marks else ""
    return f"{where}: {numbers}{marks}" + (f" ({r.label})" if r.label else "")


def _forecast_marks(table: CalibrationTable, rows: Sequence[ForecastRow]) -> tuple[Mark, ...]:
    """A series' observations: each one's predictive interval with its centre, its own error bar, its point, and a
    ring where a rule is met on it."""
    within = tuple(Range(at=r.x, lo=r.lo, hi=r.hi, centre=r.centre, dotted=False) for r in rows
                   if math.isfinite(r.lo) and math.isfinite(r.hi))
    own = tuple(Range(at=r.x, lo=r.bar_lo, hi=r.bar_hi, centre=math.nan, dotted=False) for r in rows
                if math.isfinite(r.bar_lo) and math.isfinite(r.bar_hi))
    points = tuple(Dot(x=r.x, y=r.y, marked=False, tags={"order": str(r.order), "tip": _forecast_tip(table, r)})
                   for r in rows)
    rings = tuple(Dot(x=r.x, y=r.y, marked=False, tags={"order": str(r.order), "marks": "; ".join(r.marks)})
                  for r in rows if r.marks)
    return (ErrorBars(style="interval", orientation="upright", items=within),
            ErrorBars(style="error", orientation="upright", items=own),
            Points(style="forecast", items=points), Points(style="ring", items=rings))


def _calibration_marks(table: CalibrationTable, facet: tuple[str, ...]) -> tuple[Drawn, ...]:
    out: list[Drawn] = []
    if table.band is not None:
        out.append(Spans(items=(Span(lo=table.band.lo, hi=table.band.hi),)))
    out.append(Levels(style="guide", orientation="across",
                      items=tuple(Level(at=v, label="", tags={}) for v in table.dashed)))
    out.append(Levels(style="bound", orientation="across",
                      items=tuple(Level(at=b.at, label=b.rule, tags={"rule": b.rule}) for b in table.bounds)))
    for series in drawn(table):
        rows = [r for r in table.rows if r.facet == facet and r.series == series]
        if rows:
            out.append(Series(level=series, colour=colour(table, series), marks=_forecast_marks(table, rows)))
    return tuple(out)


def _rms_marks(table: CalibrationTable, facet: tuple[str, ...]) -> tuple[Drawn, ...]:
    """The panel's running rms: 1 and the drift's lines, the curve, and its points, those the rule is met on
    marked."""
    assert table.drift is not None
    d = table.drift
    out: list[Drawn] = [Levels(style="unit", orientation="across", items=(Level(at=1.0, label="", tags={}),)),
                        Levels(style="guide", orientation="across",
                               items=(Level(at=d.upper, label="", tags={}), Level(at=d.lower, label="", tags={})))]
    points = [q for q in table.running if q.facet == facet]
    if points:
        dots = []
        for q in points:
            tip = (", ".join(x for x in (panel_title(table, facet), f"order {q.order}") if x)
                   + f": rms of the last {d.window} z's {fmt(q.rms)}" + (f"; met: {d.rule}" if q.marked else ""))
            dots.append(Dot(x=q.x, y=q.rms, marked=q.marked, tags={"order": str(q.order), "tip": tip}))
        out.append(Trace(rule=d.rule, marks=(
            Line(style="trace", runs=(tuple(Vertex(x=q.x, y=q.rms, dotted=False) for q in points),)),
            Points(style="trace", items=tuple(dots)))))
    return tuple(out)


def calibration(table: CalibrationTable, *, title: str | None, y_label: str | None) -> Drawing:
    """A calibration view's figure: its panels, each with the running rms's strip under it when a drift rule is
    drawn. `title` and `y_label` are cosmetic: None for a heading of the series (the page's), and for the view's own
    label (z, or the display's name)."""
    x, y = calibration_x_axis(table), calibration_y_axis(table)
    y_text = table.y_label if y_label is None else y_label
    panels = []
    for facet in table.panels:
        main = Plot(label=panel_title(table, facet), x=x, y=y, x_label=table.x, y_label=y_text, height=1.0,
                    marks=_calibration_marks(table, facet))
        strip = None if table.drift is None else Plot(
            label=f"{panel_title(table, facet)} running rms", x=x, y=rms_axis(table), x_label=table.x,
            y_label=f"rms, last {table.drift.window}", height=0.5, marks=_rms_marks(table, facet))
        panels.append(Panel(facet=facet, title=panel_title(table, facet), main=main, strip=strip))
    drift = [] if table.drift is None else [f"under each panel, the {drift_note(table.drift)}", CORRELATED]
    note = calibration_note(table)
    legend = Legend(series=entries(table), notes=(note, *drift),
                    keys=(Key(sample="ring", text="a surprise rule is met"),) if table.bounds else (),
                    caption="\n".join([f"{table.view}; {note}", *drift]), caption_small=True, ramp=None)
    return Drawing(heading=title if title is not None else f"{table.series}: each observation against its forecast",
                   title=title, meta=tuple(calibration_header(table)), legend=legend, panels=tuple(panels),
                   columns=columns(table), width=1.0, cells=cells(calibration_rows(table)))
