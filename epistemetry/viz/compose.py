"""Each figure as a composition of marks, built once from its table (docs/superpowers/specs/
2026-11-08-categories-pit-and-grids.md §0), which every renderer draws: so a page and a paper's figure cannot draw one
table differently, and a new figure costs no renderer code.

A slice (`slice`): small multiples, one panel per facet combination on shared axes; each series its interval as a band
and its centre as a line, dotted across a unit no observation measured, a lone unit's interval as a bar; the
observations as points; references grey and dashed. On a nominal x, a forest instead: the levels down the page, the
values across, each unit its interval as a bar and its centre as a point (hollow where no observation measured it),
the series side by side, and no line between levels.

A calibration view (`calibration`): the same grid; each observation a point coloured by its series, over the view's
fixed band (+-1) and dashed lines (+-2) on z, or over its predictive interval with its own error bar on the value's
scale; the rules' lines, and each observation a rule is met on ringed; under each panel, the running rms with its lines
and the points past them marked, and beside it the note that observations chosen together are correlated. The PIT's
histogram is each series' bins side by side, over its binomial band and flat height; reliability is each series'
groups, their frequency with its interval against their mean probability, over the diagonal. The composition draws
whatever the table holds (points, bins, groups), never asking which view it has.

A grid (`grid`): one panel of tiles, each cell shaded on the table's scale with its text over it, the rows down the
page and the columns across, an empty cell outlined; the scale's key beside it.

Hovering a unit, a point, an observation, a bin or a cell says its numbers (an observation's attributes among them);
the tables' cells are the CSV's rows.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from epistemetry.viz.forecast import CORRELATED, CalibrationTable, ForecastRow, PitBin, ReliabilityGroup, drift_note
from epistemetry.viz.cells import GridTable
from epistemetry.viz.marks import (Across, Axis, Band, Bars, Diagonal, Dot, Drawing, Drawn, Entry, ErrorBars, Key,
                                   Label, Legend, Level, Levels, Line, Mark, Panel, Plot, Points, Ramp, Range, Rect,
                                   Series, Span, Spans, Texts, Tick, Tile, Tiles, Trace, Vertex)
from epistemetry.viz.slice import Line as UnitLine
from epistemetry.viz.slice import SliceTable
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


def _dodge(table: Cut, series: str) -> float:
    """A series' offset from its level on a nominal axis, so the series sit side by side, the first highest."""
    m = len(drawn(table))
    step = min(0.25, 0.7 / m)
    return (drawn(table).index(series) - (m - 1) / 2) * step


def _forest_marks(table: SliceTable, facet: tuple[str, ...]) -> tuple[Drawn, ...]:
    out: list[Drawn] = []
    for series, lines in series_lines(table, facet):
        off = _dodge(table, series)
        bars = tuple(Range(at=-ln.x - off, lo=ln.lo, hi=ln.hi, centre=math.nan, dotted=not ln.measured)
                     for ln in lines if math.isfinite(ln.lo) and math.isfinite(ln.hi))
        centres = [ln for ln in lines if math.isfinite(ln.centre)]
        estimates = tuple(Dot(x=ln.centre, y=-ln.x - off, marked=False, tags={"tip": _tip(table, ln)})
                          for ln in centres if ln.measured)
        extrapolated = tuple(Dot(x=ln.centre, y=-ln.x - off, marked=False, tags={"tip": _tip(table, ln)})
                             for ln in centres if not ln.measured)
        observations = _observations(table, facet, series)
        observations = Points(style="observation", items=tuple(Dot(x=d.y, y=-d.x - off, marked=False, tags=d.tags)
                                                               for d in observations.items))
        out.append(Series(level=series, colour=colour(table, series), marks=(
            ErrorBars(style="interval", orientation="across", items=bars), Points(style="estimate", items=estimates),
            Points(style="extrapolated", items=extrapolated), observations)))
    return tuple(out)


def _forest(table: SliceTable, *, title: str | None, y_text: str) -> Drawing:
    """A slice on a nominal x: a forest, the levels down the page."""
    values = round_axis([*(v for ln in table.lines for v in (ln.centre, ln.lo, ln.hi)),
                         *(p.value for p in table.points)], grid=True)
    placed = sorted({(ln.x, ln.level) for ln in table.lines})
    levels = Axis(lo=-placed[-1][0] - 0.6, hi=-placed[0][0] + 0.6,
                  ticks=tuple(Tick(at=-x, text=level) for x, level in reversed(placed)), grid=False, slanted=False)
    height = max(1.0, 0.085 * len(placed) + 0.2)
    panels = tuple(Panel(facet=facet, title=panel_title(table, facet),
                         main=Plot(label=panel_title(table, facet), x=values, y=levels, x_label=y_text,
                                   y_label=table.x, height=height, marks=_forest_marks(table, facet)),
                         strip=None)
                   for facet in table.panels)
    unmeasured = any(not ln.measured for ln in table.lines)
    notes = (("hollow, its bar dotted: a unit no observation measured (the model's extrapolation)",) * unmeasured
             + ("small points: the observations",) * bool(table.points))
    legend = Legend(series=entries(table), notes=("; ".join(notes),) if notes else (),
                    keys=((Key(sample="hollow", text="no observation (the model's)"),) * unmeasured
                          + (Key(sample="observation", text="observation"),) * bool(table.points)),
                    caption=f"{table.interval} interval, centre the {table.centre}", caption_small=False, ramp=None)
    return Drawing(heading=title if title is not None else f"{table.series} by {table.x}", title=title,
                   meta=table.header(), legend=legend, panels=panels, columns=columns(table), width=1.0,
                   cells=table.text())


def slice(table: SliceTable, *, title: str | None, y_label: str | None) -> Drawing:
    """A slice's figure, a forest on a nominal x. `title` and `y_label` are cosmetic: None for a heading of the series
    (the page's; a paper's figure has none), and for the display's name."""
    y_text = y_label if y_label is not None else ("value" if table.display == "identity" else table.display)
    if table.nominal:
        return _forest(table, title=title, y_text=y_text)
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
                   meta=table.header(), legend=legend, panels=panels, columns=columns(table), width=1.0,
                   cells=table.text())


# ---------------------------------------------------------------------------------------------------------------------
# The calibration view
# ---------------------------------------------------------------------------------------------------------------------


def calibration_x_axis(table: CalibrationTable) -> Axis:
    """Every forecast's place on x, shared by every panel: a tick per level when there are few, else round ticks; or,
    when the view draws no forecast along x, the bins' edges and the groups' probabilities, round."""
    at = {(r.x, r.level) for r in table.rows if math.isfinite(r.x)}
    if not at:
        return round_axis([*(v for b in table.bins for v in (b.lo, b.hi)), *(g.mean_p for g in table.groups),
                           *((0.0, 1.0) if table.diagonal else ())], grid=False)
    return level_axis(at, grid=False) if len(at) <= LEVEL_TICKS else round_axis((r.x for r in table.rows), grid=False)


def calibration_y_axis(table: CalibrationTable) -> Axis:
    """Every point, centre, end and bar the table draws, its band, dashed lines and rules' lines, its bins with their
    bands from 0, and its groups with their intervals, shared by every panel, with round ticks."""
    values = [v for r in table.rows for v in (r.y, r.centre, r.lo, r.hi, r.bar_lo, r.bar_hi)]
    values += [*table.dashed, *(b.at for b in table.bounds), *(table.band or ())]
    values += [v for b in table.bins for v in (0.0, b.mass, b.band_lo, b.band_hi)]
    values += [v for g in table.groups for v in (g.frequency, g.band_lo, g.band_hi)]
    values += [0.0, 1.0] if table.diagonal else []
    return round_axis(values, grid=True)


def rms_axis(table: CalibrationTable) -> Axis:
    """The running rms's values, 1 and the drift's lines, with round ticks."""
    lines = () if table.drift is None else (table.drift.lower, table.drift.upper)
    return round_axis([*(q.rms for q in table.running), 1.0, *lines], grid=True)


def calibration_note(table: CalibrationTable) -> str:
    """What the calibration figure's marks are."""
    if table.bins:
        return ("bars: each series' PIT histogram, flat when its forecasts are calibrated (U-shaped too sure, humped "
                "too unsure, sloped biased); band: the level around the flat height (line) a calibrated histogram's "
                "bins fall in")
    if table.groups:
        return ("points: each group of equal count's observed frequency against its mean forecast probability, with "
                "its Jeffreys interval; on the diagonal when calibrated")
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
                   for r in rows if math.isfinite(r.y))
    rings = tuple(Dot(x=r.x, y=r.y, marked=False, tags={"order": str(r.order), "marks": "; ".join(r.marks)})
                  for r in rows if r.marks)
    return (ErrorBars(style="interval", orientation="upright", items=within),
            ErrorBars(style="error", orientation="upright", items=own),
            Points(style="forecast", items=points), Points(style="ring", items=rings))


def _bin_marks(table: CalibrationTable, bins: Sequence[PitBin]) -> tuple[Mark, ...]:
    """A series' PIT histogram: its band and flat height across [0, 1], and its bins, side by side with the other
    series' in each bin."""
    if not bins:
        return ()
    first = bins[0]
    k, m = drawn(table).index(first.series), len(drawn(table))
    rects = []
    for b in bins:
        width = (b.hi - b.lo) / m
        tip = (f"{table.series}={b.series}, bin {b.bin} [{b.lo:g}, {b.hi:g}): {fmt(b.mass)} of {b.forecasts} "
               f"forecasts (flat {fmt(b.flat)}, band [{b.band_lo:g}, {b.band_hi:g}])")
        rects.append(Rect(x0=b.lo + k * width, x1=b.lo + (k + 1) * width, y0=0.0, y1=b.mass, tags={"tip": tip}))
    return (Band(runs=((Across(x=0.0, lo=first.band_lo, hi=first.band_hi),
                        Across(x=1.0, lo=first.band_lo, hi=first.band_hi)),)),
            Line(style="series", runs=((Vertex(x=0.0, y=first.flat, dotted=False),
                                        Vertex(x=1.0, y=first.flat, dotted=False)),)),
            Bars(items=tuple(rects)))


def _group_marks(table: CalibrationTable, groups: Sequence[ReliabilityGroup]) -> tuple[Mark, ...]:
    """A series' reliability curve: each group's frequency with its interval, at its mean probability, joined."""
    if not groups:
        return ()
    dots = tuple(Dot(x=g.mean_p, y=g.frequency, marked=False, tags={"tip": (
        f"{table.series}={g.series}, group {g.bin} (p {g.lo:.3g} to {g.hi:.3g}): {g.ones} of {g.forecasts}, "
        f"frequency {fmt(g.frequency)} [{fmt(g.band_lo)}, {fmt(g.band_hi)}] against mean p {fmt(g.mean_p)}")})
                 for g in groups)
    return (ErrorBars(style="interval", orientation="upright",
                      items=tuple(Range(at=g.mean_p, lo=g.band_lo, hi=g.band_hi, centre=math.nan, dotted=False)
                                  for g in groups)),
            Line(style="series", runs=(tuple(Vertex(x=g.mean_p, y=g.frequency, dotted=False) for g in groups),)),
            Points(style="estimate", items=dots))


def _calibration_marks(table: CalibrationTable, facet: tuple[str, ...]) -> tuple[Drawn, ...]:
    out: list[Drawn] = []
    if table.band is not None:
        out.append(Spans(items=(Span(lo=table.band.lo, hi=table.band.hi),)))
    if table.diagonal:
        out.append(Diagonal())
    out.append(Levels(style="guide", orientation="across",
                      items=tuple(Level(at=v, label="", tags={}) for v in table.dashed)))
    out.append(Levels(style="bound", orientation="across",
                      items=tuple(Level(at=b.at, label=b.rule, tags={"rule": b.rule}) for b in table.bounds)))
    for series in drawn(table):
        rows = [r for r in table.rows if r.facet == facet and r.series == series]
        bins = [b for b in table.bins if b.facet == facet and b.series == series]
        groups = [g for g in table.groups if g.facet == facet and g.series == series]
        if rows:
            out.append(Series(level=series, colour=colour(table, series),
                              marks=(*_bin_marks(table, bins), *_group_marks(table, groups),
                                     *_forecast_marks(table, rows))))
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
    legend = Legend(series=entries(table), notes=(note, *drift, *table.notes),
                    keys=(Key(sample="ring", text="a surprise rule is met"),) if table.bounds else (),
                    caption="\n".join([f"{table.view}; {note}", *drift, *table.notes]), caption_small=True,
                    ramp=None)
    return Drawing(heading=title if title is not None else f"{table.series}: each observation against its forecast",
                   title=title, meta=table.header(), legend=legend, panels=tuple(panels), columns=columns(table),
                   width=1.0, cells=table.text())


# ---------------------------------------------------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------------------------------------------------


def _level_ticks(levels: Sequence[str], *, down: bool, slanted: bool) -> Axis:
    """Levels one apart, the first at 0, each cell a unit wide: across from the left, or down from the top."""
    n = len(levels)
    ticks = tuple(Tick(at=-float(k) if down else float(k), text=level) for k, level in enumerate(levels))
    lo, hi = (-(n - 1) - 0.5, 0.5) if down else (-0.5, (n - 1) + 0.5)
    return Axis(lo=lo, hi=hi, ticks=tuple(sorted(ticks)), grid=False, slanted=slanted)


def grid(table: GridTable, *, title: str | None) -> Drawing:
    """A grid's figure: one panel of tiles, each cell shaded on the table's scale with its text, an empty cell
    outlined, the scale's key beside it. `title` is cosmetic: None for a heading of the reading."""
    row = {level: k for k, level in enumerate(table.row_levels)}
    column = {level: k for k, level in enumerate(table.column_levels)}
    tiles, texts = [], []
    for c in table.cells:
        x, y = float(column[c.column]), -float(row[c.row])
        said = f"{c.count}" if c.text == "" else f"{c.count}, {c.text}"
        tip = f"{table.row}={c.row}, {table.column}={c.column}: {fmt(c.value)} ({said})"
        rect = Rect(x0=x - 0.5, x1=x + 0.5, y0=y - 0.5, y1=y + 0.5, tags={"tip": tip})
        if math.isnan(c.value):
            tiles.append(Tile(rect=rect, hue=None, strength=0.0))
        else:
            shade = table.scale.shade(c.value)
            tiles.append(Tile(rect=rect, hue=shade.hue, strength=shade.strength))
        if c.text:
            texts.append(Label(x=x, y=y, text=c.text))
    slanted = max(len(level) for level in table.column_levels) > 3
    x_axis_ = _level_ticks(table.column_levels, down=False, slanted=slanted)
    y_axis_ = _level_ticks(table.row_levels, down=True, slanted=False)
    plot = Plot(label=table.reading, x=x_axis_, y=y_axis_, x_label=table.column, y_label=table.row,
                height=max(1.0, 0.075 * len(table.row_levels) + 0.25), marks=(Tiles(items=tuple(tiles)),
                                                                             Texts(items=tuple(texts))))
    lo, hi = table.scale.ends
    empty = "; dashed: an empty cell, where the design never looked" if any(c.count == 0 for c in table.cells) else ""
    legend = Legend(series=(), notes=(f"shade: {table.scale.spelled}{empty}", *table.notes), keys=(),
                    caption=table.reading, caption_small=True,
                    ramp=Ramp(hues=table.scale.hues, lo=lo, hi=hi, text=table.reading))
    return Drawing(heading=title if title is not None else f"{table.row} by {table.column}", title=title,
                   meta=table.header(), legend=legend,
                   panels=(Panel(facet=(), title="", main=plot, strip=None),), columns=1,
                   width=max(1.0, 0.075 * len(table.column_levels) + 0.35), cells=table.text())
