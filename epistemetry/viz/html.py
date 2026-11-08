"""A table as one self-contained HTML page (the slices spec §1.2; the calibration views spec §7.4): inline SVG and a
few lines of script, nothing fetched, so the page opens anywhere and keeps.

A slice: small multiples, one panel per facet combination on shared axes; each series its interval as a band and its
centre as a line, dotted across a unit no observation measured, a lone unit's interval as a bar; the observations as
points; references grey and dashed.

A calibration view: the same grid; each observation a point coloured by its series, over the view's fixed band (+-1)
and dashed lines (+-2) on z, or over its predictive interval with its own error bar on the value's scale; the rules'
lines, and each observation a rule is met on ringed; under each panel, the running rms with its lines and the points
past them marked, and beside it the note that observations chosen together are correlated.

Hovering a unit, a point or an observation says its numbers (an observation's attributes among them); a button shows
the table itself (the CSV's rows). Light and dark follow the reader's `prefers-color-scheme`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

from epistemetry.viz.forecast import CORRELATED, CalibrationTable, ForecastRow, drift_note
from epistemetry.viz.forecast import header as calibration_header
from epistemetry.viz.forecast import rows as calibration_rows
from epistemetry.viz.slice import Line, SliceTable
from epistemetry.viz.slice import header as slice_header
from epistemetry.viz.slice import rows as slice_rows
from epistemetry.viz.style import (DARK, LIGHT, REFERENCE_DARK, REFERENCE_LIGHT, Axis, Cut, calibration_note,
                                   calibration_x_axis, calibration_y_axis, colour, columns, drawn, legend_note,
                                   panel_title, rms_axis, runs, series_lines, x_axis, y_axis)

#: A panel's drawing size in SVG units, the running rms's strip's height, and their margins: left, right, top, bottom.
WIDTH, HEIGHT, STRIP = 400.0, 260.0, 130.0
LEFT, RIGHT, TOP, BOTTOM = 52.0, 12.0, 10.0, 36.0


@dataclass(frozen=True, kw_only=True)
class Html:
    """The page. `title` and `y_label` are cosmetic: None for a heading of the series, and for the display's name (a
    calibration view's own label: z, or the display's name)."""

    title: str | None
    y_label: str | None

    def slice(self, table: SliceTable, path: Path) -> None:
        path.write_text(page(table, title=self.title, y_label=self.y_label))

    def calibration(self, table: CalibrationTable, path: Path) -> None:
        path.write_text(calibration_page(table, title=self.title, y_label=self.y_label))


def _class(table: Cut, series: str) -> str:
    k = colour(table, series)
    return "ref" if k is None else f"s{k}"


def _fmt(v: float) -> str:
    return "none" if math.isnan(v) else f"{v:.4g}"


def _tip(table: SliceTable, ln: Line) -> str:
    where = ", ".join(x for x in (panel_title(table, ln.facet), f"{table.series}={ln.series}",
                                  f"{table.x}={ln.level}") if x)
    ends = f" [{_fmt(ln.lo)}, {_fmt(ln.hi)}]" if math.isfinite(ln.lo) else ""
    notes = [n for n in (ln.note, "" if ln.measured else "no observation measured it") if n]
    return f"{where}: {_fmt(ln.centre)}{ends}" + (f" ({'; '.join(dict.fromkeys(notes))})" if notes else "")


class _Frame:
    """A panel's mapping from data to SVG coordinates, in a drawing `height` units tall."""

    def __init__(self, x: Axis, y: Axis, *, height: float) -> None:
        self.x, self.y, self.height = x, y, height

    def px(self, v: float) -> float:
        return LEFT + (v - self.x.lo) / (self.x.hi - self.x.lo) * (WIDTH - LEFT - RIGHT)

    def py(self, v: float) -> float:
        return self.height - BOTTOM - (v - self.y.lo) / (self.y.hi - self.y.lo) * (self.height - TOP - BOTTOM)

    def across(self, v: float, cls: str) -> str:
        """A horizontal line at `v` across the panel."""
        y = self.py(v)
        return f'<line class="{cls}" x1="{LEFT:g}" x2="{WIDTH - RIGHT:g}" y1="{y:.2f}" y2="{y:.2f}"/>'


def _axes(f: _Frame, *, label: str, x_label: str, y_label: str) -> list[str]:
    """A panel's opening tag, its grid and ticks, the x axis and both labels."""
    out = [f'<svg viewBox="0 0 {WIDTH:g} {f.height:g}" role="img" aria-label="{escape(label)}">']
    for v, text in f.y.ticks:
        out.append(f.across(v, "rule") + f'<text class="tick" x="{LEFT - 6:g}" y="{f.py(v) + 4:.2f}" '
                   f'text-anchor="end">{escape(text)}</text>')
    for v, text in f.x.ticks:
        out.append(f'<text class="tick" x="{f.px(v):.2f}" y="{f.height - BOTTOM + 16:g}" text-anchor="middle">'
                   f'{escape(text)}</text>')
    out.append(f'<line class="axis" x1="{LEFT:g}" x2="{WIDTH - RIGHT:g}" y1="{f.height - BOTTOM:g}" '
               f'y2="{f.height - BOTTOM:g}"/>')
    out.append(f'<text class="label" x="{(LEFT + WIDTH - RIGHT) / 2:g}" y="{f.height - 4:g}" text-anchor="middle">'
               f'{escape(x_label)}</text>')
    out.append(f'<text class="label" transform="translate(12 {(TOP + f.height - BOTTOM) / 2:g}) rotate(-90)" '
               f'text-anchor="middle">{escape(y_label)}</text>')
    return out


def _panel(table: SliceTable, facet: tuple[str, ...], f: _Frame, y_label: str) -> str:
    out = _axes(f, label=panel_title(table, facet), x_label=table.x, y_label=y_label)
    for series, lines in series_lines(table, facet):
        out.append(f'<g class="series {_class(table, series)}" data-series="{escape(series)}">')
        for run in runs(lines, band=True):
            if len(run) == 1:
                ln = run[0]
                out.append(f'<line class="bar" x1="{f.px(ln.x):.2f}" x2="{f.px(ln.x):.2f}" '
                           f'y1="{f.py(ln.lo):.2f}" y2="{f.py(ln.hi):.2f}"/>')
                continue
            upper = [f"{f.px(ln.x):.2f},{f.py(ln.hi):.2f}" for ln in run]
            lower = [f"{f.px(ln.x):.2f},{f.py(ln.lo):.2f}" for ln in reversed(run)]
            out.append(f'<polygon class="band" points="{" ".join(upper + lower)}"/>')
        for run in runs(lines, band=False):
            solid: list[str] = []
            dotted: list[str] = []
            for a, b in zip(run, run[1:], strict=False):
                seg = f"M{f.px(a.x):.2f} {f.py(a.centre):.2f}L{f.px(b.x):.2f} {f.py(b.centre):.2f}"
                (solid if a.measured and b.measured else dotted).append(seg)
            if solid:
                out.append(f'<path class="line" d="{"".join(solid)}"/>')
            if dotted:
                out.append(f'<path class="line dotted" d="{"".join(dotted)}"/>')
            if len(run) == 1:
                ln = run[0]
                out.append(f'<rect class="lone" x="{f.px(ln.x) - 3:.2f}" y="{f.py(ln.centre) - 3:.2f}" '
                           f'width="6" height="6"/>')
        for ln in lines:
            if math.isfinite(ln.centre):
                out.append(f'<circle class="hit" cx="{f.px(ln.x):.2f}" cy="{f.py(ln.centre):.2f}" r="7" '
                           f'data-tip="{escape(_tip(table, ln))}"/>')
        for p in table.points:
            if p.facet == facet and p.series == series and math.isfinite(p.value):
                tip = f"{table.series}={p.series}, {table.x}={p.level}: {_fmt(p.value)}" + (
                    f" ({p.label})" if p.label else "")
                out.append(f'<circle class="pt" cx="{f.px(p.x):.2f}" cy="{f.py(p.value):.2f}" r="3" '
                           f'data-tip="{escape(tip)}"/>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def _forecast_tip(table: CalibrationTable, r: ForecastRow) -> str:
    where = ", ".join(x for x in (panel_title(table, r.facet), f"{table.series}={r.series}", f"order {r.order}",
                                  f"batch {r.batch}") if x)
    numbers = (f"value {_fmt(r.value)}, predictive mean {_fmt(r.mean)}, variance {_fmt(r.var)}, measurement "
               f"variance {_fmt(r.measurement_var)}, z {_fmt(r.z)}")
    marks = f"; met: {', '.join(r.marks)}" if r.marks else ""
    return f"{where}: {numbers}{marks}" + (f" ({r.label})" if r.label else "")


def _calibration_panel(table: CalibrationTable, facet: tuple[str, ...], f: _Frame, y_label: str) -> str:
    out = _axes(f, label=panel_title(table, facet), x_label=table.x, y_label=y_label)
    if table.band is not None:
        top, bottom = f.py(table.band.hi), f.py(table.band.lo)
        out.append(f'<rect class="guide-band" x="{LEFT:g}" y="{top:.2f}" width="{WIDTH - LEFT - RIGHT:g}" '
                   f'height="{bottom - top:.2f}"/>')
    out += [f.across(v, "guide") for v in table.dashed]
    for b in table.bounds:
        out.append(f'<g class="bound" data-rule="{escape(b.rule)}">{f.across(b.at, "bound-line")}'
                   f'<text class="tick" x="{WIDTH - RIGHT:g}" y="{f.py(b.at) - 3:.2f}" text-anchor="end">'
                   f'{escape(b.rule)}</text></g>')
    for series in drawn(table):
        rows = [r for r in table.rows if r.facet == facet and r.series == series]
        if not rows:
            continue
        out.append(f'<g class="series {_class(table, series)}" data-series="{escape(series)}">')
        for r in rows:
            x = f.px(r.x)
            if math.isfinite(r.lo) and math.isfinite(r.hi):
                out.append(f'<line class="bar" x1="{x:.2f}" x2="{x:.2f}" y1="{f.py(r.lo):.2f}" '
                           f'y2="{f.py(r.hi):.2f}"/><line class="centre" x1="{x - 4:.2f}" x2="{x + 4:.2f}" '
                           f'y1="{f.py(r.centre):.2f}" y2="{f.py(r.centre):.2f}"/>')
            if math.isfinite(r.bar_lo) and math.isfinite(r.bar_hi):
                out.append(f'<line class="err" x1="{x:.2f}" x2="{x:.2f}" y1="{f.py(r.bar_lo):.2f}" '
                           f'y2="{f.py(r.bar_hi):.2f}"/>')
            out.append(f'<circle class="pt" cx="{x:.2f}" cy="{f.py(r.y):.2f}" r="3.5" data-order="{r.order}" '
                       f'data-tip="{escape(_forecast_tip(table, r))}"/>')
            if r.marks:
                out.append(f'<circle class="mark" cx="{x:.2f}" cy="{f.py(r.y):.2f}" r="7" data-order="{r.order}" '
                           f'data-marks="{escape("; ".join(r.marks))}"/>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def _rms_strip(table: CalibrationTable, facet: tuple[str, ...], f: _Frame) -> str:
    """The panel's running rms, under it: the curve, 1 and the drift's lines, and the points past them marked."""
    if table.drift is None:
        return ""
    d = table.drift
    out = _axes(f, label=f"{panel_title(table, facet)} running rms", x_label=table.x,
                y_label=f"rms, last {d.window}")
    out += [f.across(1.0, "one"), f.across(d.upper, "guide"), f.across(d.lower, "guide")]
    points = [q for q in table.running if q.facet == facet]
    if points:
        path = "".join(f"{'L' if k else 'M'}{f.px(q.x):.2f} {f.py(q.rms):.2f}" for k, q in enumerate(points))
        out.append(f'<g class="rms" data-rule="{escape(d.rule)}"><path class="rms-line" d="{path}"/>')
        for q in points:
            tip = (", ".join(x for x in (panel_title(table, facet), f"order {q.order}") if x)
                   + f": rms of the last {d.window} z's {_fmt(q.rms)}" + (f"; met: {d.rule}" if q.marked else ""))
            out.append(f'<circle class="{"rms-pt marked" if q.marked else "rms-pt"}" cx="{f.px(q.x):.2f}" '
                       f'cy="{f.py(q.rms):.2f}" r="{4 if q.marked else 2.5}" data-order="{q.order}" '
                       f'data-tip="{escape(tip)}"/>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def _palette_css(colours: tuple[str, ...], reference: str) -> str:
    return " ".join(f"--c{k}: {c};" for k, c in enumerate(colours)) + f" --ref: {reference};"


_CSS = """
:root { color-scheme: light dark; --bg: #ffffff; --fg: #1f2328; --muted: #59636e; --grid: #e6e8eb; %(light)s }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --grid: #262c36; %(dark)s }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 16px; background: var(--bg); color: var(--fg);
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1280px; margin: 0 auto; }
h1 { font-size: 20px; margin: 0 0 4px; }
.meta { color: var(--muted); margin: 0 0 12px; font-size: 13px; }
.meta div { overflow-wrap: anywhere; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; margin: 0 0 12px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { width: 28px; height: 10px; }
.legend .note { color: var(--muted); font-size: 13px; }
.grid { display: grid; grid-template-columns: repeat(%(columns)d, minmax(0, 1fr)); gap: 16px; }
@media (max-width: 760px) { .grid { grid-template-columns: minmax(0, 1fr); } }
figure { margin: 0; min-width: 0; }
figcaption { font-weight: 600; margin: 0 0 2px; }
svg { display: block; width: 100%%; height: auto; overflow: visible; }
.rule { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--muted); stroke-width: 1; }
.tick { fill: var(--muted); font-size: 11px; }
.label { fill: var(--fg); font-size: 12px; }
.band { fill-opacity: 0.18; stroke: none; }
.bar { stroke-width: 6; stroke-opacity: 0.3; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.dotted { stroke-dasharray: 1 4; }
.ref .line { stroke-dasharray: 6 4; stroke-width: 1.5; }
.ref .line.dotted { stroke-dasharray: 1 4; }
.pt { fill-opacity: 0.75; stroke: var(--bg); stroke-width: 0.8; }
.hit { fill: transparent; }
.hit:hover { fill: currentColor; fill-opacity: 0.25; }
.guide-band { fill: var(--muted); fill-opacity: 0.1; }
.guide { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 5 4; }
.one { stroke: var(--muted); stroke-width: 1; }
.bound-line { stroke: var(--fg); stroke-width: 1; stroke-dasharray: 8 3 2 3; }
.centre { stroke-width: 1.5; }
.err { stroke: var(--fg); stroke-width: 1; }
.mark { fill: none; stroke: var(--fg); stroke-width: 1.5; }
.rms-line { fill: none; stroke: var(--fg); stroke-width: 1.5; }
.rms-pt { fill: var(--fg); }
.rms-pt.marked { fill: var(--bg); stroke: var(--fg); stroke-width: 2; }
%(series)s
button { font: inherit; color: var(--fg); background: transparent; border: 1px solid var(--grid);
         border-radius: 6px; padding: 4px 10px; cursor: pointer; margin: 16px 0 8px; }
.table { overflow-x: auto; }
table { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--grid); padding: 3px 8px; text-align: left; white-space: nowrap; }
#tip { position: fixed; pointer-events: none; background: var(--bg); color: var(--fg); border: 1px solid var(--grid);
       border-radius: 6px; padding: 4px 8px; font-size: 12px; max-width: 320px; box-shadow: 0 2px 8px #0003; }
"""

_SCRIPT = """
(function () {
  var tip = document.getElementById("tip");
  document.addEventListener("mouseover", function (e) {
    var t = e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
  });
  document.addEventListener("mousemove", function (e) {
    if (tip.hidden) return;
    var x = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = (e.clientY + 14) + "px";
  });
  var button = document.getElementById("toggle"), table = document.getElementById("table");
  button.addEventListener("click", function () {
    table.hidden = !table.hidden;
    button.textContent = table.hidden ? "Show the table" : "Hide the table";
  });
})();
"""


def _series_css(table: Cut) -> str:
    out = [f".s{k} {{ color: var(--c{k}); }} .s{k} .line, .s{k} .bar, .s{k} .centre {{ stroke: var(--c{k}); }} "
           f".s{k} .band, .s{k} .pt, .s{k} .lone {{ fill: var(--c{k}); }}" for k in range(len(table.order))]
    out.append(".ref { color: var(--ref); } .ref .line, .ref .bar, .ref .centre { stroke: var(--ref); } "
               ".ref .band, .ref .pt, .ref .lone { fill: var(--ref); }")
    return "\n".join(out)


def _legend(table: Cut, notes: list[str]) -> str:
    items = []
    for s in drawn(table):
        cls = _class(table, s)
        dash = ' stroke-dasharray="6 4"' if cls == "ref" else ""
        items.append(f'<span class="{cls}" data-series="{escape(s)}"><svg viewBox="0 0 28 10" aria-hidden="true">'
                     f'<line x1="0" x2="28" y1="5" y2="5" stroke="currentColor" stroke-width="2"{dash}/></svg>'
                     f'{escape(s)}{" (reference)" if cls == "ref" else ""}</span>')
    items += [f'<span class="note">{escape(n)}</span>' for n in notes]
    return f'<div class="legend">{"".join(items)}</div>'


def _figure(table: Cut, facet: tuple[str, ...], inner: str) -> str:
    """One panel's figure: its caption (none without facets) and its drawings."""
    return (f'<figure data-panel="{escape(json.dumps(list(facet)))}">'
            + (f"<figcaption>{escape(panel_title(table, facet))}</figcaption>" if facet else "") + inner + "</figure>")


def _document(table: Cut, *, heading: str, meta: list[str], legend: str, panels: str,
              cells: tuple[list[str], list[list[str]]]) -> str:
    """The page around its panels: the heading, what the numbers are (`meta`), the legend, the grid, and the table
    view of `cells` (its columns and rows)."""
    columns_, body = cells
    head = "".join(f"<th>{escape(c)}</th>" for c in columns_)
    rows = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in body)
    css = _CSS % {"light": _palette_css(LIGHT, REFERENCE_LIGHT), "dark": _palette_css(DARK, REFERENCE_DARK),
                  "columns": columns(table), "series": _series_css(table)}
    lines = "".join(f"<div>{escape(line)}</div>" for line in meta)
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(heading)}</title><style>{css}</style></head><body><main>"
            f"<h1>{escape(heading)}</h1><div class=\"meta\">{lines}</div>{legend}"
            f'<div class="grid">{panels}</div>'
            f'<button id="toggle" type="button">Show the table</button>'
            f'<div class="table" id="table" hidden><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
            f"</table></div></main><div id=\"tip\" hidden></div><script>{_SCRIPT}</script></body></html>\n")


def page(table: SliceTable, *, title: str | None, y_label: str | None) -> str:
    """A slice's page."""
    heading = title if title is not None else f"{table.series} by {table.x}"
    y_text = y_label if y_label is not None else ("value" if table.display == "identity" else table.display)
    frame = _Frame(x_axis(table), y_axis(table), height=HEIGHT)
    panels = "".join(_figure(table, facet, _panel(table, facet, frame, y_text)) for facet in table.panels)
    return _document(table, heading=heading, meta=slice_header(table), legend=_legend(table, [legend_note()]),
                     panels=panels, cells=slice_rows(table))


def calibration_page(table: CalibrationTable, *, title: str | None, y_label: str | None) -> str:
    """A calibration view's page."""
    heading = title if title is not None else f"{table.series}: each observation against its forecast"
    x = calibration_x_axis(table)
    main = _Frame(x, calibration_y_axis(table), height=HEIGHT)
    strip = _Frame(x, rms_axis(table), height=STRIP)
    y_text = table.y_label if y_label is None else y_label
    panels = "".join(_figure(table, facet, _calibration_panel(table, facet, main, y_text)
                             + _rms_strip(table, facet, strip)) for facet in table.panels)
    notes = [calibration_note(table)]
    if table.drift is not None:
        notes += [f"under each panel, the {drift_note(table.drift)}", CORRELATED]
    return _document(table, heading=heading, meta=calibration_header(table), legend=_legend(table, notes),
                     panels=panels, cells=calibration_rows(table))
