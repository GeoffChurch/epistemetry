"""A slice's table as one self-contained HTML page (spec §1.2): inline SVG and a few lines of script, nothing
fetched, so the page opens anywhere and keeps.

Small multiples, one panel per facet combination on shared axes; each series its interval as a band and its centre as
a line, dotted across a unit no observation measured, a lone unit's interval as a bar; the observations as points;
references grey and dashed. Hovering a line's unit or a point says its numbers; a button shows the table itself (the
CSV's rows, `epistemetry.viz.slice.rows`). Light and dark follow the reader's `prefers-color-scheme`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

from epistemetry.viz.slice import Line, SliceTable, header, rows
from epistemetry.viz.style import (DARK, LIGHT, REFERENCE_DARK, REFERENCE_LIGHT, Axis, colour, columns,
                                   legend_note, panel_title, runs, series_lines, x_axis, y_axis)

#: A panel's drawing size in SVG units, and its margins: left, right, top, bottom.
WIDTH, HEIGHT = 400.0, 260.0
LEFT, RIGHT, TOP, BOTTOM = 52.0, 12.0, 10.0, 36.0


@dataclass(frozen=True, kw_only=True)
class Html:
    """The page. `title` and `y_label` are cosmetic: None for the series against x, and for the display's name."""

    title: str | None
    y_label: str | None

    def render(self, table: SliceTable, path: Path) -> None:
        path.write_text(page(table, title=self.title, y_label=self.y_label))


def _class(table: SliceTable, series: str) -> str:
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
    """A panel's mapping from data to SVG coordinates."""

    def __init__(self, x: Axis, y: Axis) -> None:
        self.x, self.y = x, y

    def px(self, v: float) -> float:
        return LEFT + (v - self.x.lo) / (self.x.hi - self.x.lo) * (WIDTH - LEFT - RIGHT)

    def py(self, v: float) -> float:
        return HEIGHT - BOTTOM - (v - self.y.lo) / (self.y.hi - self.y.lo) * (HEIGHT - TOP - BOTTOM)


def _panel(table: SliceTable, facet: tuple[str, ...], f: _Frame, y_label: str) -> str:
    out = [f'<svg viewBox="0 0 {WIDTH:g} {HEIGHT:g}" role="img" aria-label="{escape(panel_title(table, facet))}">']
    for v, text in f.y.ticks:
        y = f.py(v)
        out.append(f'<line class="rule" x1="{LEFT:g}" x2="{WIDTH - RIGHT:g}" y1="{y:.2f}" y2="{y:.2f}"/>'
                   f'<text class="tick" x="{LEFT - 6:g}" y="{y + 4:.2f}" text-anchor="end">{escape(text)}</text>')
    for v, text in f.x.ticks:
        x = f.px(v)
        out.append(f'<text class="tick" x="{x:.2f}" y="{HEIGHT - BOTTOM + 16:g}" text-anchor="middle">'
                   f'{escape(text)}</text>')
    out.append(f'<line class="axis" x1="{LEFT:g}" x2="{WIDTH - RIGHT:g}" y1="{HEIGHT - BOTTOM:g}" '
               f'y2="{HEIGHT - BOTTOM:g}"/>')
    out.append(f'<text class="label" x="{(LEFT + WIDTH - RIGHT) / 2:g}" y="{HEIGHT - 4:g}" text-anchor="middle">'
               f'{escape(table.x)}</text>')
    out.append(f'<text class="label" transform="translate(12 {(TOP + HEIGHT - BOTTOM) / 2:g}) rotate(-90)" '
               f'text-anchor="middle">{escape(y_label)}</text>')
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


def _series_css(table: SliceTable) -> str:
    out = [f".s{k} {{ color: var(--c{k}); }} .s{k} .line, .s{k} .bar {{ stroke: var(--c{k}); }} "
           f".s{k} .band, .s{k} .pt, .s{k} .lone {{ fill: var(--c{k}); }}" for k in range(len(table.order))]
    out.append(".ref { color: var(--ref); } .ref .line, .ref .bar { stroke: var(--ref); } "
               ".ref .band, .ref .pt, .ref .lone { fill: var(--ref); }")
    return "\n".join(out)


def _legend(table: SliceTable) -> str:
    items = []
    for s in (*table.order, *table.references):
        cls = _class(table, s)
        dash = ' stroke-dasharray="6 4"' if cls == "ref" else ""
        items.append(f'<span class="{cls}" data-series="{escape(s)}"><svg viewBox="0 0 28 10" aria-hidden="true">'
                     f'<line x1="0" x2="28" y1="5" y2="5" stroke="currentColor" stroke-width="2"{dash}/></svg>'
                     f'{escape(s)}{" (reference)" if cls == "ref" else ""}</span>')
    items.append(f'<span class="note">{escape(legend_note())}</span>')
    return f'<div class="legend">{"".join(items)}</div>'


def page(table: SliceTable, *, title: str | None, y_label: str | None) -> str:
    """The page's HTML."""
    heading = title if title is not None else f"{table.series} by {table.x}"
    y_text = y_label if y_label is not None else ("value" if table.display == "identity" else table.display)
    frame = _Frame(x_axis(table), y_axis(table))
    panels = "".join(f'<figure data-panel="{escape(json.dumps(list(facet)))}">'
                     + (f"<figcaption>{escape(panel_title(table, facet))}</figcaption>" if facet else "")
                     + _panel(table, facet, frame, y_text) + "</figure>" for facet in table.panels)
    columns_, body = rows(table)
    head = "".join(f"<th>{escape(c)}</th>" for c in columns_)
    cells = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in body)
    css = _CSS % {"light": _palette_css(LIGHT, REFERENCE_LIGHT), "dark": _palette_css(DARK, REFERENCE_DARK),
                  "columns": columns(table), "series": _series_css(table)}
    meta = "".join(f"<div>{escape(line)}</div>" for line in header(table))
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(heading)}</title><style>{css}</style></head><body><main>"
            f"<h1>{escape(heading)}</h1><div class=\"meta\">{meta}</div>{_legend(table)}"
            f'<div class="grid">{panels}</div>'
            f'<button id="toggle" type="button">Show the table</button>'
            f'<div class="table" id="table" hidden><table><thead><tr>{head}</tr></thead><tbody>{cells}</tbody>'
            f"</table></div></main><div id=\"tip\" hidden></div><script>{_SCRIPT}</script></body></html>\n")
