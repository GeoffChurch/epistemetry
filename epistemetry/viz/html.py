"""A composition of marks (`epistemetry.viz.marks`) as one self-contained HTML page (the slices spec §1.2; the
calibration views spec §7.4; the categories spec §0): inline SVG and a few lines of script, nothing fetched, so the
page opens anywhere and keeps.

Each mark is drawn here once, whichever figure it is of (`epistemetry.viz.compose`): a panel's plots as SVG, a
series' marks in a group coloured by its place in the palette through CSS, an item's tags as data attributes (hover
reads `data-tip`). Hovering says an item's numbers; a button shows the table itself (the CSV's rows). Light and dark
follow the reader's `prefers-color-scheme`.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import assert_never

from epistemetry.viz.marks import (Band, Bars, Diagonal, Drawing, Drawn, Entry, ErrorBars, Legend, Levels, Line,
                                   Mark, Panel, Plot, Points, Ramp, Series, Spans, Texts, Tiles, Trace)
from epistemetry.viz.style import DARK, LIGHT, REFERENCE_DARK, REFERENCE_LIGHT

#: A main panel's drawing size in SVG units, and its margins: left (at least; wider for long tick labels), right, top,
#: bottom.
WIDTH, HEIGHT = 400.0, 260.0
LEFT, RIGHT, TOP, BOTTOM = 52.0, 12.0, 10.0, 36.0


@dataclass(frozen=True, kw_only=True)
class Html:
    """The page."""

    def draw(self, drawing: Drawing, path: Path) -> None:
        path.write_text(page(drawing))


#: Each point style's class and radius, its marked variant's (a trace's points the drift rule is met on), and its own
#: inline style (the series' colour is the group's `color`).
_POINT = {"observation": ("pt", "3", "pt", "3", ""), "forecast": ("pt", "3.5", "pt", "3.5", ""),
          "ring": ("mark", "7", "mark", "7", ""), "hover": ("hit", "7", "hit", "7", ""),
          "trace": ("rms-pt", "2.5", "rms-pt marked", "4", ""),
          "estimate": ("est", "4", "est", "4", ' style="fill: currentColor"'),
          "extrapolated": ("est hollow", "4", "est hollow", "4",
                           ' style="fill: var(--bg); stroke: currentColor; stroke-width: 1.5"')}
_BAR = {"interval": "bar", "error": "err"}
#: Each reference line style's class, and the class of the group a labelled one is drawn in.
_LEVEL = {"guide": ("guide", "guide"), "unit": ("one", "one"), "bound": ("bound-line", "bound")}


def _tags(tags: Mapping[str, str]) -> str:
    return "".join(f' data-{k}="{escape(v)}"' for k, v in tags.items())


class _Frame:
    """A plot's mapping from data to SVG coordinates, in a drawing `width` units wide and `height` tall, its left
    margin wide enough for its y ticks' labels."""

    def __init__(self, plot: Plot, *, width: float) -> None:
        self.x, self.y = plot.x, plot.y
        self.left = max(LEFT, 22.0 + 6.0 * max((len(t.text) for t in plot.y.ticks), default=0))
        #: Slanted x labels take the room they would run across, down the page, under the plot.
        self.under = 4.5 * max((len(t.text) for t in plot.x.ticks), default=0) if plot.x.slanted else 0.0
        self.width, self.height = width, HEIGHT * plot.height + self.under
        self.bottom = BOTTOM + self.under

    def px(self, v: float) -> float:
        return self.left + (v - self.x.lo) / (self.x.hi - self.x.lo) * (self.width - self.left - RIGHT)

    def py(self, v: float) -> float:
        return self.height - self.bottom - (v - self.y.lo) / (self.y.hi - self.y.lo) * (self.height - TOP
                                                                                        - self.bottom)

    def across(self, v: float, cls: str) -> str:
        """A horizontal line at `v` across the plot."""
        y = self.py(v)
        return f'<line class="{cls}" x1="{self.left:g}" x2="{self.width - RIGHT:g}" y1="{y:.2f}" y2="{y:.2f}"/>'

    def upright(self, v: float, cls: str) -> str:
        """A vertical line at `v` up the plot."""
        x = self.px(v)
        return f'<line class="{cls}" x1="{x:.2f}" x2="{x:.2f}" y1="{TOP:g}" y2="{self.height - self.bottom:g}"/>'


def _axes(f: _Frame, plot: Plot) -> list[str]:
    """A plot's opening tag, its grid and ticks, the x axis and both labels."""
    out = [f'<svg viewBox="0 0 {f.width:g} {f.height:g}" role="img" aria-label="{escape(plot.label)}">']
    for v, text in f.y.ticks:
        out.append((f.across(v, "rule") if f.y.grid else "") + f'<text class="tick" x="{f.left - 6:g}" '
                   f'y="{f.py(v) + 4:.2f}" text-anchor="end">{escape(text)}</text>')
    for v, text in f.x.ticks:
        at = (f'x="{f.px(v):.2f}" y="{f.height - f.bottom + 16:g}" text-anchor="middle"' if not f.x.slanted else
              f'transform="translate({f.px(v):.2f} {f.height - f.bottom + 12:g}) rotate(-45)" text-anchor="end"')
        out.append((f.upright(v, "rule") if f.x.grid else "") + f'<text class="tick" {at}>{escape(text)}</text>')
    out.append(f'<line class="axis" x1="{f.left:g}" x2="{f.width - RIGHT:g}" y1="{f.height - f.bottom:g}" '
               f'y2="{f.height - f.bottom:g}"/>')
    out.append(f'<text class="label" x="{(f.left + f.width - RIGHT) / 2:g}" y="{f.height - 4:g}" '
               f'text-anchor="middle">{escape(plot.x_label)}</text>')
    out.append(f'<text class="label" transform="translate(12 {(TOP + f.height - f.bottom) / 2:g}) rotate(-90)" '
               f'text-anchor="middle">{escape(plot.y_label)}</text>')
    return out


def _points(f: _Frame, m: Points) -> list[str]:
    cls, r, marked_cls, marked_r, style = _POINT[m.style]
    return [f'<circle class="{marked_cls if d.marked else cls}" cx="{f.px(d.x):.2f}" cy="{f.py(d.y):.2f}" '
            f'r="{marked_r if d.marked else r}"{style}{_tags(d.tags)}/>' for d in m.items]


def _error_bars(f: _Frame, m: ErrorBars) -> list[str]:
    cls = _BAR[m.style]
    out = []
    for b in m.items:
        dotted = " dotted" if b.dotted else ""
        if m.orientation == "upright":
            x = f.px(b.at)
            bar = (f'<line class="{cls}{dotted}" x1="{x:.2f}" x2="{x:.2f}" y1="{f.py(b.lo):.2f}" '
                   f'y2="{f.py(b.hi):.2f}"/>')
            if math.isfinite(b.centre):
                bar += (f'<line class="centre" x1="{x - 4:.2f}" x2="{x + 4:.2f}" y1="{f.py(b.centre):.2f}" '
                        f'y2="{f.py(b.centre):.2f}"/>')
        else:
            y = f.py(b.at)
            bar = (f'<line class="{cls}{dotted}" x1="{f.px(b.lo):.2f}" x2="{f.px(b.hi):.2f}" y1="{y:.2f}" '
                   f'y2="{y:.2f}"/>')
            if math.isfinite(b.centre):
                bar += (f'<line class="centre" x1="{f.px(b.centre):.2f}" x2="{f.px(b.centre):.2f}" '
                        f'y1="{y - 4:.2f}" y2="{y + 4:.2f}"/>')
        out.append(bar)
    return out


def _band(f: _Frame, m: Band) -> list[str]:
    out = []
    for run in m.runs:
        if len(run) == 1:
            a = run[0]
            out.append(f'<line class="bar" x1="{f.px(a.x):.2f}" x2="{f.px(a.x):.2f}" y1="{f.py(a.lo):.2f}" '
                       f'y2="{f.py(a.hi):.2f}"/>')
            continue
        upper = [f"{f.px(a.x):.2f},{f.py(a.hi):.2f}" for a in run]
        lower = [f"{f.px(a.x):.2f},{f.py(a.lo):.2f}" for a in reversed(run)]
        out.append(f'<polygon class="band" points="{" ".join(upper + lower)}"/>')
    return out


def _line(f: _Frame, m: Line) -> list[str]:
    out = []
    for run in m.runs:
        if m.style == "trace":
            path = "".join(f"{'L' if k else 'M'}{f.px(v.x):.2f} {f.py(v.y):.2f}" for k, v in enumerate(run))
            out.append(f'<path class="rms-line" d="{path}"/>')
            continue
        solid: list[str] = []
        dotted: list[str] = []
        for a, b in zip(run, run[1:], strict=False):
            seg = f"M{f.px(a.x):.2f} {f.py(a.y):.2f}L{f.px(b.x):.2f} {f.py(b.y):.2f}"
            (dotted if a.dotted or b.dotted else solid).append(seg)
        if solid:
            out.append(f'<path class="line" d="{"".join(solid)}"/>')
        if dotted:
            out.append(f'<path class="line dotted" d="{"".join(dotted)}"/>')
        if len(run) == 1:
            v = run[0]
            out.append(f'<rect class="lone" x="{f.px(v.x) - 3:.2f}" y="{f.py(v.y) - 3:.2f}" width="6" height="6"/>')
    return out


def _levels(f: _Frame, m: Levels) -> list[str]:
    cls, group = _LEVEL[m.style]
    out = []
    for lv in m.items:
        line = f.across(lv.at, cls) if m.orientation == "across" else f.upright(lv.at, cls)
        if not lv.label:
            out.append(line)
            continue
        at = (f'x="{f.width - RIGHT:g}" y="{f.py(lv.at) - 3:.2f}"' if m.orientation == "across" else
              f'x="{f.px(lv.at) - 3:.2f}" y="{TOP + 10:g}"')
        out.append(f'<g class="{group}"{_tags(lv.tags)}>{line}<text class="tick" {at} text-anchor="end">'
                   f'{escape(lv.label)}</text></g>')
    return out


def _spans(f: _Frame, m: Spans) -> list[str]:
    out = []
    for s in m.items:
        top, bottom = f.py(s.hi), f.py(s.lo)
        out.append(f'<rect class="guide-band" x="{f.left:g}" y="{top:.2f}" width="{f.width - f.left - RIGHT:g}" '
                   f'height="{bottom - top:.2f}"/>')
    return out


def _diagonal(f: _Frame) -> list[str]:
    lo, hi = max(f.x.lo, f.y.lo), min(f.x.hi, f.y.hi)
    return [f'<line class="guide" x1="{f.px(lo):.2f}" x2="{f.px(hi):.2f}" y1="{f.py(lo):.2f}" y2="{f.py(hi):.2f}"/>']


def _bars(f: _Frame, m: Bars) -> list[str]:
    out = []
    for r in m.items:
        x0, x1, y0, y1 = f.px(r.x0), f.px(r.x1), f.py(r.y1), f.py(r.y0)
        out.append(f'<rect class="bin" x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0:.2f}" height="{y1 - y0:.2f}" '
                   f'style="fill: currentColor; fill-opacity: 0.45"{_tags(r.tags)}/>')
    return out


def _tiles(f: _Frame, m: Tiles) -> list[str]:
    out = []
    for t in m.items:
        x0, x1, y0, y1 = f.px(t.rect.x0), f.px(t.rect.x1), f.py(t.rect.y1), f.py(t.rect.y0)
        shade = (' class="tile empty" style="fill: none; stroke: var(--muted); stroke-dasharray: 3 3"'
                 if t.hue is None else f' class="tile" style="fill: var(--c{t.hue}); fill-opacity: {t.strength:.3f}"')
        out.append(f'<rect{shade} x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0:.2f}" height="{y1 - y0:.2f}"'
                   f'{_tags(t.rect.tags)}/>')
    return out


def _texts(f: _Frame, m: Texts) -> list[str]:
    return [f'<text class="cell" x="{f.px(t.x):.2f}" y="{f.py(t.y):.2f}" text-anchor="middle" '
            f'dominant-baseline="central" style="fill: var(--fg); font-size: 10px">{escape(t.text)}</text>'
            for t in m.items]


def _mark(f: _Frame, m: Mark) -> list[str]:
    match m:
        case Points():
            return _points(f, m)
        case ErrorBars():
            return _error_bars(f, m)
        case Band():
            return _band(f, m)
        case Line():
            return _line(f, m)
        case Levels():
            return _levels(f, m)
        case Spans():
            return _spans(f, m)
        case Diagonal():
            return _diagonal(f)
        case Bars():
            return _bars(f, m)
        case Tiles():
            return _tiles(f, m)
        case Texts():
            return _texts(f, m)
        case _:
            assert_never(m)


def _drawn(f: _Frame, d: Drawn) -> list[str]:
    match d:
        case Series():
            cls = "ref" if d.colour is None else f"s{d.colour}"
            return [f'<g class="series {cls}" data-series="{escape(d.level)}">',
                    *(s for m in d.marks for s in _mark(f, m)), "</g>"]
        case Trace():
            return [f'<g class="rms" data-rule="{escape(d.rule)}">', *(s for m in d.marks for s in _mark(f, m)),
                    "</g>"]
        case _:
            return _mark(f, d)


def _plot(plot: Plot, *, width: float) -> str:
    f = _Frame(plot, width=width)
    return "".join([*_axes(f, plot), *(s for d in plot.marks for s in _drawn(f, d)), "</svg>"])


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


def _series_css(palette: int) -> str:
    out = [f".s{k} {{ color: var(--c{k}); }} .s{k} .line, .s{k} .bar, .s{k} .centre {{ stroke: var(--c{k}); }} "
           f".s{k} .band, .s{k} .pt, .s{k} .lone {{ fill: var(--c{k}); }}" for k in range(palette)]
    out.append(".ref { color: var(--ref); } .ref .line, .ref .bar, .ref .centre { stroke: var(--ref); } "
               ".ref .band, .ref .pt, .ref .lone { fill: var(--ref); }")
    return "\n".join(out)


def _entry(e: Entry) -> str:
    cls = "ref" if e.colour is None else f"s{e.colour}"
    dash = ' stroke-dasharray="6 4"' if e.colour is None else ""
    return (f'<span class="{cls}" data-series="{escape(e.level)}"><svg viewBox="0 0 28 10" aria-hidden="true">'
            f'<line x1="0" x2="28" y1="5" y2="5" stroke="currentColor" stroke-width="2"{dash}/></svg>'
            f'{escape(e.level)}{" (reference)" if e.colour is None else ""}</span>')


def _ramp(ramp: Ramp) -> str:
    """A colour scale's key: its low end's text, the ramp (none to each hue, a diverging scale's first hue below its
    middle), its high end's."""
    if len(ramp.hues) == 1:
        stops = (f'<stop offset="0" stop-color="var(--c{ramp.hues[0]})" stop-opacity="0"/>'
                 f'<stop offset="1" stop-color="var(--c{ramp.hues[0]})" stop-opacity="1"/>')
    else:
        stops = (f'<stop offset="0" stop-color="var(--c{ramp.hues[0]})" stop-opacity="1"/>'
                 f'<stop offset="0.5" stop-color="var(--c{ramp.hues[0]})" stop-opacity="0"/>'
                 f'<stop offset="0.5" stop-color="var(--c{ramp.hues[1]})" stop-opacity="0"/>'
                 f'<stop offset="1" stop-color="var(--c{ramp.hues[1]})" stop-opacity="1"/>')
    return (f'<span class="ramp">{escape(ramp.lo)} <svg viewBox="0 0 120 10" width="120" height="10" '
            f'aria-hidden="true"><defs><linearGradient id="ramp">{stops}</linearGradient></defs>'
            f'<rect width="120" height="10" fill="url(#ramp)" stroke="var(--grid)"/></svg> {escape(ramp.hi)}</span>')


def _legend(legend: Legend) -> str:
    items = [_entry(e) for e in legend.series]
    items += [] if legend.ramp is None else [_ramp(legend.ramp)]
    items += [f'<span class="note">{escape(n)}</span>' for n in legend.notes]
    return f'<div class="legend">{"".join(items)}</div>'


def _figure(panel: Panel, *, width: float) -> str:
    """One panel's figure: its caption (none without facets) and its plots."""
    inner = _plot(panel.main, width=width) + ("" if panel.strip is None else _plot(panel.strip, width=width))
    return (f'<figure data-panel="{escape(json.dumps(list(panel.facet)))}">'
            + (f"<figcaption>{escape(panel.title)}</figcaption>" if panel.title else "") + inner + "</figure>")


def page(drawing: Drawing) -> str:
    """The page: the heading, what the numbers are, the legend, the grid of panels, and the table view."""
    head = "".join(f"<th>{escape(c)}</th>" for c in drawing.cells.columns)
    rows = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in drawing.cells.rows)
    palette = sum(1 for e in drawing.legend.series if e.colour is not None)
    css = _CSS % {"light": _palette_css(LIGHT, REFERENCE_LIGHT), "dark": _palette_css(DARK, REFERENCE_DARK),
                  "columns": drawing.columns, "series": _series_css(palette)}
    lines = "".join(f"<div>{escape(line)}</div>" for line in drawing.meta)
    panels = "".join(_figure(p, width=WIDTH * drawing.width) for p in drawing.panels)
    heading = drawing.heading
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(heading)}</title><style>{css}</style></head><body><main>"
            f"<h1>{escape(heading)}</h1><div class=\"meta\">{lines}</div>{_legend(drawing.legend)}"
            f'<div class="grid">{panels}</div>'
            f'<button id="toggle" type="button">Show the table</button>'
            f'<div class="table" id="table" hidden><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
            f"</table></div></main><div id=\"tip\" hidden></div><script>{_SCRIPT}</script></body></html>\n")
