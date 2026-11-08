"""A composition of marks (`epistemetry.viz.marks`) as a vector figure for a paper (the slices spec §1.2; the
calibration views spec §7.4; the categories spec §0), through matplotlib, which the optional `viz` extra installs and
nothing else in the package imports.

The same compositions as `epistemetry.viz.html` draws, each mark drawn here once: one panel per facet combination on
shared axes, as many to a row, a strip under each panel when the figure has one, in the light palette by level; the
legend's samples and caption under the panels. What a reader would hover over is the page's alone, and is not drawn.
"""
from __future__ import annotations

import math
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never

from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from epistemetry.viz.marks import (Axis, Band, Bars, Diagonal, Drawing, Drawn, Entry, ErrorBars, Key, Legend, Levels,
                                   Line, Mark, Plot, Points, Ramp, Series, Spans, Texts, Tiles, Trace)
from epistemetry.viz.style import GRID_LIGHT, LIGHT, MUTED_LIGHT, REFERENCE_LIGHT

#: The vector formats a paper takes; a raster is refused.
VECTOR = (".pdf", ".svg")
#: A main panel's size in inches.
PANEL_WIDTH, PANEL_HEIGHT = 3.6, 2.4
#: The ink of what is not a series: a rule's lines and marks, the running rms, a value's own error bar.
INK = "#1f2328"


@dataclass(frozen=True, kw_only=True)
class Mpl:
    """The figure, as PDF or SVG by the path's suffix."""

    def draw(self, drawing: Drawing, path: Path) -> None:
        if path.suffix.lower() not in VECTOR:
            raise ValueError(f"a figure for a paper is vector: {path.name} should end in one of {VECTOR}")
        figure(drawing).savefig(path, bbox_inches="tight")


def _ink(colour: int | None) -> tuple[str, Literal["-", "--"]]:
    """A series' colour and its line's dash: the palette's, or a reference's grey and dashed."""
    return (REFERENCE_LIGHT, "--") if colour is None else (LIGHT[colour], "-")


@dataclass(frozen=True, kw_only=True)
class _Grid:
    """A figure's panels, in order, each its axes and the strip under it (or None), and which of them sit on the
    grid's bottom row and left column."""

    figure: Figure
    panels: tuple[Axes, ...]
    strips: tuple[Axes | None, ...]
    bottom: tuple[bool, ...]
    left: tuple[bool, ...]


def _grid(drawing: Drawing) -> _Grid:
    """One panel per facet combination, `columns` to a row, on shared axes, with a strip under each when the figure
    has them; the grid's spare cells hidden."""
    n = len(drawing.panels)
    ncols = drawing.columns
    nrows = math.ceil(n / ncols)
    first = drawing.panels[0]
    main_height = PANEL_HEIGHT * first.main.height
    strip_height = None if first.strip is None else PANEL_HEIGHT * first.strip.height
    per = 1 if strip_height is None else 2
    height = (main_height + (0.0 if strip_height is None else strip_height)) * nrows + 0.6
    fig = Figure(figsize=(PANEL_WIDTH * drawing.width * ncols, height), layout="constrained")
    ratios = [main_height] * nrows if strip_height is None else [main_height, strip_height] * nrows
    axes = fig.subplots(nrows * per, ncols, squeeze=False, gridspec_kw={"height_ratios": ratios})
    main: list[Axes] = list(axes[0::per].ravel())
    under: list[Axes | None] = [None] * len(main) if strip_height is None else list(axes[1::per].ravel())
    for ax in axes.flat[1:]:
        ax.sharex(axes.flat[0])
    for ax in main[1:]:
        ax.sharey(main[0])
    for i, below in enumerate(under):
        if below is not None:
            main[i].tick_params(labelbottom=False)
            if i:
                below.sharey(axes[1, 0])
            below.set_visible(i < n)
        main[i].set_visible(i < n)
    return _Grid(figure=fig, panels=tuple(main[:n]), strips=tuple(under[:n]),
                 bottom=tuple(i // ncols == nrows - 1 or i + ncols >= n for i in range(n)),
                 left=tuple(i % ncols == 0 for i in range(n)))


def _frame(ax: Axes, x: Axis, y: Axis) -> None:
    """An axes' limits, ticks, grid and spines, as every plot has them."""
    ax.set_xlim(x.lo, x.hi)
    ax.set_ylim(y.lo, y.hi)
    ax.set_xticks([t.at for t in x.ticks], [t.text for t in x.ticks])
    if x.slanted:
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    ax.set_yticks([t.at for t in y.ticks], [t.text for t in y.ticks])
    if x.grid:
        ax.grid(axis="x", color=GRID_LIGHT, linewidth=0.6)
    if y.grid:
        ax.grid(axis="y", color=GRID_LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _points(ax: Axes, m: Points, ink: str) -> None:
    xs, ys = [d.x for d in m.items], [d.y for d in m.items]
    if not xs:
        return
    match m.style:
        case "observation":
            ax.scatter(xs, ys, s=10, color=ink, alpha=0.75, linewidths=0.4, edgecolors="white", zorder=3)
        case "forecast":
            ax.scatter(xs, ys, s=16, color=ink, alpha=0.8, linewidths=0.4, edgecolors="white", zorder=3)
        case "ring":
            ax.scatter(xs, ys, s=60, facecolors="none", edgecolors=INK, linewidths=1.0, zorder=4)
        case "hover":
            return
        case "trace":
            marked = [d for d in m.items if d.marked]
            if marked:
                ax.scatter([d.x for d in marked], [d.y for d in marked], s=24, facecolors="white", edgecolors=INK,
                           linewidths=1.2, zorder=3)
        case "estimate":
            ax.scatter(xs, ys, s=22, color=ink, linewidths=0, zorder=3)
        case "extrapolated":
            ax.scatter(xs, ys, s=22, facecolors="white", edgecolors=ink, linewidths=1.0, zorder=3)
        case _:
            assert_never(m.style)


def _error_bars(ax: Axes, m: ErrorBars, ink: str) -> None:
    if not m.items:
        return
    lines = ax.vlines if m.orientation == "upright" else ax.hlines
    for dotted in (False, True):
        bars = [b for b in m.items if b.dotted == dotted]
        if not bars:
            continue
        at, lo, hi = [b.at for b in bars], [b.lo for b in bars], [b.hi for b in bars]
        match m.style:
            case "interval":
                lines(at, lo, hi, colors=ink, alpha=0.3, linewidth=4, linestyles=":" if dotted else "solid")
            case "error":
                lines(at, lo, hi, colors=INK, linewidth=0.8, linestyles=":" if dotted else "solid")
            case _:
                assert_never(m.style)
    centred = [b for b in m.items if math.isfinite(b.centre)]
    if centred:
        if m.orientation == "upright":
            ax.scatter([b.at for b in centred], [b.centre for b in centred], marker="_", s=30, color=ink,
                       linewidths=1)
        else:
            ax.scatter([b.centre for b in centred], [b.at for b in centred], marker="|", s=30, color=ink,
                       linewidths=1)


def _band(ax: Axes, m: Band, ink: str) -> None:
    for run in m.runs:
        xs = [a.x for a in run]
        if len(run) == 1:
            ax.vlines(xs, [run[0].lo], [run[0].hi], colors=ink, alpha=0.3, linewidth=4)
        else:
            ax.fill_between(xs, [a.lo for a in run], [a.hi for a in run], color=ink, alpha=0.18, linewidth=0)


def _line(ax: Axes, m: Line, ink: str, dash: Literal["-", "--"]) -> None:
    for run in m.runs:
        match m.style:
            case "trace":
                ax.plot([v.x for v in run], [v.y for v in run], color=INK, linewidth=1.2)
            case "series":
                for a, b in zip(run, run[1:], strict=False):
                    ax.plot([a.x, b.x], [a.y, b.y], color=ink, linestyle=":" if a.dotted or b.dotted else dash,
                            linewidth=1.6, solid_capstyle="round")
                if len(run) == 1:
                    ax.plot([run[0].x], [run[0].y], marker="s", markersize=4, color=ink, linestyle="none")
            case _:
                assert_never(m.style)


def _levels(ax: Axes, m: Levels) -> None:
    line = ax.axhline if m.orientation == "across" else ax.axvline
    for lv in m.items:
        match m.style:
            case "guide":
                line(lv.at, color=MUTED_LIGHT, linestyle="--", linewidth=0.8)
            case "unit":
                line(lv.at, color=MUTED_LIGHT, linewidth=0.8)
            case "bound":
                line(lv.at, color=INK, linestyle="-.", linewidth=0.8)
            case _:
                assert_never(m.style)


def _mark(ax: Axes, m: Mark, ink: str, dash: Literal["-", "--"]) -> None:
    match m:
        case Points():
            _points(ax, m, ink)
        case ErrorBars():
            _error_bars(ax, m, ink)
        case Band():
            _band(ax, m, ink)
        case Line():
            _line(ax, m, ink, dash)
        case Levels():
            _levels(ax, m)
        case Spans():
            for s in m.items:
                ax.axhspan(s.lo, s.hi, color=MUTED_LIGHT, alpha=0.1, linewidth=0)
        case Diagonal():
            ax.axline((0.0, 0.0), slope=1.0, color=MUTED_LIGHT, linestyle="--", linewidth=0.8)
        case Bars():
            for r in m.items:
                ax.add_patch(Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, facecolor=ink, alpha=0.45,
                                       linewidth=0))
        case Tiles():
            for tile in m.items:
                r = tile.rect
                if tile.hue is None:
                    ax.add_patch(Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, edgecolor=MUTED_LIGHT,
                                           linestyle="--", linewidth=0.6))
                else:
                    ax.add_patch(Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, facecolor=LIGHT[tile.hue],
                                           alpha=tile.strength, linewidth=0))
        case Texts():
            for t in m.items:
                ax.text(t.x, t.y, t.text, ha="center", va="center", fontsize=6, color=INK)
        case _:
            assert_never(m)


def _drawn(ax: Axes, d: Drawn) -> None:
    match d:
        case Series():
            ink, dash = _ink(d.colour)
            for m in d.marks:
                _mark(ax, m, ink, dash)
        case Trace():
            for m in d.marks:
                _mark(ax, m, INK, "-")
        case _:
            _mark(ax, d, INK, "-")


def _plot(ax: Axes, plot: Plot) -> None:
    for d in plot.marks:
        _drawn(ax, d)
    _frame(ax, plot.x, plot.y)


def _handles(entries: Sequence[Entry], keys: Sequence[Key]) -> list[Line2D]:
    handles = []
    for e in entries:
        ink, dash = _ink(e.colour)
        handles.append(Line2D([], [], color=ink, linestyle=dash,
                              label=e.level + (" (reference)" if e.colour is None else "")))
    for k in keys:
        match k.sample:
            case "dotted":
                handles.append(Line2D([], [], color=MUTED_LIGHT, linestyle=":", label=k.text))
            case "observation":
                handles.append(Line2D([], [], color=MUTED_LIGHT, marker="o", markersize=3, linestyle="none",
                                      label=k.text))
            case "ring":
                handles.append(Line2D([], [], color=INK, marker="o", markerfacecolor="none", markersize=6,
                                      linestyle="none", label=k.text))
            case "hollow":
                handles.append(Line2D([], [], color=MUTED_LIGHT, marker="o", markerfacecolor="white", markersize=5,
                                      linestyle="none", label=k.text))
            case _:
                assert_never(k.sample)
    return handles


def _ramp(fig: Figure, ramp: Ramp, axes: Sequence[Axes]) -> None:
    """A colour scale's key beside the panels: white to each hue (a diverging scale's first hue below its middle)."""
    stops = (["white", LIGHT[ramp.hues[0]]] if len(ramp.hues) == 1 else
             [LIGHT[ramp.hues[0]], "white", LIGHT[ramp.hues[1]]])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 1.0), cmap=LinearSegmentedColormap.from_list("ramp", stops)),
                       ax=list(axes), shrink=0.6, ticks=[0.0, 1.0])
    bar.ax.set_yticklabels([ramp.lo, ramp.hi], fontsize=7)
    bar.set_label(ramp.text, fontsize=7)


def _legend(fig: Figure, legend: Legend) -> None:
    handles = _handles(legend.series, legend.keys)
    if not handles:
        return
    size = 7 if legend.caption_small else 8
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6), frameon=False, fontsize=8,
               title=_wrapped(legend.caption, fig=fig, size=size), title_fontsize=size)


def _wrapped(caption: str, *, fig: Figure, size: float) -> str:
    """The caption's lines wrapped to the figure's width, at an average glyph of 0.55 of the font size, so a long
    note does not widen the figure past its panels."""
    width = max(40, int(fig.get_figwidth() * 72 / (0.55 * size)))
    return "\n".join(textwrap.fill(line, width=width) for line in caption.split("\n"))


def figure(drawing: Drawing) -> Figure:
    """The figure: its panels, each with the strip under it when it has one, on shared axes, and one legend under
    them."""
    grid = _grid(drawing)
    for i, (ax, under, panel) in enumerate(zip(grid.panels, grid.strips, drawing.panels, strict=True)):
        _plot(ax, panel.main)
        if panel.title:
            ax.set_title(panel.title, fontsize=9, loc="left")
        if grid.left[i]:
            ax.set_ylabel(panel.main.y_label)
        last = ax
        if under is not None and panel.strip is not None:
            _plot(under, panel.strip)
            if grid.left[i]:
                under.set_ylabel(panel.strip.y_label, fontsize=8)
            last = under
        if grid.bottom[i]:
            last.set_xlabel(panel.main.x_label)
    if drawing.legend.ramp is not None:
        _ramp(grid.figure, drawing.legend.ramp, grid.panels)
    _legend(grid.figure, drawing.legend)
    if drawing.title is not None:
        grid.figure.suptitle(drawing.title)
    return grid.figure
