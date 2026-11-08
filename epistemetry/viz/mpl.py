"""A table as a vector figure for a paper (the slices spec §1.2; the calibration views spec §7.4), through matplotlib,
which the optional `viz` extra installs and nothing else in the package imports.

The same drawings as `epistemetry.viz.html`, one panel per facet combination on shared axes, as many to a row, in the
light palette by level. A slice: each series' interval a band and its centre a line, dotted across a unit no
observation measured, a lone unit's interval a bar; the observations as points; references grey and dashed. A
calibration view: each observation a point over the view's band and dashed lines, or over its predictive interval
with its own error bar; the surprise rules' lines, and the observations one is met on ringed; under each panel the
running rms with the drift rule's lines, the points it is met on hollow, and the note that observations chosen
together are correlated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from epistemetry.viz.forecast import CORRELATED, CalibrationTable, drift_note
from epistemetry.viz.slice import SliceTable
from epistemetry.viz.style import (GRID_LIGHT, LIGHT, MUTED_LIGHT, REFERENCE_LIGHT, Axis, Cut, calibration_note,
                                   calibration_x_axis, calibration_y_axis, colour, columns, drawn, panel_title,
                                   rms_axis, runs, series_lines, x_axis, y_axis)

#: The vector formats a paper takes; a raster is refused.
VECTOR = (".pdf", ".svg")
#: One panel's size in inches, and the running rms's strip's height.
PANEL_WIDTH, PANEL_HEIGHT, STRIP_HEIGHT = 3.6, 2.4, 1.2
#: The ink of what is not a series: a rule's lines and marks, the running rms.
INK = "#1f2328"


@dataclass(frozen=True, kw_only=True)
class Mpl:
    """The figure, as PDF or SVG by the path's suffix. `title` and `y_label` are cosmetic: None for none, and for the
    display's name (a calibration view's own label: z, or the display's name)."""

    title: str | None
    y_label: str | None

    def slice(self, table: SliceTable, path: Path) -> None:
        _check_vector(path)
        figure(table, title=self.title, y_label=self.y_label).savefig(path, bbox_inches="tight")

    def calibration(self, table: CalibrationTable, path: Path) -> None:
        _check_vector(path)
        calibration_figure(table, title=self.title, y_label=self.y_label).savefig(path, bbox_inches="tight")


def _check_vector(path: Path) -> None:
    if path.suffix.lower() not in VECTOR:
        raise ValueError(f"a figure for a paper is vector: {path.name} should end in one of {VECTOR}")


def _ink(table: Cut, series: str) -> tuple[str, Literal["-", "--"]]:
    """A series' colour and its line's dash."""
    k = colour(table, series)
    return (REFERENCE_LIGHT, "--") if k is None else (LIGHT[k], "-")


@dataclass(frozen=True, kw_only=True)
class _Grid:
    """A figure's panels, in the table's order, each its axes and the running rms's strip under it (or None), and
    which of them sit on the grid's bottom row and left column."""

    figure: Figure
    panels: tuple[Axes, ...]
    strips: tuple[Axes | None, ...]
    bottom: tuple[bool, ...]
    left: tuple[bool, ...]


def _grid(table: Cut, *, strip: bool) -> _Grid:
    """One panel per facet combination, `columns` to a row, on shared axes, with a strip under each when `strip`; the
    grid's spare cells hidden."""
    n = len(table.panels)
    ncols = columns(table)
    nrows = math.ceil(n / ncols)
    per = 2 if strip else 1
    height = (PANEL_HEIGHT + (STRIP_HEIGHT if strip else 0.0)) * nrows + 0.6
    fig = Figure(figsize=(PANEL_WIDTH * ncols, height), layout="constrained")
    ratios = [PANEL_HEIGHT, STRIP_HEIGHT] * nrows if strip else [PANEL_HEIGHT] * nrows
    axes = fig.subplots(nrows * per, ncols, squeeze=False, gridspec_kw={"height_ratios": ratios})
    main: list[Axes] = list(axes[0::per].ravel())
    under: list[Axes | None] = list(axes[1::per].ravel()) if strip else [None] * len(main)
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
    """An axes' limits, ticks, grid and spines, as every panel has them."""
    ax.set_xlim(x.lo, x.hi)
    ax.set_ylim(y.lo, y.hi)
    ax.set_xticks([t.at for t in x.ticks], [t.text for t in x.ticks])
    ax.set_yticks([t.at for t in y.ticks], [t.text for t in y.ticks])
    ax.grid(axis="y", color=GRID_LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _series_handles(table: Cut) -> list[Line2D]:
    handles = []
    for s in drawn(table):
        ink, dash = _ink(table, s)
        handles.append(Line2D([], [], color=ink, linestyle=dash, label=s + (" (reference)" if dash == "--" else "")))
    return handles


def _panel(ax: Axes, table: SliceTable, facet: tuple[str, ...]) -> None:
    for series, lines in series_lines(table, facet):
        ink, dash = _ink(table, series)
        for run in runs(lines, band=True):
            xs = [ln.x for ln in run]
            if len(run) == 1:
                ax.vlines(xs, [run[0].lo], [run[0].hi], colors=ink, alpha=0.3, linewidth=4)
            else:
                ax.fill_between(xs, [ln.lo for ln in run], [ln.hi for ln in run], color=ink, alpha=0.18,
                                linewidth=0)
        for run in runs(lines, band=False):
            for a, b in zip(run, run[1:], strict=False):
                style = dash if a.measured and b.measured else ":"
                ax.plot([a.x, b.x], [a.centre, b.centre], color=ink, linestyle=style, linewidth=1.6,
                        solid_capstyle="round")
            if len(run) == 1:
                ax.plot([run[0].x], [run[0].centre], marker="s", markersize=4, color=ink, linestyle="none")
        pts = [p for p in table.points if p.facet == facet and p.series == series and math.isfinite(p.value)]
        if pts:
            ax.scatter([p.x for p in pts], [p.value for p in pts], s=10, color=ink, alpha=0.75, linewidths=0.4,
                       edgecolors="white", zorder=3)


def figure(table: SliceTable, *, title: str | None, y_label: str | None) -> Figure:
    """A slice's figure: its panels, shared axes and one legend under them."""
    grid = _grid(table, strip=False)
    x, y = x_axis(table), y_axis(table)
    y_text = y_label if y_label is not None else ("value" if table.display == "identity" else table.display)
    for i, (ax, facet) in enumerate(zip(grid.panels, table.panels, strict=True)):
        _panel(ax, table, facet)
        _frame(ax, x, y)
        if facet:
            ax.set_title(panel_title(table, facet), fontsize=9, loc="left")
        if grid.bottom[i]:
            ax.set_xlabel(table.x)
        if grid.left[i]:
            ax.set_ylabel(y_text)
    handles = _series_handles(table)
    handles.append(Line2D([], [], color=MUTED_LIGHT, linestyle=":", label="no observation (the model's)"))
    handles.append(Line2D([], [], color=MUTED_LIGHT, marker="o", markersize=3, linestyle="none", label="observation"))
    grid.figure.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6), frameon=False,
                       fontsize=8, title=f"{table.interval} interval, centre the {table.centre}", title_fontsize=8)
    if title is not None:
        grid.figure.suptitle(title)
    return grid.figure


def _calibration_panel(ax: Axes, table: CalibrationTable, facet: tuple[str, ...]) -> None:
    if table.band is not None:
        ax.axhspan(table.band.lo, table.band.hi, color=MUTED_LIGHT, alpha=0.1, linewidth=0)
    for v in table.dashed:
        ax.axhline(v, color=MUTED_LIGHT, linestyle="--", linewidth=0.8)
    for b in table.bounds:
        ax.axhline(b.at, color=INK, linestyle="-.", linewidth=0.8)
    for series in drawn(table):
        rows = [r for r in table.rows if r.facet == facet and r.series == series]
        if not rows:
            continue
        ink, _ = _ink(table, series)
        within = [r for r in rows if math.isfinite(r.lo) and math.isfinite(r.hi)]
        if within:
            ax.vlines([r.x for r in within], [r.lo for r in within], [r.hi for r in within], colors=ink, alpha=0.3,
                      linewidth=4)
            ax.scatter([r.x for r in within], [r.centre for r in within], marker="_", s=30, color=ink, linewidths=1)
        own = [r for r in rows if math.isfinite(r.bar_lo) and math.isfinite(r.bar_hi)]
        if own:
            ax.vlines([r.x for r in own], [r.bar_lo for r in own], [r.bar_hi for r in own], colors=INK,
                      linewidth=0.8)
        ax.scatter([r.x for r in rows], [r.y for r in rows], s=16, color=ink, alpha=0.8, linewidths=0.4,
                   edgecolors="white", zorder=3)
        marked = [r for r in rows if r.marks]
        if marked:
            ax.scatter([r.x for r in marked], [r.y for r in marked], s=60, facecolors="none", edgecolors=INK,
                       linewidths=1.0, zorder=4)


def _rms_strip(ax: Axes, table: CalibrationTable, facet: tuple[str, ...]) -> None:
    if table.drift is None:
        return
    ax.axhline(1.0, color=MUTED_LIGHT, linewidth=0.8)
    for v in (table.drift.lower, table.drift.upper):
        ax.axhline(v, color=MUTED_LIGHT, linestyle="--", linewidth=0.8)
    points = [q for q in table.running if q.facet == facet]
    if points:
        ax.plot([q.x for q in points], [q.rms for q in points], color=INK, linewidth=1.2)
        marked = [q for q in points if q.marked]
        if marked:
            ax.scatter([q.x for q in marked], [q.rms for q in marked], s=24, facecolors="white", edgecolors=INK,
                       linewidths=1.2, zorder=3)


def calibration_figure(table: CalibrationTable, *, title: str | None, y_label: str | None) -> Figure:
    """A calibration view's figure: its panels, each with the running rms's strip under it when a drift rule is
    drawn, shared axes, and one legend under them with the notes."""
    grid = _grid(table, strip=table.drift is not None)
    x, y = calibration_x_axis(table), calibration_y_axis(table)
    rms = rms_axis(table)
    y_text = table.y_label if y_label is None else y_label
    for i, (ax, under, facet) in enumerate(zip(grid.panels, grid.strips, table.panels, strict=True)):
        _calibration_panel(ax, table, facet)
        _frame(ax, x, y)
        if facet:
            ax.set_title(panel_title(table, facet), fontsize=9, loc="left")
        if grid.left[i]:
            ax.set_ylabel(y_text)
        last = ax if under is None else under
        if under is not None and table.drift is not None:
            _rms_strip(under, table, facet)
            _frame(under, x, rms)
            if grid.left[i]:
                under.set_ylabel(f"rms, last {table.drift.window}", fontsize=8)
        if grid.bottom[i]:
            last.set_xlabel(table.x)
    handles = _series_handles(table)
    if table.bounds:
        handles.append(Line2D([], [], color=INK, marker="o", markerfacecolor="none", markersize=6, linestyle="none",
                              label="a surprise rule is met"))
    notes = [f"{table.view}; {calibration_note(table)}"]
    if table.drift is not None:
        notes += [f"under each panel, the {drift_note(table.drift)}", CORRELATED]
    grid.figure.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6), frameon=False,
                       fontsize=8, title="\n".join(notes), title_fontsize=7)
    if title is not None:
        grid.figure.suptitle(title)
    return grid.figure
