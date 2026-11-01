"""A slice's table as a vector figure for a paper (spec §1.2), through matplotlib, which the optional `viz` extra
installs and nothing else in the package imports.

The same drawing as `epistemetry.viz.html`: one panel per facet combination on shared axes, as many to a row; each
series' interval a band and its centre a line, dotted across a unit no observation measured, a lone unit's interval a
bar; the observations as points; references grey and dashed; the light palette, by level.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from epistemetry.viz.slice import SliceTable
from epistemetry.viz.style import (LIGHT, REFERENCE_LIGHT, colour, columns, panel_title, runs, series_lines, x_axis,
                                   y_axis)

#: The vector formats a paper takes; a raster is refused.
VECTOR = (".pdf", ".svg")
#: One panel's size in inches.
PANEL_WIDTH, PANEL_HEIGHT = 3.6, 2.4


@dataclass(frozen=True, kw_only=True)
class Mpl:
    """The figure, as PDF or SVG by the path's suffix. `title` and `y_label` are cosmetic: None for none, and for the
    display's name."""

    title: str | None
    y_label: str | None

    def render(self, table: SliceTable, path: Path) -> None:
        if path.suffix.lower() not in VECTOR:
            raise ValueError(f"a figure for a paper is vector: {path.name} should end in one of {VECTOR}")
        figure(table, title=self.title, y_label=self.y_label).savefig(path, bbox_inches="tight")


def _ink(table: SliceTable, series: str) -> tuple[str, Literal["-", "--"]]:
    """A series' colour and its line's dash."""
    k = colour(table, series)
    return (REFERENCE_LIGHT, "--") if k is None else (LIGHT[k], "-")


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
    """The figure: its panels, shared axes and one legend above them."""
    n = len(table.panels)
    ncols = columns(table)
    nrows = math.ceil(n / ncols)
    fig = Figure(figsize=(PANEL_WIDTH * ncols, PANEL_HEIGHT * nrows + 0.6), layout="constrained")
    axes = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
    x, y = x_axis(table), y_axis(table)
    y_text = y_label if y_label is not None else ("value" if table.display == "identity" else table.display)
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.set_visible(False)
            continue
        facet = table.panels[i]
        _panel(ax, table, facet)
        ax.set_xlim(x.lo, x.hi)
        ax.set_ylim(y.lo, y.hi)
        ax.set_xticks([v for v, _ in x.ticks], [t for _, t in x.ticks])
        ax.set_yticks([v for v, _ in y.ticks], [t for _, t in y.ticks])
        ax.grid(axis="y", color="#e6e8eb", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if facet:
            ax.set_title(panel_title(table, facet), fontsize=9, loc="left")
        if i // ncols == nrows - 1 or i + ncols >= n:
            ax.set_xlabel(table.x)
        if i % ncols == 0:
            ax.set_ylabel(y_text)
    handles = []
    for s in (*table.order, *table.references):
        ink, dash = _ink(table, s)
        handles.append(Line2D([], [], color=ink, linestyle=dash, label=s + (" (reference)" if dash == "--" else "")))
    handles.append(Line2D([], [], color="#59636e", linestyle=":", label="no observation (the model's)"))
    handles.append(Line2D([], [], color="#59636e", marker="o", markersize=3, linestyle="none", label="observation"))
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6), frameon=False, fontsize=8,
               title=f"{table.interval} interval, centre the {table.centre}", title_fontsize=8)
    if title is not None:
        fig.suptitle(title)
    return fig
