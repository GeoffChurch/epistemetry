"""What the renderers share, so a page and a paper's figure draw one table alike (spec §1.2, §4): the palette, the
grid of panels, the axes' ranges and ticks, the runs a line is drawn in, and the `Renderer` Strategy.

The palette is categorical and in a fixed order, one hue per series level by its place in the table's `order`, never
by its rank among the levels a panel holds, so a level keeps its colour across panels and filters. Its light and dark
spellings were validated for colour-blind separation of adjacent pairs in both themes. A reference series (a chance
level, a baseline) is drawn grey and dashed, outside the palette.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from epistemetry.viz.slice import MAX_SERIES, Line, SliceTable

LIGHT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")
#: A reference series' grey, in each theme.
REFERENCE_LIGHT, REFERENCE_DARK = "#6e7781", "#8b949e"
#: The most panels a row of the grid holds.
COLUMNS = 3

assert len(LIGHT) == len(DARK) == MAX_SERIES


class Renderer(Protocol):
    """One table drawn to one file."""

    def render(self, table: SliceTable, path: Path) -> None: ...


def colour(table: SliceTable, level: str) -> int | None:
    """A series level's place in the palette, or None for a reference."""
    return None if level in table.references else table.order.index(level)


def columns(table: SliceTable) -> int:
    """How many panels a row of the grid holds."""
    return min(len(table.panels), COLUMNS)


@dataclass(frozen=True, kw_only=True)
class Axis:
    """An axis's extent and its ticks, each a position and its label."""

    lo: float
    hi: float
    ticks: tuple[tuple[float, str], ...]


def x_axis(table: SliceTable) -> Axis:
    """Every x level the table holds, at its coordinate, shared by every panel."""
    at = sorted({(ln.x, ln.level) for ln in table.lines})
    lo, hi = at[0][0], at[-1][0]
    pad = 0.04 * (hi - lo) if hi > lo else 0.5
    return Axis(lo=lo - pad, hi=hi + pad, ticks=tuple(at))


def y_axis(table: SliceTable) -> Axis:
    """Every finite number the table draws, padded, shared by every panel, with round ticks."""
    values = [v for ln in table.lines for v in (ln.centre, ln.lo, ln.hi) if math.isfinite(v)]
    values += [p.value for p in table.points if math.isfinite(p.value)]
    lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    step = _round_step((hi - lo) / 5)
    first = math.ceil(lo / step)
    ticks = tuple((k * step, _tick_text(k * step, step)) for k in range(first, math.floor(hi / step) + 1))
    return Axis(lo=lo, hi=hi, ticks=ticks)


def _round_step(raw: float) -> float:
    base = 10.0 ** math.floor(math.log10(raw))
    return next(m * base for m in (1.0, 2.0, 5.0, 10.0) if m * base >= raw)


def _tick_text(v: float, step: float) -> str:
    digits = max(0, -math.floor(math.log10(step)))
    return f"{v:.{digits}f}"


def series_lines(table: SliceTable, facet: tuple[str, ...]) -> list[tuple[str, list[Line]]]:
    """A panel's lines, by series in the table's order (references last), each sorted along x."""
    by: dict[str, list[Line]] = {}
    for ln in table.lines:
        if ln.facet == facet:
            by.setdefault(ln.series, []).append(ln)
    return [(s, sorted(by[s], key=lambda ln: ln.x)) for s in (*table.order, *table.references) if s in by]


def runs(lines: Sequence[Line], *, band: bool) -> list[list[Line]]:
    """Consecutive lines with a centre (and both ends, for a `band`): a line or band is drawn through each run and
    broken where a unit has none."""
    out: list[list[Line]] = [[]]
    for ln in lines:
        ok = math.isfinite(ln.centre) and (not band or (math.isfinite(ln.lo) and math.isfinite(ln.hi)))
        if ok:
            out[-1].append(ln)
        elif out[-1]:
            out.append([])
    return [r for r in out if r]


def panel_title(table: SliceTable, facet: tuple[str, ...]) -> str:
    return ", ".join(f"{a}={v}" for a, v in zip(table.facets, facet, strict=True))


def legend_note() -> str:
    return "dotted: a unit no observation measured (the model's extrapolation); points: the observations"
