"""What the renderers share, so a page and a paper's figure draw one composition alike (the slices spec §1.2, §4; the
calibration views spec §7.4; the categories spec §0): the palette, the axes' ranges and ticks, and the `Renderer`
Strategy, which draws a composition of marks (`epistemetry.viz.marks.Drawing`) to one file.

The palette is categorical and in a fixed order, one hue per series level by its place in the table's `order`, never
by its rank among the levels a panel holds, so a level keeps its colour across panels and filters. Its light and dark
spellings were validated for colour-blind separation of adjacent pairs in both themes. A reference series (a chance
level, a baseline) is drawn grey and dashed, outside the palette. A colour scale shades one hue (sequential) or two
(diverging, the first two of the palette: blue below, orange above) by opacity, so it reads in either theme.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from epistemetry.viz.marks import Axis, Drawing, Tick
from epistemetry.viz.slice import MAX_SERIES

LIGHT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")
#: A reference series' grey, in each theme.
REFERENCE_LIGHT, REFERENCE_DARK = "#6e7781", "#8b949e"
#: The muted ink of guides and notes, and the faint one of the grid, in the light theme (a paper's figure).
MUTED_LIGHT, GRID_LIGHT = "#59636e", "#e6e8eb"
#: The most panels a row of the grid holds.
COLUMNS = 3
#: The most x levels an axis labels one by one; past it, round ticks.
LEVEL_TICKS = 12

assert len(LIGHT) == len(DARK) == MAX_SERIES


class Renderer(Protocol):
    """A composition of marks drawn to one file."""

    def draw(self, drawing: Drawing, path: Path) -> None: ...


def level_axis(at: Iterable[tuple[float, str]], *, grid: bool) -> Axis:
    """Each level at its coordinate, a tick each."""
    ticks = sorted(set(at))
    lo, hi = ticks[0][0], ticks[-1][0]
    pad = 0.04 * (hi - lo) if hi > lo else 0.5
    return Axis(lo=lo - pad, hi=hi + pad, ticks=tuple(Tick(at=x, text=t) for x, t in ticks), grid=grid,
                slanted=False)


def round_axis(values: Iterable[float], *, grid: bool) -> Axis:
    """Every finite value, padded, with round ticks."""
    finite = [v for v in values if math.isfinite(v)]
    lo, hi = (min(finite), max(finite)) if finite else (0.0, 1.0)
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    step = _round_step((hi - lo) / 5)
    first = math.ceil(lo / step)
    ticks = tuple(Tick(at=k * step, text=_tick_text(k * step, step))
                  for k in range(first, math.floor(hi / step) + 1))
    return Axis(lo=lo, hi=hi, ticks=ticks, grid=grid, slanted=False)


def _round_step(raw: float) -> float:
    base = 10.0 ** math.floor(math.log10(raw))
    return next(m * base for m in (1.0, 2.0, 5.0, 10.0) if m * base >= raw)


def _tick_text(v: float, step: float) -> str:
    digits = max(0, -math.floor(math.log10(step)))
    return f"{v:.{digits}f}"
