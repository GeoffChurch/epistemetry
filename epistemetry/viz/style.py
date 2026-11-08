"""What the renderers share, so a page and a paper's figure draw one table alike (the slices spec §1.2, §4; the
calibration views spec §7.4): the palette, the grid of panels, the axes' ranges and ticks, the runs a line is drawn
in, and the `Renderer` Strategy, which draws either table (`slice`, `calibration`).

The palette is categorical and in a fixed order, one hue per series level by its place in the table's `order`, never
by its rank among the levels a panel holds, so a level keeps its colour across panels and filters. Its light and dark
spellings were validated for colour-blind separation of adjacent pairs in both themes. A reference series (a chance
level, a baseline) is drawn grey and dashed, outside the palette.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

from epistemetry.viz.forecast import CalibrationTable
from epistemetry.viz.slice import MAX_SERIES, Line, SliceTable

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
    """A table drawn to one file: a slice's, or a calibration view's."""

    def slice(self, table: SliceTable, path: Path) -> None: ...

    def calibration(self, table: CalibrationTable, path: Path) -> None: ...


class Cut(Protocol):
    """What both tables share, which the palette, the grid and the panels' titles read."""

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


class Tick(NamedTuple):
    """A tick's position and its label."""

    at: float
    text: str


@dataclass(frozen=True, kw_only=True)
class Axis:
    """An axis's extent and its ticks."""

    lo: float
    hi: float
    ticks: tuple[Tick, ...]


def level_axis(at: Iterable[tuple[float, str]]) -> Axis:
    """Each level at its coordinate, a tick each."""
    ticks = sorted(set(at))
    lo, hi = ticks[0][0], ticks[-1][0]
    pad = 0.04 * (hi - lo) if hi > lo else 0.5
    return Axis(lo=lo - pad, hi=hi + pad, ticks=tuple(Tick(at=x, text=t) for x, t in ticks))


def round_axis(values: Iterable[float]) -> Axis:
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
    return Axis(lo=lo, hi=hi, ticks=ticks)


def x_axis(table: SliceTable) -> Axis:
    """Every x level the table holds, at its coordinate, shared by every panel."""
    return level_axis((ln.x, ln.level) for ln in table.lines)


def y_axis(table: SliceTable) -> Axis:
    """Every finite number the table draws, padded, shared by every panel, with round ticks."""
    return round_axis([*(v for ln in table.lines for v in (ln.centre, ln.lo, ln.hi)),
                       *(p.value for p in table.points)])


def calibration_x_axis(table: CalibrationTable) -> Axis:
    """Every forecast's place on x, shared by every panel: a tick per level when there are few, else round ticks."""
    at = {(r.x, r.level) for r in table.rows}
    return level_axis(at) if len(at) <= LEVEL_TICKS else round_axis(r.x for r in table.rows)


def calibration_y_axis(table: CalibrationTable) -> Axis:
    """Every point, centre, end and bar the table draws, its band, dashed lines and rules' lines, shared by every
    panel, with round ticks."""
    values = [v for r in table.rows for v in (r.y, r.centre, r.lo, r.hi, r.bar_lo, r.bar_hi)]
    values += [*table.dashed, *(b.at for b in table.bounds), *(table.band or ())]
    return round_axis(values)


def rms_axis(table: CalibrationTable) -> Axis:
    """The running rms's values, 1 and the drift's lines, with round ticks."""
    lines = () if table.drift is None else (table.drift.lower, table.drift.upper)
    return round_axis([*(q.rms for q in table.running), 1.0, *lines])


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
    return [(s, sorted(by[s], key=lambda ln: ln.x)) for s in drawn(table) if s in by]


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


def panel_title(table: Cut, facet: tuple[str, ...]) -> str:
    return ", ".join(f"{a}={v}" for a, v in zip(table.facets, facet, strict=True))


def legend_note() -> str:
    return "dotted: a unit no observation measured (the model's extrapolation); points: the observations"


def calibration_note(table: CalibrationTable) -> str:
    """What the calibration figure's marks are."""
    notes = ["points: each observation against the forecast that chose it"]
    if table.bounds:
        notes.append("ringed: a surprise rule is met on it")
    if table.drift is not None:
        notes.append("hollow on the running rms: the drift rule is met there")
    return "; ".join(notes)
