"""Grids: a matrix of cells, each a number shaded on a declared scale with a short text over it
(docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §3). numpy and the standard library only.

The figure where a slice would need a line per row and a series per column. A reading (`GridReading`, a Strategy)
turns its source into the table (`GridTable`), one row per cell:

- `Ranks(item, descending)`, from a `RankSource` (units, each with its attributes, and joint draws of their values):
  each cell P(the item holds rank r), the share of draws in which it does, rows sorted by expected rank, columns the
  ranks 1 to u, on the sequential scale [0, 1]; each cell also carries its row's expected rank and its probability of
  rank r or better, so P(top k) is read off a column. Joint draws, never moments: items' qualities are correlated
  (they share judges and anchors), and a ranking read from marginals misstates it. The consumer draws them, with the
  seed in its own record; the figure resamples nothing.
- `Residuals(rows, columns, mirror)`, from a `ForecastSource` (`epistemetry.viz.forecast`, prequential: each
  observation under the belief before it): the forecasts grouped by two of their attributes, each cell's standardized
  residual of its total, r = sum(value - mean) / sqrt(sum(var + measurement_var)), on a diverging scale around 0, its
  text the cell's count (wins over calls when its forecasts are binary). A cell no forecast falls in is empty: where
  the design never looked. Pairwise (`mirror`), each comparison is folded into the cell with the earlier row, its value
  1 - value and its p 1 - p when flipped, and the lower triangle repeats the upper with the sign turned.

`take` reads the table, which `epistemetry.viz.tabular.write_csv` writes with a header naming the reading, the scale
and the orders the table computed.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.viz.forecast import BernoulliPredictive, Forecast, ForecastSource
from epistemetry.viz.readings import rank_probabilities, standardized_sum
from epistemetry.viz.slice import natural
from epistemetry.viz.tabular import Text, number_text

# ---------------------------------------------------------------------------------------------------------------------
# The scales
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Shade:
    """A cell's shading: a palette hue (0 blue, 1 orange) at a strength in [0, 1]."""

    hue: int
    strength: float


@runtime_checkable
class Scale(Protocol):
    """How a cell's number is shaded, declared by its reading."""

    @property
    def spelled(self) -> str: ...

    @property
    def hues(self) -> tuple[int, ...]:
        """The hues it shades in, from the low end to the high."""
        ...

    @property
    def ends(self) -> tuple[str, str]:
        """Its low and high ends, as text."""
        ...

    def shade(self, value: float) -> Shade: ...


@dataclass(frozen=True, kw_only=True)
class Sequential:
    """One hue, from none at `lo` to full at `hi`."""

    lo: float
    hi: float

    @property
    def spelled(self) -> str:
        return f"sequential from {self.lo:g} to {self.hi:g}"

    @property
    def hues(self) -> tuple[int, ...]:
        return (0,)

    @property
    def ends(self) -> tuple[str, str]:
        return f"{self.lo:g}", f"{self.hi:g}"

    def shade(self, value: float) -> Shade:
        return Shade(hue=0, strength=min(max((value - self.lo) / (self.hi - self.lo), 0.0), 1.0))


@dataclass(frozen=True, kw_only=True)
class Diverging:
    """Two hues around 0: blue below, orange above, full at `limit` and past it."""

    limit: float

    @property
    def spelled(self) -> str:
        return f"diverging around 0, full at +-{self.limit:g}"

    @property
    def hues(self) -> tuple[int, ...]:
        return (0, 1)

    @property
    def ends(self) -> tuple[str, str]:
        return f"-{self.limit:g}", f"+{self.limit:g}"

    def shade(self, value: float) -> Shade:
        return Shade(hue=0 if value < 0 else 1, strength=min(abs(value) / self.limit, 1.0))


#: The residual grid's scale: r is about N(0, 1) under a calibrated forecast, so past 3 is shaded full.
RESIDUAL_SCALE = Diverging(limit=3.0)


# ---------------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Cell:
    """One cell: its row's and column's levels, its number (NaN for an empty one), how many draws or forecasts it
    reads (0 for an empty one), its text, and the reading's extra numbers, by the table's `extra` names."""

    row: str
    column: str
    value: float
    count: int
    text: str
    extra: Mapping[str, float]


@dataclass(frozen=True, eq=False, kw_only=True)
class GridTable(ByValue):
    """A grid's numbers and what they are: the reading as spelled, its scale, what labels the rows and the columns,
    their levels in order (the orders the reading computed), the names of the reading's extra numbers, its notes, and
    one row per cell. Compared by value (`ByValue`)."""

    reading: str
    scale: Scale
    row: str
    column: str
    row_levels: tuple[str, ...]
    column_levels: tuple[str, ...]
    extra: tuple[str, ...]
    notes: tuple[str, ...]
    cells: tuple[Cell, ...]

    def __post_init__(self) -> None:
        for c in self.cells:
            if c.row not in self.row_levels or c.column not in self.column_levels:
                raise ValueError(f"a cell at ({c.row}, {c.column}) outside the grid's levels")
            if tuple(c.extra) != self.extra:
                raise ValueError(f"a cell's extra numbers are {list(c.extra)}, and the table's {list(self.extra)}")

    def header(self) -> tuple[str, ...]:
        return (f"reading: {self.reading}",
                f"scale: {self.scale.spelled}",
                f"rows: {self.row} (order: {', '.join(self.row_levels)})",
                f"columns: {self.column} (order: {', '.join(self.column_levels)})",
                *self.notes)

    def text(self) -> Text:
        return Text(columns=("row", "column", "value", "count", "text", *self.extra),
                    rows=tuple((c.row, c.column, number_text(c.value), str(c.count), c.text,
                                *(number_text(c.extra[e]) for e in self.extra)) for c in self.cells))


@runtime_checkable
class GridReading(Protocol):
    """What a grid reads from its source, and how (a Strategy)."""

    @property
    def spelled(self) -> str:
        """As the verb's `--reading` spells it."""
        ...

    def read(self, source: object) -> GridTable:
        """The table, the source refused unless it is the kind this reading reads."""
        ...


def take(source: object, reading: GridReading) -> GridTable:
    """The grid's table: `reading` of `source`."""
    return reading.read(source)


# ---------------------------------------------------------------------------------------------------------------------
# Rank probabilities
# ---------------------------------------------------------------------------------------------------------------------


@runtime_checkable
class RankSource(Protocol):
    """What a rank grid reads: the units, each with its attributes, and joint draws of their values, one row per
    draw and one column per unit (the consumer's, from `Belief.draw` over its rows or a sampled fit's own draws)."""

    @property
    def units(self) -> Sequence[Mapping[str, str]]: ...

    @property
    def draws(self) -> Float[np.ndarray, "d u"]: ...


@dataclass(frozen=True, eq=False, kw_only=True)
class JointDraws(ByValue):
    """A `RankSource` as plain data."""

    units: Sequence[Mapping[str, str]]
    draws: Float[np.ndarray, "d u"]


@dataclass(frozen=True, kw_only=True)
class Ranks:
    """P(each item holds each rank), from joint draws: rank 1 the largest value when `descending` (which end is best
    is the reader's, so it is required), `item` the attribute labelling a row."""

    item: str
    descending: bool

    @property
    def spelled(self) -> str:
        return f"ranks:{self.item}:{'descending' if self.descending else 'ascending'}"

    def read(self, source: object) -> GridTable:
        if not isinstance(source, RankSource):
            raise TypeError(f"{self.spelled} reads a rank source (units and joint draws of their values), got a "
                            f"{type(source).__name__}")
        draws = np.asarray(source.draws, dtype=float)
        units = source.units
        if draws.ndim != 2 or draws.shape[1] != len(units) or draws.shape[0] < 1:
            raise ValueError(f"joint draws are one row per draw and one column per unit: {len(units)} units, draws "
                             f"{draws.shape}")
        if not np.all(np.isfinite(draws)):
            raise ValueError("every draw is finite")
        missing = [k for k, u in enumerate(units) if self.item not in u]
        if missing:
            raise ValueError(f"units {missing} have no level of {self.item}")
        items = [u[self.item] for u in units]
        twice = natural(i for i in items if items.count(i) > 1)
        if twice:
            raise ValueError(f"{self.item} labels each unit once, and {twice} label several")
        p = rank_probabilities(draws, descending=self.descending)
        u = len(units)
        expected = p @ np.arange(1, u + 1)
        at_most = np.cumsum(p, axis=1)
        rank_of = {item: k for k, item in enumerate(natural(items))}
        order = sorted(range(u), key=lambda j: (expected[j], rank_of[items[j]]))
        columns = tuple(str(r) for r in range(1, u + 1))
        cells = tuple(Cell(row=items[j], column=columns[r], value=float(p[j, r]), count=draws.shape[0],
                           text=f"{p[j, r]:.2f}" if p[j, r] >= 0.005 else "",
                           extra={"expected_rank": float(expected[j]), "at_most": float(at_most[j, r])})
                      for j in order for r in range(u))
        return GridTable(reading=self.spelled, scale=Sequential(lo=0.0, hi=1.0), row=self.item, column="rank",
                         row_levels=tuple(items[j] for j in order), column_levels=columns,
                         extra=("expected_rank", "at_most"),
                         notes=(f"P(rank) over {draws.shape[0]} joint draws, rank 1 the "
                                f"{'largest' if self.descending else 'smallest'}; rows by expected rank; at_most: "
                                f"P(rank r or better), so P(top k) is column k's",),
                         cells=cells)


# ---------------------------------------------------------------------------------------------------------------------
# Observed against predicted, by cell
# ---------------------------------------------------------------------------------------------------------------------

#: What the residual grid says of its cells' independence, and of its forecasts.
RESIDUAL_NOTE = ("r = sum(value - mean) / sqrt(sum(var + measurement_var)) per cell, each forecast the one that chose "
                 "its observation (prequential); about N(0, 1) under a calibrated forecast when a cell's forecasts are "
                 "independent, and forecasts chosen together (one batch) share the belief that chose them, so they "
                 "are not")


@dataclass(frozen=True, kw_only=True)
class Residuals:
    """Each cell's standardized residual of its total, the forecasts grouped by their `rows` and `columns`
    attributes. `mirror` (required: it changes every cell of a pairwise grid) folds a comparison of two items into the
    cell with the earlier row, flipping a binary outcome and its p when the source named the later item first, and
    repeats the upper triangle below with the sign turned."""

    rows: str
    columns: str
    mirror: bool

    def __post_init__(self) -> None:
        if self.rows == self.columns:
            raise ValueError(f"a grid's rows and columns are two attributes, got {self.rows} twice")

    @property
    def spelled(self) -> str:
        return f"residuals:{self.rows}:{self.columns}:{'mirror' if self.mirror else 'no-mirror'}"

    def read(self, source: object) -> GridTable:
        if not isinstance(source, ForecastSource):
            raise TypeError(f"{self.spelled} reads a forecast source (each observation with the forecast that chose "
                            f"it), got a {type(source).__name__}")
        forecasts = list(source.forecasts)
        if not forecasts:
            raise ValueError("the source has no forecast")
        for f in forecasts:
            missing = [a for a in (self.rows, self.columns) if a not in f.attributes]
            if missing:
                raise ValueError(f"forecast {f.order} ({dict(f.attributes)}) has no level of {missing}")
        if self.mirror:
            return self._mirrored(forecasts)
        rows = tuple(natural(f.attributes[self.rows] for f in forecasts))
        columns = tuple(natural(f.attributes[self.columns] for f in forecasts))
        by: dict[tuple[str, str], list[Folded]] = {}
        for f in forecasts:
            by.setdefault((f.attributes[self.rows], f.attributes[self.columns]), []).append(_as_read(f))
        cells = tuple(_cell(r, c, by.get((r, c), []), flip=False) for r in rows for c in columns)
        return self._table(rows, columns, cells)

    def _mirrored(self, forecasts: Sequence[Forecast]) -> GridTable:
        levels = tuple(natural({f.attributes[a] for f in forecasts for a in (self.rows, self.columns)}))
        place = {level: k for k, level in enumerate(levels)}
        by: dict[tuple[str, str], list[Folded]] = {}
        for f in forecasts:
            a, b = f.attributes[self.rows], f.attributes[self.columns]
            if a == b:
                raise ValueError(f"forecast {f.order} compares {a} with itself")
            if not isinstance(f.predictive, BernoulliPredictive):
                raise ValueError(f"mirror folds a comparison's two orders by flipping its binary outcome, and forecast "
                                 f"{f.order}'s predictive is {type(f.predictive).__name__}")
            read = _as_read(f)
            if place[a] > place[b]:
                a, b = b, a
                read = Folded(value=1.0 - read.value, mean=1.0 - read.mean, var=read.var,
                              measurement_var=read.measurement_var, binary=True)
            by.setdefault((a, b), []).append(read)
        cells = []
        for a in levels:
            for b in levels:
                if a == b:
                    continue
                if place[a] < place[b]:
                    cells.append(_cell(a, b, by.get((a, b), []), flip=False))
                else:
                    cells.append(_cell(a, b, by.get((b, a), []), flip=True))
        return self._table(levels, levels, tuple(cells))

    def _table(self, rows: tuple[str, ...], columns: tuple[str, ...], cells: tuple[Cell, ...]) -> GridTable:
        return GridTable(reading=self.spelled, scale=RESIDUAL_SCALE, row=self.rows, column=self.columns,
                         row_levels=rows, column_levels=columns,
                         extra=("observed", "expected", "variance"), notes=(RESIDUAL_NOTE,), cells=cells)


@dataclass(frozen=True, kw_only=True)
class Folded:
    """A forecast as a residual cell reads it, folded into its cell's orientation: its value, mean, predictive
    variance, measurement variance, and whether it is binary."""

    value: float
    mean: float
    var: float
    measurement_var: float
    binary: bool


def _as_read(f: Forecast) -> Folded:
    return Folded(value=f.value, mean=f.predictive.mean, var=f.predictive.var, measurement_var=f.measurement_var,
                  binary=isinstance(f.predictive, BernoulliPredictive))


def _cell(row: str, column: str, reads: Sequence[Folded], *, flip: bool) -> Cell:
    """A cell from its forecasts, read from the row's side; `flip` reads them from the other side (the lower
    triangle of a mirrored grid: each binary outcome and its p turned, so r's sign turns and the wins are the
    column's losses)."""
    if not reads:
        return Cell(row=row, column=column, value=math.nan, count=0, text="",
                    extra={"observed": math.nan, "expected": math.nan, "variance": math.nan})
    value = np.array([1.0 - r.value if flip else r.value for r in reads])
    mean = np.array([1.0 - r.mean if flip else r.mean for r in reads])
    var = np.array([r.var for r in reads])
    measurement_var = np.array([r.measurement_var for r in reads])
    r_ = standardized_sum(value=value, mean=mean, var=var, measurement_var=measurement_var)
    n = len(reads)
    text = f"{int(value.sum())}/{n}" if all(r.binary for r in reads) else str(n)
    return Cell(row=row, column=column, value=r_, count=n, text=text,
                extra={"observed": float(value.sum()), "expected": float(mean.sum()),
                       "variance": float(np.sum(var + measurement_var))})
