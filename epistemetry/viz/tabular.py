"""Every table as CSV, by one function (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §4): a figure's
numbers are a file a write-up cites and another plotting library reads (a consumer draws its figures in
TikZ from it), so each table's header names everything that changes a number (the interval, the display, the view,
the bins and level, the rules' records, the reading) and each order the table computed, and its rows are its text
cells, which the page's table view shows too, so the two cannot differ.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import NamedTuple, Protocol


class Text(NamedTuple):
    """A table as text: its columns, and its rows' cells."""

    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


class Table(Protocol):
    """A figure's table: what its numbers are, one line each, and its cells."""

    def header(self) -> tuple[str, ...]: ...

    def text(self) -> Text: ...


def number_text(v: float) -> str:
    """A number as its repr, so it reads back exactly; an absent one (NaN) empty."""
    return "" if math.isnan(v) else repr(v)


def write_csv(table: Table, path: Path) -> None:
    """The table, its header as `# ` comment lines first, then its columns and rows."""
    text = table.text()
    with open(path, "w", newline="") as f:
        for line in table.header():
            f.write(f"# {line}\n")
        w = csv.writer(f)
        w.writerow(text.columns)
        w.writerows(text.rows)
