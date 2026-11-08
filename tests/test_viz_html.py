"""The HTML renderer (`epistemetry.viz.html`) on a fixed table: one self-contained page, every series in its legend
and in every panel that holds it, the palette's colours by level, references and unmeasured units drawn apart, and the
table view holding every row."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import pytest

from epistemetry.viz import compose
from epistemetry.viz.compose import colour
from epistemetry.viz.html import Html, page
from epistemetry.viz.slice import Line, Point, SliceTable
from epistemetry.viz.style import DARK, LIGHT


def _line(facet: str, series: str, level: str, centre: float, *, measured: bool = True,
          ends: bool = True) -> Line:
    return Line(facet=(facet,), series=series, level=level, x=math.log2(float(level)), centre=centre,
                lo=centre - 1 if ends else math.nan, hi=centre + 1 if ends else math.nan, measured=measured,
                note="" if ends else "one observation: no interval")


def _table(order: tuple[str, ...] = ("cap90", "pm100")) -> SliceTable:
    lines = []
    for facet in ("dewiki", "frnews"):
        for k, series in enumerate(order):
            for level, c in (("4", 10.0), ("8", 14.0), ("16", 20.0)):
                lines.append(_line(facet, series, level, c + k, measured=level != "16"))
        lines.append(_line(facet, "chance", "4", 1.0))
        lines.append(_line(facet, "chance", "16", 1.0))
    lines.append(_line("frnews", order[0], "32", 25.0, ends=False))
    points = tuple(Point(facet=("dewiki",), series=order[0], level="4", x=2.0, value=10.0 + d, label=f"seed={s}")
                   for s, d in ((1, -0.4), (2, 0.3)))
    return SliceTable(x="size", coordinate="size:log2", series="arm", facets=("venue",),
                      panels=(("dewiki",), ("frnews",)), order=order, references=("chance",),
                      interval="credible:0.95", display="percent", centre="posterior median", nominal=False,
                      levels=None, lines=tuple(lines), points=points)


class _Collect(HTMLParser):
    """Every start tag with its attributes, every script's src, and the text."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def _parsed(html: str) -> _Collect:
    c = _Collect()
    c.feed(html)
    c.close()
    return c


def test_the_page_holds_every_series_in_its_legend_and_panels(tmp_path: Path) -> None:
    table = _table()
    path = tmp_path / "f.html"
    Html().draw(compose.slice(table, title=None, y_label=None), path)
    c = _parsed(path.read_text())
    legend = [a["data-series"] for t, a in c.tags if t == "span" and "data-series" in a]
    assert legend == ["cap90", "pm100", "chance"]
    panels = [a for t, a in c.tags if t == "figure"]
    assert len(panels) == 2
    groups = [(a["class"], a["data-series"]) for t, a in c.tags if t == "g" and "data-series" in a]
    assert groups == [("series s0", "cap90"), ("series s1", "pm100"), ("series ref", "chance")] * 2
    assert "credible:0.95" in "".join(c.text) and "posterior median" in "".join(c.text)


def test_every_panel_is_well_formed_svg() -> None:
    html = page(compose.slice(_table(), title="t", y_label="P@1 (%)"))
    for chunk in html.split("<svg viewBox=\"0 0 400")[1:]:
        ET.fromstring("<svg viewBox=\"0 0 400" + chunk.split("</svg>")[0] + "</svg>")


def test_nothing_is_fetched() -> None:
    c = _parsed(page(compose.slice(_table(), title=None, y_label=None)))
    assert not [a for _, a in c.tags if "src" in a or ("href" in a and a["href"])]
    assert ("script", {}) in c.tags


def test_the_palette_is_both_themes_by_level_and_references_are_apart() -> None:
    html = page(compose.slice(_table(), title=None, y_label=None))
    for light, dark in zip(LIGHT, DARK, strict=True):
        assert light in html and dark in html
    assert "prefers-color-scheme: dark" in html
    # A level keeps its colour when the other is filtered out.
    assert colour(_table(("cap90", "pm100")), "pm100") == 1
    assert colour(_table(("cap90", "pm100")), "chance") is None
    c = _parsed(html)
    assert any(t == "path" and a["class"] == "line dotted" for t, a in c.tags)   # the unmeasured 8 -> 16 segment
    # frnews's cap90 at 32 has a centre and no interval (one observation): on the line, outside the band.
    starts = [i for i, (t, a) in enumerate(c.tags) if t == "g" and a.get("data-series") == "cap90"]
    band = next(a for t, a in c.tags[starts[1]:] if t == "polygon")
    assert len((band["points"] or "").split()) == 6
    assert sum(1 for t, a in c.tags[starts[1]:] if t == "circle" and a["class"] == "hit") >= 4


def test_hover_and_the_table_view_hold_every_row() -> None:
    table = _table()
    c = _parsed(page(compose.slice(table, title=None, y_label=None)))
    tips = [a["data-tip"] for _, a in c.tags if "data-tip" in a]
    assert len(tips) == len(table.lines) + len(table.points)
    assert any("no observation measured it" in (t or "") for t in tips)
    assert sum(1 for t, _ in c.tags if t == "tr") == 1 + len(table.lines) + len(table.points)


def test_a_table_of_more_than_eight_series_cannot_be_made() -> None:
    with pytest.raises(ValueError, match="facet or filter"):
        _table(tuple(f"arm{k}" for k in range(9)))
