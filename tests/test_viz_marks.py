"""The marks (`epistemetry.viz.marks`), each drawn once by each renderer: every style a mark may name is one the page
knows, and a drawing holding every mark in every style renders as a well-formed page and as a vector figure."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import get_args

import pytest

from epistemetry.viz import html
from epistemetry.viz.tabular import Text
from epistemetry.viz.marks import (Across, Axis, Band, Bars, BarStyle, Diagonal, Dot, Drawing, Drawn, Entry,
                                   ErrorBars, Key, KeySample, Label, Legend, Level, Levels, LevelStyle, Line, LineStyle,
                                   Panel, Plot, Points, PointStyle, Ramp, Range, Rect, Series, Span, Spans, Texts,
                                   Tick, Tile, Tiles, Trace, Vertex)
from tests.test_viz_html import _parsed


def test_the_page_knows_every_style() -> None:
    assert set(html._POINT) == set(get_args(PointStyle))
    assert set(html._BAR) == set(get_args(BarStyle))
    assert set(html._LEVEL) == set(get_args(LevelStyle))
    assert set(get_args(LineStyle)) == {"series", "trace"}


def _axis() -> Axis:
    return Axis(lo=-0.5, hi=3.5, ticks=tuple(Tick(at=float(k), text=str(k)) for k in range(4)), grid=True,
                slanted=False)


def _every_mark() -> Drawing:
    dots = tuple(Dot(x=float(k), y=float(k), marked=k % 2 == 0, tags={"tip": f"point {k}"}) for k in range(3))
    ranges = (Range(at=1.0, lo=0.5, hi=1.5, centre=1.0, dotted=False),
              Range(at=2.0, lo=1.5, hi=2.5, centre=math.nan, dotted=True))
    series = Series(level="a", colour=0, marks=(
        Band(runs=((Across(x=0.0, lo=0.0, hi=1.0), Across(x=1.0, lo=0.5, hi=1.5)), (Across(x=3.0, lo=2.0, hi=3.0),))),
        Line(style="series", runs=((Vertex(x=0.0, y=0.5, dotted=False), Vertex(x=1.0, y=1.0, dotted=False),
                                    Vertex(x=2.0, y=1.5, dotted=True)),
                                   (Vertex(x=3.0, y=2.5, dotted=False),))),
        *(Points(style=s, items=dots) for s in get_args(PointStyle)),
        *(ErrorBars(style=s, orientation=o, items=ranges) for s in get_args(BarStyle) for o in ("upright", "across")),
        Bars(items=(Rect(x0=0.0, x1=0.5, y0=0.0, y1=2.0, tags={"tip": "bin"}),))))
    marks: tuple[Drawn, ...] = (Spans(items=(Span(lo=0.5, hi=1.5),)),
             *(Levels(style=s, orientation=o, items=(Level(at=1.0, label="", tags={}),
                                                    Level(at=2.0, label="bound", tags={"rule": "r"})))
               for s in get_args(LevelStyle) for o in ("across", "upright")),
             Diagonal(), series, Series(level="ref", colour=None, marks=(Points(style="observation", items=dots),)),
             Trace(rule="r", marks=(Line(style="trace", runs=((Vertex(x=0.0, y=1.0, dotted=False),
                                                                Vertex(x=1.0, y=2.0, dotted=False)),)),)),
             Tiles(items=(Tile(rect=Rect(x0=0.0, x1=1.0, y0=0.0, y1=1.0, tags={"tip": "cell"}), hue=0, strength=0.4),
                          Tile(rect=Rect(x0=1.0, x1=2.0, y0=0.0, y1=1.0, tags={}), hue=None, strength=0.0))),
             Texts(items=(Label(x=0.5, y=0.5, text="0.40"),)))
    plot = Plot(label="every mark", x=_axis(), y=_axis(), x_label="x", y_label="y", height=1.0, marks=marks)
    strip = Plot(label="strip", x=_axis(), y=_axis(), x_label="x", y_label="y", height=0.5, marks=())
    return Drawing(heading="every mark", title="every mark", meta=("what the numbers are",),
                   legend=Legend(series=(Entry(level="a", colour=0), Entry(level="ref", colour=None)),
                                 notes=("a note",), keys=tuple(Key(sample=s, text=s) for s in get_args(KeySample)),
                                 caption="caption", caption_small=False,
                                 ramp=Ramp(hues=(0, 1), lo="-3", hi="3", text="r")),
                   panels=(Panel(facet=("p",), title="p", main=plot, strip=strip),), columns=1, width=1.0,
                   cells=Text(columns=("c",), rows=(("1",),)))


def test_the_page_draws_every_mark() -> None:
    page = html.page(_every_mark())
    for chunk in page.split("<svg viewBox=")[1:]:
        if 'role="img"' in chunk.split(">")[0]:
            ET.fromstring("<svg viewBox=" + chunk.split("</svg>")[0] + "</svg>")
    c = _parsed(page)
    classes = {a.get("class") for _, a in c.tags}
    assert {"band", "bar", "line", "line dotted", "lone", "pt", "mark", "hit", "rms-pt", "rms-pt marked", "est",
            "est hollow", "err", "err dotted", "centre", "guide-band", "guide", "one", "bound-line", "bound", "bin",
            "tile", "tile empty", "cell", "rms-line"} <= classes
    assert sum(1 for t, a in c.tags if a.get("data-tip")) >= 3 * len(get_args(PointStyle))


def test_the_paper_draws_every_mark(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from epistemetry.viz.mpl import Mpl
    Mpl().draw(_every_mark(), tmp_path / "m.pdf")
    assert (tmp_path / "m.pdf").read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError, match="vector"):
        Mpl().draw(_every_mark(), tmp_path / "m.png")
