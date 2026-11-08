"""The matplotlib renderer (`epistemetry.viz.mpl`), under the optional `viz` extra: a fixed table renders to PDF and
SVG, in the palette's colours by level, and a raster is refused. A smoke test: the drawing is the HTML renderer's,
whose structure tests/test_viz_html.py checks."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_viz_html import _table

pytest.importorskip("matplotlib")

from epistemetry.viz import compose  # noqa: E402
from epistemetry.viz.mpl import Mpl  # noqa: E402
from epistemetry.viz.style import LIGHT, REFERENCE_LIGHT  # noqa: E402


def test_the_figure_renders_as_pdf(tmp_path: Path) -> None:
    path = tmp_path / "f.pdf"
    Mpl().draw(compose.slice(_table(), title="arm by size", y_label="P@1 (%)"), path)
    assert path.read_bytes().startswith(b"%PDF") and path.stat().st_size > 1000


def test_the_svg_draws_each_series_in_its_colour(tmp_path: Path) -> None:
    path = tmp_path / "f.svg"
    Mpl().draw(compose.slice(_table(), title=None, y_label=None), path)
    svg = path.read_text().lower()
    for c in (LIGHT[0], LIGHT[1], REFERENCE_LIGHT):
        assert c in svg
    assert LIGHT[2] not in svg                     # two series, so the third colour is never drawn


def test_a_raster_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vector"):
        Mpl().draw(compose.slice(_table(), title=None, y_label=None), tmp_path / "f.png")
