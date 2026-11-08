"""Grids: rank probabilities from joint draws (`Ranks`) and observed against predicted by cell (`Residuals`), their
table, figure and verb (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §3, §7)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from epistemetry import viz
from epistemetry.viz import compose
from epistemetry.viz.cli import main
from epistemetry.viz.forecast import BernoulliPredictive, Forecast, Forecasts, GaussianPredictive
from epistemetry.viz.cells import Cell, GridTable, JointDraws, Ranks, Residuals, take
from epistemetry.viz.html import page
from epistemetry.viz.spec import GridPlot, make_grid, parse
from epistemetry.viz.tabular import write_csv
from tests.test_viz_html import _parsed


def _cell(table: GridTable, row: str, column: str) -> Cell:
    return next(c for c in table.cells if c.row == row and c.column == column)


# ---------------------------------------------------------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------------------------------------------------------

#: Four items: "top" always first, "bottom" always last, and "left" and "right" exchangeable between them: each above
#: the other in a quarter of the draws, tied in half.
DRAWS = np.array([[10.0, 1.0, 0.0, -10.0], [10.0, 0.0, 1.0, -10.0], [10.0, 0.5, 0.5, -10.0], [10.0, 0.5, 0.5, -10.0]])
UNITS = ({"item": "top"}, {"item": "left"}, {"item": "right"}, {"item": "bottom"})
SOURCE = JointDraws(units=UNITS, draws=DRAWS)


def test_each_rank_cell_is_exact() -> None:
    table = take(SOURCE, Ranks(item="item", descending=True))
    assert table.row_levels == ("top", "left", "right", "bottom") and table.column_levels == ("1", "2", "3", "4")
    expected = {"top": [1, 0, 0, 0], "left": [0, 0.5, 0.5, 0], "right": [0, 0.5, 0.5, 0], "bottom": [0, 0, 0, 1]}
    for item, p in expected.items():
        assert [_cell(table, item, str(r)).value for r in range(1, 5)] == p
    assert _cell(table, "left", "2").extra["expected_rank"] == 2.5 and _cell(table, "top", "1").count == 4
    ascending = take(SOURCE, Ranks(item="item", descending=False))
    assert ascending.row_levels == ("bottom", "left", "right", "top")
    assert _cell(ascending, "top", "4").value == 1.0


def test_the_cumulative_columns_are_each_row_s_running_sums() -> None:
    rng = np.random.default_rng(0)
    table = take(JointDraws(units=tuple({"item": f"i{k}"} for k in range(5)), draws=rng.normal(size=(300, 5))),
                 Ranks(item="item", descending=True))
    for row in table.row_levels:
        cells = [_cell(table, row, c) for c in table.column_levels]
        np.testing.assert_allclose([c.extra["at_most"] for c in cells], np.cumsum([c.value for c in cells]))
        assert cells[-1].extra["at_most"] == pytest.approx(1.0)
    expected = [_cell(table, r, "1").extra["expected_rank"] for r in table.row_levels]
    assert expected == sorted(expected)


def test_joint_draws_rank_what_independent_draws_of_the_same_marginals_do_not() -> None:
    rng = np.random.default_rng(1)
    shared = rng.normal(size=4000)
    joint = np.stack([shared, shared + 0.1], axis=1)
    independent = np.stack([shared, rng.permutation(shared) + 0.1], axis=1)
    units = ({"item": "x"}, {"item": "y"})
    assert _cell(take(JointDraws(units=units, draws=joint), Ranks(item="item", descending=True)), "y", "1").value == 1
    loose = _cell(take(JointDraws(units=units, draws=independent), Ranks(item="item", descending=True)), "y", "1")
    assert 0.45 < loose.value < 0.6


def test_ranks_refuse_what_they_cannot_read() -> None:
    with pytest.raises(TypeError, match="ranks:item:descending reads a rank source.*Forecasts"):
        take(Forecasts(forecasts=[]), Ranks(item="item", descending=True))
    with pytest.raises(ValueError, match="label several"):
        take(JointDraws(units=({"item": "a"}, {"item": "a"}), draws=np.zeros((2, 2))), Ranks(item="item",
                                                                                           descending=True))
    with pytest.raises(ValueError, match="no level of item"):
        take(JointDraws(units=({"item": "a"}, {"name": "b"}), draws=np.zeros((2, 2))), Ranks(item="item",
                                                                                            descending=True))
    with pytest.raises(ValueError, match="one column per unit"):
        take(JointDraws(units=UNITS, draws=np.zeros((2, 3))), Ranks(item="item", descending=True))


# ---------------------------------------------------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------------------------------------------------


def _reading(order: int, judge: str, item: str, value: float, mean: float, var: float, mv: float) -> Forecast:
    return Forecast(order=order, batch="b0", value=value, predictive=GaussianPredictive(mean=mean, var=var),
                    measurement_var=mv, attributes={"judge": judge, "item": item})


READINGS = Forecasts(forecasts=[_reading(0, "j1", "a", 2.0, 1.0, 0.5, 0.5),
                                _reading(1, "j1", "a", 0.0, 0.5, 1.0, 0.0),
                                _reading(2, "j1", "b", 3.0, 1.0, 1.0, 1.0),
                                _reading(3, "j2", "b", -1.0, 0.0, 2.0, 0.0)])


def test_each_residual_cell_is_exact() -> None:
    table = take(READINGS, Residuals(rows="judge", columns="item", mirror=False))
    a = _cell(table, "j1", "a")
    assert a.value == (2.0 - 1.0 + 0.0 - 0.5) / math.sqrt(0.5 + 0.5 + 1.0) and a.count == 2 and a.text == "2"
    assert a.extra == {"observed": 2.0, "expected": 1.5, "variance": 2.0}
    assert _cell(table, "j1", "b").value == 2.0 / math.sqrt(2.0)
    assert _cell(table, "j2", "b").value == -1.0 / math.sqrt(2.0)


def test_an_empty_cell_is_marked() -> None:
    table = take(READINGS, Residuals(rows="judge", columns="item", mirror=False))
    empty = _cell(table, "j2", "a")
    assert math.isnan(empty.value) and empty.count == 0 and empty.text == ""
    c = _parsed(page(compose.grid(table, title=None)))
    tiles = [a for t, a in c.tags if t == "rect" and "tile" in str(a.get("class", ""))]
    assert len(tiles) == 4 and [a["class"] for a in tiles].count("tile empty") == 1
    assert "never looked" in " ".join(c.text)


def _verdict(order: int, first: str, second: str, won: float, p: float) -> Forecast:
    return Forecast(order=order, batch="b0", value=won, predictive=BernoulliPredictive(p=p), measurement_var=0.0,
                    attributes={"first": first, "second": second})


def test_mirror_folds_a_pair_s_two_orders_into_one_cell() -> None:
    verdicts = Forecasts(forecasts=[_verdict(0, "a", "b", 1.0, 0.6), _verdict(1, "b", "a", 1.0, 0.3),
                                    _verdict(2, "c", "a", 0.0, 0.5)])
    table = take(verdicts, Residuals(rows="first", columns="second", mirror=True))
    assert table.row_levels == table.column_levels == ("a", "b", "c")
    ab = _cell(table, "a", "b")
    assert ab.extra["observed"] == 1.0 and ab.extra["expected"] == pytest.approx(0.6 + 0.7) and ab.text == "1/2"
    assert ab.value == pytest.approx((1.0 - 1.3) / math.sqrt(0.24 + 0.21))
    assert _cell(table, "b", "a").value == pytest.approx(-ab.value) and _cell(table, "b", "a").text == "1/2"
    assert _cell(table, "a", "c").extra["observed"] == 1.0 and _cell(table, "a", "c").text == "1/1"
    assert not [c for c in table.cells if c.row == c.column]
    assert math.isnan(_cell(table, "b", "c").value)
    unfolded = take(verdicts, Residuals(rows="first", columns="second", mirror=False))
    assert _cell(unfolded, "b", "a").count == 1


def test_mirror_refuses_a_self_pair_and_a_non_binary_forecast() -> None:
    with pytest.raises(ValueError, match="with itself"):
        take(Forecasts(forecasts=[_verdict(0, "a", "a", 1.0, 0.5)]),
             Residuals(rows="first", columns="second", mirror=True))
    with pytest.raises(ValueError, match="binary"):
        take(READINGS, Residuals(rows="judge", columns="item", mirror=True))
    with pytest.raises(TypeError, match="forecast source"):
        take(SOURCE, Residuals(rows="judge", columns="item", mirror=False))
    with pytest.raises(ValueError, match="two attributes"):
        Residuals(rows="judge", columns="judge", mirror=False)


# ---------------------------------------------------------------------------------------------------------------------
# The table, the figure and the verb
# ---------------------------------------------------------------------------------------------------------------------


def test_the_csv_names_the_reading_the_scale_and_the_orders(tmp_path: Path) -> None:
    table = take(SOURCE, Ranks(item="item", descending=True))
    write_csv(table, tmp_path / "r.csv")
    text = (tmp_path / "r.csv").read_text()
    assert "# reading: ranks:item:descending" in text and "# rows: item (order: top, left, right, bottom)" in text
    assert "# scale: sequential from 0 to 1" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert len(rows) == 16 and [float(r["value"]) for r in rows] == [c.value for c in table.cells]
    assert {"expected_rank", "at_most"} <= set(rows[0])


def test_the_grid_page_holds_every_cell_and_its_key(tmp_path: Path) -> None:
    table = take(SOURCE, Ranks(item="item", descending=True))
    c = _parsed(page(compose.grid(table, title=None)))
    tiles = [a for t, a in c.tags if t == "rect" and a.get("class") == "tile"]
    assert len(tiles) == 16 and all("item=" in str(a["data-tip"]) for a in tiles)
    assert [a for t, a in c.tags if t == "lineargradient"] and "0.50" in c.text
    pytest.importorskip("matplotlib")
    from epistemetry.viz.mpl import Mpl
    for name, t in (("ranks", table), ("residuals", take(READINGS, Residuals(rows="judge", columns="item",
                                                                              mirror=False)))):
        Mpl().draw(compose.grid(t, title=name), tmp_path / f"{name}.pdf")
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")


FLAGS = ["--figure", "grid", "--source", "tests.test_viz_grid:SOURCE", "--reading", "ranks:item:descending"]
YAML = """\
figure: grid
source: tests.test_viz_grid:SOURCE
reading: ranks:item:descending
out: OUT
"""


def test_the_three_spellings_build_the_same_grid(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    from epistemetry.viz.cli import flags, load_yaml, parser
    out = tmp_path / "g.html"
    spec = tmp_path / "spec.yaml"
    spec.write_text(YAML.replace("OUT", str(out)))
    python = make_grid(reading=Ranks(item="item", descending=True), out=out, title=None)
    from_flags = parse(flags(parser().parse_args(["plot", *FLAGS, "--out", str(out)])))
    assert from_flags == parse(load_yaml(spec)) == ("tests.test_viz_grid:SOURCE", python)
    assert viz.grid(SOURCE, reading=Ranks(item="item", descending=True), out=out) == take(SOURCE, python.reading)
    assert main(["plot", *FLAGS, "--out", str(tmp_path / "v.html")]) == 0
    assert (tmp_path / "v.csv").exists() and (tmp_path / "g.csv").exists()


def test_the_parser_reads_a_grid_s_own_fields(tmp_path: Path) -> None:
    raw: dict[str, object] = {"figure": "grid", "source": "tests.test_viz_grid:SOURCE",
                              "reading": "residuals:first:second:mirror", "out": str(tmp_path / "g.svg")}
    _, plot = parse(raw)
    assert isinstance(plot, GridPlot) and plot.reading == Residuals(rows="first", columns="second", mirror=True)
    for field, bad, match in (("reading", None, "must give"), ("reading", "ranks:item", "ranks:<item>"),
                              ("reading", "residuals:a:b:fold", "mirror|no-mirror"), ("x", "arrival", "unknown")):
        with pytest.raises((ValueError, TypeError), match=match):
            parse({**{k: v for k, v in raw.items() if k != field}, **({} if bad is None else {field: bad})})
