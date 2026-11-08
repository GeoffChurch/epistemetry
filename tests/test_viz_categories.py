"""A categorical x on the slice: `Ordinal`, `Nominal` and `Sorted`, the forest a nominal x is drawn as, and value per
candidate (`Estimates`, `Estimated`) (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §1, §7)."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from epistemetry.viz import compose
from epistemetry.viz.html import page
from epistemetry.viz.slice import (IDENTITY, Credible, Estimated, Estimates, Nominal, Observation, Observed, Ordinal,
                                   Predictive, Slice, SliceTable, Sorted, Source, take)
from epistemetry.viz.tabular import write_csv
from tests.test_viz_html import _parsed
from tests.test_viz_slice import _source

#: Candidates, each an action a design values, with its estimate's Monte Carlo error.
CANDIDATES = ("probe-c", "probe-a", "replicate", "stop")
VALUE = np.array([0.30, 0.55, 0.10, 0.42])
SE = np.array([0.02, 0.05, 0.01, 0.03])


def _candidates(*, origin: tuple[str, ...] = ("model",) * 4) -> Source:
    units = tuple({"action": a, "origin": k} for a, k in zip(CANDIDATES, origin, strict=True))
    return Source(units=units, belief=Estimates(centre=VALUE, se=SE), observations=())


def _forest(**over: object) -> Slice:
    fields: dict[str, object] = dict(x=Nominal(attribute="action", order=None), series="origin", facets=(), where={},
                                     interval=Estimated(level=0.9), display=IDENTITY, order=None, references=())
    fields.update(over)
    return Slice(**fields)  # type: ignore[arg-type]


def test_ordinal_and_nominal_levels_sit_at_their_places_in_order() -> None:
    order = ("8", "1", "4", "2")
    for x in (Ordinal(attribute="size", order=order), Nominal(attribute="size", order=order)):
        table = take(_source(), Slice(x=x, series="arm", facets=("venue",), where={}, interval=Credible(level=0.9),
                                      display=IDENTITY, order=None, references=()))
        assert {(ln.level, ln.x) for ln in table.lines} == {(level, float(k)) for k, level in enumerate(order)}
        assert table.levels == order and table.nominal == isinstance(x, Nominal)
    natural = take(_source(), Slice(x=Ordinal(attribute="size", order=None), series="arm", facets=("venue",),
                                    where={}, interval=Credible(level=0.9), display=IDENTITY, order=None,
                                    references=()))
    assert natural.levels == ("1", "2", "4", "8")
    assert {(ln.level, ln.x) for ln in natural.lines} == {("1", 0.0), ("2", 1.0), ("4", 2.0), ("8", 3.0)}


def test_a_level_outside_the_order_is_refused_by_name() -> None:
    for x in (Ordinal(attribute="size", order=("1", "2", "4")), Nominal(attribute="size", order=("1", "2", "4"))):
        with pytest.raises(ValueError, match="'8'"):
            take(_source(), Slice(x=x, series="arm", facets=("venue",), where={}, interval=Credible(level=0.9),
                                  display=IDENTITY, order=None, references=()))
    with pytest.raises(ValueError, match="each level once"):
        Nominal(attribute="size", order=("1", "1"))


def test_sorted_reproduces_the_centres_order() -> None:
    for descending in (True, False):
        table = take(_candidates(), _forest(x=Sorted(attribute="action", descending=descending)))
        expected = tuple(CANDIDATES[k] for k in np.argsort(-VALUE if descending else VALUE))
        assert table.levels == expected and table.nominal
        assert sorted((ln.x, ln.level) for ln in table.lines) == [(float(k), lv) for k, lv in enumerate(expected)]
        assert f"(order: {', '.join(expected)})" in table.header()[2]


def test_sorted_is_refused_with_two_panels_or_two_lines_at_a_level() -> None:
    with pytest.raises(ValueError, match="panels"):
        take(_source(), Slice(x=Sorted(attribute="size", descending=True), series="arm", facets=("venue",), where={},
                              interval=Credible(level=0.9), display=IDENTITY, order=None, references=()))
    with pytest.raises(ValueError, match="several lines"):
        take(_source(), Slice(x=Sorted(attribute="size", descending=True), series="arm", facets=(),
                              where={"venue": ("p",)}, interval=Credible(level=0.9), display=IDENTITY, order=None,
                              references=()))


def test_estimated_ends_are_the_centre_plus_minus_q_se() -> None:
    table = take(_candidates(), _forest())
    q = NormalDist().inv_cdf(0.95)
    for ln in table.lines:
        k = CANDIDATES.index(ln.level)
        assert ln.centre == VALUE[k] and ln.lo == VALUE[k] - q * SE[k] and ln.hi == VALUE[k] + q * SE[k]
    assert table.centre == "estimate" and table.interval == "estimated:0.9"


def test_each_interval_refuses_the_other_kind_s_reading_naming_both() -> None:
    with pytest.raises(ValueError, match=r"estimated:0\.9 reads Estimates.*a belief \(Moments\)"):
        take(_source(), _forest(x=Nominal(attribute="size", order=None), series="arm", facets=("venue",)))
    for interval in (Credible(level=0.9), Predictive(level=0.9)):
        with pytest.raises(ValueError, match=f"{interval.spelled}.*Estimates"):
            take(_candidates(), _forest(interval=interval))
    observed = take(Source(units=_candidates().units, belief=Estimates(centre=VALUE, se=SE),
                           observations=(Observation(unit=0, value=0.3, attributes={}),
                                         Observation(unit=0, value=0.32, attributes={}))),
                    _forest(interval=Observed(level=0.9)))
    assert next(ln.centre for ln in observed.lines if ln.level == "probe-c") == pytest.approx(0.31)


def test_estimates_are_validated() -> None:
    with pytest.raises(ValueError, match="standard error"):
        Estimates(centre=np.array([1.0, 2.0]), se=np.array([0.1, -0.1]))
    with pytest.raises(ValueError):
        Estimates(centre=np.array([1.0, 2.0]), se=np.array([0.1]))


def test_a_reference_stays_grey_and_outside_the_cap_on_a_nominal_axis() -> None:
    table = take(_candidates(origin=("model", "model", "human", "model")), _forest(references=("human",)))
    assert table.order == ("model",) and table.references == ("human",)
    c = _parsed(page(compose.slice(table, title=None, y_label=None)))
    groups = {a["data-series"]: str(a["class"]) for t, a in c.tags if t == "g" and "data-series" in a}
    assert groups["human"].endswith("ref") and groups["model"].endswith("s0")


def _forest_table() -> SliceTable:
    return take(_candidates(), _forest())


def test_the_forest_draws_levels_down_the_page_and_no_line_between_them() -> None:
    table = _forest_table()
    drawing = compose.slice(table, title=None, y_label="value")
    plot = drawing.panels[0].main
    assert [t.text for t in sorted(plot.y.ticks, key=lambda t: -t.at)] == sorted(CANDIDATES)
    assert plot.x_label == "value" and plot.y_label == "action"
    c = _parsed(page(drawing))
    assert not [a for t, a in c.tags if t == "path" and a.get("class") == "line"]
    bars = [a for t, a in c.tags if t == "line" and a.get("class") == "bar"]
    assert len(bars) == len(CANDIDATES)
    assert all(a["y1"] == a["y2"] for a in bars)
    tips = " ".join(str(a.get("data-tip", "")) for _, a in c.tags)
    assert all(f"action={k}" in tips for k in CANDIDATES)


def test_the_forest_s_csv_names_its_order(tmp_path: Path) -> None:
    table = take(_candidates(), _forest(x=Sorted(attribute="action", descending=True)))
    write_csv(table, tmp_path / "f.csv")
    text = (tmp_path / "f.csv").read_text()
    assert "# x: action:sorted-descending (order: probe-a, stop, probe-c, replicate)" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert [float(r["centre"]) for r in rows] == [ln.centre for ln in table.lines]


def test_the_forest_renders_as_pdf(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from epistemetry.viz.mpl import Mpl
    Mpl().draw(compose.slice(_forest_table(), title="value per candidate", y_label=None), tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").read_bytes().startswith(b"%PDF")
    assert math.isfinite((tmp_path / "f.pdf").stat().st_size)


def test_the_forest_draws_a_unit_no_observation_measured_apart() -> None:
    table = take(_source(), Slice(x=Nominal(attribute="size", order=None), series="arm", facets=("venue",), where={},
                                  interval=Credible(level=0.9), display=IDENTITY, order=None, references=()))
    c = _parsed(page(compose.slice(table, title=None, y_label=None)))
    dotted = [a for t, a in c.tags if t == "line" and a.get("class") == "bar dotted"]
    hollow = [a for t, a in c.tags if t == "circle" and a.get("class") == "est hollow"]
    unmeasured = sum(1 for ln in table.lines if not ln.measured)
    assert unmeasured and len(dotted) == len(hollow) == unmeasured
    assert len([a for t, a in c.tags if t == "circle" and a.get("class") == "pt"]) == len(table.points)
    assert "no observation measured" in " ".join(c.text)
