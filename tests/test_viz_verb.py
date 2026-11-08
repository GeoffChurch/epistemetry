"""The verb (`epistemetry plot`, `epistemetry.viz.cli`) and its schema (`epistemetry.viz.spec`): the YAML spec, the
flags and `viz.plot(...)` are one schema read by one parser, so the three spellings of a figure build the same
`Slice`; the verb resolves a source by `module:attr` and writes the figure and its table's CSV."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from epistemetry import viz
from epistemetry.viz.cli import main
from epistemetry.viz.slice import Credible, Display, Log2, Observed, take
from epistemetry.viz.spec import Plot, make_plot, overlay, parse
from tests.test_viz_slice import N, SEEN, _slice, _source

#: The source the verb resolves, as `tests.test_viz_verb:SOURCE`.
SOURCE = _source()


def _tenfold(v: np.ndarray) -> np.ndarray:
    return np.asarray(10.0 * v)


TENFOLD = Display(name="tenfold", transform=_tenfold)
NOT_A_SOURCE = object()

FLAGS = ["--figure", "slice", "--source", "tests.test_viz_verb:SOURCE", "--x", "size:log2", "--series", "arm",
         "--facet", "venue", "--where", "V=5000", "--interval", "credible:0.95", "--display",
         "tests.test_viz_verb:TENFOLD"]
YAML = """\
figure: slice
source: tests.test_viz_verb:SOURCE
x: size:log2
series: arm
facets: [venue]
where: {V: 5000}
interval: credible:0.95
display: tests.test_viz_verb:TENFOLD
out: OUT
"""


def _rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(line for line in path.read_text().splitlines() if not line.startswith("#")))


def test_the_three_spellings_build_the_same_slice(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    from epistemetry.viz.cli import flags, load_yaml, parser
    out = tmp_path / "f.html"
    spec = tmp_path / "spec.yaml"
    spec.write_text(YAML.replace("OUT", str(out)))
    python = make_plot(x=Log2(attribute="size"), series="arm", facets=["venue"], where={"V": ["5000"]},
                       interval=Credible(level=0.95), display=TENFOLD, order=None, references=(), out=out,
                       title=None, y_label=None)
    from_flags = parse(flags(parser().parse_args(["plot", *FLAGS, "--out", str(out)])))
    from_yaml = parse(load_yaml(spec))
    assert from_flags == from_yaml == ("tests.test_viz_verb:SOURCE", python)


def test_the_verb_writes_the_figure_and_its_table(tmp_path: Path) -> None:
    out = tmp_path / "figs" / "curves.html"
    assert main(["plot", *FLAGS, "--out", str(out), "--title", "curves"]) == 0
    assert "<title>curves</title>" in out.read_text()
    rows = _rows(out.with_suffix(".csv"))
    assert sum(r["kind"] == "line" for r in rows) == N and sum(r["kind"] == "point" for r in rows) == 2 * len(SEEN)
    expected = take(SOURCE, _slice(interval=Credible(level=0.95), display=TENFOLD, where={"V": ("5000",)}))
    assert [float(r["centre"]) for r in rows if r["kind"] == "line"] == [ln.centre for ln in expected.lines]


def test_a_saved_spec_with_one_field_overridden_by_its_flag(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    spec = tmp_path / "spec.yaml"
    spec.write_text(YAML.replace("OUT", str(tmp_path / "a.html")).replace("where: {V: 5000}",
                                                                         "where: {V: 5000, size: [1, 2]}"))
    assert main(["plot", str(spec), "--where", "size=4,8", "--out", str(tmp_path / "b.html")]) == 0
    rows = _rows(tmp_path / "b.csv")
    assert {r["size"] for r in rows} == {"4", "8"}
    assert not (tmp_path / "a.html").exists()
    assert overlay({"where": {"V": ["5000"], "size": ["1"]}}, {"where": {"size": ["4"]}}) == {
        "where": {"V": ["5000"], "size": ["4"]}}


def test_the_interval_and_the_display_are_never_defaulted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    without = [f for i, f in enumerate(FLAGS) if FLAGS[i - 1] != "--interval" and f != "--interval"]
    assert main(["plot", *without, "--out", str(tmp_path / "f.html")]) == 2
    assert "interval" in capsys.readouterr().err
    with pytest.raises(ValueError, match="display"):
        parse({k: v for k, v in _raw(tmp_path).items() if k != "display"})


def test_a_spec_names_its_figure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """No default figure: a spec without `figure`, or naming another, is refused, and a field of the other figure's
    schema is unknown to this one."""
    for figure in (None, "histogram"):
        raw = {k: v for k, v in _raw(tmp_path).items() if k != "figure"}
        with pytest.raises(ValueError, match="names its figure"):
            parse(raw if figure is None else {**raw, "figure": figure})
    assert main(["plot", *FLAGS[2:], "--out", str(tmp_path / "f.html")]) == 2
    assert "names its figure" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unknown fields"):
        parse({**_raw(tmp_path), "view": "standardized"})


def _raw(tmp_path: Path) -> dict[str, object]:
    return {"figure": "slice", "source": "tests.test_viz_verb:SOURCE", "x": "size:log2", "series": "arm",
            "facets": ["venue"], "where": {"V": ["5000"]}, "interval": "observed:0.9", "display": "identity",
            "out": str(tmp_path / "f.svg")}


def test_the_parser_refuses_what_it_cannot_read(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, plot = parse(_raw(tmp_path))
    assert isinstance(plot, Plot)
    assert plot.slice.interval == Observed(level=0.9) and plot.slice.display is viz.IDENTITY
    for field, bad, match in (("x", "size:log10", "log2, <attribute>:linear"), ("interval", "credible", "interval"),
                              ("interval", "bayes:0.9", "credible, predictive, observed or estimated"),
                              ("display", "tests.test_viz_verb:SOURCE", "not a Display")):
        with pytest.raises((ValueError, TypeError), match=match):
            parse({**_raw(tmp_path), field: bad})
    with pytest.raises(ValueError, match="unknown fields"):
        parse({**_raw(tmp_path), "colour": "red"})
    assert main(["plot", *FLAGS[:2], *FLAGS[4:], "--source", "tests.test_viz_verb:NOT_A_SOURCE", "--out",
                 str(tmp_path / "f.html")]) == 2
    assert "not a slice source" in capsys.readouterr().err
    with pytest.raises(ValueError, match="html, .pdf or .svg"):
        viz.plot(SOURCE, x=Log2(attribute="size"), series="arm", facets=["venue"], interval=Credible(level=0.9),
                 display=viz.IDENTITY, out=tmp_path / "f.png")
    with pytest.raises(TypeError, match="sequence of strings"):
        viz.plot(SOURCE, x=Log2(attribute="size"), series="arm", facets="venue", interval=Credible(level=0.9),
                 display=viz.IDENTITY, out=tmp_path / "f.html")


def test_plot_from_python_writes_the_figure_and_returns_the_table(tmp_path: Path) -> None:
    table = viz.plot(SOURCE, x=Log2(attribute="size"), series="arm", facets=["venue"], interval=Credible(level=0.9),
                     display=viz.IDENTITY, out=tmp_path / "f.html")
    assert (tmp_path / "f.html").exists() and len(_rows(tmp_path / "f.csv")) == N + 2 * len(SEEN)
    assert table == take(SOURCE, _slice())
