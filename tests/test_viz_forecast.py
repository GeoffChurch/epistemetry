"""The calibration view (`epistemetry.viz.forecast`): each observation against the forecast that chose it, its z
computed by the figure, the escalation rules drawn from the rules themselves. The marks and the running rms are checked
against `epistemetry.design.escalate`'s own verdicts and readings on outcomes `escalate.outcome` builds from the same
stream, so a figure and the rules a campaign runs cannot disagree about what they would escalate."""
from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from epistemetry import viz
from epistemetry.viz import compose
from epistemetry.design.decide import LevelSet, recorded
from epistemetry.design.escalate import (CalibrationDrift, DecisionChange, Outcome, RiskRise, SettledFlip, Surprise,
                                         outcome)
from epistemetry.stats.belief import LinearGaussian
from epistemetry.stats.checks import BoundOnZ, DriftOfZ
from epistemetry.viz.cli import main
from epistemetry.viz.forecast import (Along, Arrival, Calibration, CalibrationTable, Forecast, Forecasts,
                                      GaussianPredictive, OnScale, Standardized, rules_of, take)
from epistemetry.viz.tabular import write_csv
from epistemetry.viz.html import Html, page
from epistemetry.viz.readings import running_rms
from epistemetry.viz.slice import IDENTITY, Display, Linear
from epistemetry.viz.spec import CalibrationPlot, make_calibration, parse
from tests.test_viz_html import _parsed

#: The stream's length, the drift rule's window, the surprise rule's bound.
N, WINDOW, BOUND = 40, 5, 2.5
#: The base noise every measurement carries (the belief's), and the readings' realized measurement variances: dyadic,
#: so a sum of variances is exact whichever way it is added.
NOISE = 0.25
SURPRISE = Surprise(bound=BOUND)
DRIFT = CalibrationDrift(window=WINDOW, too_sure=0.4, too_unsure=0.5)


def _belief(*, mean: np.ndarray, var: np.ndarray, measurement_var: np.ndarray, values: np.ndarray,
            present: np.ndarray) -> LinearGaussian:
    """Independent units, each read once by its own measurement, which carries the base noise plus its realized
    measurement variance once present (the belief conditioned on it as read)."""
    noise = NOISE + np.where(present, measurement_var, 0.0)
    return LinearGaussian(prior_mean=mean, prior_cov=np.diag(var), rows=np.eye(len(mean)),
                          values=np.where(present, values, np.nan), noise_cov=np.diag(noise), present=present,
                          predecessor=np.full(len(mean), -1))


def _stream(seed: int) -> tuple[list[Forecast], list[Outcome], list[np.ndarray]]:
    """A stream of readings in batches of one to three, each forecast by the belief before its batch, and the outcome
    escalate builds for each batch. Readings are drawn 1.6 times wider than the belief says (it is too sure), so both
    rules are met on some and not on others; the moments are dyadic, so the figure's z and the outcome's agree to the
    bit."""
    rng = np.random.default_rng(seed)
    mean = rng.choice([-1.0, 0.0, 1.5], N)
    var = rng.choice([0.5, 1.0, 2.0], N)
    measurement_var = rng.choice([0.0, 0.5, 1.25, 3.0], N)
    values = mean + 1.6 * rng.standard_normal(N) * np.sqrt(var + NOISE + measurement_var)
    sizes: list[int] = []
    while sum(sizes) < N:
        sizes.append(min(int(rng.integers(1, 4)), N - sum(sizes)))
    forecasts, outcomes, batches = [], [], []
    present = np.zeros(N, dtype=bool)
    recent = np.zeros(0)
    start = 0
    for b, size in enumerate(sizes):
        take_ = np.zeros(N, dtype=bool)
        take_[start:start + size] = True
        before = _belief(mean=mean, var=var, measurement_var=measurement_var, values=values, present=present)
        after = _belief(mean=mean, var=var, measurement_var=measurement_var, values=values, present=present | take_)
        m, cov = before.predictive(take_)
        for k, j in enumerate(range(start, start + size)):
            forecasts.append(Forecast(order=j, batch=f"b{b}", value=float(values[j]),
                                      predictive=GaussianPredictive(mean=float(m[k]), var=float(cov[k, k])),
                                      measurement_var=float(measurement_var[j]),
                                      attributes={"arm": "ab"[j % 2], "venue": "pq"[j % 3 == 0], "t": str(j)}))
        o = outcome(before, after, take_, measurement_var=measurement_var[take_], target=LevelSet(threshold=0.0),
                    functionals=np.eye(N), rng=np.random.default_rng(b), draws=20, outer=2, recent_z=recent,
                    label=f"b{b}")
        outcomes.append(o)
        batches.append(np.arange(start, start + size))
        recent = o.recent_z
        present = present | take_
        start += size
    return forecasts, outcomes, batches


def _spec(**over: object) -> Calibration:
    fields: dict[str, object] = dict(series="arm", facets=(), where={}, order=None, references=(),
                                     view=Standardized(x=Arrival()), rules=(SURPRISE, DRIFT))
    fields.update(over)
    return Calibration(**fields)  # type: ignore[arg-type]


def _forecast(order: int, value: float, *, mean: float, var: float, measurement_var: float,
              arm: str = "a") -> Forecast:
    return Forecast(order=order, batch=f"b{order}", value=value, predictive=GaussianPredictive(mean=mean, var=var),
                    measurement_var=measurement_var, attributes={"arm": arm, "dose": str(order + 1)})


def test_z_is_the_value_standardized_by_both_variances() -> None:
    source = Forecasts(forecasts=[_forecast(0, 3.0, mean=1.0, var=1.0, measurement_var=0.0),
                                  _forecast(1, 3.0, mean=1.0, var=1.0, measurement_var=3.0),
                                  _forecast(2, -0.7, mean=0.3, var=0.37, measurement_var=0.11)])
    table = take(source, _spec(rules=()))
    assert [r.z for r in table.rows] == [(3.0 - 1.0) / math.sqrt(1.0), (3.0 - 1.0) / math.sqrt(1.0 + 3.0),
                                         (-0.7 - 0.3) / math.sqrt(0.37 + 0.11)]
    assert [r.y for r in table.rows] == [r.z for r in table.rows] and {r.center for r in table.rows} == {0.0}
    assert table.band == (-1.0, 1.0) and table.dashed == (-2.0, 2.0) and table.y_label == "z"
    assert table.predictive == ("GaussianPredictive (exact moments)",)


def test_a_forecast_with_no_variance_at_all_has_no_z_and_is_refused() -> None:
    with pytest.raises(ValueError, match="no standardized error"):
        _forecast(0, 1.0, mean=1.0, var=0.0, measurement_var=0.0)
    assert _forecast(0, 1.0, mean=1.0, var=0.0, measurement_var=0.5).measurement_var == 0.5     # a reading's own error
    for bad in (-0.1, math.inf):
        with pytest.raises(ValueError, match="measurement variance"):
            _forecast(0, 1.0, mean=1.0, var=1.0, measurement_var=bad)
    with pytest.raises(ValueError, match="variance"):
        GaussianPredictive(mean=0.0, var=-1.0)


def test_the_marks_and_the_running_rms_are_the_rules_own_on_an_escalate_stream() -> None:
    """Each batch's outcome, as `escalate.outcome` builds it: Surprise is met on it exactly when the table marks one of
    its observations, and CalibrationDrift's reading at it is the running rms the table draws at its last observation,
    to the bit, met exactly when the table marks that point."""
    forecasts, outcomes, batches = _stream(0)
    table = take(Forecasts(forecasts=forecasts), _spec())
    np.testing.assert_array_equal([r.z for r in table.rows], np.concatenate([o.z for o in outcomes]))
    by_order = {r.order: r for r in table.rows}
    rms = {q.order: q for q in table.running}
    assert sorted(rms) == list(range(WINDOW - 1, N))
    surprise, drift = "Surprise(bound=2.5)", "CalibrationDrift(window=5, too_sure=0.4, too_unsure=0.5)"
    met = {"surprise": 0, "drift": 0}
    for o, batch in zip(outcomes, batches, strict=True):
        surprised = SURPRISE.met_reading(recorded(SURPRISE.reading(o)))
        assert surprised == any(surprise in by_order[int(j)].marks for j in batch)
        met["surprise"] += surprised
        reading = DRIFT.reading(o)
        last = int(batch[-1])
        if reading["n_recent"] < WINDOW:
            assert last not in rms and not DRIFT.met_reading(recorded(reading))
            continue
        assert rms[last].rms == reading["rms_recent_z"]
        assert rms[last].marked == DRIFT.met_reading(recorded(reading))
        met["drift"] += rms[last].marked
    assert 0 < met["surprise"] < len(outcomes) and 0 < met["drift"] < len(outcomes)
    assert {m for r in table.rows for m in r.marks} == {surprise}          # the drift's verdicts are the curve's
    assert table.drift is not None and table.drift.rule == drift and table.drift.exact and table.drift.window == WINDOW
    assert (table.drift.upper, table.drift.lower) == (1.4, 0.5)
    assert sorted(b.at for b in table.bounds) == [-BOUND, BOUND]
    assert {r.batch for r in table.rows} == {f"b{b}" for b in range(len(outcomes))}


def test_with_facets_the_running_rms_is_per_panel_and_not_the_rules_reading() -> None:
    forecasts, _, _ = _stream(1)
    table = take(Forecasts(forecasts=forecasts), _spec(facets=("venue",)))
    assert table.panels == (("p",), ("q",)) and table.drift is not None and not table.drift.exact
    for panel in table.panels:
        z = np.array([r.z for r in table.rows if r.facet == panel])
        drawn = [q.rms for q in table.running if q.facet == panel]
        assert drawn == list(running_rms(z, window=WINDOW)[WINDOW - 1:])
    filtered = take(Forecasts(forecasts=forecasts), _spec(where={"venue": ("q",)}))
    assert filtered.drift is not None and not filtered.drift.exact


def test_on_scale_draws_the_predictive_interval_and_the_values_own_error_bar() -> None:
    source = Forecasts(forecasts=[_forecast(0, 3.0, mean=1.0, var=4.0, measurement_var=0.0),
                                  _forecast(1, 2.0, mean=1.5, var=0.5, measurement_var=2.0)])
    q = NormalDist().inv_cdf(0.95)
    table = take(source, _spec(view=OnScale(x=Arrival(), level=0.9, display=IDENTITY), rules=()))
    exact, noisy = table.rows
    assert (exact.y, exact.center, exact.lo, exact.hi) == (3.0, 1.0, 1.0 - q * 2.0, 1.0 + q * 2.0)
    assert math.isnan(exact.bar_lo) and math.isnan(exact.bar_hi)           # a finished run has no error of its own
    assert (noisy.bar_lo, noisy.bar_hi) == (2.0 - q * math.sqrt(2.0), 2.0 + q * math.sqrt(2.0))
    assert noisy.z == (2.0 - 1.5) / math.sqrt(0.5 + 2.0)
    assert table.band is None and table.dashed == () and table.view == "on-scale:0.9"
    negated = take(source, _spec(view=OnScale(x=Arrival(), level=0.9,
                                              display=Display(name="negated", transform=np.negative)),
                                 rules=()))
    for r, n in zip(table.rows, negated.rows, strict=True):
        assert (n.y, n.center, n.lo, n.hi) == (-r.y, -r.center, -r.hi, -r.lo)
    assert (negated.rows[1].bar_lo, negated.rows[1].bar_hi) == (-noisy.bar_hi, -noisy.bar_lo)
    assert negated.y_label == "negated" and negated.display == "negated"


def test_a_non_monotone_display_is_refused() -> None:
    source = Forecasts(forecasts=[_forecast(0, -2.0, mean=1.0, var=1.0, measurement_var=0.0)])
    with pytest.raises(ValueError, match="monotone"):
        take(source, _spec(view=OnScale(x=Arrival(), level=0.9, display=Display(name="square", transform=np.square)),
                           rules=()))


def test_a_rule_is_drawn_on_z_only_and_the_running_rms_along_arrival_only() -> None:
    with pytest.raises(ValueError, match="standardized"):
        _spec(view=OnScale(x=Arrival(), level=0.9, display=IDENTITY), rules=(SURPRISE,))
    with pytest.raises(ValueError, match="arrival order only"):
        _spec(view=Standardized(x=Along(coordinate=Linear(attribute="t"))))
    along = _spec(view=Standardized(x=Along(coordinate=Linear(attribute="t"))), rules=(SURPRISE,))
    forecasts, _, _ = _stream(0)
    table = take(Forecasts(forecasts=forecasts), along)
    assert table.x == "t" and table.coordinate == "t:linear" and table.running == () and table.drift is None
    assert [r.x for r in table.rows] == [float(r.order) for r in table.rows]


@pytest.mark.parametrize("rule", [DecisionChange(), SettledFlip(confidence=0.9), RiskRise(tail=0.05)])
def test_a_rule_that_does_not_read_z_is_refused_by_name(rule: object) -> None:
    """Through `rules_of`, which every spec's rules go through (the verb's revived records too)."""
    with pytest.raises(TypeError, match=f"{type(rule).__name__} is neither"):
        rules_of([SURPRISE, rule])


def test_one_running_rms_a_figure_and_no_rule_twice() -> None:
    with pytest.raises(ValueError, match="one running rms"):
        _spec(rules=(DRIFT, CalibrationDrift(window=10, too_sure=0.4, too_unsure=0.5)))
    with pytest.raises(ValueError, match="twice"):
        _spec(rules=(SURPRISE, Surprise(bound=BOUND)))
    assert len(_spec(rules=(SURPRISE, Surprise(bound=3.0))).rules) == 2


def test_escalates_rules_declare_what_they_read() -> None:
    assert isinstance(SURPRISE, BoundOnZ) and not isinstance(SURPRISE, DriftOfZ)
    assert isinstance(DRIFT, DriftOfZ) and not isinstance(DRIFT, BoundOnZ)


@dataclass(frozen=True, kw_only=True)
class _LooksLikeASurprise:
    """A consumer's rule with a `bound` and a `met_reading` of its own, which reads something other than z: it does
    not inherit `BoundOnZ`, so nothing says its bound is on z."""

    bound: float

    def met_reading(self, r: Mapping[str, float | None]) -> bool:
        v = r["max_abs_z"]
        return v is not None and v > self.bound

    def record(self) -> dict[str, object]:
        return {"type": "consumer.LooksLikeASurprise", "bound": self.bound}


def test_a_rule_that_only_looks_like_one_that_reads_z_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match="_LooksLikeASurprise is neither"):
        rules_of([_LooksLikeASurprise(bound=3.0)])
    with pytest.raises(TypeError):
        _spec(rules=(_LooksLikeASurprise(bound=3.0),))


def test_two_forecasts_in_one_place_of_arrival_are_refused() -> None:
    source = Forecasts(forecasts=[_forecast(0, 1.0, mean=0.0, var=1.0, measurement_var=0.0),
                                  _forecast(0, 2.0, mean=0.0, var=1.0, measurement_var=0.0)])
    with pytest.raises(ValueError, match="arrival order"):
        take(source, _spec(rules=()))


#: The fixed table the renderers draw: two venues, two arms and a reference, both rules.
def _table() -> CalibrationTable:
    forecasts, _, _ = _stream(0)
    every = [Forecast(order=f.order, batch=f.batch, value=f.value, predictive=f.predictive,
                      measurement_var=f.measurement_var,
                      attributes={**f.attributes, "arm": "chance" if f.order % 7 == 0 else f.attributes["arm"]})
             for f in forecasts]
    return take(Forecasts(forecasts=every), _spec(facets=("venue",), order=("a", "b"), references=("chance",)))


def test_the_page_holds_every_series_mark_and_running_point(tmp_path: Path) -> None:
    table = _table()
    path = tmp_path / "z.html"
    Html().draw(compose.calibration(table, title=None, y_label=None), path)
    html = path.read_text()
    c = _parsed(html)
    assert [a["data-series"] for t, a in c.tags if t == "span" and "data-series" in a] == ["a", "b", "chance"]
    groups = [(a["class"], a["data-series"]) for t, a in c.tags if t == "g" and "data-series" in a]
    assert groups == [("series s0", "a"), ("series s1", "b"), ("series ref", "chance")] * 2
    points = [a for t, a in c.tags if t == "circle" and a.get("class") == "pt"]
    assert sorted(int(a["data-order"] or "") for a in points) == list(range(N))
    rings = sorted(int(a["data-order"] or "") for t, a in c.tags if t == "circle" and a.get("class") == "mark")
    assert rings == sorted(r.order for r in table.rows if r.marks) and rings
    curve = [a for t, a in c.tags if t == "circle" and (a.get("class") or "").startswith("rms-pt")]
    assert len(curve) == len(table.running)
    assert sum(a["class"] == "rms-pt marked" for a in curve) == sum(q.marked for q in table.running) > 0
    assert sum(1 for t, a in c.tags if t == "g" and a.get("class") == "bound") == 2 * len(table.panels)
    text = "".join(c.text)
    assert "correlated" in text and "not CalibrationDrift's reading" in text and "rule: " in text
    assert sum(1 for t, _ in c.tags if t == "tr") == 1 + len(table.rows) + len(table.running)
    for chunk in html.split('<svg viewBox="0 0 400')[1:]:
        ET.fromstring('<svg viewBox="0 0 400' + chunk.split("</svg>")[0] + "</svg>")


def test_each_observations_hover_holds_its_attributes() -> None:
    table = _table()
    c = _parsed(page(compose.calibration(table, title="z", y_label=None)))
    tips = {int(a["data-order"] or ""): a["data-tip"] or "" for t, a in c.tags if t == "circle" and
            a.get("class") == "pt"}
    for r in table.rows:
        assert f"t={r.order}" in tips[r.order] and f"batch {r.batch}" in tips[r.order]


def test_the_page_on_scale_draws_each_interval_and_error_bar() -> None:
    source = Forecasts(forecasts=[_forecast(k, float(k), mean=0.5 * k, var=1.0, measurement_var=float(k % 2))
                                  for k in range(6)])
    table = take(source, _spec(view=OnScale(x=Arrival(), level=0.9, display=IDENTITY), rules=()))
    c = _parsed(page(compose.calibration(table, title=None, y_label=None)))
    assert sum(1 for t, a in c.tags if t == "line" and a.get("class") == "bar") == 6
    assert sum(1 for t, a in c.tags if t == "line" and a.get("class") == "err") == 3
    assert not [a for t, a in c.tags if a.get("class") in ("mark", "guide-band")]


def test_the_csv_holds_every_row_with_its_header(tmp_path: Path) -> None:
    table = _table()
    path = tmp_path / "z.csv"
    write_csv(table, path)
    text = path.read_text()
    assert "# view: standardized" in text and "correlated" in text
    assert f'# rule: {json.dumps(SURPRISE.record(), sort_keys=True)}' in text
    text_ = table.text()
    assert all(len(r) == len(text_.columns) for r in text_.rows)
    read = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    observations = [r for r in read if r["kind"] == "forecast"]
    assert [float(r["z"]) for r in observations] == [r.z for r in table.rows]
    assert [float(r["rms"]) for r in read if r["kind"] == "running rms"] == [q.rms for q in table.running]
    assert {r["window"] for r in read if r["kind"] == "running rms"} == {str(WINDOW)}


def test_the_figure_renders_as_pdf_and_svg(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from epistemetry.viz.mpl import Mpl
    from epistemetry.viz.style import LIGHT, REFERENCE_LIGHT
    Mpl().draw(compose.calibration(_table(), title="z", y_label=None), tmp_path / "z.pdf")
    assert (tmp_path / "z.pdf").read_bytes().startswith(b"%PDF")
    Mpl().draw(compose.calibration(_table(), title=None, y_label=None), tmp_path / "z.svg")
    svg = (tmp_path / "z.svg").read_text().lower()
    assert all(c in svg for c in (LIGHT[0], LIGHT[1], REFERENCE_LIGHT)) and LIGHT[2] not in svg
    source = Forecasts(forecasts=[_forecast(k, float(k), mean=0.5 * k, var=1.0, measurement_var=float(k % 2))
                                  for k in range(6)])
    on_scale = take(source, _spec(view=OnScale(x=Arrival(), level=0.9, display=IDENTITY), rules=()))
    Mpl().draw(compose.calibration(on_scale, title=None, y_label="P@1"), tmp_path / "v.pdf")
    assert (tmp_path / "v.pdf").stat().st_size > 1000


#: The source the verb resolves, as `tests.test_viz_forecast:SOURCE`.
SOURCE = Forecasts(forecasts=_stream(0)[0])
FLAGS = ["--figure", "calibration", "--source", "tests.test_viz_forecast:SOURCE", "--x", "arrival", "--series", "arm",
         "--view", "standardized", "--rule", json.dumps(SURPRISE.record()), "--rule", json.dumps(DRIFT.record())]
YAML = """\
figure: calibration
source: tests.test_viz_forecast:SOURCE
x: arrival
series: arm
view: standardized
rules:
  - {type: epistemetry.Surprise, bound: 2.5}
  - {type: epistemetry.CalibrationDrift, window: 5, too_sure: 0.4, too_unsure: 0.5}
out: OUT
"""


def test_the_verb_draws_a_calibration_figure_and_its_table(tmp_path: Path) -> None:
    out = tmp_path / "figs" / "z.html"
    assert main(["plot", *FLAGS, "--out", str(out)]) == 0
    assert out.exists()
    read = list(csv.DictReader(line for line in out.with_suffix(".csv").read_text().splitlines()
                               if not line.startswith("#")))
    expected = take(SOURCE, _spec())
    assert [float(r["z"]) for r in read if r["kind"] == "forecast"] == [r.z for r in expected.rows]
    assert [r["marks"] for r in read if r["kind"] == "forecast"] == ["; ".join(r.marks) for r in expected.rows]


def test_the_three_spellings_build_the_same_calibration(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    from epistemetry.viz.cli import flags, load_yaml, parser
    out = tmp_path / "z.html"
    spec = tmp_path / "spec.yaml"
    spec.write_text(YAML.replace("OUT", str(out)))
    python = make_calibration(series="arm", facets=(), where={}, view=Standardized(x=Arrival()),
                              rules=(SURPRISE, DRIFT), order=None, references=(), out=out, title=None, y_label=None)
    from_flags = parse(flags(parser().parse_args(["plot", *FLAGS, "--out", str(out)])))
    assert from_flags == parse(load_yaml(spec)) == ("tests.test_viz_forecast:SOURCE", python)
    table = viz.calibration(SOURCE, series="arm", view=Standardized(x=Arrival()), rules=(SURPRISE, DRIFT),
                            out=out)
    assert table == take(SOURCE, python.calibration)
    assert (tmp_path / "z.csv").exists()


def test_the_parser_reads_a_calibration_view_s_own_fields(tmp_path: Path) -> None:
    raw: dict[str, object] = {"figure": "calibration", "source": "tests.test_viz_forecast:SOURCE", "x": "t:linear",
                              "series": "arm", "view": "on-scale:0.8", "display": "identity",
                              "out": str(tmp_path / "v.svg")}
    _, plot = parse(raw)
    assert isinstance(plot, CalibrationPlot)
    assert plot.calibration.view == OnScale(x=Along(coordinate=Linear(attribute="t")), level=0.8, display=IDENTITY)
    assert plot.calibration.rules == ()
    for field, bad, match in (("display", None, "never defaulted"), ("view", "standardized", "give no display"),
                              ("view", "z", "standardized, on-scale"),
                              ("x", None, "never defaulted"), ("view", "pit:10:0.9", "give no x"),
                              ("view", "pit:ten:0.9", "pit:<bins>:<level>"),
                              ("view", "reliability:10", "reliability:<bins>:<level>"),
                              ("interval", "credible:0.9", "unknown"),
                              ("rules", [{"type": "epistemetry.DecisionChange"}], "DecisionChange"),
                              ("rules", ["surprise:3"], "record")):
        with pytest.raises((ValueError, TypeError), match=match):
            parse({**{k: v for k, v in raw.items() if k != field}, **({} if bad is None else {field: bad})})
