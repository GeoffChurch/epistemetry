"""The PIT and binary and sampled forecasts in the calibration view: `cdf_interval` on each predictive, the `Pit` and
`Reliability` views, and their figures (docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §2, §7)."""
from __future__ import annotations

import csv
import math
from collections.abc import Callable
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
import scipy.stats

from epistemetry.design.escalate import Surprise
from epistemetry.viz import compose
from epistemetry.viz.forecast import (Arrival, BernoulliPredictive, Calibration, CalibrationTable, DrawsPredictive,
                                      Forecast, ForecastPredictive, Forecasts, GaussianPredictive, OnScale, Pit,
                                      Reliability, Standardized, View, take)
from epistemetry.viz.html import page
from epistemetry.viz.readings import equal_count, jeffreys, pit_histogram
from epistemetry.viz.slice import IDENTITY
from epistemetry.viz.tabular import write_csv
from tests.test_viz_html import _parsed


def _forecast(order: int, value: float, predictive: ForecastPredictive, *, measurement_var: float = 0.0,
              arm: str = "a") -> Forecast:
    return Forecast(order=order, batch=f"b{order // 4}", value=value, predictive=predictive,
                    measurement_var=measurement_var, attributes={"arm": arm})


def _spec(view: View, **over: object) -> Calibration:
    fields: dict[str, object] = dict(series="arm", facets=(), where={}, order=None, references=(), view=view,
                                     rules=())
    fields.update(over)
    return Calibration(**fields)  # type: ignore[arg-type]


def test_a_gaussian_s_pit_is_phi_of_z_exactly() -> None:
    forecasts = [_forecast(0, 2.0, GaussianPredictive(mean=1.0, var=1.0)),
                 _forecast(1, 2.0, GaussianPredictive(mean=1.0, var=1.0), measurement_var=3.0)]
    table = take(Forecasts(forecasts=forecasts), _spec(Standardized(x=Arrival())))
    for r in table.rows:
        assert r.pit_lo == r.pit_hi == NormalDist().cdf(r.z)


def test_draws_of_a_gaussian_agree_with_it() -> None:
    draws = np.random.default_rng(0).normal(1.0, 2.0, size=200_000)
    sampled, exact = DrawsPredictive(draws=draws), GaussianPredictive(mean=1.0, var=4.0)
    for value in (-2.0, 1.0, 3.5):
        for mv in (0.0, 0.5):
            got = sampled.cdf_interval(value=value, measurement_var=mv)
            want = exact.cdf_interval(value=value, measurement_var=mv)
            assert got.lo == pytest.approx(want.lo, abs=0.005) and got.hi == pytest.approx(want.hi, abs=0.005)
    assert sampled.mean == pytest.approx(1.0, abs=0.02) and sampled.var == pytest.approx(4.0, rel=0.02)


def test_draws_tied_with_an_exact_value_spread_over_the_ties() -> None:
    d = DrawsPredictive(draws=np.array([0.0, 1.0, 1.0, 2.0]))
    assert d.cdf_interval(value=1.0, measurement_var=0.0) == (0.25, 0.75)
    assert d.cdf_interval(value=1.5, measurement_var=0.0) == (0.75, 0.75)
    assert d.var == pytest.approx(0.5) and "moments of its draws" in d.read
    with pytest.raises(ValueError, match="two finite"):
        DrawsPredictive(draws=np.array([1.0]))


def test_a_binary_forecast_s_mass_spreads_over_its_jump() -> None:
    b = BernoulliPredictive(p=0.3)
    assert b.cdf_interval(value=1.0, measurement_var=0.0) == (0.7, 1.0)
    assert b.cdf_interval(value=0.0, measurement_var=0.0) == (0.0, 0.7)
    one = pit_histogram(np.array([0.7]), np.array([1.0]), bins=10, level=0.9)
    np.testing.assert_allclose(one.summary, [0.0] * 7 + [1 / 3] * 3, atol=1e-12)
    zero = pit_histogram(np.array([0.0]), np.array([0.7]), bins=10, level=0.9)
    np.testing.assert_allclose(zero.summary, [1 / 7] * 7 + [0.0] * 3, atol=1e-12)


def test_the_histogram_s_total_is_the_forecasts_number() -> None:
    rng = np.random.default_rng(1)
    forecasts = []
    for k in range(60):
        p = float(rng.uniform(0.05, 0.95))
        forecasts.append(_forecast(k, float(rng.random() < p), BernoulliPredictive(p=p), arm="ab"[k % 2]))
    table = take(Forecasts(forecasts=forecasts), _spec(Pit(bins=7, level=0.9)))
    for arm in "ab":
        bins = [b for b in table.bins if b.series == arm]
        assert len(bins) == 7 and sum(b.mass for b in bins) == pytest.approx(30.0)
        assert all(b.forecasts == 30 and b.flat == 30 / 7 for b in bins)
        assert all(b.band_lo == scipy.stats.binom.ppf(0.05, 30, 1 / 7) and
                   b.band_hi == scipy.stats.binom.ppf(0.95, 30, 1 / 7) for b in bins)
    assert all(math.isnan(r.x) and math.isnan(r.y) and r.level == "" for r in table.rows)


def test_a_binary_forecast_is_validated() -> None:
    for p in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match=r"in \(0, 1\)"):
            BernoulliPredictive(p=p)
    with pytest.raises(ValueError, match="0 or 1"):
        _forecast(0, 0.5, BernoulliPredictive(p=0.3))
    with pytest.raises(ValueError, match="measurement variance is 0"):
        _forecast(0, 1.0, BernoulliPredictive(p=0.3), measurement_var=0.1)


def test_each_view_admits_only_the_forecasts_and_rules_it_draws() -> None:
    binary = Forecasts(forecasts=[_forecast(k, float(k % 2), BernoulliPredictive(p=0.4)) for k in range(4)])
    gaussian = Forecasts(forecasts=[_forecast(k, 0.1 * k, GaussianPredictive(mean=0.0, var=1.0)) for k in range(4)])
    for view in (Standardized(x=Arrival()), OnScale(x=Arrival(), level=0.9, display=IDENTITY)):
        with pytest.raises(ValueError, match="binary"):
            take(binary, _spec(view))
    with pytest.raises(ValueError, match="reads binary forecasts.*GaussianPredictive"):
        take(gaussian, _spec(Reliability(bins=2, level=0.9)))
    for grouped in (Pit(bins=5, level=0.9), Reliability(bins=2, level=0.9)):
        with pytest.raises(ValueError, match="draws no z"):
            _spec(grouped, rules=(Surprise(bound=3.0),))
    for bad in (0, -1):
        with pytest.raises(ValueError, match="bins"):
            Pit(bins=bad, level=0.9)
    with pytest.raises(ValueError, match="groups of equal count"):
        take(binary, _spec(Reliability(bins=5, level=0.9)))
    assert len(take(binary, _spec(Pit(bins=5, level=0.9))).bins) == 5


def _binary(n: int, *, seed: int) -> Forecasts:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, size=n)
    value = (rng.random(n) < p).astype(float)
    return Forecasts(forecasts=[_forecast(k, float(value[k]), BernoulliPredictive(p=float(p[k]))) for k in range(n)])


def test_reliability_groups_are_of_equal_count_with_jeffreys_ends() -> None:
    source = _binary(103, seed=2)
    table = take(source, _spec(Reliability(bins=10, level=0.9)))
    sizes = [g.forecasts for g in table.groups]
    assert sum(sizes) == 103 and max(sizes) - min(sizes) <= 1
    p = np.array([f.predictive.mean for f in source.forecasts])
    value = np.array([f.value for f in source.forecasts])
    for g, members in zip(table.groups, equal_count(p, groups=10), strict=True):
        assert g.lo == p[members].min() and g.hi == p[members].max() and g.mean_p == p[members].mean()
        assert g.ones == value[members].sum() and g.frequency == g.ones / g.forecasts
        lo = scipy.stats.beta.ppf(0.05, g.ones + 0.5, g.forecasts - g.ones + 0.5)
        hi = scipy.stats.beta.ppf(0.95, g.ones + 0.5, g.forecasts - g.ones + 0.5)
        assert g.band_lo == pytest.approx(lo, rel=1e-12, abs=1e-15)
        assert g.band_hi == pytest.approx(hi, rel=1e-12, abs=1e-15)
    assert [g.hi for g in table.groups[:-1]] <= [g.lo for g in table.groups[1:]]


def test_jeffreys_ends_are_the_beta_quantiles_at_the_extremes() -> None:
    for k, n in ((0, 10), (10, 10), (3, 7), (0, 1)):
        ends = jeffreys(k, n, level=0.95)
        assert ends.lo == pytest.approx(scipy.stats.beta.ppf(0.025, k + 0.5, n - k + 0.5), rel=1e-12, abs=1e-15)
        assert ends.hi == pytest.approx(scipy.stats.beta.ppf(0.975, k + 0.5, n - k + 0.5), rel=1e-12, abs=1e-15)


def _pit_table() -> CalibrationTable:
    rng = np.random.default_rng(4)
    forecasts = [_forecast(k, float(rng.normal()), GaussianPredictive(mean=0.0, var=1.0), arm="ab"[k % 2])
                 for k in range(80)]
    return take(Forecasts(forecasts=forecasts), _spec(Pit(bins=8, level=0.95)))


def test_the_pit_page_draws_each_series_bins_band_and_flat_line(tmp_path: Path) -> None:
    table = _pit_table()
    c = _parsed(page(compose.calibration(table, title=None, y_label=None)))
    bins = [a for t, a in c.tags if t == "rect" and a.get("class") == "bin"]
    assert len(bins) == 16 and all("bin" in str(a["data-tip"]) for a in bins)
    assert not [a for t, a in c.tags if t == "circle" and a.get("class") == "pt"]
    text = " ".join(c.text)
    assert "probability integral transform" in text and "share the belief" in text
    write_csv(table, tmp_path / "pit.csv")
    text = (tmp_path / "pit.csv").read_text()
    assert "# view: pit:8:0.95" in text and "share the belief" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert [float(r["mass"]) for r in rows if r["kind"] == "pit bin"] == [b.mass for b in table.bins]
    assert [float(r["pit_lo"]) for r in rows if r["kind"] == "forecast"] == [r.pit_lo for r in table.rows]


def test_the_reliability_page_draws_the_diagonal_and_each_group(tmp_path: Path) -> None:
    table = take(_binary(120, seed=5), _spec(Reliability(bins=6, level=0.9)))
    assert table.diagonal
    c = _parsed(page(compose.calibration(table, title=None, y_label=None)))
    assert [a for t, a in c.tags if t == "line" and a.get("class") == "guide" and a["x1"] != a["x2"]
            and a["y1"] != a["y2"]]
    assert len([a for t, a in c.tags if t == "line" and a.get("class") == "bar"]) == 6
    assert "observed frequency" in " ".join(c.text)
    pytest.importorskip("matplotlib")
    from epistemetry.viz.mpl import Mpl
    for name, t in (("pit", _pit_table()), ("reliability", table)):
        Mpl().draw(compose.calibration(t, title=name, y_label=None), tmp_path / f"{name}.pdf")
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")


# ---------------------------------------------------------------------------------------------------------------------
# On streams of calibrated forecasts: the histogram inside its band (slow)
# ---------------------------------------------------------------------------------------------------------------------

SEEDS, FORECASTS, BINS, LEVEL = 25, 500, 10, 0.999


def _gaussian_stream(seed: int, *, shrink: float) -> Forecasts:
    """Forecasts N(m, v) of values drawn from N(m, v + measurement_var); `shrink` scales the forecast's variance (1
    calibrated, below 1 too sure)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(FORECASTS):
        m, v, mv = float(rng.normal()), float(rng.uniform(0.5, 2.0)), float(rng.choice([0.0, 0.3]))
        value = float(rng.normal(m, math.sqrt(v + mv)))
        out.append(_forecast(k, value, GaussianPredictive(mean=m, var=shrink * v), measurement_var=mv))
    return Forecasts(forecasts=out)


def _sampled_stream(seed: int) -> Forecasts:
    """Each predictive 100 draws of a Gaussian, the value one more draw of it, read exactly."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(FORECASTS):
        m, s = float(rng.normal()), float(rng.uniform(0.5, 2.0))
        draws = rng.normal(m, s, size=101)
        out.append(_forecast(k, float(draws[0]), DrawsPredictive(draws=draws[1:])))
    return Forecasts(forecasts=out)


def _inside(table: CalibrationTable) -> bool:
    return all(b.band_lo <= b.mass <= b.band_hi for b in table.bins)


def _calibrated_gaussian(seed: int) -> Forecasts:
    return _gaussian_stream(seed, shrink=1.0)


def _calibrated_binary(seed: int) -> Forecasts:
    return _binary(FORECASTS, seed=seed)


@pytest.mark.slow
@pytest.mark.parametrize("stream", [_calibrated_gaussian, _sampled_stream, _calibrated_binary],
                         ids=["gaussian", "sampled", "bernoulli"])
def test_a_calibrated_stream_s_pit_falls_inside_its_band(stream: Callable[[int], Forecasts]) -> None:
    spec = _spec(Pit(bins=BINS, level=LEVEL))
    inside = sum(_inside(take(stream(seed), spec)) for seed in range(SEEDS))
    assert inside >= SEEDS - 1


@pytest.mark.slow
def test_a_too_sure_stream_s_pit_is_u_shaped() -> None:
    spec = _spec(Pit(bins=BINS, level=LEVEL))
    u_shaped = 0
    for seed in range(SEEDS):
        bins = take(_gaussian_stream(seed, shrink=0.4), spec).bins
        middle = bins[BINS // 2 - 1:BINS // 2 + 1]
        u_shaped += (bins[0].mass > bins[0].band_hi and bins[-1].mass > bins[-1].band_hi
                     and all(b.mass < b.flat for b in middle))
    assert u_shaped >= SEEDS - 1
