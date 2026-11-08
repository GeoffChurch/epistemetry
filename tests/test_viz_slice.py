"""The slice (`epistemetry.viz.slice`): a source's units, belief and observations, cut by a spec into one table of
lines with intervals and the observations as points. Checked on a synthetic `LinearGaussian` whose posterior moments
are known exactly, so every row's centre and ends are compared with the Gaussian's own."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
import scipy.stats

from epistemetry.stats.belief import LinearGaussian
from epistemetry.viz.slice import (IDENTITY, Credible, Display, Draws, Linear, Log2, Moments, Observation, Observed,
                                   Placed, Predictive, Slice, Source, SliceTable, take)
from epistemetry.viz.tabular import write_csv
from epistemetry.viz.readings import t_quantile

ARMS, SIZES, VENUES = ("b", "a"), ("1", "2", "4", "8"), ("p", "q")
UNITS = tuple({"arm": arm, "size": size, "venue": venue, "V": "5000"}
              for venue in VENUES for arm in ARMS for size in SIZES)
N = len(UNITS)
#: Each unit's noise variance: one more draw's.
NOISE = np.linspace(0.2, 0.5, N)
#: The units some observation names; the rest the model reads without one.
SEEN = (0, 1, 2, 5, 8, 9, 13, 14, 15)


def _belief() -> LinearGaussian:
    """Units with a correlated prior (one arm's sizes covary), read directly: a measurement of each unit, those of
    `SEEN` taken, each twice (two seeds)."""
    rng = np.random.default_rng(0)
    same_arm = np.array([[1.0 if (u["arm"], u["venue"]) == (v["arm"], v["venue"]) else 0.0 for v in UNITS]
                         for u in UNITS])
    prior_cov = 0.6 * same_arm + 0.3 * np.eye(N)
    seen = np.repeat(np.array(SEEN), 2)
    rows = np.eye(N)[seen]
    values = rng.normal(size=len(seen))
    return LinearGaussian(prior_mean=np.linspace(-1.0, 1.0, N), prior_cov=prior_cov, rows=rows, values=values,
                          noise_cov=np.diag(NOISE[seen]), present=np.ones(len(seen), dtype=bool),
                          predecessor=np.full(len(seen), -1))


def _source(*, belief: bool = True) -> Source:
    b = _belief()
    seen = np.repeat(np.array(SEEN), 2)
    observations = tuple(Observation(unit=int(u), value=float(v), attributes={"seed": str(i % 2)})
                         for i, (u, v) in enumerate(zip(seen, b.values, strict=True)))
    return Source(units=UNITS, belief=Moments(belief=b, rows=np.eye(N), noise=NOISE) if belief else None,
                  observations=observations)


def _slice(**over: object) -> Slice:
    fields: dict[str, object] = dict(x=Log2(attribute="size"), series="arm", facets=("venue",), where={},
                                     interval=Credible(level=0.9), display=IDENTITY, order=None, references=())
    fields.update(over)
    return Slice(**fields)  # type: ignore[arg-type]


def _unit_of(table: SliceTable, i: int) -> int:
    """The unit a line row reads, by its attributes."""
    line = table.lines[i]
    return next(k for k, u in enumerate(UNITS) if (u["venue"],) == line.facet and u["arm"] == line.series
                and u["size"] == line.level)


def test_credible_rows_are_the_posterior_moments() -> None:
    table = take(_source(), _slice())
    post = _belief().posterior()
    z = NormalDist().inv_cdf(0.95)
    assert len(table.lines) == N
    for i, line in enumerate(table.lines):
        u = _unit_of(table, i)
        sd = math.sqrt(post.cov[u, u])
        assert line.centre == pytest.approx(post.mean[u], rel=1e-12, abs=1e-12)
        assert line.lo == pytest.approx(post.mean[u] - z * sd, rel=1e-12, abs=1e-12)
        assert line.hi == pytest.approx(post.mean[u] + z * sd, rel=1e-12, abs=1e-12)
        assert line.x == math.log2(float(line.level))
    assert table.interval == "credible:0.9" and table.centre == "posterior median"


def test_predictive_adds_one_draws_noise_and_holds_the_credible_interval() -> None:
    credible = take(_source(), _slice())
    predictive = take(_source(), _slice(interval=Predictive(level=0.9)))
    post = _belief().posterior()
    z = NormalDist().inv_cdf(0.95)
    for i, (c, p) in enumerate(zip(credible.lines, predictive.lines, strict=True)):
        u = _unit_of(predictive, i)
        assert p.centre == c.centre
        assert p.hi - p.centre == pytest.approx(z * math.sqrt(post.cov[u, u] + NOISE[u]), rel=1e-12)
        assert p.lo < c.lo < c.hi < p.hi


def test_a_unit_no_observation_names_is_read_and_marked_unmeasured() -> None:
    table = take(_source(), _slice())
    post = _belief().posterior()
    unseen = [i for i in range(N) if _unit_of(table, i) not in SEEN]
    assert unseen
    for i in unseen:
        line = table.lines[i]
        assert not line.measured and math.isfinite(line.lo)
        assert line.centre == pytest.approx(post.mean[_unit_of(table, i)], rel=1e-12, abs=1e-12)
    assert all(table.lines[i].measured for i in range(N) if _unit_of(table, i) in SEEN)
    # Each observation is its own row, on its unit's cell.
    assert len(table.points) == 2 * len(SEEN)
    assert {p.label for p in table.points} == {"seed=0", "seed=1"}


def test_facets_and_filters_partition_the_units() -> None:
    table = take(_source(), _slice())
    assert table.panels == (("p",), ("q",))
    assert sorted(_unit_of(table, i) for i in range(len(table.lines))) == list(range(N))
    kept = take(_source(), _slice(where={"size": ("2", "8")}, facets=("venue",)))
    assert sorted((ln.facet, ln.series, ln.level) for ln in kept.lines) == sorted(
        ((u["venue"],), u["arm"], u["size"]) for u in UNITS if u["size"] in ("2", "8"))
    one = take(_source(), _slice(where={"venue": ("q",)}, facets=()))
    assert one.panels == ((),) and {ln.facet for ln in one.lines} == {()}
    assert len(one.lines) == N // 2


def test_a_cell_two_units_share_is_refused_naming_what_varies() -> None:
    with pytest.raises(ValueError, match="venue"):
        take(_source(), _slice(facets=()))


def test_series_order_and_colour_follow_the_level_not_the_rank() -> None:
    table = take(_source(), _slice())
    assert table.order == ("a", "b")                           # sorted when omitted
    assert [ln.series for ln in table.lines[:8]] == ["a"] * 4 + ["b"] * 4
    other = take(_source(), _slice(where={"size": ("1",)}, order=None))
    assert other.order == ("a", "b")                          # a filter on another attribute keeps the colours
    named = take(_source(), _slice(order=("b",), references=("a",)))
    assert named.order == ("b",) and named.references == ("a",)
    assert {ln.series for ln in named.lines} == {"a", "b"}


def test_more_than_eight_series_is_refused() -> None:
    units = tuple({"arm": f"arm{k}", "size": "1"} for k in range(9))
    source = Source(units=units, belief=None,
                    observations=tuple(Observation(unit=k, value=0.0, attributes={}) for k in range(9)))
    with pytest.raises(ValueError, match="facet or filter"):
        take(source, _slice(facets=(), interval=Observed(level=0.9)))
    with pytest.raises(ValueError, match="facet or filter"):
        _slice(order=tuple(f"arm{k}" for k in range(9)))
    # References are drawn outside the palette and do not count.
    assert len(take(source, _slice(facets=(), interval=Observed(level=0.9), references=("arm8",))).order) == 8


def _sin2(v: np.ndarray) -> np.ndarray:
    return np.asarray(100.0 * np.sin(v) ** 2)


def test_a_monotone_display_carries_the_ends() -> None:
    """The model's scale an arcsine square root, the reader's a percent: on [0, pi/2] the inverse is increasing."""
    rng = np.random.default_rng(3)
    units = tuple({"arm": "a", "size": s} for s in SIZES)
    obs = tuple(Observation(unit=k, value=float(v), attributes={}) for k in range(4) for v in 0.6 + 0.1 * rng.random(3))
    source = Source(units=units, belief=None, observations=obs)
    raw = take(source, _slice(facets=(), interval=Observed(level=0.9)))
    shown = take(source, _slice(facets=(), interval=Observed(level=0.9),
                                display=Display(name="percent", transform=_sin2)))
    for r, s in zip(raw.lines, shown.lines, strict=True):
        assert (s.centre, s.lo, s.hi) == pytest.approx(tuple(float(_sin2(np.array(v))) for v in (r.centre, r.lo, r.hi)),
                                                       rel=1e-14)
    assert shown.display == "percent"
    assert [p.value for p in shown.points] == pytest.approx([float(_sin2(np.array(p.value))) for p in raw.points],
                                                            rel=1e-14)
    # A decreasing transform carries an interval to an interval too, its ends swapped.
    flipped = take(source, _slice(facets=(), interval=Observed(level=0.9),
                                  display=Display(name="negated", transform=np.negative)))
    assert all(f.lo == -r.hi and f.hi == -r.lo for f, r in zip(flipped.lines, raw.lines, strict=True))


def test_a_non_monotone_display_is_refused() -> None:
    with pytest.raises(ValueError, match="monotone"):
        take(_source(), _slice(display=Display(name="square", transform=np.square)))


def test_observed_is_a_t_interval_over_the_units_observations() -> None:
    source = _source(belief=False)
    table = take(source, _slice(interval=Observed(level=0.9)))
    values = _belief().values
    for i, line in enumerate(table.lines):
        u = _unit_of(table, i)
        if u not in SEEN:
            assert math.isnan(line.centre) and line.note == "no observation" and not line.measured
            continue
        k = SEEN.index(u)
        pair = values[2 * k:2 * k + 2]
        half = scipy.stats.t.ppf(0.95, 1) * pair.std(ddof=1) / math.sqrt(2)
        assert line.centre == pytest.approx(pair.mean(), rel=1e-12)
        assert line.hi - line.centre == pytest.approx(half, rel=1e-10)
    assert table.centre == "mean of the observations"


def test_observed_with_one_observation_has_no_interval_and_says_so() -> None:
    source = Source(units=({"arm": "a", "size": "1"},), belief=None,
                    observations=(Observation(unit=0, value=0.25, attributes={"seed": "1"}),))
    line, = take(source, _slice(facets=(), interval=Observed(level=0.95))).lines
    assert line.centre == 0.25 and math.isnan(line.lo) and math.isnan(line.hi)
    assert line.note == "one observation: no interval"


@pytest.mark.parametrize("dof", [1, 2, 3, 7, 30, 400])
@pytest.mark.parametrize("p", [0.6, 0.9, 0.975, 0.995])
def test_t_quantile_is_scipys(dof: int, p: float) -> None:
    assert t_quantile(p, dof=dof) == pytest.approx(scipy.stats.t.ppf(p, dof), rel=1e-10)


def test_a_source_with_no_belief_has_no_credible_or_predictive_interval() -> None:
    for interval in (Credible(level=0.9), Predictive(level=0.9)):
        with pytest.raises(ValueError, match="no belief"):
            take(_source(belief=False), _slice(interval=interval))


def test_a_belief_read_by_draws_is_its_quantiles_and_its_seed_fixes_them() -> None:
    b = _belief()
    source = Source(units=UNITS, belief=Draws(belief=b, rows=np.eye(N), noise=NOISE, draws=40_000, seed=5),
                    observations=())
    exact = take(_source(), _slice(interval=Predictive(level=0.8)))
    drawn = take(source, _slice(interval=Predictive(level=0.8)))
    for e, d in zip(exact.lines, drawn.lines, strict=True):
        assert d.centre == pytest.approx(e.centre, abs=0.03)
        assert d.lo == pytest.approx(e.lo, abs=0.05) and d.hi == pytest.approx(e.hi, abs=0.05)
    assert take(source, _slice(interval=Predictive(level=0.8))) == drawn


def test_levels_and_interval_refusals() -> None:
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="level"):
            Credible(level=bad)
    with pytest.raises(ValueError, match="positive"):
        Log2(attribute="size").place([Placed(level="0", facet=(), series="", centre=math.nan)])
    four = [Placed(level="4", facet=(), series="", centre=math.nan)]
    assert Linear(attribute="size").place(four).at == {"4": 4.0} and Log2(attribute="size").place(four).at == {"4": 2.0}
    assert Log2(attribute="size").place(four).order is None
    with pytest.raises(ValueError, match="facet"):
        _slice(facets=("arm",))


def test_the_csv_holds_every_row_with_its_header(tmp_path: Path) -> None:
    table = take(_source(), _slice(display=Display(name="tenfold", transform=lambda v: 10.0 * v)))
    path = tmp_path / "t.csv"
    write_csv(table, path)
    text = path.read_text()
    assert "# interval: credible:0.9" in text and "# display: tenfold" in text and "posterior median" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    lines = [r for r in rows if r["kind"] == "line"]
    points = [r for r in rows if r["kind"] == "point"]
    assert len(lines) == N and len(points) == 2 * len(SEEN)
    for r, line in zip(lines, table.lines, strict=True):
        assert float(r["centre"]) == line.centre and float(r["lo"]) == line.lo and r["size"] == line.level
        assert r["venue"] == line.facet[0] and r["arm"] == line.series and r["measured"] == str(line.measured)
