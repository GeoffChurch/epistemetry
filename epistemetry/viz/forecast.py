"""Calibration views: each observation against the forecast that chose it
(docs/superpowers/specs/2026-11-08-calibration-views.md). numpy and the standard library only.

Not a slice: a slice reads one belief over units, and this figure reads one belief per observation, the one before it
arrived, which chose it. So the source (`ForecastSource`, which a consumer implements, or the plain `Forecasts`) gives
each observation with its forecast (`Forecast`): its place in arrival order, the batch (the decision that took it),
the value, the belief's predictive for it as an exact measurement (`ForecastPredictive`: `GaussianPredictive`), the
realized variance of the value's own error (a forecast from a partial learning curve its forecast variance, a finished
run 0; required), and its own attributes. The figure computes every standardized error itself,

    z = (value - mean) / sqrt(var + measurement_var),

and is never handed one: a recorded z cannot be redrawn on the value's scale, and one computed under another
denominator would be drawn as if it were this one. A forecast whose two variances are both 0 has no z, and is refused.

A spec (`Calibration`) names the x axis (`Arrival`, or `Along` an attribute through the slice's coordinates), the view
(`Standardized`: z, a shaded band at +-1 and dashed lines at +-2; `OnScale`: each value over its predictive interval at
a level, with its own error bar at the level, under a monotone display), the series, facets, filters, order and
references as the slice's, and the escalation rules drawn. `take` reads the table (`CalibrationTable`), and
`write_csv` writes it.

The rules are `epistemetry.design.escalate`'s, drawn from the rules themselves and never restated: `Surprise`'s lines
at +-bound, and each observation its own `met_reading` is met on marked; `CalibrationDrift`'s running root mean square
of the last `window` z's, computed as its `reading` computes it (so the two agree to the bit), drawn from the window's
first full point, its lines at 1 + too_sure and 1 - too_unsure, and each point its `met_reading` is met on marked. Per
panel, in arrival order: with facets, or a filter that drops a forecast, the curve is not the rule's reading, which
read every forecast in one stream, and the table says so. The curve is drawn only along `Arrival()`, since a window
over a covariate is not the rule's reading, and a rule only on `Standardized()`, since its lines are on z. Observations
chosen together are correlated (their z's share the belief that chose them), and the running rms reads them as
independent, as `CalibrationDrift` does; the table records each one's batch and the figure says so beside the curve.

`viz` imports `stats` alone (tests/test_layout.py), so the rules come through two Protocols here, `SurpriseRule` and
`DriftRule`, which escalate's `Surprise` and `CalibrationDrift` satisfy by their fields; `rules_of` sorts a spec's
rules by them once, and refuses any other rule by name (`DecisionChange`, `SettledFlip` and `RiskRise` read decisions
and risks, not z).
"""
from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.viz.slice import (Coordinate, Display, carry, check_cut, check_level, check_palette, keeps,
                                   number_text, series_order, sort_panels)

# ---------------------------------------------------------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------------------------------------------------------


@runtime_checkable
class ForecastPredictive(Protocol):
    """A belief's predictive for one observation as an exact measurement, before it arrived: its mean and variance
    (the latent's variance plus the measurement noise the belief models, not the reading's own error, which is the
    forecast's `measurement_var`), and how they were read, for the table."""

    @property
    def mean(self) -> float: ...

    @property
    def var(self) -> float: ...

    @property
    def read(self) -> str:
        """How the moments were read: exactly, for a Gaussian; a standardization by moments is otherwise an
        approximation, which the table names."""
        ...


@dataclass(frozen=True, kw_only=True)
class GaussianPredictive:
    """A Gaussian belief's predictive moments for an exact measurement: z is then N(0, 1) under a calibrated belief."""

    mean: float
    var: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and math.isfinite(self.var) and self.var >= 0.0):
            raise ValueError(f"a predictive's mean is finite and its variance finite and non-negative, got "
                             f"{self.mean}, {self.var}")

    @property
    def read(self) -> str:
        return "GaussianPredictive (exact moments)"


@dataclass(frozen=True, kw_only=True)
class Forecast:
    """One observation with the forecast that chose it: its place in arrival order (`order`, one per observation; a
    batch's are ordered as the ledger holds them), the decision that took it (`batch`), the `value` observed, the
    belief's `predictive` for it as an exact measurement, the realized variance of the value's own error
    (`measurement_var`: a value forecast from a partial learning curve its forecast variance, a finished run 0), and
    its own `attributes` (arm, judge, venue), for series, facets, filters and hover."""

    order: int
    batch: str
    value: float
    predictive: ForecastPredictive
    measurement_var: float
    attributes: Mapping[str, str]

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError(f"forecast {self.order}'s value is not finite: {self.value}")
        if not (math.isfinite(self.measurement_var) and self.measurement_var >= 0.0):
            raise ValueError(f"forecast {self.order}'s measurement variance is finite and non-negative, got "
                             f"{self.measurement_var}")
        if self.predictive.var + self.measurement_var <= 0.0:
            raise ValueError(f"forecast {self.order} has predictive variance 0 and measurement variance 0, so it has "
                             f"no standardized error: the belief was certain of a value read exactly")


@runtime_checkable
class ForecastSource(Protocol):
    """What a calibration view reads: every observation with the forecast that chose it."""

    @property
    def forecasts(self) -> Sequence[Forecast]: ...


@dataclass(frozen=True, kw_only=True)
class Forecasts:
    """A `ForecastSource` as plain data."""

    forecasts: Sequence[Forecast]


# ---------------------------------------------------------------------------------------------------------------------
# The rules, as the figure reads them
# ---------------------------------------------------------------------------------------------------------------------


@runtime_checkable
class SurpriseRule(Protocol):
    """What the figure reads of `epistemetry.design.escalate.Surprise`: its bound, drawn as lines at +-bound on z, and
    its own verdict on a reading `{"max_abs_z": |z|}`, one observation's."""

    @property
    def bound(self) -> float: ...

    def met_reading(self, r: Mapping[str, float | None]) -> bool: ...

    def record(self) -> dict[str, object]: ...


@runtime_checkable
class DriftRule(Protocol):
    """What the figure reads of `epistemetry.design.escalate.CalibrationDrift`: its window and its two tolerances,
    drawn as lines at 1 + too_sure and 1 - too_unsure, and its own verdict on a reading
    `{"rms_recent_z": rms, "n_recent": n}`, a running window's."""

    @property
    def window(self) -> int: ...

    @property
    def too_sure(self) -> float: ...

    @property
    def too_unsure(self) -> float: ...

    def met_reading(self, r: Mapping[str, float | None]) -> bool: ...

    def record(self) -> dict[str, object]: ...


@dataclass(frozen=True, kw_only=True)
class Rules:
    """A spec's rules sorted once by what they read: the `surprises` (each a bound on one z) and the `drift` (a
    running window of z's), at most one, or None."""

    surprises: tuple[SurpriseRule, ...]
    drift: DriftRule | None


def rules_of(rules: Sequence[object]) -> Rules:
    """`rules` sorted by what each reads, any other rule refused by name, a rule given twice refused, and a second
    drift refused (a figure draws one running rms: draw another window as its own figure)."""
    surprises: list[SurpriseRule] = []
    drifts: list[DriftRule] = []
    for rule in map(as_rule, rules):
        if isinstance(rule, SurpriseRule):
            surprises.append(rule)
        else:
            drifts.append(rule)
    every: list[SurpriseRule | DriftRule] = [*surprises, *drifts]
    records = [_record(r) for r in every]
    if len(set(records)) != len(records):
        raise ValueError(f"a rule is given twice: {records}")
    if len(drifts) > 1:
        raise ValueError(f"a figure draws one running rms, and {len(drifts)} CalibrationDrift rules are given: draw "
                         f"another window as its own figure")
    return Rules(surprises=tuple(surprises), drift=drifts[0] if drifts else None)


def as_rule(rule: object) -> SurpriseRule | DriftRule:
    """`rule` as a rule the figure draws, or refused by name."""
    if isinstance(rule, (SurpriseRule, DriftRule)):
        return rule
    raise TypeError(f"a calibration view draws the rules that read z, Surprise and CalibrationDrift; "
                    f"{type(rule).__name__} does not (DecisionChange, SettledFlip and RiskRise read decisions and "
                    f"risks)")


def _record(rule: SurpriseRule | DriftRule) -> str:
    """A rule's record as JSON, its keys sorted: how the table names it."""
    return json.dumps(rule.record(), sort_keys=True)


def _surprise_name(rule: SurpriseRule) -> str:
    return f"{type(rule).__name__}(bound={rule.bound:g})"


def _drift_name(rule: DriftRule) -> str:
    return f"{type(rule).__name__}(window={rule.window}, too_sure={rule.too_sure:g}, too_unsure={rule.too_unsure:g})"


# ---------------------------------------------------------------------------------------------------------------------
# The x axis and the view: Strategies
# ---------------------------------------------------------------------------------------------------------------------


class Position(NamedTuple):
    """Where a forecast sits on the x axis: its coordinate and the level it is read from, the tick's text."""

    x: float
    level: str


@runtime_checkable
class XAxis(Protocol):
    """Where each forecast sits along x."""

    @property
    def spelled(self) -> str:
        """`arrival`, or `<attribute>:<coordinate>`, as the verb's `--x` spells it."""
        ...

    @property
    def label(self) -> str:
        """The axis's label."""
        ...

    @property
    def attributes(self) -> tuple[str, ...]:
        """The attributes it reads, which every forecast kept must have."""
        ...

    def admit(self, rules: Rules) -> None:
        """Refuses rules it cannot carry."""
        ...

    def at(self, f: Forecast) -> Position: ...


@dataclass(frozen=True, kw_only=True)
class Arrival:
    """The arrival order: the axis a running window over the stream is the rule's reading along."""

    @property
    def spelled(self) -> str:
        return "arrival"

    @property
    def label(self) -> str:
        return "arrival order"

    @property
    def attributes(self) -> tuple[str, ...]:
        return ()

    def admit(self, rules: Rules) -> None:
        return None

    def at(self, f: Forecast) -> Position:
        return Position(x=float(f.order), level=str(f.order))


@dataclass(frozen=True, kw_only=True)
class Along:
    """An attribute through a slice coordinate (`Linear`, `Log2`): time, or a covariate. Along the predictive mean (an
    attribute holding it), the view tests the noise curve in aggregate: a wrong variance function shows as z's spread
    trending with the mean. A running window along it is not the rule's reading, so `CalibrationDrift` is refused."""

    coordinate: Coordinate

    @property
    def spelled(self) -> str:
        return self.coordinate.spelled

    @property
    def label(self) -> str:
        return self.coordinate.attribute

    @property
    def attributes(self) -> tuple[str, ...]:
        return (self.coordinate.attribute,)

    def admit(self, rules: Rules) -> None:
        if rules.drift is not None:
            raise ValueError(f"the running rms of {_drift_name(rules.drift)} is drawn along the arrival order only: "
                             f"a running window over {self.coordinate.attribute} is not the rule's reading")

    def at(self, f: Forecast) -> Position:
        level = f.attributes[self.coordinate.attribute]
        return Position(x=self.coordinate.at(level), level=level)


class Span(NamedTuple):
    """A shaded band's two ends."""

    lo: float
    hi: float


@dataclass(frozen=True, eq=False, kw_only=True)
class Shown(ByValue):
    """A view's reading of some forecasts, on its scale: the point drawn (`y`), the forecast's centre and its
    interval's ends, and the value's own error bar (NaN where there is none)."""

    y: Float[np.ndarray, "k"]
    centre: Float[np.ndarray, "k"]
    lo: Float[np.ndarray, "k"]
    hi: Float[np.ndarray, "k"]
    bar_lo: Float[np.ndarray, "k"]
    bar_hi: Float[np.ndarray, "k"]


@runtime_checkable
class View(Protocol):
    """What the y axis shows of each forecast."""

    @property
    def spelled(self) -> str:
        """`standardized`, or `on-scale:<level>`, as the verb's `--view` spells it."""
        ...

    @property
    def display_name(self) -> str:
        """The display transform's name, `none` for z."""
        ...

    @property
    def y_label(self) -> str: ...

    @property
    def band(self) -> Span | None:
        """A fixed shaded band, or None."""
        ...

    @property
    def dashed(self) -> tuple[float, ...]:
        """Fixed dashed lines."""
        ...

    def admit(self, rules: Rules) -> None:
        """Refuses rules it cannot carry."""
        ...

    def show(self, *, value: Float[np.ndarray, "k"], mean: Float[np.ndarray, "k"], var: Float[np.ndarray, "k"],
             measurement_var: Float[np.ndarray, "k"], z: Float[np.ndarray, "k"]) -> Shown: ...


@dataclass(frozen=True, kw_only=True)
class Standardized:
    """z on the y axis, a shaded band at +-1 and dashed lines at +-2: fixed reference lines, which change no number. A
    transform of z means nothing, so this view has none."""

    @property
    def spelled(self) -> str:
        return "standardized"

    @property
    def display_name(self) -> str:
        return "none"

    @property
    def y_label(self) -> str:
        return "z"

    @property
    def band(self) -> Span | None:
        return Span(lo=-1.0, hi=1.0)

    @property
    def dashed(self) -> tuple[float, ...]:
        return (-2.0, 2.0)

    def admit(self, rules: Rules) -> None:
        return None

    def show(self, *, value: Float[np.ndarray, "k"], mean: Float[np.ndarray, "k"], var: Float[np.ndarray, "k"],
             measurement_var: Float[np.ndarray, "k"], z: Float[np.ndarray, "k"]) -> Shown:
        none = np.full(z.shape, np.nan)
        return Shown(y=z, centre=np.zeros(z.shape), lo=none, hi=none, bar_lo=none, bar_hi=none)


@dataclass(frozen=True, kw_only=True)
class OnScale:
    """Each value as a point over its predictive interval at `level`, mean +- q sqrt(var), with its own error bar at
    the same level, value +- q sqrt(measurement_var) (none at 0), q the standard normal's quantile at (1 + level) / 2,
    under a monotone `display` (the slice's, refused unless monotone over the values it carries; a decreasing one swaps
    the ends). The centre on the display scale is the predictive's median, the transform of a Gaussian's mean. No rule
    is drawn on it: its lines are on z."""

    level: float
    display: Display

    def __post_init__(self) -> None:
        check_level(self.level)

    @property
    def spelled(self) -> str:
        return f"on-scale:{self.level:g}"

    @property
    def display_name(self) -> str:
        return self.display.name

    @property
    def y_label(self) -> str:
        return "value" if self.display.name == "identity" else self.display.name

    @property
    def band(self) -> Span | None:
        return None

    @property
    def dashed(self) -> tuple[float, ...]:
        return ()

    def admit(self, rules: Rules) -> None:
        if rules.surprises or rules.drift is not None:
            raise ValueError("a rule is drawn on z (view: standardized), and on-scale draws the values: its lines and "
                             "marks would mean nothing there")

    def show(self, *, value: Float[np.ndarray, "k"], mean: Float[np.ndarray, "k"], var: Float[np.ndarray, "k"],
             measurement_var: Float[np.ndarray, "k"], z: Float[np.ndarray, "k"]) -> Shown:
        q = NormalDist().inv_cdf((1 + self.level) / 2)
        half = q * np.sqrt(var)
        own = np.where(measurement_var > 0.0, q * np.sqrt(measurement_var), np.nan)
        (y, centre, lo, hi, bar_lo, bar_hi), decreasing = carry(
            self.display, [value, mean, mean - half, mean + half, value - own, value + own])
        if decreasing:
            lo, hi, bar_lo, bar_hi = hi, lo, bar_hi, bar_lo
        return Shown(y=y, centre=centre, lo=lo, hi=hi, bar_lo=bar_lo, bar_hi=bar_hi)


# ---------------------------------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------------------------------

#: The table's own columns, after one column per facet and the series.
_COLUMNS = ("kind", "order", "batch", "x", "level", "value", "mean", "var", "measurement_var", "z", "y", "centre", "lo",
            "hi", "bar_lo", "bar_hi", "window", "rms", "marks", "observation")


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """What a calibration figure draws: each forecast along `x`, coloured by its level of `series`, one panel per
    combination of the `facets`' levels, those `where` keeps (attribute to the levels kept), under the `view`; the
    series drawn, `order` (the palette's order; None as the slice's) and `references` (grey, outside the palette); and
    the escalation `rules` drawn, `Surprise` and `CalibrationDrift` (`rules_of`)."""

    x: XAxis
    series: str
    facets: tuple[str, ...]
    where: Mapping[str, tuple[str, ...]]
    order: tuple[str, ...] | None
    references: tuple[str, ...]
    view: View
    rules: tuple[SurpriseRule | DriftRule, ...]

    def __post_init__(self) -> None:
        check_cut(named=(*self.x.attributes, self.series, *self.facets), columns=_COLUMNS, order=self.order,
                  references=self.references)
        rules = rules_of(self.rules)
        self.view.admit(rules)
        self.x.admit(rules)


# ---------------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class ForecastRow(ByValue):
    """One observation: its panel, series level, place on x (and the level it is read from), arrival order and batch;
    its value, predictive mean and variance, measurement variance and z; on the view's scale the point drawn, the
    forecast's centre and interval ends, and the value's own error bar (NaN where there is none); its attributes as a
    label; and the surprise rules met on it (the drift rule's verdicts are the running rms's, `RunningRms.marked`).
    Compared by value, an absent number equal to an absent one (`ByValue`)."""

    facet: tuple[str, ...]
    series: str
    x: float
    level: str
    order: int
    batch: str
    value: float
    mean: float
    var: float
    measurement_var: float
    z: float
    y: float
    centre: float
    lo: float
    hi: float
    bar_lo: float
    bar_hi: float
    label: str
    marks: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class RunningRms:
    """The running root mean square of a panel's last `Drift.window` z's, ending at the observation of arrival `order`
    (its place on x), and whether the drift rule is met on it."""

    facet: tuple[str, ...]
    order: int
    x: float
    rms: float
    marked: bool


@dataclass(frozen=True, kw_only=True)
class Drift:
    """The running rms drawn: the rule as named, its window, its lines (1 + too_sure, 1 - too_unsure), and whether
    the curve is the rule's reading exactly (one panel holds every forecast of the source)."""

    rule: str
    window: int
    upper: float
    lower: float
    exact: bool


@dataclass(frozen=True, kw_only=True)
class Bound:
    """A line a surprise rule draws on z, and the rule as named."""

    at: float
    rule: str


@dataclass(frozen=True, eq=False, kw_only=True)
class CalibrationTable(ByValue):
    """A calibration view's numbers and what they are: the x axis as spelled and labelled, the attributes it was cut
    by, the panels in order, the series in palette order and the references; the view as spelled, its display and y
    label, its fixed band and dashed lines; how each predictive was read; each rule's record, the surprises' lines and
    the drift drawn (or None); and the rows (each observation by panel and arrival order; the running rms likewise).
    Compared by value (`ByValue`), so a table with absent ends equals itself."""

    x: str
    coordinate: str
    series: str
    facets: tuple[str, ...]
    panels: tuple[tuple[str, ...], ...]
    order: tuple[str, ...]
    references: tuple[str, ...]
    view: str
    display: str
    y_label: str
    band: Span | None
    dashed: tuple[float, ...]
    predictive: tuple[str, ...]
    rules: tuple[str, ...]
    bounds: tuple[Bound, ...]
    drift: Drift | None
    rows: tuple[ForecastRow, ...]
    running: tuple[RunningRms, ...]

    def __post_init__(self) -> None:
        check_palette(self.order)
        if set(self.order) & set(self.references):
            raise ValueError(f"a level is a series or a reference, not both: "
                             f"{sorted(set(self.order) & set(self.references))}")
        stray = sorted({r.series for r in self.rows} - {*self.order, *self.references})
        if stray:
            raise ValueError(f"rows of series the table does not draw: {stray}")
        if self.running and self.drift is None:
            raise ValueError("running rms rows without the drift rule they are the reading of")


def _attributes(f: Forecast, spec: Calibration) -> tuple[str, ...]:
    """The attributes a kept forecast must have and lacks."""
    return tuple(a for a in (spec.series, *spec.facets, *spec.x.attributes) if a not in f.attributes)


def running_rms(z: Float[np.ndarray, "k"], *, window: int) -> Float[np.ndarray, "k"]:
    """The root mean square of each window of `window` consecutive z's, ending at each z (NaN before the window is
    full), computed as `CalibrationDrift.reading` computes it, so the two agree to the bit."""
    out = np.full(z.shape, np.nan)
    for i in range(window - 1, len(z)):
        recent = z[i - window + 1:i + 1]
        out[i] = float(np.sqrt(np.mean(recent ** 2)))
    return out


def take(source: ForecastSource, spec: Calibration) -> CalibrationTable:
    """The calibration view's table: every forecast the spec keeps, standardized, shown by its view, and marked by
    its rules, panel by panel in arrival order."""
    rules = rules_of(spec.rules)
    forecasts = sorted(source.forecasts, key=lambda f: f.order)
    orders = [f.order for f in forecasts]
    if len(set(orders)) != len(orders):
        raise ValueError("two forecasts share a place in arrival order: observations that arrived together are "
                         "ordered within their batch as the ledger holds them")
    order = series_order((f.attributes[spec.series] for f in forecasts if spec.series in f.attributes),
                         series=spec.series, where=spec.where, order=spec.order, references=spec.references)
    drawn = {*order, *spec.references}
    kept = []
    for f in forecasts:
        if not keeps(f.attributes, spec.where):
            continue
        missing = _attributes(f, spec)
        if missing:
            raise ValueError(f"forecast {f.order} ({dict(f.attributes)}) has no level of {list(missing)}")
        if f.attributes[spec.series] in drawn:
            kept.append(f)
    if not kept:
        raise ValueError("the spec keeps no forecast of the source")

    value = np.array([f.value for f in kept], dtype=float)
    mean = np.array([f.predictive.mean for f in kept], dtype=float)
    var = np.array([f.predictive.var for f in kept], dtype=float)
    measurement_var = np.array([f.measurement_var for f in kept], dtype=float)
    z = (value - mean) / np.sqrt(var + measurement_var)
    shown = spec.view.show(value=value, mean=mean, var=var, measurement_var=measurement_var, z=z)

    facet = [tuple(f.attributes[a] for a in spec.facets) for f in kept]
    panels = sort_panels(facet, width=len(spec.facets))
    marks: list[list[str]] = [[] for _ in kept]
    for s in rules.surprises:
        name = _surprise_name(s)
        for i in range(len(kept)):
            if s.met_reading({"max_abs_z": float(abs(z[i]))}):
                marks[i].append(name)
    drift = None
    running = []
    if rules.drift is not None:
        d = rules.drift
        drift = Drift(rule=_drift_name(d), window=d.window, upper=1.0 + d.too_sure, lower=1.0 - d.too_unsure,
                      exact=len(panels) == 1 and len(kept) == len(forecasts))
        for p in panels:
            idx = np.array([i for i in range(len(kept)) if facet[i] == p])
            rms = running_rms(z[idx], window=d.window)
            for j in range(d.window - 1, len(idx)):
                i = int(idx[j])
                met = d.met_reading({"rms_recent_z": float(rms[j]), "n_recent": float(d.window)})
                running.append(RunningRms(facet=p, order=kept[i].order, x=spec.x.at(kept[i]).x, rms=float(rms[j]),
                                          marked=met))

    rank = {p: k for k, p in enumerate(panels)}
    rows = []
    for i in sorted(range(len(kept)), key=lambda i: (rank[facet[i]], kept[i].order)):
        f = kept[i]
        at = spec.x.at(f)
        rows.append(ForecastRow(
            facet=facet[i], series=f.attributes[spec.series], x=at.x, level=at.level, order=f.order, batch=f.batch,
            value=float(value[i]), mean=float(mean[i]), var=float(var[i]),
            measurement_var=float(measurement_var[i]), z=float(z[i]), y=float(shown.y[i]),
            centre=float(shown.centre[i]), lo=float(shown.lo[i]), hi=float(shown.hi[i]),
            bar_lo=float(shown.bar_lo[i]), bar_hi=float(shown.bar_hi[i]),
            label=", ".join(f"{a}={v}" for a, v in f.attributes.items()), marks=tuple(marks[i])))
    bounds = tuple(Bound(at=sign * s.bound, rule=_surprise_name(s)) for s in rules.surprises for sign in (-1.0, 1.0))
    every: list[SurpriseRule | DriftRule] = [*rules.surprises, *([rules.drift] if rules.drift is not None else [])]
    return CalibrationTable(
        x=spec.x.label, coordinate=spec.x.spelled, series=spec.series, facets=spec.facets, panels=panels, order=order,
        references=spec.references, view=spec.view.spelled, display=spec.view.display_name, y_label=spec.view.y_label,
        band=spec.view.band, dashed=spec.view.dashed,
        predictive=tuple(dict.fromkeys(f.predictive.read for f in kept)), rules=tuple(_record(r) for r in every),
        bounds=bounds, drift=drift, rows=tuple(rows),
        running=tuple(sorted(running, key=lambda r: (rank[r.facet], r.order))))


# ---------------------------------------------------------------------------------------------------------------------
# The table as CSV
# ---------------------------------------------------------------------------------------------------------------------

#: What the page says beside the running rms, and the CSV in its header.
CORRELATED = ("observations chosen together (one batch) share the belief that chose them, so their z's are "
              "correlated, and the running rms reads them as independent, as CalibrationDrift does")


def drift_note(drift: Drift) -> str:
    """What the running rms is: the rule's reading exactly, or per panel."""
    which = ("CalibrationDrift's reading exactly: one panel holds every forecast" if drift.exact else
             "per panel in arrival order, which is not CalibrationDrift's reading: the rule read every forecast in "
             "one stream")
    return f"running rms of the last {drift.window} z's, from the window's first full point; {which}"


def header(table: CalibrationTable) -> list[str]:
    """What the table's numbers are, one line each: the CSV's comment lines, and the HTML page's caption."""
    refs = f"; references: {', '.join(table.references)}" if table.references else ""
    out = [f"view: {table.view}",
           f"display: {table.display}" + ("" if table.display == "none" else
                                          " (the centre is the predictive mean carried through it)"),
           "z = (value - mean) / sqrt(var + measurement_var): the predictive's moments for an exact measurement, and "
           "the value's own realized error variance",
           f"predictive: {', '.join(table.predictive)}",
           f"x: {table.coordinate}",
           f"series: {table.series} (order: {', '.join(table.order)}{refs})",
           f"facets: {', '.join(table.facets) or 'none'}"]
    out += [f"rule: {r}" for r in table.rules]
    if table.drift is not None:
        out += [drift_note(table.drift), CORRELATED]
    return out


def rows(table: CalibrationTable) -> tuple[list[str], list[list[str]]]:
    """The table as text cells: its columns, then a row per observation and per running rms. What the CSV holds and
    the HTML page's table view shows, so the two cannot differ."""
    out = []
    for r in table.rows:
        out.append([*r.facet, r.series, "forecast", str(r.order), r.batch, repr(r.x), r.level, repr(r.value),
                    repr(r.mean), repr(r.var), repr(r.measurement_var), repr(r.z), number_text(r.y),
                    number_text(r.centre), number_text(r.lo), number_text(r.hi), number_text(r.bar_lo),
                    number_text(r.bar_hi), "", "", "; ".join(r.marks), r.label])
    window, rule = ("", "") if table.drift is None else (str(table.drift.window), table.drift.rule)
    for q in table.running:
        out.append([*q.facet, "", "running rms", str(q.order), "", repr(q.x), "", "", "", "", "", "", "", "", "", "",
                    "", "", window, repr(q.rms), rule if q.marked else "", ""])
    return [*table.facets, table.series, *_COLUMNS], out


def write_csv(table: CalibrationTable, path: Path) -> None:
    """The table, its header as `# ` comment lines first, then the rows (`rows`); numbers by their repr, so they read
    back exactly, and an absent number empty."""
    columns, body = rows(table)
    with open(path, "w", newline="") as f:
        for line in header(table):
            f.write(f"# {line}\n")
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(body)
