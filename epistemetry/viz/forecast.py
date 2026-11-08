"""Calibration views: each observation against the forecast that chose it
(docs/superpowers/specs/2026-11-08-calibration-views.md; the PIT and binary forecasts,
docs/superpowers/specs/2026-11-08-categories-pit-and-grids.md §2). numpy and the standard library only.

Not a slice: a slice reads one belief over units, and this figure reads one belief per observation, the one before it
arrived, which chose it: prequential, each observation under the belief before it, never under the final posterior,
which saw it (a posterior predictive check is optimistic, and another question). So the source (`ForecastSource`,
which a consumer implements, or the plain `Forecasts`) gives each observation with its forecast (`Forecast`): its
place in arrival order, the batch (the decision that took it), the value, the belief's predictive for it as an exact
measurement (`ForecastPredictive`: `GaussianPredictive`, `DrawsPredictive` for a predictive given as draws,
`BernoulliPredictive` for a binary outcome), the realized variance of the value's own error (a forecast from a partial
learning curve its forecast variance, a finished run 0; required), and its own attributes. The figure computes every
standardized error itself,

    z = (value - mean) / sqrt(var + measurement_var),

and is never handed one: a recorded z cannot be redrawn on the value's scale, and one computed under another
denominator would be drawn as if it were this one. A forecast whose two variances are both 0 has no z, and is refused.
It computes each forecast's probability integral transform too, as the interval from its predictive's CDF just below
the value to the CDF at it, convolved with the reading's own error (`cdf_interval`).

A spec (`Calibration`) names the view (each carrying its own x: `Standardized`, z along x, a shaded band at +-1 and
dashed lines at +-2; `OnScale`, each value over its predictive interval at a level with its own error bar, under a
monotone display; `Pit`, the PIT's histogram with its binomial band; `Reliability`, binary forecasts' frequency in
groups of equal count against their mean probability, over the diagonal), the series, facets, filters, order and
references as the slice's, and the escalation rules drawn. `take` reads the table (`CalibrationTable`), and
`epistemetry.viz.tabular.write_csv` writes it.

The rules are `epistemetry.design.escalate`'s, drawn from the rules themselves and never restated: `Surprise`'s lines
at +-bound, and each observation its own `met_reading` is met on marked; `CalibrationDrift`'s running root mean square
of the last `window` z's, computed as its `reading` computes it (so the two agree to the bit), drawn from the window's
first full point, its lines at 1 + too_sure and 1 - too_unsure, and each point its `met_reading` is met on marked. Per
panel, in arrival order: with facets, or a filter that drops a forecast, the curve is not the rule's reading, which
read every forecast in one stream, and the table says so. The curve is drawn only along `Arrival()`, since a window
over a covariate is not the rule's reading, and a rule only on `Standardized`, since its lines are on z. Observations
chosen together are correlated (their z's share the belief that chose them), and the running rms, the PIT's band and
the reliability groups' intervals read them as independent; the table records each one's batch and the figure says
so beside them.

`viz` imports `stats` alone (tests/test_layout.py), so a rule is known by the nominal base it inherits from
`epistemetry.stats.checks`, under both parts: `BoundOnZ` (`Surprise`) or `DriftOfZ` (`CalibrationDrift`). `rules_of`
sorts a spec's rules by them once, and refuses any other rule by name, however its fields are named
(`DecisionChange`, `SettledFlip` and `RiskRise` read decisions and risks, not z).
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.stats.checks import BoundOnZ, DriftOfZ
from epistemetry.stats.records import Recordable
from epistemetry.viz.readings import (Scored, normal_cdf, pit_histogram, reliability, running_rms, score)
from epistemetry.viz.slice import (Coordinate, Display, Placed, carry, check_cut, check_level, check_palette, keeps,
                                   series_order, sort_panels)
from epistemetry.viz.tabular import Text, number_text

# ---------------------------------------------------------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------------------------------------------------------


class CdfInterval(NamedTuple):
    """A predictive's CDF just below a value (`lo`) and at it (`hi`): equal for a continuous predictive, the jump at
    the value for a discrete one."""

    lo: float
    hi: float


@runtime_checkable
class ForecastPredictive(Protocol):
    """A belief's predictive for one observation as an exact measurement, before it arrived: its mean and variance
    (the latent's variance plus the measurement noise the belief models, not the reading's own error, which is the
    forecast's `measurement_var`), how they were read, for the table, and its CDF at a value."""

    @property
    def mean(self) -> float: ...

    @property
    def var(self) -> float: ...

    @property
    def read(self) -> str:
        """How the moments were read: exactly, for a Gaussian; a standardization by moments is otherwise an
        approximation, which the table names."""
        ...

    def check(self, *, value: float, measurement_var: float) -> None:
        """Refuses an outcome this predictive cannot have (a binary one's value other than 0 or 1)."""
        ...

    def cdf_interval(self, *, value: float, measurement_var: float) -> CdfInterval:
        """The CDF just below `value` and at it, of the predictive convolved with the reading's own error, a Gaussian
        of variance `measurement_var`."""
        ...


@dataclass(frozen=True, kw_only=True)
class GaussianPredictive:
    """A Gaussian belief's predictive moments for an exact measurement: z is then N(0, 1) under a calibrated belief,
    and its PIT Phi(z)."""

    mean: float
    var: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and math.isfinite(self.var) and self.var >= 0.0):
            raise ValueError(f"a predictive's mean is finite and its variance finite and non-negative, got "
                             f"{self.mean}, {self.var}")

    @property
    def read(self) -> str:
        return "GaussianPredictive (exact moments)"

    def check(self, *, value: float, measurement_var: float) -> None:
        return None

    def cdf_interval(self, *, value: float, measurement_var: float) -> CdfInterval:
        u = NormalDist().cdf((value - self.mean) / math.sqrt(self.var + measurement_var))
        return CdfInterval(lo=u, hi=u)


@dataclass(frozen=True, eq=False, kw_only=True)
class DrawsPredictive(ByValue):
    """A predictive given as draws of an exact measurement (an urn's, a sampled posterior's). Its CDF is the mean over
    draws of Phi((value - draw) / sqrt(measurement_var)), and the draws' empirical CDF when the measurement is exact
    (just below the value the share of draws below it, at it the share at or below, so a value tied with draws spreads
    over the ties). Its mean and variance are the draws' own (the empirical distribution's), so z stays defined, read
    by moments of draws."""

    draws: Float[np.ndarray, "d"]

    def __post_init__(self) -> None:
        if self.draws.ndim != 1 or len(self.draws) < 2 or not np.all(np.isfinite(self.draws)):
            raise ValueError(f"a predictive's draws are at least two finite numbers, got shape {self.draws.shape}")

    @property
    def mean(self) -> float:
        return float(np.mean(self.draws))

    @property
    def var(self) -> float:
        return float(np.var(self.draws))

    @property
    def read(self) -> str:
        return "DrawsPredictive (z by moments of its draws, an approximation; the PIT exact)"

    def check(self, *, value: float, measurement_var: float) -> None:
        return None

    def cdf_interval(self, *, value: float, measurement_var: float) -> CdfInterval:
        if measurement_var > 0.0:
            u = float(np.mean(normal_cdf((value - self.draws) / math.sqrt(measurement_var))))
            return CdfInterval(lo=u, hi=u)
        return CdfInterval(lo=float(np.mean(self.draws < value)), hi=float(np.mean(self.draws <= value)))


@dataclass(frozen=True, kw_only=True)
class BernoulliPredictive:
    """P(value = 1) for a binary outcome (a pairwise verdict's, the first-named side winning): mean p, variance
    p(1 - p), so z is the Pearson residual. Its value is 0 or 1 and its measurement variance 0, since a verdict carries
    no error of its own beyond what p models; its CDF jumps at the outcome, [0, 1 - p] at 0 and [1 - p, 1] at 1."""

    p: float

    def __post_init__(self) -> None:
        if not 0.0 < self.p < 1.0:
            raise ValueError(f"a binary forecast's p is in (0, 1), got {self.p}: a certain forecast has no z")

    @property
    def mean(self) -> float:
        return self.p

    @property
    def var(self) -> float:
        return self.p * (1.0 - self.p)

    @property
    def read(self) -> str:
        return "BernoulliPredictive (a binary outcome's probability)"

    def check(self, *, value: float, measurement_var: float) -> None:
        if value not in (0.0, 1.0):
            raise ValueError(f"a binary forecast's value is 0 or 1, got {value}")
        if measurement_var != 0.0:
            raise ValueError(f"a binary forecast's measurement variance is 0 (a verdict has no error of its own "
                             f"beyond what p models), got {measurement_var}")

    def cdf_interval(self, *, value: float, measurement_var: float) -> CdfInterval:
        return CdfInterval(lo=0.0, hi=1.0 - self.p) if value == 0.0 else CdfInterval(lo=1.0 - self.p, hi=1.0)


@dataclass(frozen=True, kw_only=True)
class Forecast:
    """One observation with the forecast that chose it: its place in arrival order (`order`, one per observation; a
    batch's are ordered as the ledger holds them), the decision that took it (`batch`), the `value` observed, the
    belief's `predictive` for it as an exact measurement, under the belief before it arrived (prequential), the
    realized variance of the value's own error (`measurement_var`: a value forecast from a partial learning curve its
    forecast variance, a finished run 0), and its own `attributes` (arm, judge, venue), for series, facets, filters
    and hover."""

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
        self.predictive.check(value=self.value, measurement_var=self.measurement_var)
        if self.predictive.var + self.measurement_var <= 0.0:
            raise ValueError(f"forecast {self.order} has predictive variance 0 and measurement variance 0, so it has "
                             f"no standardized error: the belief was certain of a value read exactly")


@runtime_checkable
class ForecastSource(Protocol):
    """What a calibration view reads: every observation with the forecast that chose it, under the belief before it
    arrived (prequential), not under a posterior that saw it."""

    @property
    def forecasts(self) -> Sequence[Forecast]: ...


@dataclass(frozen=True, kw_only=True)
class Forecasts:
    """A `ForecastSource` as plain data."""

    forecasts: Sequence[Forecast]


# ---------------------------------------------------------------------------------------------------------------------
# The rules, as the figure reads them
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Rules:
    """A spec's rules sorted once by what they read: the `surprises` (each a bound on one z) and the `drift` (a
    running window of z's), at most one, or None."""

    surprises: tuple[BoundOnZ, ...]
    drift: DriftOfZ | None


def rules_of(rules: Sequence[object]) -> Rules:
    """`rules` sorted by what each reads, any other rule refused by name, a rule given twice refused, and a second
    drift refused (a figure draws one running rms: draw another window as its own figure)."""
    surprises: list[BoundOnZ] = []
    drifts: list[DriftOfZ] = []
    for rule in map(as_rule, rules):
        if isinstance(rule, BoundOnZ):
            surprises.append(rule)
        else:
            drifts.append(rule)
    every: list[BoundOnZ | DriftOfZ] = [*surprises, *drifts]
    records = [_record(r) for r in every]
    if len(set(records)) != len(records):
        raise ValueError(f"a rule is given twice: {records}")
    if len(drifts) > 1:
        raise ValueError(f"a figure draws one running rms, and {len(drifts)} CalibrationDrift rules are given: draw "
                         f"another window as its own figure")
    return Rules(surprises=tuple(surprises), drift=drifts[0] if drifts else None)


def as_rule(rule: object) -> BoundOnZ | DriftOfZ:
    """`rule` as a rule the figure draws, one that declares it reads z by inheriting `BoundOnZ` or `DriftOfZ`
    (`epistemetry.stats.checks`), or refused by name: a rule merely holding a `bound` or a `window` is not one."""
    if isinstance(rule, (BoundOnZ, DriftOfZ)):
        return rule
    raise TypeError(f"a calibration view draws the rules that read z, a BoundOnZ (Surprise) or a DriftOfZ "
                    f"(CalibrationDrift); {type(rule).__name__} is neither (DecisionChange, SettledFlip and RiskRise "
                    f"read decisions and risks)")


def _record(rule: BoundOnZ | DriftOfZ) -> str:
    """A rule's record as JSON, its keys sorted: how the table names it, so a rule drawn is `Recordable`."""
    if not isinstance(rule, Recordable):
        raise TypeError(f"{type(rule).__name__} is not recordable, and the table names each rule it draws by its "
                        f"record")
    return json.dumps(rule.record(), sort_keys=True)


def _surprise_name(rule: BoundOnZ) -> str:
    return f"{type(rule).__name__}(bound={rule.bound:g})"


def _drift_name(rule: DriftOfZ) -> str:
    return f"{type(rule).__name__}(window={rule.window}, too_sure={rule.too_sure:g}, too_unsure={rule.too_unsure:g})"


# ---------------------------------------------------------------------------------------------------------------------
# The x axis: a Strategy, carried by the views that draw each forecast along x
# ---------------------------------------------------------------------------------------------------------------------


class Position(NamedTuple):
    """Where a forecast sits on the x axis: its coordinate and the level it is read from, the tick's text."""

    x: float
    level: str


#: A forecast a view does not draw along x.
NOWHERE = Position(x=math.nan, level="")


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

    def place(self, forecasts: Sequence[Forecast]) -> tuple[Position, ...]: ...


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

    def place(self, forecasts: Sequence[Forecast]) -> tuple[Position, ...]:
        return tuple(Position(x=float(f.order), level=str(f.order)) for f in forecasts)


@dataclass(frozen=True, kw_only=True)
class Along:
    """An attribute through a slice coordinate (`Linear`, `Log2`, `Ordinal`, `Nominal`): time, or a covariate. Along
    the predictive mean (an attribute holding it), the view tests the noise curve in aggregate: a wrong variance
    function shows as z's spread trending with the mean. A running window along it is not the rule's reading, so
    `CalibrationDrift` is refused."""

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

    def place(self, forecasts: Sequence[Forecast]) -> tuple[Position, ...]:
        levels = [f.attributes[self.coordinate.attribute] for f in forecasts]
        placement = self.coordinate.place([Placed(level=level, facet=(), series="", centre=math.nan)
                                           for level in levels])
        return tuple(Position(x=placement.at[level], level=level) for level in levels)


# ---------------------------------------------------------------------------------------------------------------------
# The views: a Strategy, each with its own x
# ---------------------------------------------------------------------------------------------------------------------


class Span(NamedTuple):
    """A shaded band's two ends."""

    lo: float
    hi: float


@dataclass(frozen=True, eq=False, kw_only=True)
class Shown(ByValue):
    """A view's reading of some forecasts, on its scale: the point drawn (`y`), the forecast's centre and its
    interval's ends, and the value's own error bar (NaN where there is none, every one for a view that draws no
    point per forecast)."""

    y: Float[np.ndarray, "k"]
    centre: Float[np.ndarray, "k"]
    lo: Float[np.ndarray, "k"]
    hi: Float[np.ndarray, "k"]
    bar_lo: Float[np.ndarray, "k"]
    bar_hi: Float[np.ndarray, "k"]


class Group(NamedTuple):
    """The kept forecasts one series draws in one panel, by their places among the kept (in arrival order)."""

    facet: tuple[str, ...]
    series: str
    members: np.ndarray


@dataclass(frozen=True, kw_only=True)
class PitBin:
    """One bin of a series' PIT histogram in a panel: its edges, the series' forecasts there (`forecasts`), the mass
    the bin holds (fractional where a forecast's PIT interval has width), the flat height forecasts / bins, and the
    binomial band's ends at the view's level."""

    facet: tuple[str, ...]
    series: str
    bin: int
    lo: float
    hi: float
    forecasts: int
    mass: float
    flat: float
    band_lo: float
    band_hi: float


@dataclass(frozen=True, kw_only=True)
class ReliabilityGroup:
    """One group of equal count of a series' binary forecasts in a panel, by p: its edges (the least and greatest p),
    its forecasts and how many came out 1 (`ones`), its mean p, its observed frequency, and the frequency's Jeffreys
    interval at the view's level."""

    facet: tuple[str, ...]
    series: str
    bin: int
    lo: float
    hi: float
    forecasts: int
    ones: int
    mean_p: float
    frequency: float
    band_lo: float
    band_hi: float


@dataclass(frozen=True, kw_only=True)
class Viewed:
    """A view's reading of the kept forecasts: each one's place on x (`NOWHERE` when the view draws none along x) and
    what it shows of it, and the histogram's bins or the reliability groups (empty when the view draws neither)."""

    positions: tuple[Position, ...]
    shown: Shown
    bins: tuple[PitBin, ...]
    groups: tuple[ReliabilityGroup, ...]


@runtime_checkable
class View(Protocol):
    """What a calibration figure shows of each forecast, along its own x."""

    @property
    def spelled(self) -> str:
        """`standardized`, `on-scale:<level>`, `pit:<bins>:<level>` or `reliability:<bins>:<level>`, as the verb's
        `--view` spells it."""
        ...

    @property
    def display_name(self) -> str:
        """The display transform's name, `none` for a view with none."""
        ...

    @property
    def x_label(self) -> str: ...

    @property
    def coordinate(self) -> str:
        """Its x as spelled."""
        ...

    @property
    def y_label(self) -> str: ...

    @property
    def attributes(self) -> tuple[str, ...]:
        """The attributes its x reads, which every forecast kept must have."""
        ...

    @property
    def band(self) -> Span | None:
        """A fixed shaded band, or None."""
        ...

    @property
    def dashed(self) -> tuple[float, ...]:
        """Fixed dashed lines."""
        ...

    @property
    def diagonal(self) -> bool:
        """Whether the line y = x is drawn."""
        ...

    @property
    def notes(self) -> tuple[str, ...]:
        """What the table says of what the view reads as independent."""
        ...

    def admit(self, rules: Rules) -> None:
        """Refuses rules it cannot carry."""
        ...

    def admit_forecast(self, f: Forecast) -> None:
        """Refuses a forecast it cannot draw."""
        ...

    def view(self, *, kept: Sequence[Forecast], scored: Scored, groups: Sequence[Group]) -> Viewed: ...


def _no_points(k: int) -> Shown:
    none = np.full(k, np.nan)
    return Shown(y=none, centre=none, lo=none, hi=none, bar_lo=none, bar_hi=none)


def _on_z_only(rules: Rules, spelled: str) -> None:
    if rules.surprises or rules.drift is not None:
        raise ValueError(f"a rule is drawn on z (view: standardized), and {spelled} draws no z: its lines and marks "
                         f"would mean nothing there")


def _not_binary(f: Forecast, spelled: str) -> None:
    if isinstance(f.predictive, BernoulliPredictive):
        raise ValueError(f"forecast {f.order} is binary (BernoulliPredictive), and {spelled} draws a value against "
                         f"its interval: a binary outcome's z is a Pearson residual on two curves, and an interval of "
                         f"0 and 1 says nothing; draw it with pit or reliability")


#: What the table says beside the views that group forecasts, which read them as independent.
BATCHED = ("observations chosen together (one batch) share the belief that chose them, so their forecasts' errors are "
           "correlated, and the band and intervals read them as independent")


@dataclass(frozen=True, kw_only=True)
class Standardized:
    """z along `x`, a shaded band at +-1 and dashed lines at +-2: fixed reference lines, which change no number. A
    transform of z means nothing, so this view has none."""

    x: XAxis

    @property
    def spelled(self) -> str:
        return "standardized"

    @property
    def display_name(self) -> str:
        return "none"

    @property
    def x_label(self) -> str:
        return self.x.label

    @property
    def coordinate(self) -> str:
        return self.x.spelled

    @property
    def y_label(self) -> str:
        return "z"

    @property
    def attributes(self) -> tuple[str, ...]:
        return self.x.attributes

    @property
    def band(self) -> Span | None:
        return Span(lo=-1.0, hi=1.0)

    @property
    def dashed(self) -> tuple[float, ...]:
        return (-2.0, 2.0)

    @property
    def diagonal(self) -> bool:
        return False

    @property
    def notes(self) -> tuple[str, ...]:
        return ()

    def admit(self, rules: Rules) -> None:
        self.x.admit(rules)

    def admit_forecast(self, f: Forecast) -> None:
        _not_binary(f, self.spelled)

    def view(self, *, kept: Sequence[Forecast], scored: Scored, groups: Sequence[Group]) -> Viewed:
        z = scored.z
        none = np.full(z.shape, np.nan)
        return Viewed(positions=self.x.place(kept),
                      shown=Shown(y=z, centre=np.zeros(z.shape), lo=none, hi=none, bar_lo=none, bar_hi=none),
                      bins=(), groups=())


@dataclass(frozen=True, kw_only=True)
class OnScale:
    """Each value along `x` as a point over its predictive interval at `level`, mean +- q sqrt(var), with its own error
    bar at the same level, value +- q sqrt(measurement_var) (none at 0), q the standard normal's quantile at (1 +
    level) / 2, under a monotone `display` (the slice's, refused unless monotone over the values it carries; a
    decreasing one swaps the ends). The centre on the display scale is the predictive's median, the transform of a
    Gaussian's mean. No rule is drawn on it: its lines are on z."""

    x: XAxis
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
    def x_label(self) -> str:
        return self.x.label

    @property
    def coordinate(self) -> str:
        return self.x.spelled

    @property
    def y_label(self) -> str:
        return "value" if self.display.name == "identity" else self.display.name

    @property
    def attributes(self) -> tuple[str, ...]:
        return self.x.attributes

    @property
    def band(self) -> Span | None:
        return None

    @property
    def dashed(self) -> tuple[float, ...]:
        return ()

    @property
    def diagonal(self) -> bool:
        return False

    @property
    def notes(self) -> tuple[str, ...]:
        return ()

    def admit(self, rules: Rules) -> None:
        _on_z_only(rules, self.spelled)

    def admit_forecast(self, f: Forecast) -> None:
        _not_binary(f, self.spelled)

    def view(self, *, kept: Sequence[Forecast], scored: Scored, groups: Sequence[Group]) -> Viewed:
        q = NormalDist().inv_cdf((1 + self.level) / 2)
        value, mean = scored.value, scored.mean
        half = q * np.sqrt(scored.var)
        own = np.where(scored.measurement_var > 0.0, q * np.sqrt(scored.measurement_var), np.nan)
        (y, centre, lo, hi, bar_lo, bar_hi), decreasing = carry(
            self.display, [value, mean, mean - half, mean + half, value - own, value + own])
        if decreasing:
            lo, hi, bar_lo, bar_hi = hi, lo, bar_hi, bar_lo
        return Viewed(positions=self.x.place(kept),
                      shown=Shown(y=y, centre=centre, lo=lo, hi=hi, bar_lo=bar_lo, bar_hi=bar_hi), bins=(), groups=())


def _check_bins(bins: int, level: float) -> None:
    if bins < 1:
        raise ValueError(f"a view's bins are at least 1, got {bins}")
    check_level(level)


@dataclass(frozen=True, kw_only=True)
class Pit:
    """The histogram of each forecast's probability integral transform over `bins` equal bins of [0, 1], one per
    series per panel: flat when the forecasts are calibrated, U-shaped when too sure, humped when too unsure, sloped
    when biased. A forecast whose PIT interval has width (a binary one) spreads its unit mass uniformly over it (the
    nonrandomized PIT), so the histogram needs no seed. A band at `level` around the flat height, each bin's count
    binomial in the series' forecasts. Any predictive with a CDF; no rule (its lines are on z)."""

    bins: int
    level: float

    def __post_init__(self) -> None:
        _check_bins(self.bins, self.level)

    @property
    def spelled(self) -> str:
        return f"pit:{self.bins}:{self.level:g}"

    @property
    def display_name(self) -> str:
        return "none"

    @property
    def x_label(self) -> str:
        return "probability integral transform"

    @property
    def coordinate(self) -> str:
        return "pit"

    @property
    def y_label(self) -> str:
        return "forecasts"

    @property
    def attributes(self) -> tuple[str, ...]:
        return ()

    @property
    def band(self) -> Span | None:
        return None

    @property
    def dashed(self) -> tuple[float, ...]:
        return ()

    @property
    def diagonal(self) -> bool:
        return False

    @property
    def notes(self) -> tuple[str, ...]:
        return (BATCHED,)

    def admit(self, rules: Rules) -> None:
        _on_z_only(rules, self.spelled)

    def admit_forecast(self, f: Forecast) -> None:
        return None

    def view(self, *, kept: Sequence[Forecast], scored: Scored, groups: Sequence[Group]) -> Viewed:
        bins = []
        for g in groups:
            h = pit_histogram(scored.pit_lo[g.members], scored.pit_hi[g.members], bins=self.bins, level=self.level)
            n = len(g.members)
            for b in range(self.bins):
                bins.append(PitBin(facet=g.facet, series=g.series, bin=b + 1, lo=b / self.bins,
                                   hi=(b + 1) / self.bins, forecasts=n, mass=float(h.summary[b]), flat=n / self.bins,
                                   band_lo=float(h.lo[b]), band_hi=float(h.hi[b])))
        return Viewed(positions=(NOWHERE,) * len(kept), shown=_no_points(len(kept)), bins=tuple(bins), groups=())


@dataclass(frozen=True, kw_only=True)
class Reliability:
    """Binary forecasts only (`BernoulliPredictive`): each series' forecasts in a panel in `bins` groups of equal count
    by p (so no group is empty and each bar is about as wide), each group's mean p against its observed frequency,
    the frequency's Jeffreys interval at `level` (the Beta(k + 1/2, n - k + 1/2) quantiles) as its bar, over the
    diagonal. The table records each group's edges. No rule (its lines are on z)."""

    bins: int
    level: float

    def __post_init__(self) -> None:
        _check_bins(self.bins, self.level)

    @property
    def spelled(self) -> str:
        return f"reliability:{self.bins}:{self.level:g}"

    @property
    def display_name(self) -> str:
        return "none"

    @property
    def x_label(self) -> str:
        return "forecast probability"

    @property
    def coordinate(self) -> str:
        return "p"

    @property
    def y_label(self) -> str:
        return "observed frequency"

    @property
    def attributes(self) -> tuple[str, ...]:
        return ()

    @property
    def band(self) -> Span | None:
        return None

    @property
    def dashed(self) -> tuple[float, ...]:
        return ()

    @property
    def diagonal(self) -> bool:
        return True

    @property
    def notes(self) -> tuple[str, ...]:
        return (BATCHED,)

    def admit(self, rules: Rules) -> None:
        _on_z_only(rules, self.spelled)

    def admit_forecast(self, f: Forecast) -> None:
        if not isinstance(f.predictive, BernoulliPredictive):
            raise ValueError(f"{self.spelled} reads binary forecasts, and forecast {f.order}'s predictive is "
                             f"{type(f.predictive).__name__}: draw it with pit, standardized or on-scale")

    def view(self, *, kept: Sequence[Forecast], scored: Scored, groups: Sequence[Group]) -> Viewed:
        out = []
        for g in groups:
            p, value = scored.mean[g.members], scored.value[g.members]
            if len(p) < self.bins:
                raise ValueError(f"{self.spelled} puts each series' forecasts in {self.bins} groups of equal count, "
                                 f"and series {g.series} has {len(p)} in panel {list(g.facet)}")
            read = reliability(p, value, groups=self.bins, level=self.level)
            grouped = read.grouped
            for b, idx in enumerate(read.members):
                out.append(ReliabilityGroup(facet=g.facet, series=g.series, bin=b + 1, lo=float(p[idx].min()),
                                            hi=float(p[idx].max()), forecasts=len(idx), ones=int(value[idx].sum()),
                                            mean_p=float(p[idx].mean()), frequency=float(grouped.summary[b]),
                                            band_lo=float(grouped.lo[b]), band_hi=float(grouped.hi[b])))
        return Viewed(positions=(NOWHERE,) * len(kept), shown=_no_points(len(kept)), bins=(), groups=tuple(out))


# ---------------------------------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------------------------------

#: The table's own columns, after one column per facet and the series.
_COLUMNS = ("kind", "order", "batch", "x", "level", "value", "mean", "var", "measurement_var", "z", "pit_lo", "pit_hi",
            "y", "centre", "lo", "hi", "bar_lo", "bar_hi", "window", "rms", "bin", "bin_lo", "bin_hi", "forecasts",
            "mass", "ones", "mean_p", "frequency", "flat", "band_lo", "band_hi", "marks", "observation")


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """What a calibration figure draws: each forecast coloured by its level of `series`, one panel per combination of
    the `facets`' levels, those `where` keeps (attribute to the levels kept), under the `view` (with its own x); the
    series drawn, `order` (the palette's order; None as the slice's) and `references` (grey, outside the palette); and
    the escalation `rules` drawn, `Surprise` and `CalibrationDrift` (`rules_of`)."""

    series: str
    facets: tuple[str, ...]
    where: Mapping[str, tuple[str, ...]]
    order: tuple[str, ...] | None
    references: tuple[str, ...]
    view: View
    rules: tuple[BoundOnZ | DriftOfZ, ...]

    def __post_init__(self) -> None:
        check_cut(named=(*self.view.attributes, self.series, *self.facets), columns=_COLUMNS, order=self.order,
                  references=self.references)
        self.view.admit(rules_of(self.rules))


# ---------------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class ForecastRow(ByValue):
    """One observation: its panel, series level, place on x (and the level it is read from; NaN and empty for a view
    that draws none along x), arrival order and batch; its value, predictive mean and variance, measurement variance,
    z and PIT interval; on the view's scale the point drawn, the forecast's centre and interval ends, and the value's
    own error bar (NaN where there is none); its attributes as a label; and the surprise rules met on it (the drift
    rule's verdicts are the running rms's, `RunningRms.marked`). Compared by value, an absent number equal to an
    absent one (`ByValue`)."""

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
    pit_lo: float
    pit_hi: float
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


#: What the page says beside the running rms, and the CSV in its header.
CORRELATED = ("observations chosen together (one batch) share the belief that chose them, so their z's are "
              "correlated, and the running rms reads them as independent, as CalibrationDrift does")


def drift_note(drift: Drift) -> str:
    """What the running rms is: the rule's reading exactly, or per panel."""
    which = ("CalibrationDrift's reading exactly: one panel holds every forecast" if drift.exact else
             "per panel in arrival order, which is not CalibrationDrift's reading: the rule read every forecast in "
             "one stream")
    return f"running rms of the last {drift.window} z's, from the window's first full point; {which}"


@dataclass(frozen=True, eq=False, kw_only=True)
class CalibrationTable(ByValue):
    """A calibration view's numbers and what they are: the x axis as labelled and spelled, the attributes it was cut
    by, the panels in order, the series in palette order and the references; the view as spelled, its display and y
    label, its fixed band, dashed lines and diagonal, and its notes; how each predictive was read; each rule's record,
    the surprises' lines and the drift drawn (or None); and the rows (each observation by panel and arrival order; the
    running rms likewise; the PIT's bins and the reliability groups by panel, series and bin). Compared by value
    (`ByValue`), so a table with absent ends equals itself."""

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
    diagonal: bool
    notes: tuple[str, ...]
    predictive: tuple[str, ...]
    rules: tuple[str, ...]
    bounds: tuple[Bound, ...]
    drift: Drift | None
    rows: tuple[ForecastRow, ...]
    running: tuple[RunningRms, ...]
    bins: tuple[PitBin, ...]
    groups: tuple[ReliabilityGroup, ...]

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

    def header(self) -> tuple[str, ...]:
        """What the table's numbers are, one line each: the CSV's comment lines, and the HTML page's caption."""
        refs = f"; references: {', '.join(self.references)}" if self.references else ""
        out = [f"view: {self.view}",
               f"display: {self.display}" + ("" if self.display == "none" else
                                             " (the centre is the predictive mean carried through it)"),
               "z = (value - mean) / sqrt(var + measurement_var): the predictive's moments for an exact measurement, "
               "and the value's own realized error variance; [pit_lo, pit_hi]: the predictive's CDF just below the "
               "value and at it, convolved with that error",
               f"predictive: {', '.join(self.predictive)}",
               f"x: {self.coordinate}",
               f"series: {self.series} (order: {', '.join(self.order)}{refs})",
               f"facets: {', '.join(self.facets) or 'none'}"]
        out += [f"rule: {r}" for r in self.rules]
        if self.drift is not None:
            out += [drift_note(self.drift), CORRELATED]
        out += list(self.notes)
        return tuple(out)

    def text(self) -> Text:
        """The table as text cells: its columns, then a row per observation, per running rms, per bin and per group.
        What the CSV holds and the HTML page's table view shows, so the two cannot differ."""
        blank = {c: "" for c in _COLUMNS}
        out: list[tuple[dict[str, str], tuple[str, ...], str]] = []
        for r in self.rows:
            out.append(({**blank, "kind": "forecast", "order": str(r.order), "batch": r.batch, "x": number_text(r.x),
                        "level": r.level, "value": repr(r.value), "mean": repr(r.mean), "var": repr(r.var),
                        "measurement_var": repr(r.measurement_var), "z": repr(r.z), "pit_lo": repr(r.pit_lo),
                        "pit_hi": repr(r.pit_hi), "y": number_text(r.y), "centre": number_text(r.centre),
                        "lo": number_text(r.lo), "hi": number_text(r.hi), "bar_lo": number_text(r.bar_lo),
                        "bar_hi": number_text(r.bar_hi), "marks": "; ".join(r.marks), "observation": r.label},
                        r.facet, r.series))
        window, rule = ("", "") if self.drift is None else (str(self.drift.window), self.drift.rule)
        for q in self.running:
            out.append(({**blank, "kind": "running rms", "order": str(q.order), "x": repr(q.x), "window": window,
                        "rms": repr(q.rms), "marks": rule if q.marked else ""}, q.facet, ""))
        for b in self.bins:
            out.append(({**blank, "kind": "pit bin", "bin": str(b.bin), "bin_lo": repr(b.lo), "bin_hi": repr(b.hi),
                        "forecasts": str(b.forecasts), "mass": repr(b.mass), "flat": repr(b.flat),
                        "band_lo": repr(b.band_lo), "band_hi": repr(b.band_hi)}, b.facet, b.series))
        for g in self.groups:
            out.append(({**blank, "kind": "reliability group", "bin": str(g.bin), "bin_lo": repr(g.lo),
                        "bin_hi": repr(g.hi), "forecasts": str(g.forecasts), "ones": str(g.ones),
                        "mean_p": repr(g.mean_p), "frequency": repr(g.frequency), "band_lo": repr(g.band_lo),
                        "band_hi": repr(g.band_hi)}, g.facet, g.series))
        return Text(columns=(*self.facets, self.series, *_COLUMNS),
                    rows=tuple((*facet, series, *(cells[c] for c in _COLUMNS)) for cells, facet, series in out))


# ---------------------------------------------------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------------------------------------------------


def _attributes(f: Forecast, spec: Calibration) -> tuple[str, ...]:
    """The attributes a kept forecast must have and lacks."""
    return tuple(a for a in (spec.series, *spec.facets, *spec.view.attributes) if a not in f.attributes)


def take(source: ForecastSource, spec: Calibration) -> CalibrationTable:
    """The calibration view's table: every forecast the spec keeps, scored, shown by its view, and marked by its
    rules, panel by panel in arrival order."""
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
            spec.view.admit_forecast(f)
            kept.append(f)
    if not kept:
        raise ValueError("the spec keeps no forecast of the source")

    pit = [f.predictive.cdf_interval(value=f.value, measurement_var=f.measurement_var) for f in kept]
    scored = score(value=[f.value for f in kept], mean=[f.predictive.mean for f in kept],
                   var=[f.predictive.var for f in kept], measurement_var=[f.measurement_var for f in kept],
                   pit_lo=[c.lo for c in pit], pit_hi=[c.hi for c in pit])
    z = scored.z
    facet = [tuple(f.attributes[a] for a in spec.facets) for f in kept]
    series = [f.attributes[spec.series] for f in kept]
    panels = sort_panels(facet, width=len(spec.facets))
    groups = [Group(facet=p, series=s, members=np.array([i for i in range(len(kept)) if facet[i] == p and
                                                       series[i] == s], dtype=int))
              for p in panels for s in (*order, *spec.references) if any(facet[i] == p and series[i] == s
                                                                         for i in range(len(kept)))]
    viewed = spec.view.view(kept=kept, scored=scored, groups=groups)
    shown = viewed.shown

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
                running.append(RunningRms(facet=p, order=kept[i].order, x=viewed.positions[i].x, rms=float(rms[j]),
                                          marked=met))

    rank = {p: k for k, p in enumerate(panels)}
    rows = []
    for i in sorted(range(len(kept)), key=lambda i: (rank[facet[i]], kept[i].order)):
        f = kept[i]
        at = viewed.positions[i]
        rows.append(ForecastRow(
            facet=facet[i], series=series[i], x=at.x, level=at.level, order=f.order, batch=f.batch,
            value=float(scored.value[i]), mean=float(scored.mean[i]), var=float(scored.var[i]),
            measurement_var=float(scored.measurement_var[i]), z=float(z[i]), pit_lo=float(scored.pit_lo[i]),
            pit_hi=float(scored.pit_hi[i]), y=float(shown.y[i]), centre=float(shown.centre[i]),
            lo=float(shown.lo[i]), hi=float(shown.hi[i]), bar_lo=float(shown.bar_lo[i]),
            bar_hi=float(shown.bar_hi[i]), label=", ".join(f"{a}={v}" for a, v in f.attributes.items()),
            marks=tuple(marks[i])))
    bounds = tuple(Bound(at=sign * s.bound, rule=_surprise_name(s)) for s in rules.surprises for sign in (-1.0, 1.0))
    every: list[BoundOnZ | DriftOfZ] = [*rules.surprises, *([rules.drift] if rules.drift is not None else [])]
    return CalibrationTable(
        x=spec.view.x_label, coordinate=spec.view.coordinate, series=spec.series, facets=spec.facets, panels=panels,
        order=order, references=spec.references, view=spec.view.spelled, display=spec.view.display_name,
        y_label=spec.view.y_label, band=spec.view.band, dashed=spec.view.dashed, diagonal=spec.view.diagonal,
        notes=spec.view.notes, predictive=tuple(dict.fromkeys(f.predictive.read for f in kept)),
        rules=tuple(_record(r) for r in every), bounds=bounds, drift=drift, rows=tuple(rows),
        running=tuple(sorted(running, key=lambda r: (rank[r.facet], r.order))), bins=viewed.bins,
        groups=viewed.groups)
