"""viz: a belief's slice and its figures (docs/superpowers/specs/2026-11-01-belief-slices-and-plots.md), and each
observation against the forecast that chose it (docs/superpowers/specs/2026-11-08-calibration-views.md).

- `slice`: a source's units, belief and observations, cut by a spec into a table of lines with intervals and the
  observations as points, and that table as CSV. numpy alone.
- `forecast`: a source's observations, each with the forecast that chose it, standardized and cut by a spec into a
  table of points, with the escalation rules that read z (`Surprise`, `CalibrationDrift`) drawn from the rules
  themselves, and that table as CSV. numpy alone.
- `grid`: a matrix of cells shaded on a declared scale, read by a `GridReading` (rank probabilities from joint draws,
  or observed against predicted by cell). numpy alone.
- `readings`: what turns a fit into a table's numbers, each computed once (the categories spec §0): a belief at
  units (`Marginal`), forecasts scored against their outcomes (`Scored`), scored observations by a window (the
  running rms), grouped (`Grouped`: the PIT's histogram, reliability's groups), draws by rank, and the quantiles they
  need, without scipy.
- `tabular`: every table as CSV, by one function (`write_csv`).
- `marks`: what a renderer draws (point, error bar, line, band, reference line, bar, tile, text, over placed axes
  and in panels), and a figure as their composition (`Drawing`); internal.
- `compose`: each table's figure as a composition of marks, built once and drawn by every renderer.
- `style`: what the renderers share: the palette (light and dark), the axes' ranges and ticks, and the `Renderer`
  Strategy, which draws a composition.
- `html`: a composition as one self-contained page (inline SVG, nothing fetched).
- `mpl`: a composition as a vector figure (PDF, SVG), through matplotlib, under the optional `viz` extra; nothing
  else imports it.
- `spec`: a figure as a spec, one schema per figure spelled as YAML, flags or `plot(...)`'s, `calibration(...)`'s
  and `grid(...)`'s arguments, read by one parser.
- `cli`: the `epistemetry plot` verb.

`plot`, `calibration`, `grid` and the figures' specs are re-exported here, so a notebook writes
`viz.plot(source, x=Log2(attribute="size"), series="arm", interval=Credible(level=0.95), display=IDENTITY, out=...)`,
`viz.calibration(source, series="arm", view=Standardized(x=Arrival()), rules=(Surprise(bound=3.0),), out=...)` or
`viz.grid(source, reading=Ranks(item="item", descending=True), out=...)`.
"""
from epistemetry.viz.forecast import (Along, Arrival, BernoulliPredictive, Calibration, CalibrationTable,
                                      DrawsPredictive, Forecast, ForecastSource, Forecasts, GaussianPredictive, OnScale,
                                      Pit, Reliability, Standardized)
from epistemetry.viz.cells import GridTable, JointDraws, RankSource, Ranks, Residuals
from epistemetry.viz.slice import (IDENTITY, Credible, Display, Draws, Estimated, Estimates, Linear, Log2, Moments,
                                   Nominal, Observation, Observed, Ordinal, Predictive, Slice, SliceSource, SliceTable,
                                   Sorted, Source, take)
from epistemetry.viz.spec import calibration, grid, plot
from epistemetry.viz.tabular import write_csv

__all__ = ["IDENTITY", "Along", "Arrival", "BernoulliPredictive", "Calibration", "CalibrationTable", "Credible",
           "Display", "Draws", "DrawsPredictive", "Estimated", "Estimates", "Forecast", "ForecastSource", "Forecasts",
           "GaussianPredictive", "GridTable", "JointDraws", "Linear", "Log2", "Moments", "Nominal", "Observation",
           "Observed", "OnScale", "Ordinal", "Pit", "Predictive", "RankSource", "Ranks", "Reliability", "Residuals",
           "Slice", "SliceSource", "SliceTable", "Sorted", "Source", "Standardized", "calibration", "grid", "plot",
           "take", "write_csv"]
