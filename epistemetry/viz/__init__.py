"""viz: a belief's slice and its figures (docs/superpowers/specs/2026-11-01-belief-slices-and-plots.md), and each
observation against the forecast that chose it (docs/superpowers/specs/2026-11-08-calibration-views.md).

- `slice`: a source's units, belief and observations, cut by a spec into a table of lines with intervals and the
  observations as points, and that table as CSV. numpy alone.
- `forecast`: a source's observations, each with the forecast that chose it, standardized and cut by a spec into a
  table of points, with the escalation rules that read z (`Surprise`, `CalibrationDrift`) drawn from the rules
  themselves, and that table as CSV. numpy alone.
- `style`: what the renderers share: the palette (light and dark), the grid of panels, the axes, the `Renderer`
  Strategy, which draws either table.
- `html`: a table as one self-contained page (inline SVG, nothing fetched).
- `mpl`: a table as a vector figure (PDF, SVG), through matplotlib, under the optional `viz` extra; nothing else
  imports it.
- `spec`: a figure as a spec, one schema per figure spelled as YAML, flags or `plot(...)`'s and `calibration(...)`'s
  arguments, read by one parser.
- `cli`: the `epistemetry plot` verb.

`plot`, `calibration` and both figures' specs are re-exported here, so a notebook writes
`viz.plot(source, x=Log2(attribute="size"), series="arm", interval=Credible(level=0.95), display=IDENTITY, out=...)`
or `viz.calibration(source, x=Arrival(), series="arm", view=Standardized(), rules=(Surprise(bound=3.0),), out=...)`.
"""
from epistemetry.viz.forecast import (Along, Arrival, Calibration, CalibrationTable, Forecast, ForecastSource,
                                      Forecasts, GaussianPredictive, OnScale, Standardized)
from epistemetry.viz.slice import (IDENTITY, Credible, Display, Draws, Linear, Log2, Moments, Observation, Observed,
                                   Predictive, Slice, SliceSource, SliceTable, Source, take, write_csv)
from epistemetry.viz.spec import calibration, plot

__all__ = ["IDENTITY", "Along", "Arrival", "Calibration", "CalibrationTable", "Credible", "Display", "Draws",
           "Forecast", "ForecastSource", "Forecasts", "GaussianPredictive", "Linear", "Log2", "Moments", "Observation",
           "Observed", "OnScale", "Predictive", "Slice", "SliceSource", "SliceTable", "Source", "Standardized",
           "calibration", "plot", "take", "write_csv"]
