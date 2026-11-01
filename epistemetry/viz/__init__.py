"""viz: a belief's slice and its figures (docs/superpowers/specs/2026-11-01-belief-slices-and-plots.md).

- `slice`: a source's units, belief and observations, cut by a spec into a table of lines with intervals and the
  observations as points, and that table as CSV. numpy alone.
- `style`: what the renderers share: the palette (light and dark), the grid of panels, the axes, the `Renderer`
  Strategy.
- `html`: the table as one self-contained page (inline SVG, nothing fetched).
- `mpl`: the table as a vector figure (PDF, SVG), through matplotlib, under the optional `viz` extra; nothing else
  imports it.
- `spec`: a figure as a spec, one schema spelled as YAML, flags or `plot(...)`'s arguments, read by one parser.
- `cli`: the `epistemetry plot` verb.

`plot` and the slice's spec are re-exported here, so a notebook writes
`viz.plot(source, x=Log2(attribute="size"), series="arm", interval=Credible(level=0.95), display=IDENTITY, out=...)`.
"""
from epistemetry.viz.slice import (IDENTITY, Credible, Display, Draws, Linear, Log2, Moments, Observation, Observed,
                                   Predictive, Slice, SliceSource, SliceTable, Source, take, write_csv)
from epistemetry.viz.spec import plot

__all__ = ["IDENTITY", "Credible", "Display", "Draws", "Linear", "Log2", "Moments", "Observation", "Observed",
           "Predictive", "Slice", "SliceSource", "SliceTable", "Source", "plot", "take", "write_csv"]
