"""The reduction these tests pin: the library's only one before the panel evaluation (`R_SQUARED` weights, raw scores,
the lower weighted median, the inter-quartile width of the raw scores), stated explicitly now that every part of it is
the caller's choice. The frozen values in the tests were computed under it."""
from __future__ import annotations

from epistemetry.panel import R_SQUARED, InterquartileWidth, LowerMedian, RawScores, Readout, Reduction

RAW_MEDIAN = Readout(scale=RawScores(), location=LowerMedian(), conflict=InterquartileWidth(scale=RawScores()))
R2_RAW_MEDIAN = Reduction(weight=R_SQUARED, readout=RAW_MEDIAN)
