"""The reliability scope: over what an instrument's noise floor is read, resolved once by the caller.

An instrument's reliability is read off its noise floor, 1 - its correlation with the consensus of the others. The
floor can be read per GROUP (each language of a translation panel, each source segment of a WMT panel: one floor per
instrument per group, `relational_anomaly`'s and `first_order_anomaly`'s per-group reading) or POOLED over every
group (one floor per instrument). Neither dominates, and the choice is the job's, so it is a setting the caller
states, not a default:

    floor = (1 - lambda) * per-group floor + lambda * pooled floor,      lambda = `ReliabilityScope.strength` in [0, 1]

Measured on the exploration split of the panel-evaluation spec (WMT22 en-de, en-ru, zh-en and SummEval coherence;
GeoffChurch/a benchmark, `results/explore_scope.md`, `results/two_way.md`, `results/frozen_efit.md`), the
trade-off between the two is monotone in lambda, which is why every lambda between them is a legitimate stated
setting rather than a dominated one:

- `POOLING` (lambda = 1, the pooled floor) is the preset for pooling instruments into an aggregate: the only scope
  that ties or beats the best baseline on every WMT panel at segment level (+0.003, +0.009, +0.003 Kendall against
  -0.012 to -0.024 per group), and the one that sees an instrument biased toward the candidates' length (detection AUC
  0.83-0.89 against 0.38-0.42), which agrees with the others within a group and disagrees across groups. It gives up
  detection of partial breakage (0.90-0.94 against 0.97-1.00) and of ceilings (0.60-0.70 against 0.87-0.92), and its
  confidence does not vary by group.
- `AUDITING` (lambda = 0, the per-group floor) is the preset for auditing instruments: partial breakage and ceilings,
  whose failure shows group by group, and the per-group confidence that tracks where the aggregate is wrong. It is
  blind to length bias and loses 0.01-0.02 of segment Kendall in pooling.

The mix is linear in the floor (equivalently in the correlation), so each preset is exactly its pure floor (a
weight of 0 times a finite floor adds nothing): `AUDITING` and `POOLING` reproduce the per-group and pooled floors
bit for bit. The bench's prototype mixed in Fisher z; on a stated, not estimated, lambda the scale only reparametrizes
the path between the two presets, and the linear one is exact at both ends.

An estimated strength was tried and dropped: the empirical-Bayes shrinkage of each per-group correlation toward the
instrument's level (v/(v + tau^2) with v = 1/(C - 3); and corrected, with a bootstrapped v and a two-way random-effects
decomposition that shrinks only the instrument-by-group effect) is dominated by a fixed lambda: the corrected one is
significantly better than lambda = 0.5 on none of 54 measured cells, and lambda = 0.5 better on 13
(a benchmark `results/eb_dominance/summary.csv`; the panel-evaluation spec, section 8, decision 11).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, kw_only=True)
class ReliabilityScope:
    """The shrinkage strength lambda of each per-group noise floor toward the pooled one (this module's docstring).
    `strength` is required: 0 is per group (`AUDITING`), 1 pooled (`POOLING`), and any value between is their mix."""

    strength: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.strength) and 0.0 <= self.strength <= 1.0):
            raise ValueError(f"the scope's strength is a fraction in [0, 1], got {self.strength}")

    def floor(self, *, group: np.ndarray, pooled: np.ndarray) -> np.ndarray:
        """The scoped floor from the per-group floors and the pooled ones (broadcastable to them)."""
        return (1.0 - self.strength) * group + self.strength * pooled


#: Pooling instruments into an aggregate: the pooled floor (this module's docstring).
POOLING = ReliabilityScope(strength=1.0)

#: Auditing instruments: the per-group floor (this module's docstring).
AUDITING = ReliabilityScope(strength=0.0)
