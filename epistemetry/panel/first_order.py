"""The first-order form of the panel: instruments that SCORE items, not instruments that relate them.

`relational_anomaly` reads each instrument's C x C similarity structure. Most panels a caller has are first-order
instead: F instruments each scoring the C candidates of N groups (metrics scoring the systems' translations of each
source segment, judges scoring each document's summaries), an (F, N, C) array of scores on a common scale (each
instrument standardised over its cells, say). `first_order_anomaly` is that form's reading, step for step the
relational one's:

- each instrument's reference is the median of the OTHER instruments' scores of each cell (`loo_median`), and its
  cell discrepancy |score - reference|, scored by `two_way_spike` over the instrument's cells and the cell's
  instruments;
- its noise floor is 1 - its Pearson correlation with the reference, read per group (over the group's C candidates)
  or pooled (over every cell), mixed by the caller's `ReliabilityScope` (`epistemetry.panel.scope`), and its
  reliability `frame_reliability` of the floor;
- the self-inclusive bound (the reference the median of all instruments, itself included) is kept as
  `noise_floor_incl`, scoped alike, and `identification_gap` is the width between them, as for the relational form.

`lower_tail` is a second instrument readout beside the weights, for failures that show group by group: an
instrument's per-group correlation with its reference, in Fisher z, against what its own level and the group predict,
in units of its bootstrapped sampling sd. It is good on ceilings and weak on uniform breakage, which its level
absorbs (GeoffChurch/a benchmark, `results/two_way.md`): it is beside the weights, not a replacement for them.

numpy only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from epistemetry._shape import Float
from epistemetry.panel.moments import frame_reliability
from epistemetry.panel.residual import loo_median, two_way_spike, weighted_pearson_rows
from epistemetry.panel.scope import ReliabilityScope

#: |rho| is clipped here before its Fisher transform: a resample of two distinct candidates reads |rho| = 1 exactly.
FISHER_BOUND = 1.0 - 1e-6

#: A bootstrap variance at or below this is no information: a correlation's sampling variance over C candidates is
#: about 1/(C - 3), and one 1e11 times smaller arises only from rounding where every resample of a group is scored
#: alike (an instrument tied over the group's candidates, as at a ceiling). Such a cell is left out.
VARIANCE_FLOOR = 1e-12

#: The bootstrap gathers at most this many floats at once. A block size, not a setting: the resamples are drawn in
#: one call before any block is gathered, so the result does not depend on it.
_BLOCK = 2_000_000


@dataclass(frozen=True, eq=False, kw_only=True)
class FirstOrderAnomaly:
    """`first_order_anomaly`'s output. Not comparable with `==`: it holds arrays."""

    score: Float[np.ndarray, "F N C"]            #: two_way_spike of the discrepancy
    discrepancy: Float[np.ndarray, "F N C"]      #: |score - the median of the other instruments'|
    reference: Float[np.ndarray, "F N C"]        #: that median
    noise_floor: Float[np.ndarray, "F N"]        #: scoped: 1 - the correlation with the reference
    reliability: Float[np.ndarray, "F N"]        #: frame_reliability(noise_floor)
    noise_floor_incl: Float[np.ndarray, "F N"]   #: the self-inclusive bound, scoped alike

    @property
    def identification_gap(self) -> Float[np.ndarray, "F N"]:
        """`noise_floor - noise_floor_incl`: wide where the reliability ordering depends on the instrument being in its
        own reference (`AnomalyResult.identification_gap`'s reading, for this form)."""
        return self.noise_floor - self.noise_floor_incl


def _group_correlation(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(F, N): each instrument's Pearson correlation with its reference over each group's candidates."""
    return weighted_pearson_rows(values[..., None, :], reference, np.ones_like(reference))[..., 0]


def _floors(values: np.ndarray, reference: np.ndarray, scope: ReliabilityScope) -> np.ndarray:
    F = values.shape[0]
    group = 1.0 - _group_correlation(values, reference)
    flat = reference.reshape(F, -1)
    pooled = 1.0 - weighted_pearson_rows(values.reshape(F, 1, -1), flat, np.ones_like(flat))   # (F, 1)
    return scope.floor(group=group, pooled=pooled)


def first_order_anomaly(values: Float[np.ndarray, "F N C"], *, scope: ReliabilityScope) -> FirstOrderAnomaly:
    """The first-order panel's cells, references and scoped reliabilities (this module's docstring). `values` (F, N, C)
    are every instrument's scores of every group's candidates, on a common scale, complete."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 3:
        raise ValueError(f"values are (instruments, groups, candidates), got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("every score must be finite: a first-order panel is complete")
    F, N, C = v.shape
    reference = loo_median(v, axis=0)
    disc = np.abs(v - reference)
    floor = _floors(v, reference, scope)
    incl = np.broadcast_to(np.median(v, axis=0), v.shape)
    return FirstOrderAnomaly(score=two_way_spike(disc.reshape(F, N * C)).reshape(F, N, C), discrepancy=disc,
                             reference=reference, noise_floor=floor, reliability=frame_reliability(floor),
                             noise_floor_incl=_floors(v, incl, scope))


@dataclass(frozen=True, eq=False, kw_only=True)
class LowerTail:
    """`lower_tail`'s output. Not comparable with `==`: it holds arrays."""

    suspicion: Float[np.ndarray, "F"]     #: the mean over groups of max(-deviation - threshold, 0)^2
    deviation: Float[np.ndarray, "F N"]   #: (z - level - group) / sqrt(variance); NaN where it is no information
    level: Float[np.ndarray, "F"]         #: each instrument's level, in Fisher z
    group: Float[np.ndarray, "N"]         #: each group's effect, mean 0 over the groups with a defined cell
    variance: Float[np.ndarray, "F N"]    #: the bootstrapped sampling variance of each per-group Fisher-z correlation
    threshold: float


def _bootstrap_variance(values: np.ndarray, reference: np.ndarray, *, resamples: int, seed: int) -> np.ndarray:
    """(F, N) the variance over `resamples` resamples of each group's candidates (with replacement) of each
    instrument's Fisher-z correlation with its reference. The reference of a cell is the median of the other
    instruments' scores of that cell, which no other candidate enters, so recomputing it in a resample is
    re-indexing it."""
    F, N, C = values.shape
    idx = np.random.default_rng(seed).integers(0, C, (N, resamples, C))
    out = np.empty((F, N))
    step = max(1, _BLOCK // (F * resamples * C))
    for lo in range(0, N, step):
        g = np.arange(lo, min(N, lo + step))
        sel = idx[g]                                                     # (G, B, C)
        zz = values[:, g[:, None, None], sel]                            # (F, G, B, C)
        rr = reference[:, g[:, None, None], sel]
        rho = weighted_pearson_rows(zz[..., None, :], rr, np.ones_like(rr))[..., 0]
        out[:, g] = np.var(np.arctanh(np.clip(rho, -FISHER_BOUND, FISHER_BOUND)), axis=-1, ddof=1)
    return out


def _two_way_fit(z: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The weighted least-squares fit of z (F, N) on an instrument level and a group effect, weights `w` (0 for a
    cell with no data): the normal equations with the group effects eliminated, solved for the levels (the system is
    singular along a common shift, so its minimum-norm solution), and the shift fixed by the group effects' mean 0."""
    W_g = w.sum(axis=0)
    has = W_g > 0
    inv = np.where(has, 1.0 / np.where(has, W_g, 1.0), 0.0)
    wz = w * z
    A = np.diag(w.sum(axis=1)) - (w * inv) @ w.T
    b = wz.sum(axis=1) - (w * inv) @ wz.sum(axis=0)
    level = np.linalg.lstsq(A, b, rcond=None)[0]
    group = np.where(has, (wz - w * level[:, None]).sum(axis=0) * inv, 0.0)
    shift = group[has].mean() if has.any() else 0.0
    return level + shift, np.where(has, group - shift, 0.0)


def lower_tail(values: Float[np.ndarray, "F N C"], *, resamples: int, seed: int, threshold: float) -> LowerTail:
    """The standardised lower tail of each instrument's per-group reliability (this module's docstring).

    d_fg = (z_fg - level_f - group_g) / sqrt(v_fg): z_fg the Fisher-z correlation of instrument f with the median of
    the others over group g's candidates, v_fg its variance over `resamples` bootstrap resamples of those candidates
    (from `seed`), and level_f and group_g the weighted least-squares fit of z on instrument and group with weights
    1/v. An instrument's suspicion is the mean over groups of max(-d - `threshold`, 0)^2: how far, in its own sampling
    units, it falls below what its level and the group predict, beyond `threshold` sds. A cell whose bootstrap
    variance is at most `VARIANCE_FLOOR` (a group whose candidates every resample scores alike) is left out of the
    fit and the mean."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 3:
        raise ValueError(f"values are (instruments, groups, candidates), got shape {v.shape}")
    if resamples < 2:
        raise ValueError(f"a bootstrap variance needs at least 2 resamples, got {resamples}")
    if not math.isfinite(threshold):
        raise ValueError(f"the threshold must be finite, got {threshold}")
    reference = loo_median(v, axis=0)
    z = np.arctanh(np.clip(_group_correlation(v, reference), -FISHER_BOUND, FISHER_BOUND))
    var = _bootstrap_variance(v, reference, resamples=resamples, seed=seed)
    ok = var > VARIANCE_FLOOR
    w = np.where(ok, 1.0 / np.where(ok, var, 1.0), 0.0)
    level, group = _two_way_fit(np.where(ok, z, 0.0), w)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(ok, (z - level[:, None] - group[None, :]) / np.sqrt(var), np.nan)
    suspicion = np.nanmean(np.maximum(-d - threshold, 0.0) ** 2, axis=1)
    return LowerTail(suspicion=suspicion, deviation=d, level=level, group=group, variance=var, threshold=threshold)
