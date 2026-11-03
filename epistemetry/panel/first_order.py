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
instrument's per-group correlation with its reference, in Fisher z, against what its own level and the group predict
(a two-way random-effects decomposition, its variance components by EM), in units of its bootstrapped sampling sd. It is good on ceilings and weak on uniform breakage, which its level
absorbs (GeoffChurch/a benchmark, `results/two_way.md`): it is beside the weights, not a replacement for them.

numpy only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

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


@runtime_checkable
class TailStatistic(Protocol):
    """How an instrument's standardised deviations d (N,) become its suspicion, beyond the caller's threshold t."""

    def suspicion(self, d: np.ndarray, *, threshold: float) -> np.ndarray: ...   # (F, N) -> (F,), NaN-aware


@dataclass(frozen=True, kw_only=True)
class SquaredExcess:
    """The mean over groups of max(-d - t, 0)^2: how far below, weighted by how far. It reads a few very low groups
    strongly, so it is the sharper statistic where an instrument's failing groups are few and deep (on the bench's
    ceilings, SummEval 0.99 and WMT22 en-ru 0.83 at t = 0), and the less stable where a few cells have a small
    bootstrap variance (en-de 0.49)."""

    def suspicion(self, d: np.ndarray, *, threshold: float) -> np.ndarray:
        return np.asarray(np.nanmean(np.maximum(-d - threshold, 0.0) ** 2, axis=1))


@dataclass(frozen=True, kw_only=True)
class TailFraction:
    """The fraction of groups with d < -t: how often below, whatever the depth. The steadier statistic (on the bench's
    ceilings at t = 2: en-de 0.79, en-ru 0.78, SummEval 0.93), and the coarser where failures are few."""

    def suspicion(self, d: np.ndarray, *, threshold: float) -> np.ndarray:
        return np.asarray(np.nanmean(np.where(np.isfinite(d), (d < -threshold).astype(float), np.nan), axis=1))


@dataclass(frozen=True, eq=False, kw_only=True)
class LowerTail:
    """`lower_tail`'s output. Not comparable with `==`: it holds arrays."""

    suspicion: Float[np.ndarray, "F"]     #: the tail statistic of each instrument's deviations
    deviation: Float[np.ndarray, "F N"]   #: (z - level - group) / sqrt(variance); NaN where it is no information
    level: Float[np.ndarray, "F"]         #: each instrument's level, in Fisher z
    group: Float[np.ndarray, "N"]         #: each group's effect (its BLUP)
    group_variance: float                 #: the group effects' variance s^2
    heterogeneity: Float[np.ndarray, "F"]   #: each instrument's variance tau_f^2 across groups beyond sampling noise
    variance: Float[np.ndarray, "F N"]    #: the bootstrapped sampling variance; NaN where undefined
    threshold: float


def _bootstrap_variance(values: np.ndarray, reference: np.ndarray, *, resamples: int, seed: int) -> np.ndarray:
    """(F, N) the variance over `resamples` resamples of each group's candidates (with replacement) of each
    instrument's Fisher-z correlation with its reference; NaN where fewer than half the resamples define one (a
    resample that scores every drawn candidate alike, on either side, has no correlation and is left out). The
    reference of a cell is the median of the other instruments' scores of that cell, which no other candidate enters,
    so recomputing it in a resample is re-indexing it."""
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
        undefined = (np.ptp(zz, axis=-1) == 0) | (np.ptp(rr, axis=-1) == 0)
        zb = np.where(undefined, np.nan, np.arctanh(np.clip(rho, -FISHER_BOUND, FISHER_BOUND)))
        enough = (~undefined).sum(axis=-1) >= max(2, resamples // 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, g] = np.where(enough, np.nanvar(np.where(enough[..., None], zb, 0.0), axis=-1, ddof=1), np.nan)
    return out


#: The variance components' EM (`_two_way_fit`) stops when no variance moves by more than this, relative, in a step,
#: or after `_EM_STEPS` steps. Numerical settings of an exact fixed point, not modelling choices.
_EM_TOLERANCE = 1e-10
_EM_STEPS = 10_000


@dataclass(frozen=True, eq=False, kw_only=True)
class _TwoWay:
    level: np.ndarray     # (F,) mu_f, generalised least squares
    group: np.ndarray     # (N,) the BLUP of gamma_g
    group_var: float      # s^2
    heterogeneity: np.ndarray   # (F,) tau_f^2


def _two_way_fit(z: np.ndarray, v: np.ndarray, ok: np.ndarray) -> _TwoWay:
    """z_fg = mu_f + gamma_g + delta_fg + e_fg, e ~ N(0, v_fg) known, gamma_g ~ N(0, s^2) a group effect common to every
    instrument, delta_fg ~ N(0, tau_f^2) the instrument's own heterogeneity across groups, mu fixed: the variance
    components by EM to their maximum-likelihood fixed point, mu by generalised least squares given them, gamma its
    BLUP. Given the variances the groups are independent, each group's covariance diag(tau^2 + v) + s^2 11' inverted
    by Sherman-Morrison. Cells not `ok` are missing."""
    F, N = z.shape
    zf = np.where(ok, z, 0.0)
    vf = np.where(ok, v, 1.0)
    s, tau2 = 0.1, np.full(F, 0.1)
    for _ in range(_EM_STEPS):
        w = np.where(ok, 1.0 / (tau2[:, None] + vf), 0.0)
        sw = w.sum(axis=0)
        c = s / (1.0 + s * sw)
        A = np.diag(w.sum(axis=1)) - (w * c) @ w.T
        b = (w * zf).sum(axis=1) - (w * c) @ (w * zf).sum(axis=0)
        mu = np.linalg.lstsq(A, b, rcond=None)[0]
        r = np.where(ok, zf - mu[:, None], 0.0)
        wr = (w * r).sum(axis=0)
        vinv_r = w * r - w * (c * wr)[None, :]                            # V_g^-1 r_g
        gamma = s * vinv_r.sum(axis=0)
        gamma_var = s / (1.0 + s * sw)
        delta = tau2[:, None] * vinv_r
        delta_var = tau2[:, None] - tau2[:, None] ** 2 * (w - c[None, :] * w ** 2)
        s_new = float(np.mean(gamma ** 2 + gamma_var))
        counts = ok.sum(axis=1)
        tau_new = np.where(ok, delta ** 2 + delta_var, 0.0).sum(axis=1) / np.maximum(counts, 1)
        moved = max(abs(s_new - s) / max(s, 1e-300), float(np.max(np.abs(tau_new - tau2) / np.maximum(tau2, 1e-300))))
        s, tau2 = s_new, tau_new
        if moved <= _EM_TOLERANCE:
            break
    return _TwoWay(level=mu, group=gamma, group_var=s, heterogeneity=tau2)


def lower_tail(values: Float[np.ndarray, "F N C"], *, resamples: int, seed: int, threshold: float,
               statistic: TailStatistic) -> LowerTail:
    """The standardised lower tail of each instrument's per-group reliability (this module's docstring).

    d_fg = (z_fg - level_f - group_g) / sqrt(v_fg): z_fg the Fisher-z correlation of instrument f with the median of
    the others over group g's candidates, v_fg its variance over `resamples` bootstrap resamples of those candidates
    (from `seed`), and level_f and group_g the two-way random-effects decomposition of z (`_two_way_fit`: an
    instrument level, a group effect common to every instrument, and the instrument's own heterogeneity across
    groups, v the known sampling variance), the group effect its BLUP. An instrument's suspicion is `statistic` of its
    deviations beyond `threshold` sds below what its level and the group predict (`SquaredExcess`, `TailFraction`;
    neither dominates on the bench, so both are offered and the choice is the caller's). A cell whose bootstrap
    variance is undefined or at most `VARIANCE_FLOOR` (a group the instrument, or its reference, scores alike) is left
    out of the fit and the mean."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 3:
        raise ValueError(f"values are (instruments, groups, candidates), got shape {v.shape}")
    if resamples < 2:
        raise ValueError(f"a bootstrap variance needs at least 2 resamples, got {resamples}")
    if not math.isfinite(threshold):
        raise ValueError(f"the threshold must be finite, got {threshold}")
    reference = loo_median(v, axis=0)
    z = np.arctanh(np.clip(_group_correlation(v, reference), -FISHER_BOUND, FISHER_BOUND))
    constant = (np.ptp(v, axis=-1) == 0) | (np.ptp(reference, axis=-1) == 0)   # no correlation to read
    var = np.where(constant, np.nan, _bootstrap_variance(v, reference, resamples=resamples, seed=seed))
    ok = np.isfinite(var) & (np.where(np.isfinite(var), var, 0.0) > VARIANCE_FLOOR)
    fit = _two_way_fit(z, np.where(ok, var, 1.0), ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(ok, (z - fit.level[:, None] - fit.group[None, :]) / np.sqrt(np.where(ok, var, 1.0)), np.nan)
    return LowerTail(suspicion=statistic.suspicion(d, threshold=threshold), deviation=d, level=fit.level, group=fit.group,
                     group_variance=fit.group_var, heterogeneity=fit.heterogeneity, variance=var, threshold=threshold)
