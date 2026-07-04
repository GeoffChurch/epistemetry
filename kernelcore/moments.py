"""Shared numeric primitives for the Scorer basis: median/MAD standardization, continuous frame
reliability, and reliability-weighted quantiles/medians. `robust_z`/`frame_reliability` relocated
VERBATIM from the former consumer/relational.py (lines ~23-70); `weighted_quantile`/`weighted_median`
were relocated then vectorized to a last-axis rank-agnostic form in P2.1. Both residual.py and verdict.py
import from here, resolving frame_reliability's former dual-home (Task 1.2 of
docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). Only
numpy is imported here (tests/test_hygiene.py enforces that repo-wide).
"""
from __future__ import annotations

import numpy as np


def robust_z(x: np.ndarray, axis: int) -> np.ndarray:
    """Median/MAD standardization along `axis`. The MAD is floored RELATIVELY to the global scale of
    `x` (not just +1e-9): a near-constant row/column (MAD≈0, e.g. a degenerate/low-rank embedder) would
    otherwise yield ~1e10 z-scores that dominate every threshold. The relative floor caps that while
    leaving normal rows (MAD≫floor) untouched."""
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis, keepdims=True) * 1.4826
    floor = 1e-3 * np.median(np.abs(x - np.median(x))) + 1e-12        # global-scale relative floor
    return (x - med) / np.maximum(mad, floor)


def frame_reliability(noise_floor: np.ndarray) -> np.ndarray:
    """Continuous per-frame reliability ∈ [0,1] replacing the hard noise-floor gate. noise_floor =
    median row-discrepancy = 1 − the frame's median correlation with the consensus, so (1 − nf) IS
    that correlation and (1 − nf)² is the frame's shared variance / R² with the consensus — the
    classical reliability coefficient. A blind frame (corr≈0) → ~0; a faithful frame (corr≈0.9) → ~0.8.
    No threshold: degrades gracefully and keeps 1-competent-frame languages instead of abstaining."""
    return np.clip(1.0 - noise_floor, 0.0, 1.0) ** 2


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Lower weighted q-quantile over the LAST axis (inf{x: F(x) ≥ q}). values:(...,F);
    weights broadcastable to values; returns values.shape[:-1]. Rank-agnostic: any leading
    batch axes pass through untouched. The generalization weighted_median (q=0.5) delegates to.
    The ⊤/conflict statistic is the reliability-weighted inter-quartile WIDTH (q=0.75 − q=0.25):
    wide ONLY when reliable frames split into disagreeing camps. A lone outlier sits OUTSIDE the
    quartiles (→ width≈0; it is an ANOMALY, read off `score`, not a conflict), and down-weighted
    dissent never enters them (→ width≈0; that is ⊥/low coverage, read off Σ weights) — so the
    width isolates ⊤ from both. A weighted MAD would instead read ≈0 on a clean 50/50 split (median
    and deviation-median both land on one camp), missing ⊤ exactly where it matters. Same lower
    tie-break as the median (conservative for high=anomalous)."""
    w = np.broadcast_to(weights, values.shape)
    order = np.argsort(values, axis=-1)
    vs = np.take_along_axis(values, order, axis=-1)
    ws = np.take_along_axis(w, order, axis=-1)
    cw = np.cumsum(ws, axis=-1)
    total = ws.sum(axis=-1, keepdims=True)
    idx = np.clip((cw < q * total).sum(axis=-1, keepdims=True), 0, values.shape[-1] - 1)
    return np.take_along_axis(vs, idx, axis=-1)[..., 0]


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Lower weighted median over the last axis = weighted_quantile(values, weights, 0.5). The
    robust (agreement-requiring) reliability-weighted aggregator: down-weights unreliable frames
    continuously while resisting a single high outlier (an embedder artifact), which a weighted MEAN
    would not (mean leaks artifacts, AUC 0.89 vs 0.52). It returns a DATA value (the CDF-crossing value),
    the genuine weighted generalization of the median — NOT the unweighted even-n 'average the two middle'
    convention, which doesn't generalize to unequal weights. It equals min ONLY at F=2 (the two middle
    order-stats are the only two); at F≥3 it is the true majority value (e.g. [9,9,9,9,1]→9, not 1), so it
    is NOT the min-of-many veto. The lower tie-break is conservative for high=anomalous (favors precision);
    at F=2 you are below the attribution floor anyway, so lean on confidence (Σ weights), not this value."""
    return weighted_quantile(values, weights, 0.5)
