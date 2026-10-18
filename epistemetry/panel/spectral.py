"""Geometric collapse diagnostics on a paired (hypothesis, reference) embedding set — the sharper
lens NN-retrieval can't provide. Retrieval (collision, MRR) saturates at rank-1 and is blind to
mean-reversion `hyp_i = a + (1-eps)(gold_i - a)`: each hyp stays nearest its own golden and even
cos(hyp_i, gold_i)~=1 (the shared centroid dominates the off-origin cone), so a centered shrink is
invisible. This reads the difference field `D = hyp - gold` directly.

UNCENTERED by design: `D = 1·dbar^T + D_c` splits exactly in the SVD (the offset's left singular
vector is uniform, orthogonal to the mean-zero D_c), so the constant offset is its own component and
locates the attractor when collapse is off-centroid (`dbar = -eps*(mu-a)`). We never pre-center; the
attractor falls out of an affine fit instead. Pure numpy; spectral/least-squares only, so n<<d is
fine (no log-det / density estimation)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, kw_only=True)
class DifferenceSpectrum:
    """Closed result of difference_spectrum() — the affine-fit + SVD read of the difference field
    D = hyp − gold. Serialize via dataclasses.asdict() at JSON/JSONL boundaries."""
    n: int
    alpha: float
    eps: float
    r2: float
    offset_norm: float
    attractor_offcentroid: float | None
    radial_r2: float
    aligned_energy: float
    thickness_pr_ratio: float
    nuclear_ratio: float
    spectrum_ratio: list[float] = field(default_factory=list)
    spectrum_ratio_mean: float = 0.0
    resid_mean: float = 0.0
    resid_p95: float = 0.0
    resid_max_id: int = 0


def _participation_ratio(sv: np.ndarray) -> float:
    """Effective dimensionality (Σσ²)² / Σσ⁴ — scale-invariant, so it reads SHAPE not size."""
    s2 = np.asarray(sv, dtype="float64") ** 2
    denom = float((s2 ** 2).sum())
    return float(s2.sum() ** 2 / denom) if denom > 0 else 0.0


def difference_spectrum(hyp: np.ndarray, gold: np.ndarray) -> DifferenceSpectrum:
    """`hyp`, `gold`: (n, d) row-paired (hyp_i is the translation whose reference is gold_i),
    L2-normalized rows assumed. Fits `hyp ≈ alpha·gold + beta` (scalar alpha, vector beta) and reads
    the difference field's structure. Returns:
      alpha, eps=1-alpha  — affine slope deficit = a directional (mean-reversion) pull. CONFOUNDED:
                  faithful-but-nonidentical translation decorrelates hyp from gold, which also drops
                  the slope, so eps>0 does NOT imply the cloud shrank. For actual shrinkage read the
                  unconfounded nuclear_ratio / thickness_pr_ratio; eps+radial_r2 only say whether the
                  difference field has an inward (toward-attractor) component;
      attractor_offcentroid — ‖a - gold_mean‖ with a=beta/(1-alpha) (0 = centroid collapse, large = off-center;
                  None when alpha = 1, which has no attractor);
      offset_norm — ‖dbar‖ (the constant offset; would be discarded by centering);
      radial_r2 — squared Frobenius cosine of the centered field D_c vs the centered goldens G_c
                  (1 = pure scalar mean-reversion; <1 = selective/operator collapse or noise);
      aligned_energy — fraction of D_c energy inside span(G_c) (structured/radial vs orthogonal noise);
      thickness_pr_ratio, nuclear_ratio — PR(hyp)/PR(gold) (shape) and Σσ ratio (scale);
      spectrum_ratio[, _mean] — per-direction σ_k(D_c)/σ_k(G_c);
      resid_mean/_p95/_max_id — per-sentence residual ‖hyp_i - (alpha·gold_i + beta)‖ for outliers."""
    H = np.asarray(hyp, dtype="float64")
    G = np.asarray(gold, dtype="float64")
    n = H.shape[0]
    hbar = H.mean(0)
    gbar = G.mean(0)
    Hc = H - hbar
    Gc = G - gbar

    g_energy = float((Gc * Gc).sum())
    alpha = float((Hc * Gc).sum() / g_energy) if g_energy > 0 else 0.0
    beta = hbar - alpha * gbar
    eps = 1.0 - alpha
    attractor = beta / eps if abs(eps) > 1e-12 else None
    attractor_offcentroid = float(np.linalg.norm(attractor - gbar)) if attractor is not None else None

    resid = H - (alpha * G + beta)
    rss = float((resid * resid).sum())
    tss = float((Hc * Hc).sum())
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    rnorm = np.linalg.norm(resid, axis=1)

    D = H - G
    dbar = D.mean(0)
    Dc = D - dbar
    d_energy = float((Dc * Dc).sum())

    # radial_r2: squared Frobenius cosine of D_c vs G_c (=1 iff D_c = scalar·G_c, i.e. mean-reversion)
    cross = float((Dc * Gc).sum())
    radial_r2 = (cross * cross) / (d_energy * g_energy) if d_energy > 0 and g_energy > 0 else 0.0

    sv_G = np.linalg.svd(Gc, compute_uv=False)
    sv_H = np.linalg.svd(Hc, compute_uv=False)
    sv_D = np.linalg.svd(Dc, compute_uv=False)
    pr_G = _participation_ratio(sv_G)
    thickness_pr_ratio = _participation_ratio(sv_H) / pr_G if pr_G > 0 else 0.0
    nuclear_ratio = float(sv_H.sum() / sv_G.sum()) if sv_G.sum() > 0 else 0.0

    rank = int((sv_G > 1e-9 * (sv_G[0] if sv_G.size else 1.0)).sum())
    if rank > 0 and d_energy > 0:
        _, _, Vt = np.linalg.svd(Gc, full_matrices=False)
        Dc_in = Dc @ Vt[:rank].T                          # project onto the golden subspace
        aligned_energy = float((Dc_in * Dc_in).sum() / d_energy)
    else:
        aligned_energy = 0.0
    spectrum_ratio = (sv_D[:rank] / sv_G[:rank]).tolist() if rank > 0 else []

    return DifferenceSpectrum(
        n=n, alpha=alpha, eps=eps, r2=r2,
        offset_norm=float(np.linalg.norm(dbar)),
        attractor_offcentroid=attractor_offcentroid,
        radial_r2=radial_r2, aligned_energy=aligned_energy,
        thickness_pr_ratio=thickness_pr_ratio, nuclear_ratio=nuclear_ratio,
        spectrum_ratio=spectrum_ratio,
        spectrum_ratio_mean=float(np.mean(spectrum_ratio)) if spectrum_ratio else 0.0,
        resid_mean=float(rnorm.mean()),
        resid_p95=float(np.percentile(rnorm, 95)),
        resid_max_id=int(np.argmax(rnorm)),
    )
