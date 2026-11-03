"""GENERATOR 1 -- the residual field `disc = row_discrepancy(M, K*)` and its functionals (docs
/superpowers/specs/2026-07-04-kernelcore-refactor-design.md §2, in the consumer repo). Relocated
VERBATIM from two consumer repo sources (Task 1.4):

  - consumer/scorer.py (~20-118): EmbedderScorer, AnomalyResult, stack_matrices,
    row_discrepancy, fit_psd_lowrank, relational_anomaly, coembedding_em, anomaly_from_stack.
    `fit_psd_lowrank` (~78-84) is coembedding_em's M-step helper -- it is not separately named in
    the task brief's function list, but coembedding_em calls it directly (`consensus =
    fit_psd_lowrank(Wk, rank)`), so it is pulled in alongside it: leaving it out would make the
    explicitly-requested coembedding_em non-functional above iters=0. It depends on nothing but
    numpy.
    NOT relocated: `ConsensusResult` / `consensus_anomaly` (scorer.py ~121-161) -- traced per the
    task brief's dependency-graph check: neither ConsensusResult nor consensus_anomaly is
    referenced by EmbedderScorer, AnomalyResult, stack_matrices, row_discrepancy, fit_psd_lowrank,
    relational_anomaly, coembedding_em, or anomaly_from_stack (verified by reading every line of
    scorer.py ~20-118). consensus_anomaly is a separate, standalone cross-FRAME reducer with its
    own callers elsewhere (scripts/scorer_em_multi.py) -- it belongs to verdict.py (Task 1.8), not
    here. No reorder risk: residual.py does not depend on not-yet-extracted verdict code.
  - consumer/relational.py (~11-20, ~73-80): weighted_pearson_rows, two_way_spike -- now LOCAL
    to this module (intra-module helpers; no longer imported from a shared relational module).

`frame_reliability` and `robust_z` (used by relational_anomaly/coembedding_em and two_way_spike
respectively) now come from epistemetry.panel.moments (Task 1.2), resolving frame_reliability's former
dual-home. `weighted_quantile` is NOT imported here: reading every relocated function confirms
none of them call it (only consensus_anomaly does, which stays in verdict.py). Only numpy +
epistemetry.panel.moments + stdlib dataclasses are imported here.

Post-relocation, the relational generator was further made rank-polymorphic over LEADING (batch)
axes, mirroring P2.1's precedent for the reduction generator (moments.py/verdict.py's last-axis
convention): `weighted_pearson_rows`, `row_discrepancy`, `two_way_spike` now operate on the
TRAILING axes of any-rank input, `relational_anomaly` gained an ndarray overload (a pre-stacked
(...,F,C,C) of kernel matrices, batched or single-panel, alongside the original list[EmbedderScorer]
path), and `AnomalyResult.__post_init__`'s shape checks were relaxed to trailing dims -- so a BATCH
of panels can be scored in one relational_anomaly call. Every edit is an axis substitution (or a
shape-check relaxation) that is a no-op for the pre-existing rank-2/rank-3 usage -- byte-identical,
verified atol=0 both against epistemetry/tests/test_residual.py's own frozen literals and against
the consumer repo's certifier (epistemetry_cert baseline, also atol=0). The per-concept
`for i in range(C)` loop in row_discrepancy stays (unrolling it would reorder float summation --
not byte-identical; P2.6 backlog), as does the torch/GPU backend (P2.6 backlog).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from epistemetry.panel.moments import frame_reliability, robust_z
from epistemetry.panel.scope import ReliabilityScope


# ---------------------------------------------------------------------------------------------
# Relocated verbatim from consumer/relational.py (~11-20, ~73-80) -- now local to residual.py.
# ---------------------------------------------------------------------------------------------


def weighted_pearson_rows(Dr: np.ndarray, db: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per-frame weighted Pearson corr of each row Dr[...,l,:] against the consensus profile db,
    weighted by w (consensus similarity -> emphasise the near-cluster). Dr:(...,N,M) db,w:(...,M);
    leading axes are batch/panel axes, kept intact (rank-polymorphic, P2.1-style -- mirrors
    epistemetry.panel.moments.weighted_quantile's own last-axis convention). `w`/`db` are reduced over
    their own last axis (M) with an explicit inserted row-axis (`w[..., None, :]`) rather than bare
    numpy broadcasting: bare `Dr * w` would (for batched input) align `w`'s BATCH axes against
    Dr's row axis N instead of against Dr's matching batch axes -- silently wrong, or a shape error
    if N happens to differ from a batch size. For 2-D Dr / 1-D db,w (the pre-batching usage) every
    inserted axis is size-1 and the arithmetic is bit-for-bit what it was before (verified atol=0
    in epistemetry/tests/test_residual.py)."""
    w_row = w[..., None, :]                                          # (...,1,M): broadcasts over rows
    ws = w.sum(-1, keepdims=True)                                    # (...,1)
    mx = (Dr * w_row).sum(-1, keepdims=True) / ws[..., None]         # (...,N,1)
    my = (db * w).sum(-1, keepdims=True) / ws                        # (...,1)
    cov = (w_row * (Dr - mx) * (db - my)[..., None, :]).sum(-1) / ws  # (...,N)
    vx = (w_row * (Dr - mx) ** 2).sum(-1) / ws                        # (...,N)
    vy = (w * (db - my) ** 2).sum(-1, keepdims=True) / ws             # (...,1)
    return cov / np.sqrt(vx * vy + 1e-12)


def two_way_spike(disc: np.ndarray) -> np.ndarray:
    """Symmetric reliability score: geometric mean of the positive robust-z on each margin. High
    only when a cell is an outlier BOTH among its frame's concepts (last axis) AND among its
    concept's frames (2nd-to-last axis). A diffuse/unstable concept lifts many frames mildly -> low
    per-concept z -> suppressed; a correlated erratum is a few sharp outliers on an otherwise-normal
    column -> kept. disc:(...,F,C); leading axes are batch/panel axes, scored independently
    (rank-polymorphic, P2.1-style). `floor_axis=(-2, -1)` (this panel's own two axes, whatever batch
    depth precedes them) keeps robust_z's degenerate-cell floor scoped PER PANEL -- without it, a
    batch's floor would flatten across every panel and let one panel's scale leak into another's."""
    zl = np.clip(robust_z(disc, axis=-1, floor_axis=(-2, -1)), 0, None)
    zc = np.clip(robust_z(disc, axis=-2, floor_axis=(-2, -1)), 0, None)
    return np.sqrt(zl * zc)


# ---------------------------------------------------------------------------------------------
# Relocated verbatim from consumer/scorer.py (~20-118).
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)   # eq=False: don't autogenerate the raising __eq__
class EmbedderScorer:
    """An embedder applied to one frame's sentences → the symmetric cosine kernel (the binary scorer
    the relational engine operates on). `emb` rows MUST be L2-normalized — matrix() is a cosine kernel
    only then; validated at construction."""
    frame: str                          # e.g. the language code
    emb: np.ndarray                     # (C, d), L2-normalized rows
    provenance: str = "golden"          # golden | forward:<translator> | <embedder name>

    def __post_init__(self) -> None:
        if self.emb.ndim != 2:
            raise ValueError(f"EmbedderScorer.emb must be 2-D (C,d), got {self.emb.shape}")
        n0 = float(np.linalg.norm(self.emb[0]))
        if not 0.5 < n0 < 2.0:                       # catches un-normalized raw embeddings (norm≫1)
            raise ValueError(f"EmbedderScorer.emb rows must be L2-normalized (row0 norm={n0:.2f})")

    def matrix(self) -> np.ndarray:
        return self.emb @ self.emb.T

    def __eq__(self, other: object) -> bool:
        """Content equality, exact (atol=0) -- NOT the dataclass-default field-tuple `==`, which
        raises on the ndarray `emb` field (comparing two unequal-identity ndarrays via `==` yields
        an array, and tuple equality then tries to `bool()` it, ambiguous for >1 element). Mirrors
        epistemetry.panel.opinion.Opinion.__eq__; compatible with `slots=True` (a custom __eq__ is just
        another class-body method, not an instance attribute)."""
        if not isinstance(other, EmbedderScorer):
            return NotImplemented
        return (
            self.frame == other.frame
            and np.array_equal(self.emb, other.emb)
            and self.provenance == other.provenance
        )


@dataclass(frozen=True, eq=False, kw_only=True)     # eq=False: don't autogenerate the raising __eq__
class AnomalyResult:
    """Output of the relational engine. A struct, not a positional tuple — adding a field never shifts
    an existing one (the 5-tuple it replaced was routinely unpacked with `_` at positions 2 and 4).
    Rank-polymorphic (P2.1-style): every field may carry identical leading batch axes -- score/
    discrepancy (...,F,C), noise_floor/reliability (...,F), consensus (...,C,C) -- for a batch of
    panels scored in one relational_anomaly call. The shapes below are the un-batched (batch=())
    case; __post_init__ checks trailing dims against whatever leading batch shape `score` carries."""
    score: np.ndarray            # (...,F,C) two-way-spike anomaly per (frame, concept)
    discrepancy: np.ndarray      # (...,F,C) row-discrepancy vs each frame's LEAVE-ONE-OUT consensus
    noise_floor: np.ndarray      # (...,F)   median row-discrepancy per frame == median(discrepancy)
    reliability: np.ndarray      # (...,F)   (1 - noise_floor)² = R² with the consensus
    consensus: np.ndarray        # (...,C,C) reference matrix (entrywise-median center: NOT guaranteed PSD — see relational_anomaly)
    noise_floor_incl: np.ndarray  # (...,F)  the SELF-INCLUSIVE bound — see `identification_gap`

    @property
    def identification_gap(self) -> np.ndarray:
        """(...,F) `noise_floor - noise_floor_incl` — how much a frame's grade depends on the
        frame being in its own consensus; it is the WIDTH that carries the signal, and the sign is
        informative but not guaranteed (the mean shift was positive at every panel size measured,
        yet an individual frame can move either way, because dropping it changes WHICH order
        statistic the entrywise median lands on). The two noise floors BRACKET an unobservable: the
        self-inclusive one overstates reliability (a frame graded against a reference it helped
        write), the leave-one-out one understates it (the F-1 reference is noisier). Neither is
        unbiased, so the width between them is the honest read on whether this panel's reliability
        ordering is determined at all.

        Narrow (measured: +1.3% of the floor at F=200, reliability-rank Spearman 0.9993 between the
        two) — the ordering is stable and either bound would do. Wide (+32% at F=5, Spearman 0.53)
        — the ordering is substantially arbitrary, and a caller leaning on these weights should
        know. No single number can report that about itself, which is why the bound is a field and
        not an internal. Numbers: a consumer's
        `experiments/loo_consensus_probe-results.md`."""
        return self.noise_floor - self.noise_floor_incl

    def __post_init__(self) -> None:
        *batch, F, C = self.score.shape                          # the load-bearing shapes (trailing)
        if self.discrepancy.shape != (*batch, F, C):
            raise ValueError(f"discrepancy {self.discrepancy.shape} != score {(*batch, F, C)}")
        if (self.noise_floor.shape != (*batch, F) or self.reliability.shape != (*batch, F)
                or self.noise_floor_incl.shape != (*batch, F)):
            raise ValueError(f"noise_floor/reliability/noise_floor_incl must be {(*batch, F)}, got "
                             f"{self.noise_floor.shape}/{self.reliability.shape}/"
                             f"{self.noise_floor_incl.shape}")
        if self.consensus.shape != (*batch, C, C):
            raise ValueError(f"consensus {self.consensus.shape} != {(*batch, C, C)}")

    def __eq__(self, other: object) -> bool:
        """Content equality, exact (atol=0) -- NOT the dataclass-default field-tuple `==`, which
        raises on ndarray fields (comparing two unequal-identity ndarrays via `==` yields an
        array, and tuple equality then tries to `bool()` it, ambiguous for >1 element). Mirrors
        epistemetry.panel.opinion.Opinion.__eq__."""
        if not isinstance(other, AnomalyResult):
            return NotImplemented
        return (
            np.array_equal(self.score, other.score)
            and np.array_equal(self.discrepancy, other.discrepancy)
            and np.array_equal(self.noise_floor, other.noise_floor)
            and np.array_equal(self.reliability, other.reliability)
            and np.array_equal(self.consensus, other.consensus)
            and np.array_equal(self.noise_floor_incl, other.noise_floor_incl)
        )


def stack_matrices(scorers: list[EmbedderScorer]) -> np.ndarray:
    """The (F, C, C) stack of each scorer's score matrix over the shared node (concept) grid."""
    return np.stack([s.matrix() for s in scorers])


def row_discrepancy(matrices: np.ndarray, consensus: np.ndarray) -> np.ndarray:
    """Per-frame symmetric row-discrepancy of each frame matrix vs the consensus matrix
    (1 − consensus-weighted Pearson of concept i's similarity row, leave-one-out on the diagonal).
    matrices:(...,F,C,C) consensus:(...,C,C) -> (...,F,C); leading axes are batch/panel axes, kept
    intact (rank-polymorphic, P2.1-style) so a BATCH of panels can be scored in one call. The
    per-concept loop stays (unrolling it would change float-summation order -> not byte-identical;
    P2.6 backlog)."""
    *batch, F, C, _ = matrices.shape
    disc = np.zeros((*batch, F, C))
    for i in range(C):
        cols = [j for j in range(C) if j != i]
        disc[..., :, i] = 1 - weighted_pearson_rows(
            matrices[..., :, i, cols], consensus[..., i, cols],
            np.clip(consensus[..., i, cols], 0, None) + 1e-9)
    return disc


def loo_median(a: np.ndarray, axis: int = -3) -> np.ndarray:
    """Leave-one-out entrywise medians along `axis`: `out[..., f, ...]` is the median over every
    slice BUT `f`. Same shape as `a`.

    O(1) per frame on top of the one sort a plain median already pays, via order statistics. Sort
    once along `axis`; for even F the full median averages ranks F/2 and F/2+1 (1-indexed), and
    dropping one element leaves F-1 (odd) whose median is the remainder's rank F/2 -- which is the
    ORIGINAL rank F/2+1 when the dropped element ranked at or below F/2, and the original rank F/2
    otherwise. Odd F is the mirror image, with the third case (dropping the median itself) averaging
    its two neighbours. Verified exact (atol=0) against brute-force `np.delete` in
    tests/test_residual.py, batched and unbatched, for F in 2..15.

    Why this exists: `relational_anomaly` grades every frame against a consensus CONTAINING that
    frame, which is the optimistic bound of a pair RSA has reported since Nili et al. 2014 (each
    subject's RDM against the group mean "either including (upper bound) or excluding (lower bound)
    that participant's data"). Measured, the including-self ranking recovers a large-panel target
    worse than leave-one-out at every panel size -- 0.465 against 0.693 at F=5, 0.708 against 0.814
    at F=14 (a consumer's `experiments/loo_vs_incl_probe-results.md`)."""
    a = np.moveaxis(a, axis, 0)
    F = a.shape[0]
    if F < 2:
        raise ValueError(f"loo_median needs at least 2 slices along axis {axis}, got {F}")
    order = np.argsort(a, axis=0)
    S = np.take_along_axis(a, order, axis=0)
    rank = np.argsort(order, axis=0)                 # rank[f] = 0-indexed sorted position of slice f
    if F % 2 == 0:
        lo, hi = F // 2 - 1, F // 2                  # the two order stats the full median averages
        out = np.where(rank <= lo, S[hi], S[lo])
    else:
        m = F // 2                                   # 0-indexed rank of the full median
        below, above = 0.5 * (S[m] + S[m + 1]), 0.5 * (S[m - 1] + S[m])
        out = np.where(rank < m, below, np.where(rank > m, above, 0.5 * (S[m - 1] + S[m + 1])))
    return np.moveaxis(out, 0, axis)


def row_discrepancy_loo(matrices: np.ndarray) -> np.ndarray:
    """Per-frame row-discrepancy against each frame's OWN leave-one-out consensus.
    matrices:(...,F,C,C) -> (...,F,C). The self-inclusive twin is `row_discrepancy`.

    Structurally identical to `row_discrepancy` except that every frame is scored against a
    different reference, so the shared-`db` broadcast that function relies on does not apply: the
    frame axis is moved into the BATCH position (row axis size 1) and `weighted_pearson_rows`
    reduces one row per frame against that frame's own consensus profile. The per-concept loop is
    kept for the same reason it is kept there -- unrolling it would reorder float summation."""
    *batch, F, C, _ = matrices.shape
    cons = loo_median(matrices, axis=-3)                             # (...,F,C,C), one per frame
    disc = np.zeros((*batch, F, C))
    for i in range(C):
        cols = [j for j in range(C) if j != i]
        db = cons[..., i, cols]                                      # (...,F,C-1) per-frame profile
        Dr = matrices[..., i, cols][..., None, :]                    # (...,F,1,C-1): F is batch now
        disc[..., :, i] = 1 - weighted_pearson_rows(
            Dr, db, np.clip(db, 0, None) + 1e-9)[..., 0]
    return disc


def fit_psd_lowrank(kernel: np.ndarray, rank: int) -> np.ndarray:
    """Best rank-`rank` PSD projection of a kernel: M Mᵀ from the top eigenpairs (negatives clipped).
    The co-embedding M-step (denoises the consensus). Single source — was copied across the EM scripts."""
    w, V = np.linalg.eigh((kernel + kernel.T) / 2)
    idx = np.argsort(w)[::-1][:rank]
    Mk = V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))
    return Mk @ Mk.T


def _pooled_median(disc: np.ndarray) -> np.ndarray:
    """(F,) each frame's median discrepancy over every panel of a batch and every concept: the pooled noise floor.
    For an unbatched (F, C) field it is the per-panel floor itself, computed over the same numbers."""
    F = disc.shape[-2]
    return np.median(np.moveaxis(disc, -2, 0).reshape(F, -1), axis=-1)


def relational_anomaly(
    scorers: list[EmbedderScorer] | np.ndarray, consensus: np.ndarray | None = None, *, scope: ReliabilityScope
) -> AnomalyResult:
    """The unified relational QC engine. Accepts either a list of EmbedderScorer (stacked via
    stack_matrices -- the original path) OR a pre-stacked ndarray of kernel matrices directly:
    (F,C,C) for a single panel, or (...,F,C,C) for a BATCH of panels scored independently in one
    call (leading axes are batch axes, kept intact -- rank-polymorphic, P2.1-style). Form (or
    accept) a consensus kernel, score each cell by the two-way spike of its row-discrepancy, with a
    CONTINUOUS per-frame reliability (no hard gate). Pass `consensus` to score one scorer set (e.g.
    a translator's forward kernels) against a DIFFERENT reference (e.g. the golden consensus); for
    the batched ndarray path, a passed-in `consensus` must carry the matching (...,C,C) batch shape.

    LEAVE-ONE-OUT BY DEFAULT. When this function forms the consensus itself, each frame is scored
    against the entrywise median of the OTHERS (`row_discrepancy_loo`), not against one containing
    it. The self-inclusive form is the optimistic bound of a pair RSA has reported since Nili et al.
    2014, and measurably the worse of the two: its reliability ranking recovers a large-panel target
    at Spearman 0.465 against leave-one-out's 0.693 at F=5, and 0.708 against 0.814 at F=14, winning
    65-88% of draws (a consumer's `experiments/loo_vs_incl_probe-results.md`).
    `discrepancy`/`noise_floor`/`reliability`/`score` are all the leave-one-out reading; the
    self-inclusive floor is kept as `noise_floor_incl`, because the WIDTH between them is the only
    signal a caller has that a small panel's reliability ordering is not determined at all -- see
    `AnomalyResult.identification_gap`.

    A caller-supplied `consensus` is external to the panel by construction, so there is no frame to
    leave out and the two readings coincide exactly (`identification_gap` is zero).

    Re-blessed against the certifier when this became the default: REAL 0.9964 / ARTIFACT 0.5164 /
    SPLIT-top 0.9922, all inside their pre-registered bands, and ABS/chrF r=0.8615 unmoved.

    THE NOISE FLOOR IS SCOPED by the caller's `scope` (`epistemetry.panel.scope`): for a batch of panels, each
    frame's floor per panel (`AUDITING`, what this function always computed), pooled over the batch (`POOLING`), or a
    stated mix. On a single unbatched panel there is nothing to pool over and every scope reads the same floor."""
    M = stack_matrices(scorers) if isinstance(scorers, list) else scorers
    if consensus is None:
        # Entrywise median of the stacked kernels — a deliberately ROBUST center, not a
        # cone-respecting one: the elementwise median of PSD matrices need not be PSD. Measured on
        # the pinned-14 FLORES grid (200 langs × 150 concepts, 2026-07-07): EVERY language's
        # consensus exits the cone, but mildly — λ_min median −0.36 (worst −1.10, asm_Beng) vs
        # λ_max ≈ 59, i.e. ~−0.5% (worst −1.9%) relative negative eigenmass. Harmless here because
        # downstream reads only ROWS of it (weighted Pearson needs no PSD-ness), and the entrywise
        # robustness is the certified artifact filter (ARTIFACT AUC 0.52 vs the mean's 0.89 leak).
        # Do NOT consume `consensus` as a Gram/kernel (Cholesky, kernel methods, embedding) without
        # projecting via fit_psd_lowrank — the sanctioned PSD-ification (coembedding_em's M-step).
        # A cone-respecting robust center (Frobenius geometric median / Bures–Wasserstein median)
        # is a backlogged OPTION, not a fix — swapping it re-blesses the certifier and must re-earn
        # the injection-battery credentials (consumer repo,
        # a consumer's docs/plans/2026-07-02-kernelcore-refactor-backlog.md §P2.5).
        consensus = np.median(M, axis=-3)          # the F axis -- 3rd-from-last, batch-agnostic
        disc = row_discrepancy_loo(M)              # each frame vs the consensus of the OTHERS
    else:
        # A caller-supplied reference is external to this panel by construction (e.g. a translator's
        # forward kernels scored against the GOLDEN consensus), so no frame is in it and there is
        # nothing to leave out -- the LOO and self-inclusive paths coincide.
        disc = row_discrepancy(M, consensus)
    nf = scope.floor(group=np.median(disc, axis=-1), pooled=_pooled_median(disc))   # per panel: the C axis
    disc_incl = row_discrepancy(M, consensus)                                          # the self-inclusive bound
    nf_incl = scope.floor(group=np.median(disc_incl, axis=-1), pooled=_pooled_median(disc_incl))
    return AnomalyResult(score=two_way_spike(disc), discrepancy=disc, noise_floor=nf,
                         reliability=frame_reliability(nf), consensus=consensus, noise_floor_incl=nf_incl)


def coembedding_em(scorers: list[EmbedderScorer], *, rank: int, iters: int,
                   scope: ReliabilityScope) -> AnomalyResult:
    """The general co-embedding estimator (docs §4). `iters=0` returns EXACTLY relational_anomaly(scorers)
    — the bad-ref corner / multi-embedder corner. `iters>0` alternately refits a rank-`rank` PSD consensus
    (M-step) and re-weights frames by reliability (E-step). Frames may be embedder-frames OR
    (embedder,language) frames — the single- and multi-embedder EMs are THIS one function with more
    frames, not two implementations."""
    if iters == 0:
        # Delegate, don't reimplement: `iters=0` IS the corner, so it must stay bit-identical to
        # relational_anomaly(scorers) -- including its leave-one-out consensus. Passing an
        # explicitly-computed median here instead would take relational_anomaly's caller-supplied-
        # reference branch, which skips LOO, and silently break the identity this docstring states.
        return relational_anomaly(scorers, scope=scope)
    M = stack_matrices(scorers)
    consensus = np.median(M, axis=0)      # entrywise-median start (PSD caveat: see relational_anomaly)
    for _ in range(iters):
        r = frame_reliability(np.median(row_discrepancy(M, consensus), axis=1))
        Wk = (r[:, None, None] * M).sum(0) / r.sum()
        consensus = fit_psd_lowrank(Wk, rank)
    # KNOWN LIMITATION (iters>0 only): the refitted `consensus` is built FROM these frames, so
    # scoring them against it is self-inclusive -- the very thing the iters=0 path now avoids. An
    # LOO variant would have to refit F times per iteration. Not built: this path ships unused
    # (`iters=0` is the default and every caller takes it), so the cost is documented, not paid.
    return relational_anomaly(scorers, consensus=consensus, scope=scope)


def anomaly_from_stack(G: np.ndarray, *, scope: ReliabilityScope) -> AnomalyResult:
    """Convenience: relational engine over a pre-stacked (F, C, d) array of L2-normalized frame
    embeddings (one frame per row-block) — for callers that already hold a stack rather than scorers."""
    return relational_anomaly([EmbedderScorer(frame=str(f), emb=G[f]) for f in range(len(G))], scope=scope)
