"""How many INDEPENDENT frames a panel really has, and why that needs the fiber.

`Opinion`'s `sum_w` is a count of frames weighted by reliability, and a panel of correlated frames
reports more evidence than it has. On a fixed 14-embedder panel (the "pinned-14" grid below), appending
exact duplicates makes `sum_w` RISE (slope +0.5552) although a duplicate carries no information,
and consensus variance falls as only `F**-0.79` where independence would give `F**-1`.

The correction is `confidence = sum_i w[i] / r_i` -- each frame's own weight divided by its own
duplicate multiplicity -- and getting there took THREE separate fixes, each of which looked done
before the next one surfaced:

  1. THE REDUNDANCY ESTIMATE. A frame x frame correlation of raw discrepancies cannot tell
     "near-duplicate encoders" from "frames that correctly agree because there is real shared
     signal" -- injecting a genuine anomaly every frame detects inflates it ~50%, which a
     pre-registered validity gate fires on. The two have different SHAPES: real shared signal is
     shared by ALL frames (a rank-1 common factor), redundancy by SOME (block structure beyond it).
     So `common_factor_residual` regresses each frame on the LEAVE-ONE-OUT mean of the others and
     `frame_gram` correlates the residuals. Gate: 1.0867 +- 0.0015 against a <=1.3 band, where the
     raw form reads 1.5039.

  2. THE REDUCTION OF IT. `effrank(K)/F` is the wrong functional and over-corrects, provably: for
     13 independent frames plus one duplicated k+1 times, effrank = (F+k)^2/((F-1)+(k+1)^2), which
     halves from 14.0 to 7.37 while the honest count stays 14. Effective rank penalizes eigenvalue
     CONCENTRATION, which duplication causes, rather than counting members. `n_eff_members` counts
     them: r_i is frame i's duplicate multiplicity, so sum_i 1/r_i gives a duplicate block of size
     k+1 a total of 1 and each independent frame 1.

  3. THE SHAPE OF THE DISCOUNT. Applying that count as a panel SCALAR (`sum_w * n_eff / F`) is
     wrong whenever the weights are unequal: duplicating an above-average frame grows `sum_w`
     faster than `F`, the ratio does not cancel, and the corrected confidence still rises. See
     `effective_weight`, which divides per frame instead and is flat.

FINITE-SAMPLE BIAS, AND IT IS NOW CORRECTED. `r_i` sums only the POSITIVE part of a noisy
correlation, so independent frames' incidental correlations of order 1/sqrt(cells) survive one-sided
and bias `r_i` up, `n_eff` down. Uncorrected, F=14 read n_eff/F = 0.75 at 200 cells, 0.88 at 1000,
0.972 at 30000 -- a 25% spurious discount on a panel with no redundancy at all.

`clip_bias` gives that excess a closed form and `debias_multiplicity` subtracts it, which
`estimate_multiplicity` -- the production path -- applies. Re-validated against the full battery: the null goes
from 0.737 to 0.990 of F at the worst point (F=14, 150 cells), the validity gate is unchanged at
1.0867 +- 0.0015 (identical by construction -- the ratio is a property of K, computed before any
multiplicity), the duplication ladder stays flat (-0.034 against the Sigma-w defect's +0.555), and
the calibration slope holds at -1.134, CI [-1.319, -0.950], against -1.150 before.

It barely moves a genuinely redundant panel, which is the point: the pinned-14 grid goes 7.221 ->
7.347 of 14 and the 5-frame MT-quality panel 3.612 -> 3.734 of 5. The correction matters where real
redundancy is SMALL relative to the noise floor, and the floor is set by the cell count.

CELLS BIND, NOT FRAMES. This paragraph used to warn that the bias is "not negligible for a small
panel", which is backwards: at EQUAL cell count a smaller panel is BETTER behaved, because there
are fewer off-diagonal entries for the clip to bias. Independent synthetic frames at 200 cells read
n_eff/F = 0.919 at F=5 against 0.754 at F=14; at 1000 cells, 0.965 against 0.878. So the quantity to
check before trusting a discount is the CELL COUNT (`N*C`), and it is worth checking because for
some consumers it is a caller's choice per call rather than a property of the panel -- a quality metric that
scores whatever batch it is handed has cell count `len(hyps)`: ~10% spurious discount at 150 sentences, ~4% at
1000.

COMPOSITION PRECISION: +-0.5 EFFECTIVE MEMBERS, roughly independent of F and of cell count. An
exact duplicate adds no independent members, so inserting one must leave `n_eff` unchanged -- but
it also changes every OTHER frame's leave-one-out regressor, and the panel-level count moves.
Measured on the pinned grid at 30000 cells (spread over which frame was duplicated): 0.665 at F=4,
0.436 at F=5, 0.563 at F=8, 0.468 at F=14 -- about half a member throughout, which is 6.5% of n_eff
at F=14 but ~20% at F=5. It does not shrink with more cells: on a real 5-frame panel the spread
RISES from 0.79 at 40 cells to 0.91 at 150, where genuine cell noise would fall as 1/sqrt(cells), so
it is structural in F -- at F=5 each regressor is a mean of only four others. Report `n_eff` with
that width: the pinned-14 panel is 7.35 +- 0.47, not 7.35.

PLUS A SMALL PANEL-SPECIFIC BIAS, sign not predictable. The mean delta -- averaged over which frame
is duplicated -- is NOT universally zero, and an earlier version of this paragraph claimed it was.
Pinned-grid subsets read -0.077 to +0.029 across F=4..14, but a real 5-frame
MT-quality panel reads **+0.167**, with a without-replacement subsample interval of [+0.020, +0.280]
that excludes zero, at every cell count from 40 to 150 (it GROWS with cells, so it is not
finite-sample). Same estimator, opposite sign: the duplication response depends on a panel's own
correlation structure. Budget it at order +-0.2 members on top of the +-0.5 spread.

WHY A SMALL PANEL SHOULD STILL CORRECT. Total error budget ~0.7 members against a correction of
1.27 on that panel (n_eff 3.73 against an uncorrected assertion of 5), so the correction is about
twice its own uncertainty. And on that panel the bias is POSITIVE -- the estimator under-detects
redundancy, hence UNDER-discounts, the same direction as the uncorrected `sum_w` -- so the residual
error points the same way as the error being removed rather than overshooting past it.

Three independent tests, and only this combination clears all of them: the validity gate (is the
estimate confounded), a duplication ladder (does the discount respond correctly -- +0.0063 against
the defect's +0.5552), and calibration (is the MAGNITUDE right -- log-log variance slope -1.150,
CI [-1.333, -0.969], against the naive count's -0.787 and the raw-correlation count's -1.623, whose
CIs both exclude -1).

WHAT TO FEED IT, AND THIS IS LOAD-BEARING. Every function here takes per-frame **row-discrepancy**
arrays -- the PRE-`two_way_spike` field, `AnomalyResult.discrepancy`. It must NOT be fed the
post-spike `score`. `two_way_spike` is a clipped double-robust-z on both margins, so it destroys the
linear common-factor structure fix (1) depends on: re-running the validity gate on
score-derived K reads **1.5072 +- 0.0187** against a <=1.3 band -- no better than the confounded
form it replaces -- while the same estimator on discrepancies reads **1.0867 +- 0.0015**. The
estimate is only validated on discrepancies.

That is why the multiplicity is STATED by the caller, as a `FrameCounting`, rather than computed
from the `Opinion` it discounts: an Opinion holds scores, so a self-computing version would silently
apply a discount whose validation does not cover its input. `EstimatedMultiplicity` carries the
discrepancies from where `AnomalyResult.discrepancy` is in scope; `IndependentFrames` and
`DeclaredMultiplicity` are the two ways to state it without estimating. There is no default: a
caller that forgets would get the uncorrected count, which overstates evidence on a correlated panel.

WHY THIS LIVES WITH THE FIBER FAMILY, NOT THE MOMENTS. `n_eff` is not a function of
(sum_w, sum_wx, sum_wx2) -- it needs the per-frame values to correlate frames against each other at
all. So a redundancy-corrected confidence is structurally a RETAINING statistic: `Consensus` (whose
accumulator is `Opinion`) can compute it and `Confidence` (whose accumulator is `MomentAcc`) cannot,
which is the accumulator-type-is-the-retention-policy rule doing its job rather than an oversight.
`sum_w` is exactly mergeable; a redundancy-corrected total is not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Shape annotations are optional and checked when present: see epistemetry._shape.
from epistemetry._shape import Float


def frame_gram(values: Float[np.ndarray, "F N C"],
                weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F F"]:
    """(F,F) weighted Pearson correlation of frames, treating frames as the variables and the
    flattened (language, concept) cells as the observations.

    `values` (F,N,C), `weights` (F,N). `weights.sum(0)` -- the panel's own total-reliability-per-
    language statistic -- is collapsed to ONE shared per-cell weight and applied identically to
    every frame, so the whole matrix is a single genuine weighted-covariance Gram matrix normalized
    to correlations, and hence PSD by construction. A per-PAIR weight (mixing frame i's and frame
    j's weights per entry) would not carry that guarantee, which is why the collapse happens once,
    before the pairwise structure.

    Negative entries are NOT clipped: clipping breaks the PSD-by-construction property and biases
    every downstream count, since an anti-correlated pair would read as independent rather than as
    the diversity it is.
    """
    F, N, C = values.shape
    flat = values.reshape(F, N * C).astype(float)
    w = np.repeat(np.clip(weights.sum(0), 0.0, None), C)
    ws = w.sum() + 1e-12
    mean = (flat * w).sum(1, keepdims=True) / ws
    xc = flat - mean
    cov = (xc * w) @ xc.T / ws
    var = np.diag(cov)
    return cov / np.sqrt(np.outer(var, var) + 1e-12)


def common_factor_residual(values: Float[np.ndarray, "F N C"],
                            weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F N C"]:
    """Remove from each frame the part explained by the OTHER frames' common component.

    `values` (F,N,C) -> residual (F,N,C). For frame f the regressor is `mean_{g != f} values[g]`,
    fitted as a weighted least-squares line (intercept and slope) over cells with the same per-cell
    weight `frame_gram` uses -- so a residual correlation is comparable to a raw one entry for
    entry, differing only in what was projected out.

    LEAVE-ONE-OUT matters twice. A frame included in its own regressor partly predicts itself,
    inflating its loading and over-removing the idiosyncratic structure this is trying to KEEP.
    And it avoids the -1/(F-1) artifact a common-factor removal normally induces by centering the
    frames against each other: measured on independent synthetic frames, the residual correlation
    reads -0.0003 and the residual effective rank 13.994 of 14, rather than the -0.077 and 13 a
    self-inclusive version would give.
    """
    F, N, C = values.shape
    if F < 3:
        # With two frames the "others" are one frame, so the regression removes their entire shared
        # component and the residuals carry no usable pairwise structure; with one there is nothing
        # to correlate. Return the values unchanged and let n_eff_members read the raw correlation
        # -- at F<3 there is no block structure for the residual to isolate anyway.
        return values.astype(float)
    X = values.reshape(F, N * C).astype(float)
    w = np.repeat(np.clip(weights.sum(0), 0.0, None), C)
    ws = w.sum() + 1e-12
    total = X.sum(0)
    out = np.empty_like(X)
    for f in range(F):
        common = (total - X[f]) / (F - 1)
        cm = (common * w).sum() / ws
        cc = common - cm
        vcc = (w * cc * cc).sum() / ws + 1e-12
        xm = (X[f] * w).sum() / ws
        xc = X[f] - xm
        b = (w * xc * cc).sum() / ws / vcc
        out[f] = xc - b * cc
    return out.reshape(F, N, C)


def frame_multiplicity(K: Float[np.ndarray, "F F"]) -> Float[np.ndarray, "F"]:
    """(F,) `r_i = sum_j max(K[i,j], 0)` -- frame i's duplicate MULTIPLICITY. 1 for a frame with no
    positive correlates, k+1 for each member of a duplicated block of that size.

    Only the positive part is summed: an anti-correlated pair is diversity, not duplication, and
    must not cut anyone's multiplicity below their own self-similarity.

    Floored at 1.0, which is REACHABLE rather than defensive: a frame is fully redundant with
    itself so its multiplicity cannot be below 1, and a frame with zero weighted variance reads
    `K[i,i] ~ 0` through `frame_gram`'s variance floor -- without the floor that one frame would
    drive every downstream count out of range. tests/test_redundancy.py exercises the degenerate
    constant-frame input that reaches it.
    """
    return np.maximum(np.maximum(K, 0.0).sum(axis=1), 1.0)


def clip_bias(F: int, cells: int) -> float:
    """The multiplicity a frame picks up from NOISE alone: `(F-1) / sqrt(2*pi*cells)`.

    DERIVED, then checked. For independent frames the sample correlations are approximately
    N(0, 1/cells), and `frame_multiplicity` keeps only the positive half, so each of the F-1
    off-diagonal terms contributes E[max(X,0)] = sigma/sqrt(2*pi) with sigma = 1/sqrt(cells). Hence
    n_eff ~ F / (1 + (F-1)/sqrt(2*pi*cells)) for a panel with no real redundancy.

    Measured against independent synthetic frames, the prediction is within 2% everywhere tested --
    F=5: 4.424 predicted against 4.433 at 150 cells, 4.760 against 4.784 at 1000. F=14: 10.243
    against 10.376 at 200, 12.027 against 12.262 at 1000, 13.593 against 13.597 at 30000. It
    slightly OVER-states the bias (by 0.2-1.9%), so subtracting it slightly under-corrects, which
    is the direction that under-discounts rather than inventing independence.

    `cells` is `N*C`, the number of observations each frame-pair correlation is computed over. This
    matters most where the cell count is a CALLER's choice rather than a property of the panel."""
    return float((F - 1) / np.sqrt(2.0 * np.pi * max(cells, 1)))


def debias_multiplicity(r: Float[np.ndarray, "F"], cells: int) -> Float[np.ndarray, "F"]:
    """(F,) `r` with the null expectation removed: `1 + max(r - 1 - clip_bias, 0)`.

    Kept separate from `frame_multiplicity` on purpose. That function is an ALGEBRAIC identity on a
    correlation matrix -- identity reads F, all-ones reads 1, a duplicated block of size k+1 reads
    k+1 -- and its tests assert those exactly. This is a STATISTICAL correction that depends on the
    sample size. Two different kinds of thing; composing them is `estimate_multiplicity`'s job.

    The `max(..., 0)` floor means the correction can only ever REDUCE a discount, never invent one:
    a panel whose measured excess is smaller than the noise floor reads r=1, i.e. fully independent.
    That errs toward crediting evidence the panel may not have, the same direction as the
    uncorrected `sum_w`, rather than over-discounting past the truth.

    The frame count is `len(r)` and is NOT a parameter. It used to be, and annotating `r` as
    `"F"` made the redundancy obvious: every call site passed `r.shape[0]`, so the argument existed
    only to be passed inconsistently. Deriving it removes a way to be wrong -- the clip bias depends
    on how many frames were correlated against each other, which is exactly how many multiplicities
    there are."""
    r = np.asarray(r, dtype=float)
    return 1.0 + np.maximum(r - 1.0 - clip_bias(r.shape[0], cells), 0.0)


def estimate_multiplicity(discrepancy: Float[np.ndarray, "F N C"],
                           weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F"]:
    """(F,) THE production path: residual correlation -> multiplicity -> debias.

    `discrepancy` is the PRE-`two_way_spike` field (F,N,C) -- see this module's docstring, the
    distinction is a gate pass against a gate failure. One function rather than three composed at
    each call site, because the composition is the validated object: the gate was run on the
    residual K, the duplication ladder on `sum_i 1/r_i` of it, and the debias on top of both. A
    caller assembling its own chain can silently get a combination nothing validated."""
    F, N, C = np.asarray(discrepancy).shape
    K = frame_gram(common_factor_residual(discrepancy, weights), weights)
    return debias_multiplicity(frame_multiplicity(K), N * C)



class FrameCounting(Protocol):
    """How a panel's frames are counted as evidence: each frame's multiplicity `r_i` (how many
    near-copies of it the panel holds), from the panel's (F,N) reliability weights. `confidence`
    is then `sum_i w_i / r_i`. Stated by the caller, never defaulted: see this module's docstring."""

    def multiplicity(self, weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F"]:
        ...


@dataclass(frozen=True, kw_only=True)
class IndependentFrames:
    """Every frame counts once (`r_i = 1`), so `confidence` is plain `sum_i w_i`. Right when the
    frames are known to be independent; on a correlated panel it overstates the evidence."""

    def multiplicity(self, weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F"]:
        return np.ones(np.shape(weights)[0])


@dataclass(frozen=True, eq=False, kw_only=True)
class DeclaredMultiplicity:
    """A multiplicity the caller knows without estimating it, e.g. one judge run under `k` seeds
    is `k` frames that count as one, so each has `r = k`."""

    r: Float[np.ndarray, "F"]

    def multiplicity(self, weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F"]:
        r = np.array(self.r, dtype=float)
        if r.shape != np.shape(weights)[:1]:
            raise ValueError(f"multiplicity {r.shape} must be (F,) matching weights {np.shape(weights)}")
        return r


@dataclass(frozen=True, eq=False, kw_only=True)
class EstimatedMultiplicity:
    """The validated estimate, `estimate_multiplicity`, from the panel's PRE-`two_way_spike`
    row-discrepancies (`AnomalyResult.discrepancy` stacked over frames, (F,N,C)), never its scores:
    see this module's docstring."""

    discrepancy: Float[np.ndarray, "F N C"]

    def multiplicity(self, weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "F"]:
        disc = np.asarray(self.discrepancy, dtype=float)
        if disc.shape[:2] != np.shape(weights):
            raise ValueError(f"discrepancy {disc.shape} must be (F,N,C) matching weights {np.shape(weights)}")
        return estimate_multiplicity(disc, np.asarray(weights, dtype=float))

def n_eff_members(K: Float[np.ndarray, "F F"]) -> float:
    """`sum_i 1/r_i` -- the panel's effective member count, in [1, F] for any correlation matrix.

    Gives a duplicated block of size k+1 a total of 1 and each independent frame 1, which is the
    property `effrank` fails (see this module's docstring). This is the panel-level SUMMARY; the
    per-frame `frame_multiplicity` is what a weighted readout must actually use -- see
    `effective_weight`.
    """
    return float((1.0 / frame_multiplicity(K)).sum())


def effective_weight(discrepancy: Float[np.ndarray, "F N C"],
                      weights: Float[np.ndarray, "F N"]) -> Float[np.ndarray, "N"]:
    """(N,) the panel's redundancy-corrected total weight per language: `sum_i w[i] / r_i`.

    `discrepancy` is the PRE-`two_way_spike` field (`AnomalyResult.discrepancy`), not the score --
    see this module's docstring, the distinction is the difference between a gate pass and a gate
    failure. One-call convenience for a caller that has it; `Consensus` takes the `r` vector instead
    so the estimate is built once, upstream, rather than per reduction.

    THE DISCOUNT IS PER FRAME, NOT A PANEL SCALAR, and the difference is not cosmetic. The obvious
    form `sum_w * n_eff / F` is WRONG whenever the weights are unequal: duplicating an
    above-average frame grows `sum_w` faster than it grows `F`, so the ratio does not cancel and
    the corrected confidence still RISES. Measured on a synthetic panel of 6 independent frames
    with 3 copies of frame 0 appended: `sum_w` x1.686 against F x1.5, and the scalar form rises
    7.652 -> 8.659 even though `n_eff` correctly holds at ~5.96 throughout.

    Dividing each frame's own weight by its own multiplicity is exactly flat instead: a duplicate
    block of size k+1 each carrying weight w contributes (k+1)*w/(k+1) = w, one frame's worth, and
    an independent frame keeps its full weight because r_i == 1. This is the per-frame weight
    decorrelation the decorrelation spike proposed as variant A1 and never got to evaluate; the
    global-scalar variant A2 is the one that does not survive contact with unequal weights.
    """
    r = estimate_multiplicity(discrepancy, weights)
    return (np.asarray(weights, dtype=float) / r[:, None]).sum(0)


def effective_frames(discrepancy: Float[np.ndarray, "F N C"],
                      weights: Float[np.ndarray, "F N"]) -> float:
    """The panel's effective frame COUNT, for reporting (`discrepancy`, not score -- see above): `n_eff_members` of the
    common-factor-residual correlation, debiased. Measured on the pinned-14 embedder panel: 7.35 of 14
    (7.22 before the clip-bias correction). The
    raw-correlation form reads 3.14 on the same data, and the validity gate says that number is
    confounded by frames correctly agreeing.

    Use `effective_weight` for the actual confidence readout -- this scalar is a summary, and
    scaling `sum_w` by it is the mistake `effective_weight`'s docstring documents."""
    return float((1.0 / estimate_multiplicity(discrepancy, weights)).sum())
