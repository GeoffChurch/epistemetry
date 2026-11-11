"""How a panel's per-frame scores reduce to its consensus, resolved once by the caller: four Strategies and the presets
that combine them (docs/specs/2026-11-10-panel-evaluation.md, where every number below is measured).

- **The weight** (`FactorWeight`): how far the panel trusts each frame, from its noise floor. A frame's correlation
  with the consensus, `r = 1 - noise_floor`, is its loading on the panel's common factor, and `1 - r^2` its unique
  variance; every weight here is `loading^a / max(unique variance, floor)^b`. `UNIFORM` (0, 0) ignores reliability;
  `LOADING` (1, 0) is the loading; `R_SQUARED` (2, 0) the share of the frame's variance the factor explains
  (`frame_reliability`); `PRECISION` (1, 1) the factor model's optimal composite weight. In that order they trust the
  best frame more: on frames of reliability 0.98, 0.80 and 0.42 it holds 33%, 44.5%, 54% and 90% of the weight. Past
  half, it alone decides a weighted median, so its artifacts pass: that is the dial between using the best instrument
  and surviving its failure.
- **The scale** (`FrameScale`) the scores are compared on across frames: `RawScores` as each frame's scorer gives
  them, or `WithinFramePercentile`, each score's rank among its frame's own cells. For the score the raw scale is the
  better: detection and efficiency agree to 0.004, and raw scores filter an artifact better (its AUC's distance from
  0.5 is 0.167 against 0.189 in the best frame, 0.070 against 0.093 in a random one, with `LOADING` weights).
- **The location** (`Location`) across frames: `LowerMedian`, robust to a lone frame holding under half the weight,
  or `Mean`, which leaks that frame's artifacts (−0.03 on average, −0.13 at worst) and gains efficiency only where one
  instrument is far better than the rest; per-frame scores are spiky, so the mean's efficiency under Gaussian noise
  does not apply.
- **The conflict** (`Disagreement`), on its own scale, not the score's. It has two jobs: to read high where the frames
  split, against a unanimous error (which frames of unequal sensitivity flag by unequal amounts) and against a clean
  cell (which a frame may score slightly above its many exact zeros). No measure does both best; each is a point on
  one trade, AUC against the unanimous error and against the clean cell, with `LOADING` weights and 3% of cells
  corrupted:

  | conflict | split vs unanimous | split vs clean |
  |---|---|---|
  | `InterquartileWidth(scale=RawScores())` | 0.615 | **0.929** |
  | `VoteSplit(flag=TopShare(share=StatedShare(tau=0.1)))` | 0.743 | 0.889 |
  | `VoteSplit(flag=AboveScore(cut=1.0))` | 0.820 | 0.852 |
  | `VoteSplit(flag=TopShare(share=StatedShare(tau=0.2)))` | 0.833 | 0.824 |
  | `InterquartileWidth(scale=WithinFramePercentile())` | **0.867** | 0.773 |

  The vote's flags are their own Strategy (`Flag`). On each frame's top share (`TopShare`), the best τ (by the two
  jobs' mean) grows with the share of cells in error, less than in proportion: 0.125 at 1%, 0.15 at 2% to 3%, 0.175
  at 5%, 0.25 at 10% and 15%, several times the error share because a frame does not rank every error in its own top. So τ set to
  the error share does badly (0.537 and 0.812 at 3%), and its square root overshoots past 10% (0.782 and 0.612 at
  15%). `CoflaggedShare`, which estimates the share from the panel, reads it several times too high, and higher on a
  split panel than a unanimous one, so its τ moves with the very thing the conflict reads: of the 72 cells at the six
  shares measured (1% to 15%), it is undominated in 4 at power 1 and 14 at power 0.5, all at 10% and 15%.

  A cut on the score (`AboveScore`) needs no share: each frame flags what it scores above one noise unit, so the share
  flagged follows the errors and a split panel flags as a unanimous one does. At a cut of 1 it is undominated in 65
  of the 72 cells (69 under `coembedding_em`), level with the inter-quartile widths (70 on percentiles, 68 on raw) and
  ahead of every stated τ (35 to 43 at 0.1 to 0.2); a stated τ can tie it at one share, but no single τ does so at
  every share. A cut of 1.25 leans to the clean cell and 0.75 to the unanimous error, the better from 10% up.

Confidence is `Σ w/r` over the weights.

The presets, one per operating point (every value of every Strategy is undominated somewhere, so all stay
selectable; these are the combinations a caller is known to want):

- `BALANCED` (`LOADING`; `RawScores`, `LowerMedian`; `InterquartileWidth` on `WithinFramePercentile`): reliable
  frames count for more, and the best of three decides alone only when its loading exceeds the other two's together;
  against `R_SQUARED` it gives back at most 0.024 of detection and 0.067 of efficiency in any cell, and gains up to
  0.16 in filtering an artifact in the best frame (its AUC's distance from 0.5). Conflict is disagreement about which
  cells are anomalous, with no parameter, and the best of any measure at the two jobs' mean at 10% and 15% (0.780 and
  0.736). The vote at a cut of 1 has the better mean from 1% to 5% (0.850 against 0.834 at 1%) and catches a split
  better in the injection battery (0.88 and 0.92 against 0.79 and 0.85 on 6 and 14 embedders), but reads a unanimous
  error as conflict more (0.60 and 0.66 against 0.46 and 0.40), the larger loss on that battery; it stays selectable.
  Its score is undominated in 6, 9 and 9 of the 12 cells at 1%, 3% and 10%.
- `ROBUST` (`UNIFORM`; `RawScores`, `LowerMedian`; `InterquartileWidth` on `RawScores`): the best at filtering an
  artifact in the most reliable frame (undominated in 9 to 10 of 12 cells). Reliability is ignored, so a blind frame
  counts as much as the best: on three frames of unequal quality detection falls by 0.06 to 0.09 against `R_SQUARED`.
  Conflict is the best at separating a split from a clean cell (0.933, 0.911 and 0.846 at the three shares, level with
  the upper-spread scale at 1%), and reads a unanimous error of unequal sizes as conflict.

No preset puts efficiency first. The mean on raw scores ranks a unanimous error's size best where quality is unequal,
by at most 0.06 of Spearman, and lets an artifact in the best frame through (AUC about 0.95); no caller is known to
want that trade, and each part of it stays selectable.

The combination that was this library's only reduction before the evaluation (`R_SQUARED`; `RawScores`,
`LowerMedian`; `InterquartileWidth` on `RawScores`) has no preset: it is spelled out by a caller who wants it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from epistemetry._shape import Bool, Float
from epistemetry.panel.moments import weighted_quantile


@dataclass(frozen=True, kw_only=True)
class FactorWeight:
    """A frame's weight from its noise floor: `r^loading_power / max(1 - r^2, unique_floor)^unique_power` with
    `r = clip(1 - noise_floor, 0, 1)` (this module's docstring). Every field is required: `unique_floor` bounds the
    weight of a frame whose unique variance nears 0, and is unused where `unique_power` is 0."""

    loading_power: float
    unique_power: float
    unique_floor: float

    def __post_init__(self) -> None:
        for name, power in (("loading_power", self.loading_power), ("unique_power", self.unique_power)):
            if not (math.isfinite(power) and power >= 0.0):
                raise ValueError(f"{name} is a finite power >= 0, got {power}")
        if not (math.isfinite(self.unique_floor) and 0.0 <= self.unique_floor < 1.0):
            raise ValueError(f"unique_floor is a variance in [0, 1), got {self.unique_floor}")
        if self.unique_power > 0.0 and self.unique_floor == 0.0:
            raise ValueError("a weight on the unique variance needs unique_floor > 0, or a perfect frame's is infinite")

    def weights(self, noise_floor: Float[np.ndarray, "*shape"]) -> Float[np.ndarray, "*shape"]:
        r = np.clip(1.0 - np.asarray(noise_floor, dtype=float), 0.0, 1.0)
        return r ** self.loading_power / np.maximum(1.0 - r ** 2, self.unique_floor) ** self.unique_power


#: Every frame alike (this module's docstring).
UNIFORM = FactorWeight(loading_power=0.0, unique_power=0.0, unique_floor=0.0)
#: The loading, the frame's correlation with the consensus.
LOADING = FactorWeight(loading_power=1.0, unique_power=0.0, unique_floor=0.0)
#: The share of the frame's variance the consensus explains, `frame_reliability`, bit for bit.
R_SQUARED = FactorWeight(loading_power=2.0, unique_power=0.0, unique_floor=0.0)
#: The factor model's composite weight, loading over unique variance; a unique variance under 0.02 counts as 0.02, so
#: no frame weighs more than 50.
PRECISION = FactorWeight(loading_power=1.0, unique_power=1.0, unique_floor=0.02)


class FrameScale(Protocol):
    """The scale each frame's scores are put on before they are compared across frames: (F, N, C) to (F, N, C)."""

    def rescale(self, values: Float[np.ndarray, "F N C"]) -> Float[np.ndarray, "F N C"]: ...


@dataclass(frozen=True, kw_only=True)
class RawScores:
    """The scores as each frame's scorer gives them."""

    def rescale(self, values: Float[np.ndarray, "F N C"]) -> Float[np.ndarray, "F N C"]:
        return values


@dataclass(frozen=True, kw_only=True)
class WithinFramePercentile:
    """Each score's rank among its own frame's cells over its count, ties at their average rank, a missing (NaN) score
    missing. A frame's percentiles depend on its own cells only, so they commute with merging Opinions, which
    concatenates frames."""

    def rescale(self, values: Float[np.ndarray, "F N C"]) -> Float[np.ndarray, "F N C"]:
        flat = np.asarray(values, dtype=float).reshape(len(values), -1)
        counts = (~np.isnan(flat)).sum(1, keepdims=True)
        return (np.stack([_average_ranks(row) for row in flat]) / np.maximum(counts, 1)).reshape(np.shape(values))


def _average_ranks(x: Float[np.ndarray, "M"]) -> Float[np.ndarray, "M"]:
    """Ranks 1..n of the finite entries, ties at their average, NaN where missing (`scipy.stats.rankdata`'s
    `nan_policy="omit"`, which this numpy-only module cannot import)."""
    out = np.full(len(x), np.nan)
    finite = np.flatnonzero(~np.isnan(x))
    order = finite[np.argsort(x[finite], kind="stable")]
    v = x[order]
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    ends = np.r_[starts[1:], len(v)]
    out[order] = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    return out


class Location(Protocol):
    """The consensus across frames: (N, C, F) scaled scores and (N, 1, F) weights to (N, C)."""

    def locate(self, values: Float[np.ndarray, "N C F"], weights: Float[np.ndarray, "N 1 F"]
               ) -> Float[np.ndarray, "N C"]: ...


@dataclass(frozen=True, kw_only=True)
class LowerMedian:
    """The weighted lower median, `weighted_median`."""

    def locate(self, values: Float[np.ndarray, "N C F"], weights: Float[np.ndarray, "N 1 F"]
               ) -> Float[np.ndarray, "N C"]:
        return weighted_quantile(values, weights, 0.5)


@dataclass(frozen=True, kw_only=True)
class Mean:
    """The weighted mean; NaN where the weights sum to 0."""

    def locate(self, values: Float[np.ndarray, "N C F"], weights: Float[np.ndarray, "N 1 F"]
               ) -> Float[np.ndarray, "N C"]:
        w = np.broadcast_to(weights, values.shape)
        total = w.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, (values * w).sum(-1) / np.where(total > 0, total, 1.0), np.nan)


class Disagreement(Protocol):
    """How far the frames disagree about each cell, the conflict: the (F, N, C) fiber and its (F, N) weights to (N, C),
    NaN where no frame weighs. It reads the fiber as each frame's scorer gave it and puts it on whatever scale it
    needs, so the conflict's scale is its own, not the score's."""

    def conflict(self, values: Float[np.ndarray, "F N C"], weights: Float[np.ndarray, "F N"]
                 ) -> Float[np.ndarray, "N C"]: ...


@dataclass(frozen=True, kw_only=True)
class InterquartileWidth:
    """The weighted inter-quartile width of the frames' scores on `scale`, per cell: wide only when the weight splits
    into camps, so a lone dissenter outside the quartiles, or a down-weighted one, reads 0 (`weighted_quantile`).
    What it measures is its scale's: on `RawScores` the spread of the scores' size, so frames that all flag a cell by
    different amounts read as conflict; on `WithinFramePercentile` disagreement about which cells rank high, so a
    clean cell one frame scores slightly above its many exact zeros reads as conflict too."""

    scale: FrameScale

    def conflict(self, values: Float[np.ndarray, "F N C"], weights: Float[np.ndarray, "F N"]
                 ) -> Float[np.ndarray, "N C"]:
        Sf = np.moveaxis(self.scale.rescale(values), 0, -1)       # (N, C, F)
        Wf = np.moveaxis(np.asarray(weights, dtype=float), 0, -1)[:, None, :]
        return weighted_quantile(Sf, Wf, 0.75) - weighted_quantile(Sf, Wf, 0.25)


class FlagShare(Protocol):
    """The share τ of its own cells a frame flags: from the frames' within-frame percentiles (F, M) over all M cells,
    NaN where missing, and their (F, N) weights, a τ in (0, 1)."""

    def share(self, percentiles: Float[np.ndarray, "F M"], weights: Float[np.ndarray, "F N"]) -> float: ...


@dataclass(frozen=True, kw_only=True)
class StatedShare:
    """τ as stated: the share of cells the caller expects a frame to flag."""

    tau: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tau) and 0.0 < self.tau < 1.0):
            raise ValueError(f"tau is a share of cells in (0, 1), got {self.tau}")

    def share(self, percentiles: Float[np.ndarray, "F M"], weights: Float[np.ndarray, "F N"]) -> float:
        return self.tau


@dataclass(frozen=True, kw_only=True)
class CoflaggedShare:
    """τ from the panel: `(K / M) ** power`, K / M the share of cells the frames flag together, fitted to how their
    top-k lists overlap beyond chance as k grows. `power` is required: at 1 τ is that share itself; the vote wants a
    larger τ than the share in error (a frame does not rank every error in its own top), and at 1%, 3% and 10% of cells
    in error the best stated τ was about the square root of the share, so 0.5 is the rule those runs suggested. Held
    out at 2% and 5% the rule holds when the true share is used, and at 15% it overshoots (this module's docstring).

    The model: K cells every frame ranks above the rest, each frame in its own order, and the rest ranked
    independently. Two frames' top k then share about k^2 / K cells while k <= K (two random k-subsets of the K) and
    K + (k - K)^2 / (M - K) past it (the K, and chance among the rest); less the k^2 / M of two independent lists, that
    excess is a curve g_K(k) that bends at K. The weighted mean excess over pairs of frames, at every k up to M / 2, is
    fitted by s g_K(k) in least squares with weights 1 / k^2 (the excess's variance grows as k^2 / M), s in closed
    form for each K, and the K of the smallest residual kept. On planted panels it recovers K exactly, and within a
    cell where the errors stand 4 sds above the frames' noise; s, the share of the curve the model explains, falls
    toward 0 where the frames detect too weakly to co-flag (about 0.1 at 2 sds), and τ there is the fit's best guess
    at nothing in particular.

    The maximum of the excess's covariance is at K too, in expectation, but past K it falls only as -2K / M per cell,
    within noise of flat, so its argmax wanders right; the fit reads the bend from the whole curve. A pair weighs the
    product of the two frames' weights, summed over languages, so a blind frame's ranks count for little.

    On the simulated panels it does not find the share in error: at 2% it reads about 0.1 on a unanimous panel and
    0.2 to 0.3 on a split one, and at 15% about 0.2 and 0.25. Cells every frame finds unusual co-flag whether or not
    they are errors (the simulator's references are shared by every embedder), and where half the frames carry the
    errors the overlap curve blends pairs that share them with pairs that do not, which the one-bend model does not
    describe. As the vote's τ it is undominated only at 10% and 15%, in 4 of the 72 cells measured at power 1 and 14
    at power 0.5 (this module's docstring)."""

    power: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.power) and self.power > 0.0):
            raise ValueError(f"power is finite and positive, got {self.power}")

    def share(self, percentiles: Float[np.ndarray, "F M"], weights: Float[np.ndarray, "F N"]) -> float:
        U = np.where(np.isnan(percentiles), -np.inf, np.asarray(percentiles, dtype=float))
        F, M = U.shape
        if F < 2:
            raise ValueError("a share estimated from co-flagging needs at least two frames")
        if M < 4:
            raise ValueError(f"a share estimated from co-flagging needs at least four cells, got {M}")
        k = np.arange(1, M // 2 + 1, dtype=float)
        cuts = 1.0 - k / M                                          # a frame's top k: u > 1 - k / M
        W = np.asarray(weights, dtype=float)
        W = W / W.max() if W.max() > 0 else W       # the fit is scale-free in the weights; tiny ones underflow as products
        flagged = np.stack([M - np.searchsorted(np.sort(u), cuts, side="right") for u in U]).astype(float)
        excess = np.zeros(len(k))
        total = 0.0
        for f in range(F):
            for g in range(f + 1, F):
                omega = float((W[f] * W[g]).sum())
                if omega <= 0.0:
                    continue
                both = M - np.searchsorted(np.sort(np.minimum(U[f], U[g])), cuts, side="right")
                excess += omega * (both - flagged[f] * flagged[g] / M)
                total += omega
        if total <= 0.0:
            raise ValueError("no two frames weigh together, so no share co-occurs")
        excess /= total
        return float((_bend(excess, k, M) / M) ** self.power)


def _bend(excess: Float[np.ndarray, "K"], k: Float[np.ndarray, "K"], M: int) -> int:
    """`CoflaggedShare`'s fit: the K in 1..len(k) minimizing the weighted residual of `excess` on s g_K, s free.
    g_K is b k^2 up to K (b = 1/K - 1/M) and a0 + a1 k + a2 k^2 past it, so every sum the fit needs is a prefix or
    suffix sum of w k^j and w k^j excess, j <= 4: linear in len(k), not quadratic."""
    w = 1.0 / k ** 2
    powers = np.stack([w * k ** j for j in range(5)])                       # (5, K): w k^j
    moments = np.stack([w * k ** j * excess for j in range(3)])             # (3, K): w k^j excess
    pre_p, pre_m = np.cumsum(powers, 1), np.cumsum(moments, 1)
    suf_p, suf_m = powers.sum(1, keepdims=True) - pre_p, moments.sum(1, keepdims=True) - pre_m
    K = k                                                                   # every candidate bend at once
    b = 1.0 / K - 1.0 / M
    a0, a1, a2 = K + K ** 2 / (M - K), -2.0 * K / (M - K), 1.0 / (M - K) - 1.0 / M
    cross = b * pre_m[2] + a0 * suf_m[0] + a1 * suf_m[1] + a2 * suf_m[2]
    square = (b ** 2 * pre_p[4] + a0 ** 2 * suf_p[0] + 2 * a0 * a1 * suf_p[1]
              + (a1 ** 2 + 2 * a0 * a2) * suf_p[2] + 2 * a1 * a2 * suf_p[3] + a2 ** 2 * suf_p[4])
    explained = np.where(square > 0, cross ** 2 / np.where(square > 0, square, 1.0), 0.0)
    return int(K[int(np.argmax(explained))])                                # least residual = most explained


class Flag(Protocol):
    """Which cells each frame flags, for `VoteSplit`: from the (F, N, C) fiber, NaN where missing, and its (F, N)
    weights, a boolean (F, N, C), False where missing. Each frame's flags may be decided from its own scores alone or
    from the panel's."""

    def flags(self, values: Float[np.ndarray, "F N C"], weights: Float[np.ndarray, "F N"]
              ) -> Bool[np.ndarray, "F N C"]: ...


@dataclass(frozen=True, kw_only=True)
class TopShare:
    """A frame flags its own top `share` of cells: its within-frame percentile above 1 - τ. Scale-free, so it asks
    nothing of the scorer's units, but the best τ grows with the share of cells in error (this module's docstring)."""

    share: FlagShare

    def flags(self, values: Float[np.ndarray, "F N C"], weights: Float[np.ndarray, "F N"]
              ) -> Bool[np.ndarray, "F N C"]:
        U = WithinFramePercentile().rescale(values)                 # (F, N, C)
        tau = self.share.share(U.reshape(len(U), -1), np.asarray(weights, dtype=float))
        return np.nan_to_num(U, nan=-np.inf) > 1.0 - tau


@dataclass(frozen=True, kw_only=True)
class AboveScore:
    """A frame flags the cells it scores above `cut`, on its scorer's own scale. Each frame decides from its own scores,
    so a panel where half the frames carry the errors flags them as one where all do, and with more cells in error
    more clear the cut: the share flagged follows the errors with nothing estimated. The cut means something only
    where the scores are in noise units: the library's scorers' (`two_way_spike`, a robust z) are, and on them a cut
    of 1 is one noise unit, the best or level with it from 1% to 5% of cells in error and 0.75 at 10% to 15% (this
    module's docstring). Scores in other units need a cut of their own."""

    cut: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.cut):
            raise ValueError(f"cut is a finite score, got {self.cut}")

    def flags(self, values: Float[np.ndarray, "F N C"], weights: Float[np.ndarray, "F N"]
              ) -> Bool[np.ndarray, "F N C"]:
        return np.nan_to_num(np.asarray(values, dtype=float), nan=-np.inf) > self.cut


@dataclass(frozen=True, kw_only=True)
class VoteSplit:
    """Each frame votes a cell flagged or not (`flag`); the conflict is how evenly the weight divides, 4 p (1 - p) with
    p the weighted share voting flagged: 0 when the frames agree either way, 1 at an even split. A unanimous error of
    unequal sizes clears every frame's flag and reads 0, as on percentiles; a clean cell one frame scores slightly
    above its exact zeros clears none and reads 0, as on raw scores. Integrated over a uniform τ, `TopShare`'s vote
    would be the percentiles' weighted mean difference, which reads that clean cell as conflict: the cut at the top is
    what does the work, so where it sits is not a nuisance."""

    flag: Flag

    def conflict(self, values: Float[np.ndarray, "F N C"], weights: Float[np.ndarray, "F N"]
                 ) -> Float[np.ndarray, "N C"]:
        V = np.asarray(values, dtype=float)
        W = np.asarray(weights, dtype=float)
        Wc = np.where(~np.isnan(V), W[:, :, None], 0.0)
        total = Wc.sum(0)
        if not ((Wc > 0).sum(0) >= 2).any():
            # No cell has two frames that weigh: every vote is unanimous whatever the flags, so none are asked for.
            return np.where(total > 0, 0.0, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(total > 0, (Wc * self.flag.flags(V, W)).sum(0) / np.where(total > 0, total, 1.0), np.nan)
        return 4.0 * p * (1.0 - p)


@dataclass(frozen=True, kw_only=True)
class Readout:
    """What a stored Opinion's fiber is read through: the score's scale and location, and the conflict's own
    `Disagreement`. The weights are the Opinion's own."""

    scale: FrameScale
    location: Location
    conflict: Disagreement


@dataclass(frozen=True, kw_only=True)
class Reduction:
    """A whole reduction from noise floors and scores: the weight the Opinion is built with, and its readout."""

    weight: FactorWeight
    readout: Readout


#: Reliable frames count for more; conflict is disagreement about which cells are anomalous (this module's docstring).
BALANCED = Reduction(weight=LOADING, readout=Readout(scale=RawScores(), location=LowerMedian(),
                                                    conflict=InterquartileWidth(scale=WithinFramePercentile())))
#: The best at surviving the most reliable frame's failure (this module's docstring).
ROBUST = Reduction(weight=UNIFORM, readout=Readout(scale=RawScores(), location=LowerMedian(),
                                                  conflict=InterquartileWidth(scale=RawScores())))
