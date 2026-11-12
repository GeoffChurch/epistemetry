# How a panel's frames are counted: maximum diversity and the reading of a correlation

`epistemetry.panel.redundancy` turned each frame's multiplicity into two Strategies under one composition, `Redundancy`:
how a residual frame–frame correlation reads as similarity (`CorrelationReading`) and how frames are counted over it (`MemberCount`).
`MEMBER_SUM`, the validated composition, is unchanged: `PositivePart` read by `RowSum`.

Two questions prompted it.

1. **The member sum can fall when a frame joins.**
   Two independent frames read 2.
   A third correlated 0.5 with both reads 1.833, because the newcomer raises both incumbents' multiplicity while counting only one half itself.
   The confidence $\sum_i w_i/r_i$ falls with it.
   Leinster and Meckes' maximum diversity, $D = 1/\min_p p^\top S p$ over the simplex, cannot fall (the old maximizer stays feasible), agrees with the member sum on exact duplicates, independent frames and equicorrelated frames, and reads 2.0 there.
   `MaxDiversityShare` turns it into per-frame multiplicities $r_i = 1/(D p_i)$, which sum to $D$ and are at least 1 by the optimality conditions.
   A frame outside the maximizer's support has $r_i = \infty$: the others already account for it.
   The solver is `epistemetry.stats.diversity`, with two Strategies of its own: `ConvexProgram` (positive semidefinite similarity, scales) and `SubsetSearch` (exact for any nonnegative similarity, $2^F$ subsets).
2. **Why negative correlations are clipped.**
   `PositivePart` reads an anti-correlated pair as diversity.
   The alternative, `SharedVariance` ($K \circ K$), reads it as duplication, which it is in information terms; it is positive semidefinite, and its null excess is $1/\text{cells}$ rather than $1/\sqrt{2\pi\,\text{cells}}$.

## The synthetic battery

`experiments/redundancy_counts.py --seeds 40 --workers 24`, mean ± standard error over seeds.

**Null** (independent frames, $n_\text{eff}/F$ after the null correction; 1 is right):

| arm | F5/150 | F5/1000 | F14/150 | F14/1000 |
|---|---|---|---|---|
| positive/sum (`MEMBER_SUM`) | 0.981 ± 0.006 | 0.993 ± 0.001 | 0.971 ± 0.004 | 0.988 ± 0.002 |
| positive/maxdiv | 0.980 ± 0.006 | 0.993 ± 0.001 | 0.961 ± 0.004 | 0.986 ± 0.002 |
| shared/sum | 0.997 ± 0.001 | 1.000 ± 0.000 | 0.992 ± 0.001 | 0.999 ± 0.000 |
| shared/maxdiv | 0.997 ± 0.001 | 1.000 ± 0.000 | 0.992 ± 0.001 | 0.999 ± 0.000 |

**Duplication ladder** (6 independent frames plus $k$ exact copies of frame 0; confidence relative to $k=0$; flat is right):

| arm | k1 | k2 | k3 |
|---|---|---|---|
| positive/sum (`MEMBER_SUM`) | 1.012 ± 0.001 | 1.011 ± 0.001 | 1.011 ± 0.001 |
| positive/maxdiv | 1.005 ± 0.001 | 1.006 ± 0.001 | 1.013 ± 0.002 |
| shared/sum | 0.938 ± 0.001 | 0.808 ± 0.001 | 0.701 ± 0.002 |
| shared/maxdiv | 0.951 ± 0.001 | 0.888 ± 0.002 | 0.857 ± 0.002 |

**Monotonicity** (a two-factor correlated panel grown one frame at a time to F = 10; falls of the undebiased count per growth, never is right):

| arm | runs' falls | worst fall | final count |
|---|---|---|---|
| positive/sum (`MEMBER_SUM`) | 0.200 ± 0.073 | 0.014 ± 0.006 | 6.949 ± 0.146 |
| positive/maxdiv | 0 | 0 | 7.029 ± 0.138 |
| shared/sum | 0.025 ± 0.025 | 0.000 | 8.142 ± 0.145 |
| shared/maxdiv | 0 | 0 | 8.184 ± 0.139 |

## What it says

**The clip is load-bearing, not only a modelling choice.**
`SharedVariance` fails the duplication ladder: three copies of one frame cut the confidence to 0.70 of a panel without them (0.86 under maximum diversity), where a copy should change nothing.
The mechanism is `common_factor_residual`: each frame is regressed on the leave-one-out mean of the others, so once frame 0's copies are in that mean, the others' residuals anti-correlate with the copies (−0.36 on average at three copies, against +0.005 among the others).
`PositivePart` discards those negative correlations; `SharedVariance` squares them into redundancy that is not there.
Its better null (0.992 against 0.971 at F = 14, 150 cells) does not buy that back.
By the keep-the-frontier rule it stays until the owner decides: it is best on the null, and dominated on the ladder by a margin far outside its error.
A residual that did not induce negative correlation under duplication could put it back on the frontier.

**Maximum diversity over the positive part is the candidate.**
It never falls, by construction and in every grown panel; the member sum fell in one growth run in five, by little on these panels (0.014 at worst on average) and by 0.167 on the constructed case above.
Its ladder is as flat as the member sum's.
Its null is lower at F = 14 and 150 cells (0.961 against 0.971, about two standard errors), the one cell where the two differ.

**Not yet measured, and needed before any default moves:** the validity gate and the calibration slope, which need a real panel (the pinned 14-embedder grid the member sum was validated on), and the composition precision (±0.5 members for the member sum).
The gate is a property of $K$ before any reading, so it cannot change; the calibration slope can.
`MEMBER_SUM` stays the only preset until then.

## The common component, and what a negative correlation means (2026-11-12, second pass)

A proposal from a consuming project held that the residual step induces about $-1/(F-1)$ between independent frames and that the clip's job was to discard it.
It does not: the leave-one-out regressor exists to avoid that artefact (`common_factor_residual`'s docstring measured $-0.0003$), and the null above reads independent frames as independent.
The anti-correlation the ladder exposed is specific to duplication: copies of one frame dominate every other frame's leave-one-out mean.

Three questions followed, each answered by measurement or by derivation.

**Orientation is a dead end.**
A sign-flipped copy of a frame residualizes to a correlation of $-1$ with it, because the regression fits each frame's slope, so flipping each residual by the sign of its slope looked like the fix.
On the battery it made things worse: three copies' confidence fell from 1.03 to 0.78 under the positive part and the null fell from 0.974 to 0.961 at F = 14, 150 cells.
An independent frame's slope is near zero, its sign is noise, and that noise is correlated with the very residual correlations being read.

**|ρ| is dominated by ρ².**
Both read a negative correlation as redundancy, but on every cell of the battery, under either common component, |ρ| is worse: a null of 0.964 against 0.993 at F = 14, 150 cells, three copies at 0.545 against 0.713 (plain mean) and 0.835 against 0.936 (weighted), a flipped twin at 0.922 against 1.012.
It was never added.

**Whether anti-correlated frames are worth more than two depends on the location, so it is not a free reading.**
With error correlation $\rho$ between one pair and the rest independent, a weighted mean's effective number is exactly $F^2 / \mathbf 1^\top R \mathbf 1$ (simulated to two decimals), which exceeds F when $\rho < 0$.
The panel's default location is `LowerMedian`, and a median gains much less from cancelling errors: at F = 5 and $\rho = -0.9$ the mean's effective number is 1.57 times that of independent frames and the median's 1.17 times; on the positive side the two shrink in the same proportion (0.73 at $\rho = 0.9$).
Counting cancelling errors needs a multiplicity below 1, which `Opinion` refuses (a frame duplicates itself), and under the mean the exact count is per cell, $(\sum w)^2 / \sqrt w^\top R \sqrt w$, not per frame.
Not built: whether it would matter depends on how much genuine anti-correlation a real panel's residuals hold beyond noise, which is the first thing to measure on one.

**The multiplicity-weighted regressor.**
`MultiplicityWeightedMean(rounds)` weights each other frame by $1/r$ in a frame's regressor, iterated from the plain mean, so k copies weigh as one frame.
It is a third Strategy of `Redundancy`, `common`, beside the reading and the count; `MEMBER_SUM` keeps `LeaveOneOutMean`.

`experiments/redundancy_counts.py --seeds 40 --workers 24`, the ladder with a sign-flipped copy added ("flip"; 1 is right):

| arm | null F14/150 | k1 | k2 | k3 | flip |
|---|---|---|---|---|---|
| loo/positive/sum (`MEMBER_SUM`) | 0.971 ± 0.004 | 1.012 ± 0.001 | 1.011 ± 0.001 | 1.011 ± 0.001 | 0.814 ± 0.003 |
| loo/positive/maxdiv | 0.961 ± 0.004 | 1.005 ± 0.001 | 1.006 ± 0.001 | 1.013 ± 0.002 | 0.862 ± 0.003 |
| loo/shared/sum | 0.992 ± 0.001 | 0.938 ± 0.001 | 0.808 ± 0.001 | 0.701 ± 0.002 | 0.992 ± 0.001 |
| loo/shared/maxdiv | 0.992 ± 0.001 | 0.951 ± 0.001 | 0.888 ± 0.002 | 0.857 ± 0.002 | 0.998 ± 0.001 |
| weighted/positive/sum | 0.969 ± 0.004 | 1.013 ± 0.001 | 1.012 ± 0.001 | 1.012 ± 0.002 | 0.875 ± 0.003 |
| weighted/positive/maxdiv | 0.960 ± 0.004 | 1.010 ± 0.001 | 1.017 ± 0.001 | 1.019 ± 0.001 | 1.063 ± 0.004 |
| weighted/shared/sum | 0.992 ± 0.001 | 0.983 ± 0.000 | 0.958 ± 0.001 | 0.931 ± 0.001 | 0.998 ± 0.001 |
| weighted/shared/maxdiv | 0.992 ± 0.001 | 0.988 ± 0.000 | 0.980 ± 0.000 | 0.976 ± 0.000 | 1.002 ± 0.000 |

The other null cells change by at most 0.002 between common components.

**`MEMBER_SUM` fails a flipped twin.**
A negated copy of one of six frames cuts its confidence to 0.81 of the panel without it, where a copy should change nothing.
The twin dominates the original's regressor, the original's residual takes on the other frames, and the positive part reads that as redundancy among everyone; the clip then counts the twin itself as independent.
Weighting the regressor moves it to 0.875; reading the square instead fixes it under either common component.

**The weighted regressor with the squared reading and maximum diversity is the candidate.**
Best null in every cell, never falls as a panel grows, a flipped twin at 1.002, and copies within 2.4% of flat (0.976 at three).
`MEMBER_SUM` keeps the flatter copies ladder (1.1% over); they are on the frontier together.
On the battery, `loo/shared/*` is beaten by `weighted/shared/*` in every cell but costs four residual passes to its one, so both stay.

**Before any of it becomes a preset or default,** on the pinned 14-embedder grid: the validity gate (a property of K, which the common component changes, so it must be rerun for `MultiplicityWeightedMean`), the calibration slope of each candidate, and the mass of negative residual correlation beyond the null, which decides whether a location-derived count for cancelling errors is worth building.

## On the real panel (2026-11-12)

The eight compositions on the pinned 14-embedder grid (30000 cells), through the validity gate, the duplication ladder with a negated copy, and the calibration slope:

| arm | n_eff of 14 | gate (≤ 1.3) | k1 | k3 | negated copy | calibration slope [95% CI] |
|---|---|---|---|---|---|---|
| loo/positive/sum (`MEMBER_SUM`) | 7.35 | 1.0867 | 1.009 | 0.980 | 1.057 | −1.134 [−1.319, −0.950] |
| loo/positive/maxdiv | 7.46 | 1.0867 | 1.015 | 0.996 | 1.072 | −1.130 [−1.314, −0.946] |
| loo/shared/sum | 7.33 | 1.0867 | 0.999 | 0.963 | 1.007 | −1.070 [−1.248, −0.893] |
| loo/shared/maxdiv | 7.62 | 1.0867 | 0.993 | 0.972 | 1.003 | −1.056 [−1.231, −0.880] |
| weighted/positive/sum | 6.99 | 1.2087 | 1.003 | 1.001 | 1.020 | −1.144 [−1.336, −0.955] |
| weighted/positive/maxdiv | 7.24 | 1.2392 | 1.000 | 0.999 | 1.005 | −1.139 [−1.328, −0.950] |
| weighted/shared/sum | 7.27 | 1.0968 | 1.003 | 0.995 | 1.010 | −1.068 [−1.246, −0.888] |
| weighted/shared/maxdiv | 7.43 | 1.1799 | 0.997 | 0.995 | 0.996 | −1.076 [−1.251, −0.898] |

Every arm passes the gate and calibrates: every interval holds −1, and the squared reading sits closest to it.
The weighted regressor flattens the real ladder and narrows the gate's margin, since its K depends on the multiplicities.

**The real panel's anti-correlation is the common-factor model's, not cancelling errors.**
63% of its residual off-diagonals lie below −3 null standard deviations (mean negative part −0.146 against 0.0023 under the null), and the weighted regressor barely moves that.
The most negative pairs cross blocks of near-duplicate embedders, whose raw correlations with each other match the panel's; the negatives survive collapsing the largest block to one member.
Removing one common factor from a panel of several blocks subtracts every other block's factor from each frame, so frames in different blocks anti-correlate while their errors are independent.
A count crediting anti-correlation as cancelling errors would credit that as evidence, and is not built; the clip reads it as independence, which is right here, and the squared reading as redundancy, which is not, though it calibrates as well.
What would reopen it: a residual that removes the block factors too (a k-factor model), after which a remaining negative correlation could be error cancellation.


## Small panels and noisy copies (2026-11-12, third pass)

**At five frames no composition is accurate enough to rank.**
On a five-embedder panel at 150 sentences, appending an exact duplicate of one frame (which should leave n_eff unchanged) moves it by 0.36 to 0.80 members rms on the real panel and 0.44 to 0.60 on 40 five-frame panels drawn from the pinned grid, against n_eff of 2.6 to 4.2, and the two orderings disagree.
The readings disagree about the level by nearly a member: the positive part reads that panel as 3.73 frames, the square as 2.64 to 2.88.

**On public panels the square lets a noisy copy raise confidence.**
Six compositions (all but `*/positive/maxdiv`, whose exact search is 2^F at F about 31) on WMT22 MQM (en-de, zh-en, en-ru) and SummEval coherence, each with 3 or 6 copies of one metric plus Gaussian noise at 0.1 or 0.5 of its sd, 5 seeds; mean log-ratio of mean confidence, injected over clean (0 is right):

| arm | 3 copies, noise 0.1 | 3 copies, noise 0.5 | 6 copies, noise 0.1 | 6 copies, noise 0.5 |
|---|---|---|---|---|
| uncounted | +0.098 | +0.051 | +0.198 | +0.109 |
| loo/positive/sum (`MEMBER_SUM`) | −0.030 | −0.002 | −0.099 | −0.013 |
| weighted/positive/sum | −0.020 | +0.006 | −0.067 | +0.003 |
| loo/shared/sum | −0.026 | +0.029 | −0.108 | +0.049 |
| weighted/shared/sum | −0.022 | +0.023 | −0.072 | +0.045 |
| loo/shared/maxdiv | −0.007 | +0.028 | −0.043 | +0.061 |
| weighted/shared/maxdiv | −0.004 | +0.026 | −0.028 | +0.062 |

Paired by seed against `MEMBER_SUM`, every squared reading rises more under noise 0.5, by 0.025 to 0.075 at t 3.6 to 16.3; on SummEval it rises more than the uncounted sum does.
A noisy copy's residual is its original's error plus independent noise, so it correlates with the original at sqrt(var e / (var e + var n)), and the square reads a moderate correlation as near-independence.
The positive part never lets a copy raise confidence, at the price of over-discounting near-exact copies (−0.099 at 6 copies, noise 0.1), the conservative direction.
The square reads these 30-metric panels a quarter larger (15.7 to 18.2 against 12.1 to 14.5); no test here says which level is right.
Confidence's rank correlation with the aggregate's error cannot decide it: one multiplicity per frame for the whole panel only reweights frames between groups, and the arms differ by at most 0.04 against intervals 0.11 to 0.35 wide.

**What would decide the level:** the calibration regression with its intercept anchored at single frames, where every composition reads n_eff = 1, rather than the free-intercept slope that every composition passes.

**Presets.** `MEMBER_SUM` remains the only one.
Each candidate operating point is either beaten on what it was for or untested:
the square's flatness under near-exact copies comes with an anti-conservative failure under noisy ones, which are the realistic kind (one model's sizes, one metric family's variants);
`weighted/positive/sum` is within noise of `MEMBER_SUM` on public panels, flatter on the 14-embedder ladder (k3 1.001 against 0.980, without an interval), with less gate margin (1.21 against 1.09) and a larger duplication bias at five frames (+0.60 against +0.38).
Every composition stays constructible; a preset waits for an operating point someone has and a measurement that shows it.
