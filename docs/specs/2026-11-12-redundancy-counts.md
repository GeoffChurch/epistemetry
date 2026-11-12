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
