# Evaluating the panel pipeline: which of its choices survive, and as what

Status: in progress; steps 1 to 3 done, and the loading weight added after them.
Issues: #29 (the reliability weight), #30 (`coembedding_em`), both answered by this evaluation.

## Why

`panel` reduces a panel of instruments to a verdict through a chain of choices, each a sensible robust heuristic, few derived from a model.
`models.panel_fit` is the model-based alternative, and no evaluation has said which is better on which axis.
Two of the plug-in's defaults are already known to fail in common cases:

- **Conflict measures magnitude, not disagreement.**
  `ConsensusResult` documents conflict as high "ONLY when reliable frames split", but on simulated embedder panels it reads a unanimous error at AUC 0.96 (`experiments/panel_battery.py`), because instruments of unequal sensitivity flag the same error by different amounts.
  Every real panel has instruments of unequal sensitivity.
- **The robustness claims fail on small panels.**
  With two frames the lower median is the minimum (an AND rule); with three, a lone dissenter is already conflict (`tests/test_panel_battery.py`).
  Three-judge panels are common.

The goal is the best final design: each choice that has a variant on the Pareto frontier becomes a required Strategy, the dominated variants are deleted, and the defaults are whole presets set at the edge.

## The pipeline, step by step

| step | today | theory | alternatives to measure |
|---|---|---|---|
| per-frame score | `two_way_spike`: geometric mean of positive robust z along both margins | heuristic "flagged along both" | the residual of Tukey's median polish (a fitted additive two-way model) |
| row discrepancy | 1 − weighted Pearson of a kernel row against the leave-one-out median | RSA's correlation distance; leave-one-out measured better (Spearman 0.693 against 0.465 at F = 5) | none planned |
| instrument weight | `(1 − nf)²`, the squared correlation with the consensus | weak: in a factor model the optimal composite weight is loading over unique variance, about `r / (1 − r²)`, unbounded as an instrument nears perfect | uniform; factor-model precision; `coembedding_em`'s reweighting (#30); `panel_fit`'s fitted reliability; an oracle from the simulator's truth, as the ceiling |
| score scale before reducing | each frame's robust z, raw | none: frames of unequal sensitivity are not on one scale | each frame's within-frame percentile, which makes conflict disagreement about the verdict |
| location across frames | weighted lower median | maximum likelihood under Laplace noise; robust, about 64% efficient under Gaussian noise | weighted mean (efficient, not robust) |
| spread across frames | weighted IQR | robust scale, breakdown 25% | to be decided by the scale axis above, not separately |
| confidence | `Σᵢ wᵢ / rᵢ` | ordinal: summed `r²` is not a precision | follows the weight: under precision weights it is a posterior precision |

The reliability scope (`AUDITING`/`POOLING`) and the instrument counting (`FrameCounting`, #28) are already Strategies and stay outside this evaluation, fixed at `AUDITING` and `IndependentFrames` (the simulated instruments are independent given their noise).

## The arms

- **Plug-in, per axis:** weight × scale × location, every combination, with the per-frame score as a fourth axis only if the first three leave it open.
- **`panel_fit`:** fed each embedder's per-cell scores as an instruments × items panel (cells are items).
  Its verdict has a score with an interval, a conflict separated from difficulty, and a reliability per instrument, so it is compared on every metric below and on interval coverage, which the plug-in does not offer.
- **Oracle weights:** computed from the simulator's true noise; not a candidate, the ceiling.
  If the oracle does not beat uniform weights in some regime, no weight can, and the weight axis is settled there.

## The simulator

`experiments/panel_battery.py`'s, extended.
`tests/panel_sim.py`: concepts share a rank-8 geometry at unit variance per dimension; each language's references lie near them; each embedder sees the references with its own noise.
Each embedder's true reliability per language is the fidelity of its kernel to the references' kernel (the median over concepts of the kernel rows' Pearson correlation, the diagonal left out): noise 0.2 is 0.98, 0.5 is 0.89, 1.0 is 0.64, 2.0 is 0.28, 50 is 0.
Corruptions can be graded: a vector moved toward another concept's by a size in (0, 1], so the efficiency metric has a true size to recover.
Corruptions as in the battery: REAL (every embedder), ARTIFACT (one), SPLIT (half, spanning the range of noise), each in 3% of cells.

Regimes, crossed:

- panel size: 3, 6 and 14 embedders;
- quality (`Regime`s): homogeneous (noise 0.7, reliability 0.80); a wide spread (0.2 to 1.5, reliability 0.98 to 0.42); one excellent instrument among weak ones (0.1 and 1.0: 0.995 and 0.64); one or two blind instruments (noise 50) beside a spread of 0.2 to 1.0.

The battery's artifact is made in the most reliable embedder, the hardest case for any weighting that trusts it: on the wide spread, today's plug-in lets it through at score AUC 0.66 with 6 embedders and 0.58 with 14 (`experiments/panel_battery.py --noise 0.2 1.5`).

25 seeds per cell.

## Metrics

1. **Reliability recovery:** Spearman correlation of each arm's instrument weights with the true quality.
2. **Detection:** AUC of the score on REAL cells.
3. **Artifact filtering:** distance of the score's AUC on ARTIFACT cells from 0.5.
4. **Conflict as disagreement:** AUC of conflict separating SPLIT cells from REAL cells.
   The documented meaning requires it high; today's design is expected to fail it.
5. **Efficiency:** correlation of the score with the true per-cell corruption size on a panel with no artifact, where the mean should win.
6. **Coverage** (`panel_fit` only): its intervals' coverage of the true score.
7. **Cost:** wall time per panel.

## Decision rule, stated before running

- A variant is kept unless it is significantly worse, both statistically (the seeds' 95% interval) and in effect, and the evaluation errs on the side of keeping: even a bad arm may be salvageable.
- Parsimony, a method's elegance and simplicity, is an axis of its own that no number measures, so there is no materiality margin, and a simpler arm is never dominated by a more elaborate one on the measured metrics alone.
- Deleting a variant needs the user; a deleted variant's numbers go to the wiki's dead-end record so it is not proposed again.
- `frontier` reports the cells where each arm is undominated on the measured metrics: information for that decision, not a deletion rule.
- The plug-in and `panel_fit` are compared under the same rule; neither replaces the other on the measured metrics alone.
- Survivors become required Strategies on `consensus_anomaly` and the fiber aggregators, with no library default.
  Presets, one per operating point a user has (for example robust-and-cheap, efficient, model-based), are whole combinations, documented with what each optimizes and gives up.
- `coembedding_em(iters > 0)` (#30) is one weight arm under the same rule.

This rule replaces the one first stated here (an arm beaten on every metric and tied on none deleted), after step 2 showed what it does; the ruling is the user's.

## Order of work

1. Extend the simulator with the regimes and the truth each metric needs.
2. Prototype every plug-in arm inside the experiment, not the library, so dominated arms never reach it.
3. Wire `panel_fit` as an arm.
4. Run, and record the table here.
5. Promote the survivors into `panel` as Strategies, with presets; delete the dominated (`coembedding_em`'s reweighting included, if dominated); migrate consumers.
6. Rewrite the README's panel section and the docstrings to the measured behavior.

Until step 6, `ConsensusResult`'s docstring states conflict's measured behavior rather than its intended one.

## Step 2: the plug-in's arms

`experiments/panel_evaluation.py --sizes 3 6 14 --seeds 100 --workers 24` (80 s): every combination of scorer (`anomaly_from_stack`, `coembedding_em` at 4 iterations), weight (uniform, `r²`, precision `r / (1 − r²)`), scale (raw, percentile) and location (lower median, mean), 24 candidates and 8 oracle arms, on 100 panels per regime and size.
The arm that is today's pipeline is checked against `consensus_anomaly` exactly on every panel.
Two things were added after the first run: an artifact in a randomly drawn embedder (`artifact_random`), since the worst case alone made every weight look like a liability; and the scorer as a full factorial axis with its cost, since co-embedding had been run only with raw scores and the median.

Each axis, as the paired difference between two arms that differ only in it, averaged over the 12 cells (positive: the first is better; for an artifact, closer to 0.5), with the range over cells:

| axis | detection | worst-case artifact | random artifact | conflict | efficiency |
|---|---|---|---|---|---|
| percentile vs raw | +0.001 | −0.025 [−0.059, +0.002] | −0.017 | **+0.218** [+0.013, +0.423] | +0.007 |
| mean vs median | +0.003 | −0.029 [−0.132, +0.055] | −0.015 | 0 | −0.003 [−0.057, +0.036] |
| `r²` vs uniform | +0.035 [−0.002, +0.101] | **−0.124** [−0.294, +0.030] | −0.009 | +0.037 [−0.144, +0.267] | +0.065 [−0.011, +0.194] |
| precision vs `r²` | +0.001 | −0.009 [−0.034, +0.006] | +0.004 | −0.009 | 0.000 |
| co-embedding vs relational | −0.016 | +0.037 [+0.001, +0.104] | +0.008 | −0.009 | −0.028 |

(The other axes held at `r²`, percentile, median, relational.)

- **The percentile scale is what makes conflict mean disagreement**, at a cost of 0.02 in filtering artifacts.
  On raw scores with uniform weights, conflict is worse than uninformative: it ranks unanimous errors above splits (AUC 0.34 to 0.38 on six-embedder spread and blind panels).
- **Weighting is a dial between using the best instrument and surviving its failure.**
  `r²` weights detect more and rank sizes better, and an artifact in the best embedder leaks (down to −0.29 on three embedders, where any unequal weight makes the best one a dictator); a typical artifact is unaffected.
- **Precision weights are `r²` pushed slightly further along the same dial:** within 0.04 of it on every metric in every cell.
  Their theoretical advantage for an excellent instrument (the weight unbounded as `r → 1`) is real but small, +0.019 efficiency with one excellent among six, against −0.034 worst-case artifact there.
- **The mean buys nothing on average.**
  Its efficiency under Gaussian noise does not apply: per-frame scores are spiky.
  It trades artifacts for efficiency only with one excellent instrument among fourteen.
- **`coembedding_em(iters=4)` (#30) sits on the robust side of the dial:** better at filtering an artifact in the best embedder (up to +0.10), worse at detection and efficiency, at 2.5 times the cost (0.29 s against 0.12 s per 14-embedder panel).
- **Oracle weights are a ceiling on detection only.**
  Precision weights from the true reliability make the best embedder a dictator, so its artifact leaks (AUC about 0.96) and conflict is zero on small panels; on detection the estimated weights come within about 0.01 of them.

**The decision rule as first written keeps almost everything.**
`frontier` implements it (paired by seed, an arm dominated when another is significantly better on some metric and significantly worse on none, cost included): 19 of 24 candidates survive somewhere at 100 seeds.
More seeds keep more, not fewer: with power, every real difference turns significant, and two arms that differ trade off on one of six metrics.
Treating differences below a margin δ as ties leaves 17, 16 and 14 of 24 at δ = 0.01, 0.02 and 0.03.
At every margin, every value of every axis survives somewhere; what is dominated are combinations, chiefly the mean with raw scores and co-embedding with the mean.
So the rule settles which axes are Strategies (all four) but cannot choose presets: those follow from operating points, below.
The user has since ruled out a margin: parsimony is an unquantified axis of its own, so no δ can stand for it, and an arm is kept unless it is significantly worse statistically and in effect (the decision rule, above).
No arm is deleted on these numbers.

## Step 3: `panel_fit`

`experiments/panel_evaluation.py --sizes 3 6 14 --seeds 100 --workers 24`, with one BLAS thread per worker (30 minutes), adds `models.panel_fit` fitted to the relational scorer's per-cell scores: an embedders × cells panel of 480 items, each scenario's panel fitted on its own.
Its configuration is stated in the experiment: contamination and item difficulty on, the scores declared bounded below at 0 (`two_way_spike` is a positive part, about 60% of its scores exactly 0), one data start, the information criterion for the residual factor, 500 iterations at tolerance 10⁻⁶.
Three kinds of arm:
`panel_fit/rank0`, the quality's posterior mean as the score, with no conflict;
`panel_fit/rank1`, with one residual factor, for conflict;
and `panel_fit`'s fitted reliability as a plug-in weight, one per embedder for every language (a fit per language would have 40 items), across both scales and locations.
The step-2 arms' numbers are unchanged, metric for metric, on every panel, and so is their frontier.
Coverage (metric 6) is not measured: the mode's verdict gives no interval (`NotCalibrated`), and the simulator has no truth on the quality's scale.

What the fits did:

- **None raised**, of 6,000 fits at each rank.
- **Conflict was never identified.**
  The information criterion found the residual factor unsupported on every panel, so `panel_fit/rank1` gives no conflict anywhere, and its scores are the rank-0 fit's at twice the cost.
  Held-out items, tried on a few split panels, called it identified on six embedders with gains of 0.00 to 0.23 nats: 14 split cells in 480 are too few for a persistent axis.
- **Many fits did not converge** in 500 iterations: of each cell's 500 scenario fits, 79 to 100% on three embedders, 39 to 71% on six, 7 to 54% on fourteen.
- **On a panel with no common signal the quality factor vanishes.**
  On artifact-only panels of three and six embedders, and on most three-embedder panels, the loadings shrink toward 0 without limit (reliabilities 10⁻³¹¹ to 10⁻⁵⁵ after 500 iterations), which is why those fits do not converge.
  The scores shrink with them (spread as small as 10⁻¹⁵⁵) but still rank the cells, along the direction the loadings vanish in; the verdict flags none of it.
  The plug-in reads such reliabilities as no weight (its floor, a total weight of 10⁻⁹), so the `panel_fit` weight gives no score there: on every three-embedder panel in some scenario, on 58 to 99 of 100 six-embedder panels, and on 0 to 11 of fourteen.
  Its metrics are over the panels where it gives one, so on three and six embedders they describe the panels where the fit found a factor.
- Read as exact (no bound declared), every panel tried raised in the posterior's Cholesky (the point mass at 0, as WMT22's MaTESe did), so `UndeclaredStart`, which begins with that fit, was not run.

Cost per scenario panel: the relational scorer 0.02 to 0.10 s; the rank-0 fit 1.8 to 3.7 s, 20 to 150 times as much; the rank-1 fit 3.7 to 8.2 s.

Paired differences, averaged over the cells where both arms give the metric on at least ten panels, with the range over cells (positive: the first is better):

| comparison | detection | worst-case artifact | random artifact | conflict | efficiency |
|---|---|---|---|---|---|
| `panel_fit/rank0` vs `r²`/percentile/median | −0.007 [−0.038, +0.007] | +0.031 [−0.082, +0.173] | −0.036 [−0.090, −0.006] | not given | −0.011 [−0.092, +0.037] |
| `panel_fit/rank0` vs uniform/raw/median | +0.027 [−0.001, +0.064] | −0.113 [−0.209, −0.038] | −0.078 [−0.131, −0.035] | not given | +0.050 [−0.014, +0.123] |
| `panel_fit` weight vs `r²` weight (percentile, median) | −0.010 [−0.045, +0.001], 11 cells | +0.036 [−0.001, +0.090], 5 cells | +0.002 [−0.023, +0.033], 8 cells | −0.313 [−0.384, −0.233], 8 cells | −0.009 [−0.064, +0.010], 9 cells |

- **`panel_fit/rank0` detects and ranks sizes about as well as the reliability-weighted plug-in**, better than uniform weights, and worse on three embedders (−0.038 detection and −0.092 efficiency against `r²` with one blind among three).
- **On an artifact in the best embedder it is the better of the two on three embedders of unequal quality** (+0.16 to +0.17 against `r²`/percentile) and with one excellent among six (+0.10), and worse on homogeneous panels (−0.08); worse than uniform weights everywhere.
  On three embedders that advantage comes from fits whose loadings vanished.
- **A typical artifact gets through it more than through either plug-in arm**, in every cell (−0.006 to −0.131): contamination does not filter a lone embedder's spike as well as the median.
- **It gives no conflict** on these panels, at 20 to 150 times the cost.
- **Its reliability is a weaker weight than `r²`.**
  It recovers the true ranking of the embedders only on fourteen, and on six with a spread or a blind one (Spearman 0.66 to 0.87, against 0.94 to 0.96 for `r²`), and not at all on three.
  As a weight it is within 0.01 of `r²` on detection on average (−0.045 with one excellent among three), filters a worst-case artifact better on fourteen embedders of unequal quality (+0.04 to +0.09), and reads conflict worse wherever both give it (−0.23 to −0.38 on the percentile scale).
  It is fitted to each scenario's panel, the cell being judged included; on a split panel that plausibly makes the flagged half the quality and concentrates the weight on it, a reading not checked here.
- **The frontier:** `panel_fit/rank0` is undominated in 3 cells (one excellent among six, one blind among three and among six), `panel_fit/rank1` in none (rank 0's scores at half the cost), and the `panel_fit` weight in 1 to 3 cells per scale and location, all on fourteen embedders.
  Under the decision rule none is deleted.

Found in `panel_fit`, reported and not fixed in this step:

- a quality factor that vanishes is not reported as such: the reliabilities go to 0 and the scores to 10⁻¹⁵⁵ with no `NotIdentified`, and the EM runs to its cap;
- scores with a point mass, read as exact, raise in the posterior's Cholesky rather than being refused or flagged, and `UndeclaredStart` passes the raise on, so a fit with both starts fails on any zero-inflated panel even where the data start alone succeeds.

## After step 3: the loading as a weight

The loading `r = 1 − nf` itself, added as a weight (and `oracle_loading` from the true reliability), rerun at 100 seeds; every earlier arm's numbers are unchanged on every panel.
`relational/loading/percentile/median` is the only candidate undominated in all 12 cells.

Against `r²` (percentile, median), averaged over regimes, by panel size [range over regimes]:

| | 3 embedders | 6 | 14 |
|---|---|---|---|
| detection | −0.005 [−0.016, +0.002] | −0.007 | −0.004 |
| worst-case artifact | **+0.066** [−0.004, +0.147] | +0.047 [+0.002, +0.129] | +0.024 |
| random artifact | +0.018 | 0.000 | −0.004 |
| conflict | **+0.084** [+0.013, +0.172] | −0.008 | −0.007 |
| efficiency | −0.017 [−0.039, 0.000] | −0.017 [−0.060, +0.001] | −0.003 |

Against uniform it gains +0.052, +0.029 and +0.007 detection and +0.108, +0.044 and +0.007 efficiency at 3, 6 and 14 embedders, and gives back 0.153, 0.063 and 0.020 of worst-case artifact filtering.
So it is the middle of the dial the step-2 table showed, and on small panels most of what `r²` gains over uniform it keeps at about half the cost in robustness.

## Questions step 2 leaves for step 5

- **The weights as one family with named instances (agreed).**
  Uniform, `r²` and precision are points on one axis, how far the panel trusts its best instrument, and in factor-model terms (loading `r`, unique variance `1 − r²`) all of them are `loading^a × (unique variance)^(−b)`: uniform (0, 0), the loading `r` (1, 0), `r²` (2, 0), precision (1, 1).
  So one Strategy, `FactorWeight(loading_power=, unique_power=, unique_floor=)`, every field required and keyword-only, with the named weights as frozen instances of it rather than subclasses: a run records what its weight computes, and two spellings of one weight compare equal.
  `unique_floor` bounds precision as `r → 1` (the experiment clips `r` at 0.99, a weight of at most 50); it is required in every instance, unused where `unique_power` is 0, since a required field some instances ignore costs less than a second class.
  A continuous setting is offered only if the evaluation shows the best point moving between regimes in a way the named instances cannot follow.
  The loading `r` was added as an arm after step 3, because it keeps the best of three instruments under half the weight (44.5% at reliabilities 0.98, 0.80, 0.42, where `r²` gives 54%), so on such a panel the other two instruments, agreeing, outvote it in the weighted median.
- **Presets, as operating points:** one that reads conflict as disagreement and uses the reliable instruments (`r²`, percentile, median); one that survives its best instrument failing (uniform, raw, median, or co-embedding on small panels); whether an efficiency-first preset earns a place once `panel_fit` is in the table.

## Step 5: the score's scale and the conflict apart

At step 5 the readout first put the score and the conflict on one scale, so a preset that wanted conflict to mean disagreement (percentiles) took the score onto percentiles too.
The battery then showed the price on the other side: on percentiles, conflict separates split cells from clean ones worse than on raw scores (0.79 against 0.96 on six embedders), because about 60% of `two_way_spike`'s scores are exactly 0 and a clean cell one frame scores slightly above them jumps to a rank near 0.6.
So the experiment gained a second conflict metric, `conflict_clean` (split cells against the split panel's clean ones), and the conflict became its own Strategy (`Disagreement`), judged by its own arms (`Disagreeing`: scorer, weight, conflict), the score's arms judged on the score's metrics.
The two are independent (no conflict reads the score's location, and the score reads no conflict), so the frontier of their combinations is the product of the two frontiers.

Candidate conflicts: the inter-quartile width on each scale (raw, percentile, and the prototype `UpperSpread` at its 0.90 and 0.99 quantiles), and a vote split: each frame votes a cell flagged when it is in its own top τ of cells, and the conflict is 4 p (1 − p), p the weighted share voting flagged.
The vote ran at τ = 0.02, 0.05, 0.1, 0.2 and 0.3, at the τ `CoflaggedShare` estimates (where the frames' top-k lists stop overlapping beyond chance, fitted to the overlap curve's bend), and at the true error share as a ceiling.
Since the vote's τ should track how many cells are in error, the run was repeated at 1%, 3% and 10% of cells corrupted, 100 seeds each.

Relational scorer, `LOADING` weights, mean over the 12 cells (split vs unanimous / split vs clean):

| conflict | 1% | 3% | 10% |
|---|---|---|---|
| IQR, raw | 0.610 / **0.952** | 0.615 / **0.929** | 0.619 / **0.846** |
| IQR, upper99 | 0.711 / 0.940 | 0.717 / 0.894 | 0.666 / 0.818 |
| vote, τ = 0.1 | 0.788 / 0.910 | 0.743 / 0.889 | 0.579 / 0.774 |
| vote, τ = 0.2 | 0.844 / 0.825 | 0.833 / 0.824 | 0.740 / 0.784 |
| IQR, percentile | **0.877** / 0.791 | **0.867** / 0.773 | **0.823** / 0.737 |
| vote, τ estimated | 0.805 / 0.735 | 0.758 / 0.769 | 0.720 / 0.749 |
| vote, τ = error share | 0.506 / 0.827 | 0.537 / 0.812 | 0.579 / 0.774 |

- **No conflict does both jobs best.** The vote bends the trade outward in the middle at low error shares (at 3%, τ = 0.1 is level with upper99 on clean cells and 0.026 better on unanimous errors), but the ends belong to the two IQRs, and at 10% the vote at any τ is inside the IQRs' trade.
- **The vote's best τ grows with the error share, less than in proportion:** 0.1 at 1%, 0.1–0.2 at 3%, 0.2–0.3 at 10%.
  A frame does not rank every error in its own top, so τ at the error share reads unanimous errors as splits.
- **`CoflaggedShare` finds the share it targets but the wrong one for the vote:** on planted panels it recovers the shared share exactly, and as the vote's τ it is dominated in all but one of the 36 cells.
  A τ that tracks about the square root of the error share would fit the three runs, so `CoflaggedShare` gained a required `power` (τ = (K / M) ** power) and the rule was tested at shares the runs did not see (below).
- **τ = 0.02 and 0.3 are undominated in no cell at any share** (with `LOADING` weights); they are values of one parameter, not code.

### Held out: the square-root rule at 2%, 5% and 15%

The same run at 2%, 5% and 15% of cells corrupted, 100 seeds each, with two more arms: `CoflaggedShare(power=0.5)`, and as its ceiling the vote at the square root of the true share.
Relational scorer, `LOADING` weights, mean over the 12 cells (split vs unanimous / split vs clean), and in how many of the 12 each is undominated among the arms a caller can run (the ceilings excluded):

| conflict | 2% | 5% | 15% |
|---|---|---|---|
| IQR, raw | 0.617 / **0.942** (11) | 0.619 / **0.906** (12) | 0.596 / **0.782** (12) |
| vote, τ = 0.1 | 0.771 / 0.902 (12) | 0.692 / 0.856 (5) | 0.524 / 0.711 (0) |
| vote, τ = 0.2 | 0.846 / 0.827 (11) | 0.812 / 0.817 (12) | 0.665 / 0.738 (11) |
| IQR, percentile | **0.880** / 0.784 (12) | **0.857** / 0.764 (12) | 0.773 / 0.698 (12) |
| vote, τ estimated | 0.774 / 0.763 (0) | 0.750 / 0.775 (0) | 0.678 / 0.703 (8) |
| vote, τ = √ estimated | 0.822 / 0.599 (0) | 0.817 / 0.606 (0) | **0.783** / 0.611 (9) |
| vote, τ = √ error share | 0.819 / 0.879 | 0.823 / 0.794 | 0.782 / 0.612 |
| vote, τ = error share | 0.531 / 0.817 | 0.551 / 0.801 | 0.596 / 0.736 |

- **The rule holds with the true share at 2% and 5%, and overshoots at 15%.**
  At √0.02 ≈ 0.14 and √0.05 ≈ 0.22 the ceiling is level with the best stated τ (undominated in 12 and 10 of 12 against the field); at √0.15 ≈ 0.39 it gives up clean cells (0.612) for 0.009 on unanimous errors over the IQR on percentiles.
  With 10%'s best τ of 0.2–0.3, the best τ levels off near 0.2–0.3 rather than growing as the square root.
- **The estimate is the failure, not the rule.**
  On 8 seeds per cell (relational scorer, uniform weights), `CoflaggedShare(power=1)` reads 0.05–0.12 on unanimous panels at 2% and 0.18–0.33 on split ones; at 15%, 0.18–0.22 and 0.20–0.32.
  Cells every frame finds unusual co-flag whether or not they are errors (every embedder sees the same references), and where half the frames carry the errors the overlap curve blends pairs that share them with pairs that do not.
  So the split panel votes with a wider τ than the unanimous one: the parameter moves with the very thing the conflict reads, and at either power the estimate is undominated in no cell at 1% to 5%.
- **Every other conclusion stands.** Both IQRs are undominated in 11 or 12 of 12 cells at every held-out share; the vote at τ = 0.2 in 11 to 12; at τ = 0.1 only up to 5%.
  `BALANCED` keeps the IQR on percentiles.
- **Left open:** an estimator of the vote's best τ from the panel, rather than of the error share; it would have to read the same τ off a split panel and a unanimous one with the same errors.
  Closed in the next section: there is little to estimate, and a cut on the score does the job without estimating.

Full outputs: the runs' JSON and tables are not committed (150 MB each); `experiments/panel_evaluation.py --sizes 3 6 14 --seeds 100 --frac 0.02` (and 0.05, 0.15) reproduces them.

### Closing the open item: a cut on the score, not an estimated share

**How much an estimator could gain.**
τ swept from 0.05 to 0.4 in steps of 0.025 to 0.1, at 1%, 2%, 3%, 5%, 10% and 15% of cells in error (40 seeds, relational scorer, `LOADING` weights), scored by the mean of the two jobs' AUCs.
Through 5%, a stated τ of 0.175 is within 0.008 of the best τ at each share, the best chosen in hindsight; only at 10% and 15% does the best move away (to 0.25), worth 0.018 and 0.035, and there the inter-quartile width on percentiles has the better mean than the vote at any τ.
A perfect estimator of the best τ would gain little.

**What an estimator was for, without one.**
The requirement the open item set (the same flags on a split panel as on a unanimous one with the same errors) is met by any flag a frame decides from its own scores alone.
The library's scorers emit `two_way_spike`, a geometric mean of positive robust z-scores, so a cut on the score is a cut in noise units: a frame flags what it scores above one noise unit, and with more cells in error more of them clear it, so the share flagged follows the errors with nothing estimated.
The vote's flags became a Strategy (`Flag`): `TopShare(share=...)`, the frame's top share as before (with `StatedShare` or `CoflaggedShare`), or `AboveScore(cut=...)`, the cells it scores above the cut.
The cut means something only where scores are in noise units, which a caller's own scores need not be; the docstring says so.

**The run.**
The harness gained `vote/cut0.75`, `vote/cut1`, `vote/cut1.25` and `vote/0.15`, run at all six shares, 100 seeds each.
Relational scorer, `LOADING` weights, mean over the 12 cells (split vs unanimous / split vs clean) and undominated cells of 12 among the arms a caller can run:

| conflict | 1% | 3% | 5% | 10% | 15% |
|---|---|---|---|---|---|
| IQR, raw | 0.610 / **0.952** (10) | 0.615 / **0.929** (11) | 0.619 / **0.906** (12) | 0.619 / **0.846** (12) | 0.596 / **0.782** (12) |
| vote, τ = 0.1 | 0.788 / 0.910 (12) | 0.743 / 0.889 (11) | 0.692 / 0.856 (1) | 0.579 / 0.774 (0) | 0.524 / 0.711 (0) |
| vote, τ = 0.2 | 0.844 / 0.825 (8) | 0.833 / 0.824 (9) | 0.812 / 0.817 (9) | 0.740 / 0.784 (7) | 0.665 / 0.738 (0) |
| vote, cut 1.25 | 0.810 / 0.892 (11) | 0.786 / 0.878 (12) | 0.757 / 0.863 (12) | 0.663 / 0.814 (7) | 0.579 / 0.753 (0) |
| vote, cut 1 | 0.836 / 0.863 (10) | 0.820 / 0.852 (12) | 0.797 / 0.841 (12) | 0.721 / 0.805 (12) | 0.638 / 0.756 (8) |
| vote, cut 0.75 | 0.846 / 0.812 (4) | 0.840 / 0.807 (10) | 0.823 / 0.802 (9) | 0.771 / 0.780 (12) | 0.700 / 0.742 (12) |
| IQR, percentile | **0.877** / 0.791 (11) | **0.867** / 0.773 (12) | **0.857** / 0.764 (12) | **0.823** / 0.737 (12) | **0.773** / 0.698 (11) |
| vote, τ estimated | 0.805 / 0.735 (0) | 0.758 / 0.769 (0) | 0.750 / 0.775 (0) | 0.720 / 0.749 (0) | 0.678 / 0.703 (4) |

Over all 72 cells (six shares), undominated: cut 1 in 65 (69 under `coembedding_em`), cut 1.25 in 54, cut 0.75 in 56; the IQR on percentiles in 70 and on raw in 68; the stated τ of 0.1, 0.15 and 0.2 in 35, 41 and 43; `CoflaggedShare` in 4 at power 1 and 14 at power 0.5, all at 10% and 15%.

- **The cut is the vote's frontier across shares.**
  At 1% to 5% the cut at 1 is level with τ = 0.175 (paired differences within 0.01, 40 seeds); at 10% and 15% it beats it on both jobs by 0.008 to 0.016, significant but small.
  What it buys is that one value is near the best at every share, where the best τ moves from 0.125 to 0.25.
- **The best cut moves little:** 1 (or 1.25) up to 5%, 0.75 from 10%; the same under `coembedding_em`.
- **The injection battery** (`experiments/panel_battery.py`, 6 and 14 embedders, 15 seeds, 3%), conflict AUC of the corrupted cells against the panel's clean ones: the cut at 1 catches SPLIT at 0.88 and 0.92 (`BALANCED`'s IQR on percentiles: 0.79 and 0.85) and reads REAL at 0.60 and 0.66 (0.46 and 0.40); the cut at 0.75, 0.81 and 0.89, and 0.49 and 0.49.
- **`BALANCED` keeps the IQR on percentiles.**
  The cut at 1 has the better two-job mean from 1% to 5% (0.850 against 0.834 at 1%, 0.819 against 0.811 at 5%), the IQR at 10% and 15% (0.780 and 0.736 against 0.763 and 0.697), and on the battery the cut's loss on REAL outweighs its gain on SPLIT.
  The cut stays selectable, with no preset: no caller is known whose operating point it is.
- **`CoflaggedShare` stays**, undominated in 18 of the 144 cells across its two powers; deleting it is the owner's call.
- **Dead end, with its numbers:** estimating the vote's share from co-flagging (above); a better estimator has at most 0.008 to gain through 5% of cells in error.

For the score, decoupled, the raw scale beats percentiles: detection and efficiency agree to 0.004, and raw scores filter an artifact better at every share (with `LOADING` weights, the AUC's distance from 0.5 at 3%: 0.167 against 0.189 in the best frame, 0.070 against 0.093 in a random one).
`relational/loading/raw/median` is undominated in 6, 9 and 9 of 12 cells at the three shares, `relational/loading/percentile/median` in 2, 3 and 3.

The presets (`epistemetry.panel.reduction`):

- `BALANCED`: `LOADING`; raw, lower median; IQR on percentiles. Conflict as disagreement with no parameter, the best at the two jobs' mean at 10% and level with the vote at τ = 0.2 at 1% and 3%.
- `ROBUST`: `UNIFORM`; raw, lower median; IQR on raw. The best at surviving the best instrument's artifact and at separating a split from a clean cell.

The injection battery under them (`experiments/panel_battery.py`, 6 and 14 embedders, 15 seeds): `BALANCED`'s conflict reads REAL as agreement (0.46, 0.40) and catches SPLIT at 0.79 and 0.85; `ROBUST`'s catches SPLIT at 0.90 and 0.93 and reads REAL at 0.93 and 0.97.
A consumer whose certification asks conflict to catch SPLIT against clean cells above 0.95 wants `ROBUST`'s conflict, or the pre-evaluation reduction spelled out.

## Open questions

- **Real data.** A simulator's verdict holds for its own geometry.
  WMT22's metric scores with MQM annotations are public: a panel of metrics with human ground truth, on which the reduction steps (weight, scale, location) can be compared without the kernel step.
  `panel_fit` was developed against those panels, but this repo does not ship them.
  Proposed as a second stage once the simulated table exists.
- **The per-frame score axis** (median polish) is run only if the first three axes leave detection open.
