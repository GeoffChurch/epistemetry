# Evaluating the panel pipeline: which of its choices survive, and as what

Status: in progress; steps 1 and 2 done.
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

- A variant stays if it is Pareto-optimal on some metric in some regime, with the seeds' 95% interval separating it from every variant that beats it elsewhere.
- A variant beaten on every metric in every regime, and tied on none, is deleted, and its numbers go to the wiki's dead-end record so it is not proposed again.
- The plug-in stays beside `panel_fit` if it wins anywhere, cost included; otherwise `panel_fit` replaces it.
- Survivors become required Strategies on `consensus_anomaly` and the fiber aggregators, with no library default.
  Presets, one per operating point a user has (for example robust-and-cheap, efficient, model-based), are whole combinations, documented with what each optimizes and gives up.
- `coembedding_em(iters > 0)` (#30) is one weight arm under the same rule.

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

**The decision rule as written keeps almost everything.**
`frontier` implements it (paired by seed, an arm dominated when another is significantly better on some metric and significantly worse on none, cost included): 19 of 24 candidates survive somewhere at 100 seeds.
More seeds keep more, not fewer: with power, every real difference turns significant, and two arms that differ trade off on one of six metrics.
Treating differences below a margin δ as ties leaves 17, 16 and 14 of 24 at δ = 0.01, 0.02 and 0.03.
At every margin, every value of every axis survives somewhere; what is dominated are combinations, chiefly the mean with raw scores and co-embedding with the mean.
So the rule settles which axes are Strategies (all four) but cannot choose presets: those follow from operating points, below.

## Questions step 2 leaves for step 5

- **A materiality margin.** Whether the frontier rule should treat differences below some δ as ties, and which δ; it changes which combinations are offered, not which axes exist.
- **One dial or named weights.** Uniform, `r²` and precision are three points on one axis of how far the panel trusts its best instrument; a single concentration parameter may describe it better than three Strategies.
- **Presets, as operating points:** one that reads conflict as disagreement and uses the reliable instruments (`r²`, percentile, median); one that survives its best instrument failing (uniform, raw, median, or co-embedding on small panels); whether an efficiency-first preset earns a place once `panel_fit` is in the table.

## Open questions

- **Real data.** A simulator's verdict holds for its own geometry.
  WMT22's metric scores with MQM annotations are public: a panel of metrics with human ground truth, on which the reduction steps (weight, scale, location) can be compared without the kernel step.
  `panel_fit` was developed against those panels, but this repo does not ship them.
  Proposed as a second stage once the simulated table exists.
- **The per-frame score axis** (median polish) is run only if the first three axes leave detection open.
