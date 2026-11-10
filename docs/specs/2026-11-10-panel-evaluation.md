# Evaluating the panel pipeline: which of its choices survive, and as what

Status: proposed, not built.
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

## Open questions

- **Real data.** A simulator's verdict holds for its own geometry.
  WMT22's metric scores with MQM annotations are public: a panel of metrics with human ground truth, on which the reduction steps (weight, scale, location) can be compared without the kernel step.
  `panel_fit` was developed against those panels, but this repo does not ship them.
  Proposed as a second stage once the simulated table exists.
- **The per-frame score axis** (median polish) is run only if the first three axes leave detection open.
