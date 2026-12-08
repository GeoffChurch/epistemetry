# epistemetry

**Bayesian measurement from instruments that disagree.**

Multilevel models over declared factors, measurement models for biased and failing instruments, and adaptive
experimental design that decides what to measure next and when to stop.

Instruments disagree, judges disagree, and learning curves forecast their own ends badly. This package is the
numerics for working with that honestly: pooling instruments that disagree, rating items from comparisons by judges
with their own biases, deciding what to measure next and when to stop, and stating what was found afterwards.

It has six parts. `stats` sits under the other five, and `models` under `ratings`; no other part imports another
(`tests/test_layout.py` enforces it), so any part can leave for its own distribution as a move rather than a
refactor.

| part | the question | modules | needs |
|---|---|---|---|
| [`panel`](#panel-many-instruments-one-verdict) | which items are anomalous, how much competent attention was on each, and did the competent instruments disagree? | `residual`, `first_order`, `scope`, `spectral`, `coherence`, `anchor`, `opinion`, `aggregate`, `verdict`, `redundancy`, `moments` | numpy |
| [`models`](#models-latent-gaussian-models-over-declared-factors) | what is a result made of, which of its causes can the data separate, and how do its parts covary? | `declarations`, `kernels`, `lgm`, `hyperpriors`, `hyperposterior`, `subspace`, `seed_tail`, `likelihoods`, `panel_fit` | numpy (scipy from its inference Strategies on; jax, the `jax` extra, to sample `panel_fit`'s posterior) |
| [`ratings`](#ratings-items-judged-in-pairs) | which item wins, net of each judge's biases, how sure is that, and which comparison should be made next? | `pairwise`, `posterior`, `selection`, `candidate` | scipy |
| [`design`](#design-what-to-measure-next-and-when-to-stop) | which action is worth its cost, how to fill parallel capacity, which way to run it against which resources, when to stop, and what can be claimed afterwards? | `decide`, `calibrate`, `adaptive`, `screen`, `replay`, `schedule` | numpy |
| [`viz`](#viz-a-beliefs-slice-drawn) | what does the model believe at each cell of a figure, how sure is it, and where does it lean on borrowing rather than measurement? were its forecasts right? | `slice`, `forecast`, `grid`, `readings`, `marks`, `compose`, `tabular`, `style`, `html`, `mpl`, `spec`, `cli` | numpy (matplotlib and pyyaml under the `viz` extra) |
| [`stats`](#stats-shared-underneath) | how far should a sparse estimate shrink, is the model telling the truth, did the sampler mix, and what of its draws is kept? | `priors`, `shares`, `checks`, `nuts`, `diagnostics`, `belief`, `urn`, `records`, `retention` | numpy |

## Install and use

Consumers pin a commit: `epistemetry @ git+https://github.com/GeoffChurch/epistemetry@<sha>`. For development,
`pip install -e '.[shapecheck,dev,viz,jax]'` (or `uv sync --all-extras`), then `pytest` and `mypy`, which CI runs too.
`pytest --shapecheck` also enforces the shape annotations at runtime, as CI does; it is off by default because it
slows the suite down (on 2 cores, 2 minutes with it and 1m16s without, 2026-11-07).
`pytest -n auto --dist worksteal` (the `dev` extra's pytest-xdist) runs it on every core, as CI does.
`pytest -m slow` runs the statistical tests instead: whether each model recovers what was simulated, and calibration
over data drawn from the prior. CI runs them weekly (`.github/workflows/slow.yml`); the suite on every push checks
that the code computes what it says, mostly by exact identities on a few draws.

---

## panel: many instruments, one verdict

You have $F$ instruments (embedders, LLM judges, annotators, model checkpoints), each producing a similarity
structure over the *same* $C$ items. They disagree. `panel` turns that disagreement into a verdict that says three
separate things:

- **score**: how anomalous is this item?
- **confidence**: how much competent attention was on it?
- **conflict**: did the competent instruments *disagree*?

The third is the one most pipelines cannot express.

### The capability that needs more than one instrument

A single instrument cannot tell **"I am broken"** from **"the thing I am measuring is broken."**
That is not a quality problem, it is a structural one: the distinction is a fact about
*agreement between instruments*, and a panel of one has no agreement to read.

Measured on a 14-embedder panel (200 languages × 150 concepts), corrupting exactly one member and
asking each reading to flag the corrupted cells:

| | flags a genuinely bad reference | flags its own malfunction |
|---|---|---|
| best single instrument alone | 0.994 | **0.990** ← cannot tell the difference |
| the 14-way consensus | 0.994 | **0.52** ← rejects it |

The panel buys **attribution**, not sharpness. On detecting real errors the best single
instrument is statistically tied with the panel (0.9928 vs 0.9963). What it cannot do at any
panel size of one is refuse to believe itself.

**The robust reducer is what delivers this.** Swap the weighted lower median for a weighted mean
and the same panel reads 0.89 on its own artifact — one corrupted member's outlier flows straight
into the verdict. `Consensus` carries a do-not-change-this-to-a-mean comment for that reason.

### conflict ≠ low confidence

A tie means two opposite things and one number cannot say which. Re-pooling judges' verdicts
through `Consensus` splits the pairs an agreement rule calls "tie" into **genuinely contested**
ones (reliable judges disagree) and **uncovered** ones (the judges were coins on that case, and
the panel's weight there is small). Opposite situations. A Bradley–Terry
rating, or any single scalar, collapses them.

That split is the most portable thing here.

### What it computes

Five generators over a panel, and one readout. Each answers a different question about the same data.

| module | question | key entry points |
|---|---|---|
| `residual` | which (instrument, item) cells disagree with the consensus? | `relational_anomaly`, `coembedding_em`, `EmbedderScorer` |
| `residual` | is this panel's reliability ordering even determined? | `AnomalyResult.identification_gap`, `loo_median` |
| `first_order` | the same, for instruments that score items rather than relate them; and which instruments fail group by group? | `first_order_anomaly`, `FirstOrderAnomaly`, `lower_tail` |
| `scope` | over what is an instrument's noise floor read: per group, pooled, or between? | `ReliabilityScope`, `POOLING`, `AUDITING` |
| `spectral` | did the outputs collapse toward an attractor, and where is it? | `difference_spectrum` |
| `coherence` | how fast does meaning decay under repeated application? | `CollisionFidelityEstimator`, `half_life`, `mean_pairwise_dispersion` |
| `anchor` | how far is this from a trusted reference, in absolute terms? | `forward_accuracy`, `anchored_confirm` |
| `opinion` | the panel's evidence as a **mergeable object**, not a scalar | `Opinion`, `MomentAcc`, `merge` |
| `aggregate` / `verdict` | reduce a panel to (score, confidence, conflict) | `Consensus`, `ConsensusResult`, `WeightedMean`, `Confidence`, `verdict` |
| `redundancy` | how many *independent* instruments does this panel have? | `Redundancy`, `MEMBER_SUM`, `estimate_multiplicity`, `effective_frames` |

Three of these are worth calling out as capabilities rather than functions:

**`relational_anomaly`** scores cells, not items. `two_way_spike` requires a cell to look
anomalous from the **instrument margin and the item margin** (a geometric mean of positive
robust-$z$ on both), which kills the "one hard item drags its whole row" failure mode. It is
rank-polymorphic: a batch of panels scores in one call.

**`difference_spectrum`** reads a paired difference field $D = \text{hyp} - \text{gold}$ by an
*uncentered* SVD. $D = \mathbf{1}\bar d^\top + D_c$ splits exactly, because the offset's left
singular vector is uniform and orthogonal to the mean-zero part, so the attractor falls out of
an affine fit instead of being centered away. This sees mean-reversion in the regime where
retrieval saturates at rank-1 and $\cos(\text{hyp},\text{gold}) \approx 1$ hides the shrink.

**`Opinion` and the aggregator family.** The accumulator's *type* is its retention policy, with
no flag anywhere saying so. Statistics with a finite sufficient statistic (mean, $\Sigma w$) use
`MomentAcc` and merge in $O(1)$; order statistics (median, IQR) have no such statistic, so their
accumulator is the exact fiber and merging concatenates. A reader can tell which from the
signature.

### What is measured, and what is not

**Earned.** A consumer certifies `panel` on its own 14-embedder panel with an injection battery:
three corruptions in 3% of cells, each a reference vector swapped for another concept's. The
consensus score detects REAL, made in every embedder (AUC 0.9964, band ≥ 0.990); filters ARTIFACT,
made in one embedder (0.5164, band 0.50 ± 0.08); and the conflict catches SPLIT, made in half of
them (0.9922, band ≥ 0.95). Those numbers need that panel. What they rest on is checked here
(`tests/test_panel_battery.py`): a swapped reference ranks first or second among its frame's cells,
and on exact panels a lone frame below half the weight cannot move the score, every frame agreeing
moves it by the full amount, and a panel split in half is conflict while the lower median abstains.
`experiments/panel_battery.py` runs the battery on simulated panels (true reliabilities from 0.98 to
0.42) under each preset of `epistemetry.panel.reduction`. ARTIFACT's filtering weakens on smaller
panels and when the corrupted embedder is the most reliable, whose weight pulls the median (score
AUC 0.60 at 6 embedders and 0.57 at 14 under `BALANCED`; 0.55 and 0.52 under `ROBUST`, which ignores
reliability). Conflict has two jobs that no measure does best at once: `ROBUST`'s catches SPLIT
best (0.90 and 0.93) but reads REAL as conflict too (0.93 and 0.97), since a unanimous error is not
unanimous in size; `BALANCED`'s reads REAL as agreement (0.46 and 0.40) and catches SPLIT at 0.79
and 0.85.

**Earned, and stated by the caller: how many instruments a panel really has.** Correlated
instruments are not independent evidence: on a 14-embedder panel the effective count is **7.35** of
14, and appending exact duplicates makes $\Sigma w$ *rise* (slope +0.5552). So `confidence` is
$\sum_i w_i/r_i$ over each instrument's multiplicity $r_i$, and every entry point requires the
caller to say how $r$ is obtained (a `FrameCounting`): `EstimatedMultiplicity(discrepancy=..., redundancy=MEMBER_SUM)`, the
estimate validated on three independent tests (a confounding gate, a duplication ladder, and a
calibration slope of −1.134 with CI [−1.319, −0.950]); `DeclaredMultiplicity(r=...)`, when the
caller knows it ($k$ runs of one instrument under different seeds count once); or
`IndependentFrames()`, plain $\Sigma w$. The estimate needs the pre-`two_way_spike` discrepancies,
which an `Opinion` does not carry, so it is built where they are in scope; a version computed from
the scores fails the gate at 1.5072. The multiplicity is stored on the `Opinion`, so a stored
Opinion reads back corrected.
`EstimatedMultiplicity` takes the composition as a `Redundancy` (what each frame's common component is regressed on,
a reading of the residual correlation as similarity, and a count over it), and `MEMBER_SUM` is the validated one. Its count can fall when a correlated instrument joins (two independent
instruments read 2, a third correlated 0.5 with both 1.83); `MaxDiversityShare` counts by Leinster–Meckes maximum
diversity (`epistemetry.stats.diversity`), which cannot, and is level with it on the synthetic battery but not yet
measured on a real panel (`docs/specs/2026-11-12-redundancy-counts.md`).

**Not earned: two open defects, in descending severity.**

1. **The reliability weight is not validated (#29).** The one held-out test of it (predict a
   held-out judge from the others, weighted vs unweighted) is a null: 0.780 vs 0.773,
   $+0.007 \pm 0.020$. `frame_reliability` is a plug-in $(1-\text{nf})^2$, not a fitted parameter.
2. **`coembedding_em(iters>0)` scores frames against a consensus refit from them (#30).** Every
   other path scores each instrument against the consensus of the others, which recovers a
   large-panel target at Spearman 0.693 against the self-inclusive form's 0.465 at F=5; this one
   is self-inclusive and has not been measured.

The redundancy figures in this section (7.35 of 14, the slopes, the gate) and the held-out
reliability test were measured on that consumer's panel.

**Prior art.** The panel-discrepancy engine is a re-assembly of RSA noise ceilings, multi-view
outlier detection's attribute/class taxonomy, Dawid–Skene reliability estimation, and outlier
ensembles — three of which are strictly more developed. What survives the comparison is the
two-way spike, the (conflict, confidence) readout, and a working implementation.

### Using it

**One panel**: $F$ instruments over the same $C$ items, scored per cell.

```python
from epistemetry.panel import AUDITING, EmbedderScorer, relational_anomaly

scorers = [EmbedderScorer(name, emb) for name, emb in instruments]   # emb: (C, d), L2-normalized
r = relational_anomaly(scorers, scope=AUDITING)   # the scope is required; on one panel every scope reads alike
# r.score (F,C)  r.discrepancy (F,C)  r.noise_floor (F,)  r.reliability (F,)  r.consensus (C,C)
# Each frame is scored against the consensus of the OTHERS. r.noise_floor_incl (F,) is the
# self-inclusive bound; r.identification_gap is the width between them -- wide means this
# panel's reliability ordering is not determined, which no single number can tell you.
```

**The reliability scope is the caller's.** For a batch of panels (`relational_anomaly` on an (N, F, C, C) stack) or a
first-order panel (F instruments scoring the C candidates of N groups), an instrument's noise floor is read per group,
pooled over the groups, or mixed between: `ReliabilityScope(strength=lambda)`, lambda in [0, 1] and required. Two
presets, measured on an exploration split of WMT22 panels: `POOLING` (lambda = 1, the pooled floor),
for pooling instruments into an aggregate, ties or beats the best baseline on every WMT22 panel and sees a
length-biased instrument, at the cost of partial-breakage and ceiling detection; `AUDITING` (lambda = 0, the per-group
floor), for auditing instruments, finds partial breakage and ceilings and is blind to length bias. The trade-off is
monotone in lambda, so a stated lambda between is a legitimate setting. An estimated strength (empirical Bayes) was
dominated by a fixed one and is not offered.

```python
from epistemetry.panel import POOLING, TailFraction, first_order_anomaly, lower_tail

r = first_order_anomaly(z, scope=POOLING)        # z: (F, N, C) scores on a common scale
# r.reliability (F,N)  r.score (F,N,C) two_way_spike of |z - median of the others|  r.identification_gap (F,N)
t = lower_tail(z, resamples=200, seed=0, threshold=2.0, statistic=TailFraction())
# t.suspicion (F,): how far each instrument's per-group reliability falls below its level and the group's, in its own
# bootstrap sds -- a second instrument readout beside the weights: good on ceilings, weak on uniform breakage
```

**Many panels**, reduced across instruments to the verdict triple:

```python
from epistemetry.panel import BALANCED, MEMBER_SUM, EstimatedMultiplicity, consensus_anomaly

# scores: F arrays of (N,C); noise_floors: (F,N); discrepancies: (F,N,C), each AnomalyResult.discrepancy
v = consensus_anomaly(scores, noise_floors, reduction=BALANCED,
                      counting=EstimatedMultiplicity(discrepancy=discrepancies, redundancy=MEMBER_SUM))
# v.score (N,C)   v.confidence (N,)   v.conflict (N,C)   v.n_eff: the effective instrument count
```

**Or fit the panel as a model** (`epistemetry.models.panel_fit`, below in `models`): the same verdict triple, with
an interval on each item's score, each instrument's reliability fitted jointly with the items' quality rather than read
off a median, each cell's posterior probability of contamination charged to the instrument or the item, and conflict
told apart from difficulty where the panel's disagreement has structure. The plug-in `Consensus` stays, since it has
no fit to fail and no evaluation has yet said which is better on which axis. It lives in `models`, which `panel` may not
import, so its verdict is its own type with the same field names.

**Or store the panel's evidence and read it out later.** `Opinion` is a mergeable object, so
panels pooled from different sources combine lawfully instead of by re-running the reduction:

```python
from epistemetry.panel import BALANCED, MEMBER_SUM, EstimatedMultiplicity, Opinion, consensus_readout, merge

w  = BALANCED.weight.weights(noise_floors)
op = Opinion.from_fiber(scores, w, multiplicity=EstimatedMultiplicity(discrepancy=discrepancies,
                                                                     redundancy=MEMBER_SUM).multiplicity(w))
v  = consensus_readout(op, readout=BALANCED.readout)   # identical to consensus_anomaly above, exactly
both = merge(op, other)                       # two panels, counted as independent of each other
```

---

## models: latent Gaussian models over declared factors

`models` is one latent Gaussian model over declared factors, of which pairwise ratings and learning-curve beliefs
are instances. Built so far: what a model is declared from, the design it compiles to, its exact Gaussian
inference, and for a non-Gaussian likelihood its mode with the Laplace evidence and its posterior by NUTS; and one
instance with inference of its own, the fitted panel model (`panel_fit`).

- `declarations`: attributes, categorical or ordered (`Log2`, a `Table` of coordinates), each with its rule for an
  observation that lacks it (`AbsentLevel`, `NotApplicable`); implications (`Implied`, from one or more sources,
  total through `Otherwise` or partial through `Undefined`; a `Tree` declared child -> parent and counted from the
  root, one attribute per depth); `Nesting`; factors as declared tuples, each part with its kernel and the factor
  with a `Spread` or a `GroupedSpread` (a name shared is one hyperparameter); `FixedEffect`s with a required prior
  (`Flat`, `Normal`). `Declarations.resolve` gives every unit's level of every attribute. A `ShiftedPart` is an
  ordered part each group of units (its level of a categorical `by`) reads moved by the group's own offset, a
  hyperparameter named `offsets[by=group]` under N(0, sd^2) with the sd the hyperparameter `prior`.
- `kernels`: `Identity`, `SquaredExponential`, `Exponential` and `FinitePoolNesting` (nested prefixes of one
  shuffled pool), each a correlation whose lengths are named hyperparameters.
- `lgm`: `Design.of(declarations, observations)` compiles them over the caller's units under the drop rule
  (factors of one structure merged into one, which carries all their names; `structure` says what was kept, merged
  and left out, and `factor(name)` reads a factor by any of its names), gives the latent covariance for a `theta`
  naming every declared hyperparameter (`covariance`), the fixed columns, and the aliasing readout
  (`aliasing(threshold=...)`): which levels no number of observations can separate, read before any are spent.
- `likelihoods`: the noise the exact path reads, a Strategy: Gaussian, its variance `KnownVariance` per observation or
  a `VarianceFunction` of hyperparameters and per-observation covariates fitted with the spreads (a training seed's
  noise); or a `GaussianMixture` of components per observation, each tied to the latent predictor or at a location of
  its own (a seed that converges or fails), fitted by variational EM: given its responsibilities the exact path reads
  the tied components' effective variance and adds the noise's `bound`, the sum the evidence lower bound, and `updated`
  is the E-step. Every noise gives the exact density of observations whose latent is N(mean, cov) (`log_predictive`) and
  the CDF of their mean (`mean_cdf`), what a held-out check scores.
- `lgm.ExactGaussian.of(design=, observed=, y=, noise=, folding=, hyperpriors=)`: the exact Gaussian Strategy. Its
  restricted log-likelihood (`restricted`, the flat-prior columns restricted out), `gls`, `log_likelihood` and the
  posterior at any units (`posterior`) are computed through Woodbury over latent cells, with the factors a `Folding` Strategy picks
  folded into block-diagonal noise (`FoldCheapest`: the cheapest structure, the seed draws in practice; `CarryAll`);
  the numbers are the same either way. `fit_reml` maximizes the restricted log-likelihood plus the log prior
  (`log_prior`: the offsets' and the `hyperpriors`') within bounds, and reports the two apart (`RemlFit.reml`,
  `.log_prior`);
  under a mixture noise, `restricted` and `log_likelihood` are the evidence lower bound at its responsibilities.
  The search reads the exact gradient: `restricted_gradient` gives the value and its derivative in every
  hyperparameter from the one factorization (about two evaluations' cost whatever their number), and `log_prior`
  returns a `LogPrior(value, gradient)`. Every piece
  with a hyperparameter gives its own derivative beside its value (`Kernel.pair_gradients`, `Scale.weight_gradient`,
  `NoiseVariance.variance_gradient` and `bound_gradient`; a `VarianceFunction` or `GaussianMixture` is declared with
  its `jacobian`). `fit_reml(progress=)`, a `Progress` (default `QUIET`), is told each
  L-BFGS-B iteration's objective and the time so far as it completes, the same fit bit for bit. Each carried factor is added to the latent cells' covariance only
  at the cell pairs it can relate (`Kernel.pairs`), the same sum bit for bit.
  What a Laplace approximation over the hyperparameters reads also comes from one factorization:
  `restricted_curvature(theta, names=, log_scale=)` and `log_prior_curvature` give a `Curvature(names, value,
  gradient, hessian)` in the search's coordinates, and `posterior_tangents(theta, beta=, targets=, names=,
  log_scale=)` the targets' posterior with its mean and covariance Jacobians (each factor's dC is the design's own,
  `CompiledFactor.cross_tangents`). On a simulated history of 3029 observations, 1405 latent cells and 43
  hyperparameters, one thread, the exact Hessian took 7.3 s against 87 s for central differences of the gradient, and
  the Jacobian 1.4 s against 37 s for differences of `posterior` (`experiments/hyperposterior_cost.py`). The design's
  own second derivatives at the held adjoint are central differences of each piece's exact first derivative (the
  pieces state first derivatives only), no factorization; every term that reads the factorization is exact.
  `posterior_tangents` also returns `restricted` at the same theta (`value`), and `digest()` is a content digest of
  the model.
- `hyperpriors`: priors over an exact model's hyperparameters that `fit_reml` maximizes with it, a Strategy
  (`HyperPrior`: the names it reads, those whose density it states on their log, which the search must then move on the
  log scale, and its `LogPrior`). `ExchangeableLogNormal(spreads=, tau=)` is a group of spreads' (per-pair interaction
  spreads, say): each log sd normal about a shared log scale at `tau`, the scale flat and integrated out, so a common
  scale is the data's alone and a member the data barely measure is drawn toward the others. Each is named across models
  (`ExchangeableLogNormal(name=, spreads=, tau=)`): `ExactGaussian.placed(theta, fitted=)` gives a model its
  hyperparameters from a fit made under another model's hyperpriors (`fitted`), a member the fit did not hold placed by
  the fit's prior of the same name at the geometric mean of every member it measured, those this model does not declare
  included. `NestedByAxis(name=, spreads=, axes=, nested=, tau=, share_points=)` is the same group with a hierarchy
  inside: members are pairs of axes, and each axis in `nested` has a center of its own for its members' log sds, the
  share of their spread that is the axis's uniform and integrated by Gauss-Legendre points; each member is still
  N(mu, tau^2) marginally. Every `HyperPrior` states its Hessian (`log_prior_hessian`).

- `hyperposterior`: `LaplaceHyperposterior(model, coordinates=, targets=, point=, trust=, precision_floor=, tail=,
  loop=)`, a Laplace posterior over every hyperparameter of an exact model given its history, kept online. Its
  expansion at a point holds log p(theta | H)'s value, exact gradient and Hessian (the model's log prior, each offset
  no observation reads at its own normal prior, the box as support) and the targets' posterior given H to first order
  (`posterior_tangents`), a spread no observation reads held apart exactly as s^2 K (`Coordinates.of(model, lower=,
  upper=, log_scale=)`: linearized coordinates, then additive). `update(rows=, noise=, values=, responsibilities=)`
  takes any linear measurements of the targets and returns the `Mode` of log p(theta | H, T) on the expansion's model
  by trust-region Newton from the last one (`TrustRegion(drift_sd=, max_refits=, tolerance=, max_steps=, max_step=)`:
  steps within `drift_sd` history sds of the expansion, a point whose linearized covariance is indefinite outside); a
  step that reaches the edge expands again there, the only refit. Under a seed tail (`tail`, below) Newton alternates
  with the E-step from the given responsibilities (`loop`, an `EStep`) until none moves, so an outlying result is
  read as the wide component; `Mode.responsibilities` are each result's, and `targets_given(mode, rows=, noise=,
  values=)` the targets' posterior at the mode with the results read at them. Warm starts: results appended are
  absorbed from the last mode and the responsibilities passed back in; `with_history(model, coordinates=, targets=,
  start=)` is the posterior over a history that grew, expanded at the last mode. The results' density's gradient and
  Hessian are analytic. `digest` is the model's, to ask whether this is the history expanded. `refresh(mode, rows=,
  noise=, values=, tolerance=, max_passes=)` reads away the expansion's first-order error at the mode (which can be
  large in a thresholded functional while the mode stays inside the region): a new posterior expanded at the mode and
  updated again, pass after pass until one moves the mode by less than `tolerance` or `max_passes` are made, returning
  `Refreshed` with every pass (`RefreshPass`: its posterior, mode and move) so a consumer can read what it thresholds
  after each.
- `subspace`: which directions of the hyperparameters a decision reads, a diagnostic of which hyperparameters it
  depends on, in nats per posterior sd. `DecisionSubspace.of(posterior, mode, results=, functionals=)` is the exact
  Fisher information of the decision's functionals in the hyperparameters, given the results (each read at its
  responsibility under the posterior's seed tail) on the expansion's model, whitened by the live posterior: directions
  one sd long scored sqrt(lambda) / 2 (Pinsker's bound on any event's probability moving per sd),
  `select(threshold=, max_dims=)`, and `captured(directions, dims=)` (the share of the decision's KL against the best
  subspace of that dimension).
- `seed_tail`: what a unit's measurements may do beyond the base Gaussian, a Strategy (`GaussianSeeds()`, or
  `ContaminatedSeeds(wide=, scale=)`: a share `wide` of deviations `scale` times wider). `e_step(tail, mean=, cov=,
  noise=, values=, start=, held=, loop=)` is variational EM's E-step for the responsibilities under a Gaussian
  posterior of the results' latent part; `tailed_belief` runs it over a `LinearGaussian`'s present measurements,
  `mixture_score` scores a value under the mixture predictive, and `contamination_mle(cells, wide_bounds=,
  scale_bounds=, grid_points=)` fits `wide` and `scale` to replicate cells by maximum likelihood (`TailEstimate`).
- `spread_priors`: the spreads' priors as Strategies over named hyperparameters (`Treatments` of `JointDivision`,
  `PenalizedComplexity`, `Pooled`), each owning the coordinates its spreads are carried in, with its log density, every
  Jacobian and constant included, and its gradient.
- `laplace`: `LatentModel.of(design, observations, treatments)`, the latent field non-centered (a level's column
  scaled by its spread); `fit_map` is the mode at given spreads by Newton, `fit` the spreads by the Laplace evidence
  plus their log prior with its exact gradient, block elimination a Strategy (`EliminateSmallBlocks`, `Dense`). Built
  for identity kernels and normal fixed effects; anything else is refused by name.
- `posterior`: `sample(model, sampling=, seed=)` draws the latent field and the spreads together by NUTS
  (`stats.nuts`), in the coordinates `Sampling.parametrization` states: `NonCentered()`, each effect its spread times a
  unit z, or `PartiallyCentered(fitting=)`, each effect at a power of its spread between non-centered and centered,
  weighted by the share of its precision the data supply, one less its Laplace posterior variance over its prior's at
  the fit at the mode; both sample the same posterior (#26).
  On simulated rating stores with many top-level groups of few items, partial centering at 0.95 reached a fit
  passing the gate on all 16, in a median 91 s against non-centered's 205 s at 0.99, and at 0.9 it is the fastest on
  thin stores; on a real store of few groups crossed with many slots it passed on none of 4 seeds, where non-centered
  at 0.99 passed all 4, so neither dominates. Weights read from the conditional information center a few-level factor
  and diverge more, so they were deleted. Checked against Stan on a fixture under each
  (`tests/data/stan_bradley_terry`, `-m slow`).
- `declarations.Loading`: a grouped spread whose values may be negative, each group's signed weight on a shared
  factor: the factor-analytic covariance lambda_g lambda_h k between two groups' readings (an error count reads quality
  with a negative weight). With every value positive it is the `GroupedSpread`, bit for bit.
- `panel_fit`: the jointly fitted first-order panel model, `E-fit`. Instrument f's score of item i is
  alpha_f + lambda_f q_i + sum_k u_fk e_ki + eps_fi: the item's quality q_i (optionally shifted by item covariates), K
  low-rank residual factors over the instruments (disagreement that persists across items), a factor per declared
  family of instruments loading on its members only (`Families`, the caller's: a metric family's shared errors, which
  would otherwise take the free residual), and a noise that is clean,
  N(0, sigma_f^2 d_i) with the item's difficulty d_i, or with probability sigmoid(a_f + b_i + c) the instrument's own
  marginal (a broken reading). It is a latent Gaussian model in this part's grammar (the quality and each residual
  factor an item factor with a `Loading` by instrument, the offsets flat, the noise a `GaussianMixture`), and the tests
  check its numbers against `lgm.ExactGaussian`'s; given the responsibilities the items are independent beside the
  offsets, so its own exact Strategy is a Woodbury solve per item. `fit` finds the mode by variational EM in the
  restricted likelihood (offsets and covariate effects integrated out; loadings and noise by closed-form M-steps; the
  difficulties' and propensities' spreads by their Laplace marginals), accelerated by SQUAREM, and reaches `fit_reml`'s
  optimum where both apply. Each instrument's scale is the caller's declaration, never read off its scores
  (`Panel.of(scales=)`, one `ScoreScale(lower=, upper=, resolution=)` per instrument, all three required): a score at a
  bound is read as every reading at or past it, an interior score of an instrument binned at h as every reading within
  h/2 of it, and each such cell's likelihood is its interval's probability (its reading's posterior a truncated
  normal), so an instrument giving most items its top score (WMT22's MaTESe at zero errors, BLEU's 100) cannot draw the
  clean component onto that point mass; `ScoreScale(lower=None, upper=None, resolution=0.0)` reads every score as
  exact. `PanelFit.verdict` gives each item's score, its confidence (posterior precision at
  the mode, a ranking), its conflict (its weight on the residual factors), its difficulty, each instrument's
  reliability on its clean readings, the expected reliability of one of its scores with its junk counted, and its
  failure propensity, and each cell's anomaly, but no interval: the mode's intervals covered below
  nominal at every panel size measured, so its `lower` and `upper` are `NotCalibrated`. A declared bound gives the
  likelihood a ridge on which an instrument's components swap roles (its clean part past the bound with the top marks,
  every other reading charged to contamination); `fit(support=CleanSupport(clean_share=))` names such an instrument,
  stops the EM once the rest has settled, and the verdict reports it in `not_identified` with its instrument readouts
  NaN. `fit(starts=)` takes one or more `Start`s (`DataStart()`, `UndeclaredStart()`, the fit with every scale
  dropped continued) and keeps the end with the highest objective. `PanelFit.loo(g)` predicts
  instrument g from the others as an exact conditional of the one fit. **Conflict is not difficulty**: a fixed half of
  the instruments high and the other half low is conflict, a scatter of the same variance with no axis is difficulty
  (AUC 0.999 each way on a simulated panel), and conflict reads only the free residual factors, never a declared
  family's. Whether the panel supports a residual factor is the `identification`
  rule `fit` is given: `HeldOutItems(folds=, seed=)` (the rank-K fit predicts held-out items' scores better than rank
  0) or `InformationCriterion()` (BIC against the rank-0 fit, cheaper); where it says no, conflict is `NotIdentified`
  and the verdict reads the rank-0 fit. The configuration the panel evaluation froze is rank 0 with contamination and
  difficulty, and rank 1 only where held-out items identify it. `sample` draws the full posterior by NUTS for small
  panels (offsets sheared and loadings rescaled to remove the factor model's ridges; penalized-complexity priors on
  the spreads, `PanelPrior`, recorded with the posterior), and its verdict is refused (`NotMixed`, naming what failed)
  unless every reported quantity passes the caller's `MixingGate`; `sample_gated` doubles the chains until it does (4
  chains of 2,000 draws passed R-hat 1.05 and bulk ESS 100 on 24 of 24 small prior panels, their 90% intervals
  covering 0.931). On a simulated panel of WMT's size a rank-1 fit and its rank-0 comparison take about 55 s; real
  WMT22 panels need about 4 times the EM steps.

```python
from epistemetry.models.declarations import (Categorical, Declarations, Factor, NotApplicable, Observation, Part,
                                             Raw, Spread, Tree)
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import Design

tree = Tree(name="arm", source="arm", parent=(("tuned", "base"), ("tuned_more", "tuned")))
d = Declarations(attributes=(Categorical(name="arm", absent=NotApplicable()),), implications=(tree,), nestings=(),
                 factors=tuple(Factor(name=a, parts=(Part(attribute=a, kernel=Identity()),),
                                      spread=Spread(name="arm_sd" if k == 0 else "shift_sd"), centering=Raw())
                               for k, a in enumerate(tree.depths)),
                 fixed=(), covariates=())
units = [Observation(levels={"arm": a}, covariates={}) for a in ("base", "tuned", "tuned_more", "shipped")]
Design.of(d, units).covariance({"arm_sd": 0.3, "shift_sd": 0.05})   # a configuration tree's covariance
```

## ratings: items judged in pairs

`ratings.pairwise` is one fit over every comparison a panel of judges made: each item's quality per judge, net of the
judge's order advantage and affinity offsets, with four random-effect spreads per judge. It is an instance of `models`:
`declarations(decomposition, instruments, bias_sd=)` states the Bradley-Terry model as LGM declarations (each comparison
a `Composite` of its first and second item, the quality and each judge's offset read first minus second, the order
sensitivity first only, the pair terms on the pair) and `BradleyTerry.of(data, priors)` compiles it under `models`' drop
rule, so a term that separates nothing in this store (with one judge, the offset; with one item ever shown first, the
order sensitivity) is left out, its effects zero and its spread unreported (None). An item's quality decomposes over
factors declared in `models`' grammar (`Decomposition`: the items' attributes, implications and nestings,
`QualityFactor`s over them, main or joint, and each item's recorded levels, an unrecorded attribute at its level
`absent`; `Decomposition.categorical` is one main factor per attribute). Factors that split the compared items alike
merge into one under all their names (`BradleyTerry.kept_as`, `structure`), which is the residual where they split the
items as the items split themselves; `Decomposition.aliasing(threshold=)` says which levels the items cannot separate,
one row per item, before any comparison is spent, and `ComparisonData.restricted(comparisons)` is the data over some
comparisons (the items and instruments they involve, renumbered, levels carried). Their contrasts are estimated jointly,
and the quality's spreads share one prior on how its variance divides (`QualityPrior`, a
`models.spread_priors.JointDivision`). A judge's order advantage and affinity bonus decompose the same way
(`InstrumentDecomposition`): each the sum of terms over the instruments' attributes, a term `Fixed` (a column per level
at `N(0, bias_sd^2)`) or `Learned` (a random factor whose spread `tau[name]` the data decide);
`InstrumentDecomposition.independent(n)` is each instrument on its own, and `pooled_by("judge", levels)` is each judge's
fixed term plus each instrument's learned deviation from it, so a judge's instruments borrow from each other as far as
they agree. Every prior is stated in `Priors(instruments, quality, spreads)`, the instrument terms' in
`InstrumentPriors`, the judges' spreads an `InstrumentSpreads` Strategy (`PenalizedComplexitySpreads`, or
`PooledSpreads` with one population per term and each level of its `by` attributes), and every optimizer setting in
`models.laplace.Fitting`. `fit(data, priors=, fitting=)` is the mode, by Laplace over the latent model
(`models.laplace`), always from cold: it ranks and chooses and states no interval. In between cold fits refit only the
effects with `refit_parameters(data, held, fitting=)`, which holds `held`'s spreads and is exact given them.

**Typed.** `pairwise` is generic in the caller's labels: `fit(ComparisonData.of(items, judges, comparisons,
decomposition, instrument_decomposition=InstrumentDecomposition.independent(len(judges))), ...)` is a
`PairwiseFit[ItemId, JudgeKey]` when those are the labels' types, and `percentiles` comes back keyed by `ItemId`.

### Its posterior

`sample(data, sampling=..., priors=..., seed=...)` draws the pairwise model's posterior with `models.posterior`'s
no-U-turn sampler and
returns a `Posterior`, which answers the questions that carry an interval (`percentiles`,
`terms`, `quality_draws`, `predict`) from the draws: an interval is a quantile of the draws, so it
carries the uncertainty of every spread at once. `predict(candidates, new=...)` forecasts under an instrument the data
never saw only when `new` declares it, with its levels (`{"slot 7": {"judge": "gemma"}}`): it reads the terms of the
levels the data hold and draws the rest from their priors, and an instrument neither held nor declared is refused.
`PairwiseFit.predict(candidates, new=...)` is the same forecast at the mode, every effect without a column integrated
over its prior. `pairwise.fit` is the mode: it ranks and chooses
and states no interval. Four numbers decide whether to believe a fit: **R-hat** (chains agree), **effective sample size** (enough independent
draws), **divergences** (the sampler did not fall off a cliff in the geometry), and
`spread_prior_mass` (the prior probability of each spread's central 95% posterior interval;
near 0.95 means the data did not move it). `Gate` holds the first three to thresholds.

```python
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.posterior import Posterior, sample_gated
from epistemetry.stats.diagnostics import Gate

sampling = Sampling(chains=4, warmup=1000, draws=1000, target_accept=0.9, max_depth=10, parametrization=NonCentered())
gate = Gate(r_hat_max=1.05, ess_min=100.0, max_divergences=0)   # every setting stated: each changes a fit
post = sample_gated(data, sampling=sampling, priors=priors, gate=gate,
                    check=Posterior.diagnostics)        # retried once at twice the length, else NotMixed
est = post.percentiles(0)                              # {item: Estimate(mean, 2.5%, 97.5%)}
terms = post.terms(0)                                  # order advantage, bonus, four spreads (None: left out)
post.spread_prior_mass(0)                              # near 0.95: the data did not move it; None: left out
```

Coverage of the true percentile by the 95% interval on simulated stores (12 items, 4 judges; 200
stores per row, clustered standard errors 0.003 to 0.007), against the curvature intervals the
mode once stated (`pairwise.fit` no longer states any):

| store | mode's curvature | posterior |
|---|---|---|
| thin (160 judgments, offset spread 1.0) | 0.646 | **0.883** |
| less thin (480) | 0.867 | **0.922** |
| no offsets (160, spread 0) | 0.926 | **0.966** |
| drawn from the prior (160) | 0.891 | **0.947** |

The posterior is wider (0.40 against 0.30 on thin stores) and that width is the honest part: the
curvature interval undercovers exactly where the offset spreads are least determined.
`tests/test_posterior_calibration.py` (`-m slow`, about two minutes) checks the sampler against
the model on stores drawn from its own prior: 0.948 coverage over 640 intervals, ranks uniform.

### Choosing comparisons

`ratings.selection.choose(fit, target, candidates, k)` returns the k candidate comparisons that most reduce a
target's posterior uncertainty, greedily, by the closed-form rank-one update, so no refit is needed. Candidates may
name items, pairs or judges the fit has not seen: their parameters enter at their prior. The targets:

- `PercentileVariance(instrument, items)`, whose level is the mean 95% half-width;
- `TopKMisorder(instrument, items, k)`, whose level is the expected number of misordered pairs across the cut;
- `ContrastVariance(contrasts)`, the mean posterior variance of within-factor contrasts, averaged per factor so a
  factor with many levels counts as much as one with two.

`level(fit, target)` is what a stopping rule compares, and `predict(fit, candidates)` gives each candidate's win
probability. `PairwiseBelief.of(fit, target, candidates)` is the same Laplace model as an
`epistemetry.stats.belief.Belief`, an action a mask over the candidates, so `design.decide`'s `kg_star`,
`greedy_batch` and stopping rules read it as they read any belief; `level`, `score_after` and `choose` are its
variance-reduction policy. Its covariance is the fit's less a low-rank downdate, never a candidates-by-candidates
matrix, so a pool of every ordered pair of 136 items (18,360 candidates) scores in about four seconds. From a posterior, `value_of_calls` says what judging more of the candidates is expected to be worth per
call at each look-ahead horizon (`Lookahead`, `Horizon`), and `target_diagnostics` checks R-hat, effective sample
size and divergences over exactly the draws the target reads.

### Forecasting a sequence one step ahead

`ratings.lfo.forecasts(data, held_out, fit=, refit=)` forecasts each call of a held-out sequence (a tournament) from
the comparisons before it, without a fit per call: approximate leave-future-out cross-validation (Bürkner, Gabry and
Vehtari 2020). A call is forecast from the last fit's draws, weighted
by the likelihood of the verdicts recorded since and Pareto-smoothed (`stats.psis`); where the weights' k-hat exceeds
the threshold, the rule refits on the base and the calls so far and the sequence continues from that fit. Effects the
fit never saw, a new instrument's among them (declared from `data`'s own instrument decomposition), are drawn once for
the sequence and weighted with the draws. `refit` is a Strategy: `AboveKHat(threshold=)` (the paper's 0.7),
`AboveKHatOrFewDraws(threshold=, effective_draws=)`, which also refits where the weights rest on too few draws, or
`Always()`, which is the exact refit-every-call procedure, `fit` on each prefix then `predict`, bit for bit. `fit` is
the caller's, so gating and caching are too. Each `Forecast` carries its `k_hat`, its weights' `effective_draws` and
whether it was `refitted`. A held-out call that recorded no verdict is passed as `Unjudged`: it is forecast where it
stands and tells the later calls nothing.

```python
from functools import partial
from epistemetry.ratings.lfo import AboveKHat, forecasts
from epistemetry.ratings.pairwise import Comparison

fit = partial(sample_gated, sampling=sampling, priors=priors, gate=gate, check=Posterior.diagnostics)
made = forecasts(data, tournament_calls, fit=fit, refit=AboveKHat(threshold=0.7))   # the calls in the order made
judged = [(f.p, f.comparison.first_won) for f in made if isinstance(f.comparison, Comparison)]   # an Unjudged has none
log_loss = -sum(math.log(p if won == 1.0 else 1.0 - p) for p, won in judged)
```

Against `Always()` on simulated stores of six 30-call tournaments (four seeds of each shape, every prefix fit passing
the gate; `experiments/psis_lfo.py`):

| held-out tournament | refitted | largest gap in p | mean gap in p | log-loss gap per call | wall time |
|---|---|---|---|---|---|
| instruments the base has seen | 11 of 120 calls | 0.056 | 0.0085 | +0.0004 | 90 s against 1,169 s |
| a new instrument (a new slot of a known judge) | 9 of 120 calls | 0.048 | 0.0088 | -0.0007 | 72 s against 1,141 s |

---

## design: what to measure next, and when to stop

A scheduler deciding which run to continue, which judgment to buy or which audit to make faces one problem: units
whose final values are uncertain, actions that reduce the uncertainty at a cost, and a decision that reads a few
functionals of the units.

- **The belief** is any `epistemetry.stats.belief.Belief` (below, in `stats`): `decide` reads a belief only through
  that protocol, so the same targets, policies and stopping rules serve every belief that meets it.
- **`decide`.** A target is a risk on joint draws of the functionals a decision reads: `BestArm`,
  `ThreeWay(margin)` (better, worse or within the margin), `LevelSet(threshold)`, `AdoptKeepAsk(low, high)` (adopt an
  arm whose gain is worth its extra cost at every rate in a bracket, keep the base at none, ask the owner when the
  call turns on the rate), `AdoptKeepAskByStake(rates, weights, uses)` (the same calls judged by what a wrong one
  loses, |gain - rate x extra cost| averaged over the bracket's weighted rate points and summed over the `uses` the
  call governs, an ask free and answered at the true rate). A target a stop reads is a `PricedTarget`, with its
  `price`, what a unit of cost is worth in its risk's units: `Priced(target, price)` states one beside any target, and
  `AdoptKeepAskByStake`, whose loss holds the owner's exchange, derives its own, the mean rate. An action's
  `value` is the risk now minus the expected risk after it, with its standard error over independent replicates
  (`replicated`): batch means over one set of outer draws, which share their inner draws, missed the inner draws'
  error. `kg_star` picks the action with the most value per unit
  cost over a menu that includes several horizons per unit, under `Precedence`. `greedy_batch` fills parallel
  capacity, treating pending measurements as taken at their predictive mean (the kriging believer, with the noise
  correlation in that mean); its stop reads the decision's draws as the caller passes them (`draws`: drawn once,
  sized for the stop's margin), not a valuation's inner draws nor the believed belief's. Stopping is a replayable
  `StopRule`, judged from recorded `Evidence`:
  `ValueOfInformation(margin)` (no action is worth its cost at the target's price, which the evidence carries from
  the target and the reading records, so no stop holds a price that could disagree with its target's),
  `AtLevel(level, margin, blocks)` (the evidence's target's risk on its draws, by batch means),
  `ProbabilisticRegret(epsilon, delta, margin)` (Wilson's rule: the decision's
  regret exceeds epsilon with probability at most delta, over the joint draws `Evidence` carries, the decision the
  evidence's own target, as every rule reads it; every target's risk
  is the mean of its `regret`), or `Observed(rules)` around any of them.
  `GittinsIndex` screens units by Weitzman's Pandora's-box index of each one's predictive draws.
- **`calibrate`.** The structural core gives each functional a center and a scale; its error *shape* comes from
  data. `ErrorPool` and `RevisionPool` hold standardized errors and revisions from held-out groups, keyed by an
  opaque state with declared fallbacks, and `recalibrated_draws` feeds them to `value`. Its errors come from an
  `ErrorSource`: an `ErrorPool` draws each functional independently, and a `JointErrorPool` draws them coupled from
  joint error records (one held-out group's errors at one state), which keeps a shared component such as arms
  measured against one base. A pool too small for its key follows the declared fallback; a gap no fallback covers
  raises, naming the key.
- **`screen`.** A policy run over a population of units in one order, live as units arrive: `advance(screen, *,
  ledger, arrived)` is a pure function of the screen's configuration (`Screen`: the policy, the drop rule and a seed,
  recordable, a run's identity), the decisions it has already made (its ledger) and what has arrived (`Arrived`), and
  returns the units it needs next (`Running`) or its calls (`Stopped`), both records that round-trip through JSON.
  Decision k draws from `stream(seed, NEXT, k)`, so a screen resumed from its ledger in another process continues as
  it would have, and a ledger decision the data place elsewhere is refused. `replay` is `advance` on a finished design,
  so a live screen and its replay are one loop.
- **`replay`.** The adoption test for a policy. A finished `Design` is a screen of arms against a shared base: every
  unit's outcome under every arm (already over the base: `GeoffChurch/REU_Slum_Optimization`'s gain and extra cost, in columns),
  what observing each arm on each unit cost, and what the base cost there. `replay` runs a `Policy` over many orders
  of the units (`Order`s, each carrying a seed; `random_orders` makes them), each arm
  on its own prefix of the order: each `Step` names the live arms that
  observe the next units, and an arm left out is dropped for good, never shown or charged again, so an arm whose call
  is settled stops costing while the others go on. It is charged what it observed (the base once a unit, while any
  arm is live), and its calls, made per arm from what that arm saw (one row per arm, whatever the policy), are counted
  where they differ from the `Truth`: the calls made on the whole design, computed once (`Truth.of`) and passed to
  every replay compared on it, so every policy is judged against the same calls. Each `Run` carries its `Order` and
  records its decisions (`Decision`, recordable, so a run's ledger round-trips through JSON: the units seen, each arm's prefix then, the live arms, the step taken, and for
  each arm a rule judged, the rule and the reading that decided it, from the policy's `Judgment`, so a verdict is
  re-derived from the record alone). Every draw is keyed by the order's seed and the draw's place (`stream`: decision
  k's, the calls'), so policies replayed on the same orders see the same random numbers, and a screen resumed in
  another process draws what it would have. A `DropRule` drops an arm at once on a unit,
  for every policy and the truth alike, and travels with the truth (`Truth.drop`): `VetoBelow` (seqscreen's collapse
  veto, the arm called `KEEP`) or `NoVeto`. Two policies replayed on the same orders are
  compared order by order. A design, an order, a truth, a run and a replay compare by value (arrays element by
  element, an order by its units and seed), so "every policy was scored against one truth" is `==`, and every rule
  records itself as data that `stats.records.revive` rebuilds. Calls are scored by a `Scoring`: `Exact`, or `AsksApart`, which counts a call that asks
  the owner as a question rather than an error. `ValueOfMoreUnits` is this layer's own policy, recordable (its
  functionals a small recorded matrix, its cost model configuration), so its record is a run's identity: after a floor of
  units, KG* for each live arm over horizons of the next h units, on a belief of that arm's own prefix (a Strategy;
  `Bootstrap`: the finite-population Bayesian bootstrap), at a `CostModel`'s predicted marginal cost (`MeanSoFar`, or
  `ProportionalTo(covariate)`, which scales by a per-unit size the `Design` states for every unit in `covariates`, so
  a cost model is configuration; the base falls on the last live arm). Each arm is valued, priced and called by its own target, chosen at each
  decision from what it has seen (a `TargetOf`: an arm's own stake can set its price; `SameTarget` is one target for
  all), and goes on while the policy's `StopRule`, read over every horizon at that target's price, is not met, so a
  settled arm, worth nothing more, stops by itself, and every arm observes at most `step` units before deciding
  again (1 is KG*'s standard policy; value of information is not concave, so the best horizon is often the rest of
  the design, and run whole it commits to all of it on one valuation). Its targets are one arm's, and the screen's risk
  the sum of the arms' terms (`AdoptKeepAsk`'s is): a decision that does not decompose over arms, the best of several
  variants, is a one-arm screen whose outcome columns are the variants, observed together. A policy says how many
  more units to see and for which arms, never which units: the order is the replay's, so a belief that assumes
  exchangeable units stays honest.
- **`schedule`.** One scheduling problem: what to run, and how, against every resource it uses
  A value source (`ValueSource`: a campaign)
  states a versioned `Statement`: its belief (`StatedBelief`, any `Belief` that names its `Representation` and records
  itself: dense `LinearGaussian` or `FactoredGaussian`), the rows its decisions read, its priced target and stop rule,
  its candidate actions (each the measurements it takes, the jobs it launches and its cost; a bundle launches several),
  its jobs underway and its required horizon. Two ways to run one job are two actions, and their equivalence is the
  belief's: two candidates sharing every latent the run's outcome has (a shared error is a latent, never each one's
  independent noise) and differing by a deviation of variance tau^2, so a second alternative is worth little and is
  taken only when nothing else is worth more; tau = 0 is one measurement both actions name. A resource model
  (`ResourceModel`: a market, a quota, a budget) owns disjoint resource names and answers `snapshot`, `quote` and
  `fits` with its own admission rule as a dry run. Both are structural Protocols, so a project implements one without
  importing this package. `Composition` adds the models' prices, needs every model to fit and starts an action at the
  latest of their starts, and refuses two models owning one resource. The solver is a Strategy (`Scheduler`);
  `Decomposed` is today's arrangement made explicit, each source solving its own subset problem greedily by value per
  cost, which with no price or delay is exactly `greedy_batch`. It values from the statement alone, one route: in
  process the source's own belief, across a process boundary the statement's record, which revives the belief by its
  type. An offer arriving at T is valued on the belief with the jobs landing by T believed, so delay costs value only
  when a related result lands first (redundancy). `admit` is the launch check, recording a launch refused after a
  fitting quote (`Refusal`, `refusal_rate`), and `forecasts` each quoted start beside the actual one (`StartForecast`,
  `start_errors`): the two canaries. `FixedModel` is a given model for tests and replays.
- **`adaptive`.** Inference beside the decisions. `Decision` is the ledger record a campaign writes per decision.
  `active_inference_mean` is the augmented inverse-propensity estimate of a mean when only an audited share of units
  ran to the end (Zrnic and Candès, 2024), with two standard errors: the campaign's own mean and the population's.
  `audit_share_for_information` and `audit_probability` size the audit. `normal_mixture_cs` and `betting_cs` are
  anytime-valid confidence sequences for a running mean (Howard et al. 2021; Waudby-Smith and Ramdas 2024).

**What shaped it, measured on a training campaign's learning curves:**

- **Forecast errors are spike-and-slab, and shared within a configuration.** The standardized errors have excess
  kurtosis 73, and their correlation is 0.54 between seeds of one arm. A Gaussian with the right variance is still
  miscalibrated against that, which is why the error shape is recalibrated from data rather than assumed
  (`tests/test_calibrate.py` reproduces the failure synthetically).
- **One set of inner draws must be shared by every outer draw.** Drawn afresh per outer draw, `BestArm`'s max of
  sample means valued a null action at +7 standard errors.
- **`active_inference_mean` needs both standard errors.** One alone over-covered the campaign's own mean (0.98).
- **The integration check.** On 250 held-out arm-vs-base comparisons in 35 families (three-way at 0.5 pp),
  a replay running on this layer reproduces a hand-built prototype's frontier: 58.5% of the GPU-seconds of running
  every arm to the end, for 2 wrong calls, at a price of 3e-5 per GPU-second.
- **Exploration is adaptive, claims are not.** At five seeds an anytime-valid paired test has power 0.22 where a
  fixed design has 0.71, so a campaign uses this layer to decide what to run, and states its arm-level claims from
  fixed confirmatory designs on fresh seeds.

Not built yet: `value_of_calls`' draw reweighting as a revision strategy (deferred: it would need weighted draws
through `value` and every target).

---

## viz: a belief's slice, drawn

A figure is a small spec, not a page written by hand. `viz` cuts a belief over units into a table (each cell's
posterior center with an interval, along an x attribute, one line per series level, one panel per facet combination,
the observations as points) and draws that table as a self-contained HTML page or a vector figure for a paper, writing
the table's CSV beside it so a write-up can cite the numbers.

A consumer implements `SliceSource`, or builds the plain `Source`: its **units**, each a mapping from attribute name
to level (`{"V": "5000", "venue": "news", "size": "4", "arm": "tuned"}`); its **belief**, read unit by unit
(`Moments(belief=, rows=, noise=)` for a Gaussian, each unit's row its functional over the belief's parameters and
`noise` one more draw's variance; `Draws(..., draws=, seed=)` for any other `Belief`, its draws' quantiles), or None
for data only; and its **observations** (`Observation(unit=, value=, attributes={"seed": "42"})`). The source decides
which units exist: a unit no observation names is read from the belief like any other and drawn dotted, without
points, since that is the model's extrapolation. A cell two units share (an attribute neither faceted nor filtered
that varies) is refused, naming the attribute.

**The interval is required, never defaulted**, because the two belief intervals answer different questions:

| interval | what it is | where the band is |
|---|---|---|
| `Credible(level=0.95)` | the posterior of the unit's latent, $m \pm z\,s$ | where the cell's value is; it narrows as seeds accumulate |
| `Predictive(level=0.95)` | the same plus one more draw's noise, $m \pm z\sqrt{s^2 + \sigma^2}$ | where a new seed would land; never narrower than the seed noise |
| `Observed(level=0.95)` | a t interval over the unit's own observations (none with one, said so in the table) | the honest version of a range over seeds, for a source of data only |
| `Estimated(level=0.95)` | an estimate $\pm z\,\text{se}$, from a source whose `belief` is `Estimates(center=, se=)` | a Monte Carlo value's error (a candidate's value of information), not a belief's |

Each interval admits only its own reading (`Credible` and `Predictive` a belief, `Estimated` the `Estimates`,
`Observed` any), and a mismatch is refused naming both.

A cell with one seed still has a credible interval (what the model borrows for it), and the distance between the
points and the band shows where the model leans on borrowing. A non-Gaussian belief's interval is its draws'
quantiles. **The display transform is required too** (`IDENTITY` names none): a `Display(name=, transform=)` carries
the center, the ends and the points from the model's scale to the reader's (an arcsine square root's inverse to a
percent). It must be monotone over the values it carries, or it is refused; the line is then the posterior *median*
on the display scale, which the table's header says, with the transform's name.

**The x axis** is `Log2` or `Linear` for a number, `Ordinal(attribute=, order=)` for levels in an order (each at its
place, one apart, a line through them), `Nominal(attribute=, order=)` for levels with none (items, presets: no line
between them, drawn down the page as a forest, the series side by side), or `Sorted(attribute=, descending=)`, a
nominal axis in the order of the table's own centers (one panel and one line per level, or refused). `order` is
optional (the levels' natural order when left out), and a level outside a given one is refused; the table's header
records the order it placed.

Colors follow the series level, never its rank, from one fixed eight-color palette (light and dark, validated for
color-blind separation of adjacent pairs): a level keeps its color across panels and filters, a ninth series is
refused (facet or filter), and references (`references=("chance",)`) are drawn gray and dashed outside the palette.

**The verb.** One schema per figure, one parser, three spellings; a spec names its figure (`figure: slice` here,
`calibration` below: required, never defaulted), the output's suffix picks the renderer (`.html` the page, `.pdf` or
`.svg` the paper's figure through matplotlib) and the table goes to `<stem>.csv` beside it:

```bash
# A saved spec (checked in beside the figure it regenerates), and the same with one field overridden by its flag.
epistemetry plot figs/curves.yaml
epistemetry plot figs/curves.yaml --where V=10000 --out figs/curves_v10k.pdf
# No file: every field is a flag (--facet, --where and --reference repeat; --order is comma-separated).
epistemetry plot --figure slice --source project.figures:history --x size:log2 --series arm --facet venue \
    --where V=5000 --interval credible:0.95 --display project.figures:percent --out curves.html
```

```yaml
# figs/curves.yaml
figure: slice                      # or calibration (below)
source: project.figures:history     # module:attr, a SliceSource, resolved once (the current directory is importable)
x: size:log2                       # or <attribute>:linear | :ordinal[:L1,L2..] | :nominal[:L1,L2..] | :sorted-descending
series: arm
facets: [venue]
where: {V: 5000}                   # attribute: a level or a list of levels kept
interval: credible:0.95            # credible | predictive | observed | estimated : level
display: project.figures:percent    # identity, or module:attr naming a Display
order: [tuned, shipped]            # optional: the series drawn, in palette order (sorted levels when omitted)
references: [chance]               # optional
out: figs/curves.html
title: Learning curves             # optional, as is y_label
```

```python
from epistemetry import viz
from epistemetry.viz import Credible, Log2

table = viz.plot(source, x=Log2(attribute="size"), series="arm", facets=["venue"], where={"V": ["5000"]},
                 interval=Credible(level=0.95), display=percent, out="curves.html")
```

What a spelling may leave out is only what changes no number: the series' order (it fixes only which color a level
gets), the references, the title and y label, and the facets and filters (leaving one out that mattered makes two units
share a cell, which is refused). A flag replaces its field of a saved spec, `--where` attribute by attribute. The YAML
spelling and `.pdf`/`.svg` output need the `viz` extra (`pip install 'epistemetry[viz]'`); the slice, the HTML page and
the flags need nothing beyond numpy. `viz.take(source, slice)` gives the table without drawing it, and
`viz.write_csv` writes it (every figure's table, its header naming everything that changes a number).

### The calibration view: each observation against the forecast that chose it

A campaign that forecasts before it measures wants to see whether its forecasts were right. No single belief can say:
each observation is read against the belief *before* it arrived, the one that chose it. A consumer implements
`ForecastSource`, or builds the plain `Forecasts`, from its ledger: each `Forecast` its arrival `order`, the `batch`
(the decision that took it), the `value`, the belief's `predictive` for it as an exact measurement
(`GaussianPredictive(mean=, var=)`: the latent's variance plus the noise the belief models; `DrawsPredictive(draws=)`
for one given as draws; `BernoulliPredictive(p=)` for a binary outcome, its value 0 or 1 and its measurement variance
0), the **realized** `measurement_var` of the value's own error (a value forecast from a partial learning curve its
forecast variance, a finished run 0; required, never defaulted), and its `attributes`. The figure computes every
standardized error itself, $z = (y - m) / \sqrt{v + v_\text{meas}}$, and is never handed one; a forecast with both
variances 0 has no z and is refused. It computes each forecast's probability integral transform too, the interval from
its predictive's CDF just below the value to the CDF at it, convolved with the value's own error (`cdf_interval`:
$\Phi(z)$ at both ends for a Gaussian, the jump at the outcome for a binary one).

| part | choices | what it draws |
|---|---|---|
| view (required) | `Standardized(x=Arrival())` | z along x, a shaded band at $\pm 1$ and dashed lines at $\pm 2$ |
| | `OnScale(x=Arrival(), level=0.9, display=IDENTITY)` | each value along x over its predictive interval $m \pm q\sqrt{v}$, with its own error bar $\pm q\sqrt{v_\text{meas}}$ (none at 0), under a monotone display |
| | `Pit(bins=10, level=0.95)` | each series' histogram of the PIT over equal bins of [0, 1] (a binary forecast's mass spread over its jump, so no seed), with the band a calibrated histogram's bins fall in: flat when calibrated, U-shaped too sure, humped too unsure, sloped biased |
| | `Reliability(bins=10, level=0.9)` | binary forecasts only: each series' forecasts in groups of equal count by p, each group's observed frequency with its Jeffreys interval against its mean p, over the diagonal |
| x (`Standardized`'s and `OnScale`'s, required) | `Arrival()` | the arrival order |
| | `Along(coordinate=Log2(attribute="size"))` | an attribute through the slice's coordinates: time, a covariate, an attribute holding the predictive mean (a wrong variance function shows as z's spread trending with it) |
| rules | `Surprise(bound=3.0)` | lines at $\pm$bound, and each observation the rule's own `met_reading` is met on ringed |
| | `CalibrationDrift(window=20, too_sure=0.5, too_unsure=0.5)` | under each panel, the running rms of the last `window` z's from the window's first full point, computed as the rule's `reading` computes it (equal to the bit), its lines at $1 +$ too_sure and $1 -$ too_unsure, the points it is met on marked |

The rules are `epistemetry.design.escalate`'s, drawn from the rules themselves and never restated, so a figure and the
rules a campaign runs cannot disagree. A rule says it reads z by inheriting `BoundOnZ` or `DriftOfZ`
(`epistemetry.stats.checks`), as `Surprise` and `CalibrationDrift` do; any other rule is refused by name, whatever its
fields (`DecisionChange`, `SettledFlip` and `RiskRise` read decisions and risks, not z). Rules draw on `Standardized` only, and the running rms along
`Arrival()` only, since a window over a covariate is not the rule's reading. With facets (or a filter that drops a
forecast) the running rms is per panel, which is not the rule's reading, and the table says which. Observations chosen
together share the belief that chose them, so their z's are correlated, and the running rms reads them as
independent, as `CalibrationDrift` does: the page says so beside the curve, and the table records each one's batch.
`Standardized` and `OnScale` refuse a binary forecast (its z falls on two curves, and an interval of 0 and 1 says
nothing), and `Pit` and `Reliability` draw no forecast along x, so they take none. Series, facets, filters, order and
references are the slice's.

```python
from epistemetry import viz
from epistemetry.design.escalate import CalibrationDrift, Surprise
from epistemetry.viz import Arrival, Standardized

table = viz.calibration(ledger, series="arm", facets=(), where={}, view=Standardized(x=Arrival()),
                        rules=(Surprise(bound=3.0), CalibrationDrift(window=20, too_sure=0.5, too_unsure=0.5)),
                        out="z.html")
```

```yaml
# figs/z.yaml
figure: calibration
source: project.figures:ledger      # module:attr, a ForecastSource
x: arrival                         # or a slice's coordinate; with standardized and on-scale only
series: arm
view: standardized                 # or on-scale:<level> (with display:), pit:<bins>:<level>, reliability:<bins>:<level>
rules:                             # the rules' records, as a ledger holds them (optional: none drawn when left out)
  - {type: epistemetry.Surprise, bound: 3.0}
  - {type: epistemetry.CalibrationDrift, window: 20, too_sure: 0.5, too_unsure: 0.5}
out: figs/z.html
```

On the command line a rule is its record as JSON, `--rule '{"type": "epistemetry.Surprise", "bound": 3.0}'`
(repeating), revived by `epistemetry.stats.records.revive`, so the module defining it must be imported (a source
module that runs the rules has). The table (`viz.CalibrationTable`, written by `viz.write_csv`) holds a row per
observation (its panel, series, x, order, batch, value, predictive moments, measurement variance, z, PIT interval, the
view's center and ends on the display scale, its label and the rules marking it), the running rms per panel with its
window, the PIT's bins and the reliability groups (each with its edges, count and band), and in its header the view,
the display, how each predictive was read, and each rule's record.

Not built yet: the seed-spread figure (replicate groups, not forecasts).

### Grids: rank probabilities, and observed against predicted by cell

A grid is a matrix of cells, each a number shaded on a declared scale with a short text over it, its table one row
per cell. Its reading is required:

| reading | source | each cell |
|---|---|---|
| `Ranks(item="item", descending=True)` | a `RankSource` (or `JointDraws(units=, draws=)`): the units and **joint** draws of their values, one row per draw | P(the item holds rank r), rows by expected rank; the table adds each row's expected rank and P(rank r or better) |
| `Residuals(rows="judge", columns="item", mirror=False)` | a `ForecastSource`, as the calibration view's | $r = \sum (y - m) / \sqrt{\sum (v + v_\text{meas})}$ of the cell's forecasts, on a diverging scale; an empty cell marked |

`mirror=True` folds a pairwise comparison's two orders into one cell (a binary outcome and its p flipped), the lower
triangle the upper with the sign turned. Joint draws are required for ranks because items' qualities are correlated,
and a ranking read from marginals misstates it; the consumer draws them, with its seed in its own record.

```python
table = viz.grid(source, reading=Ranks(item="item", descending=True), out="ranks.html")
```

```bash
epistemetry plot --figure grid --source project.figures:draws --reading ranks:item:descending --out ranks.pdf
epistemetry plot --figure grid --source project.figures:verdicts --reading residuals:first:second:mirror --out r.html
```

---

## stats: shared underneath

| module | what | key entry points |
|---|---|---|
| `priors` | penalized-complexity priors on spreads, and Dirichlet/beta pooling toward a parent | `pc_rate`, `PC_RATE`, `shrink`, `shrink_chain`, `beta_shrink` |
| `shares` | the joint prior on how a variance divides among factors (Fuglstad et al., arXiv:1902.00242) | `divide`, `spreads`, `log_prior`, `sample` |
| `checks` | is the model telling the truth? | `calibration`, `log_score`, `stable_across_starts`, `pit`, `pit_shares`, `held_out_folds`; `BoundOnZ`, `DriftOfZ` (a rule that reads standardized errors) |
| `nuts` | a no-U-turn sampler in numpy, with Stan's windowed adaptation | `run_chain` |
| `psis` | Pareto-smoothed importance sampling (Vehtari et al. 2024): the weights' upper tail replaced by a fitted generalized Pareto's order statistics, and its shape k-hat, which says whether the weights can be trusted | `smooth`, `Smoothed`, `tail_size` |
| `diagnostics` | did the chains mix? rank-normalized split R-hat, bulk and tail ESS, and a gate | `r_hat`, `effective_sample_size`, `diagnose`, `Gate` |
| `belief` | the protocol every belief the decision layer reads meets, and its Gaussian core, dense and factored | `Belief`, `Revision`, `LinearGaussian`, `FactoredGaussian`, `Representation`, `GaussianRevision` |
| `urn` | a finite population's arm means under the Bayesian bootstrap: no parametric form, exact once every unit is seen | `FinitePopulation`, `UrnRevision` |
| `worlds` | a belief over finitely many possible worlds: a worlds matrix and its weights, in independent blocks; exact conditioning on observed variables, the exact chance of each answer (#34) | `Block`, `FiniteWorlds`, `answers`, `condition`, `chances`, `marginals` |
| `odds` | stated chances of events over the worlds: coherence, the nearest coherent chances, the maximum-entropy fit (#35) | `support`, `coherent`, `nearest`, `maximum_entropy` |
| `retention` | what a fit keeps of its draws: the draws, their mean and covariance, or each quantity's moments, each a monoid under merging chains | `Retention`, `KeepSample`, `KeepMeanCovariance`, `KeepMoments`, `Sample`, `MeanCovariance`, `Moments` |
| `records` | a configuration object (a target, a stopping or escalation rule, a drop rule, a spread prior), or a statement's belief, as data: its fields, each as its annotation says (an array as its dtype, shape and elements), and its type, `<namespace>.<ClassName>` (each class declares its namespace: `class Rule(Recordable, namespace="myproject")`), rebuilt by `revive` | `Recordable`, `revive` |

`checks` is shared by every part: `calibration` for audited picks or held-out claims, and `pit` over
`held_out_folds` for a scheduler's forecasts, folds which never split a group's units (their errors are correlated,
so row-level splits overstate calibration).

`retention` is a Strategy over what a fit keeps, chosen where the fit is asked for: `Sample` answers every readout,
ranks and quantiles included; `MeanCovariance` every linear contrast; `Moments` each quantity's own mean and variance.
Merging the forms two sets of chains keep gives the form their pooled chains keep, exactly, so chains sampled apart
retain what one run would. A pairwise posterior hands over its draws whole (`Posterior.draws`), and `posterior.rebuilt`
makes it again from them, with its data and priors, without sampling: a seeded fit is reproducible from its inputs, so
its draws can be a cache keyed by its input digest rather than a record.

`belief` sits here, under every part, so that `ratings` can implement it for the pairwise model without importing
`design`. A `Belief` gives the functionals' moments and joint draws now (`moments`, `draw`), says whether an action
measures anything new (`adds`), revises functionals for an action (`revise`, a `Revision`: a sampler of the draws
after, outer draws of what the action finds, each with inner draws of what is left unknown, the inner randomness
shared), and believes an action taken at its predictive mean (`believe`, the kriging believer behind
`greedy_batch`). Nothing in the protocol is Gaussian. `LinearGaussian` is the reference implementation: a belief over
$n$ latent units read through $m$ *potential* measurements, all declared up front with each one's row, its value once
taken, the measurement that must precede it, and one joint noise covariance. Its action is the measurements to take,
so information only accumulates, and its revision is a `GaussianRevision`. `absorbed(mean=, cov=)` reads its
measurements against a posterior of its units that has already absorbed the present ones (a mixture over
hyperparameters, moment-matched), the rest conditioned on them through the noise and one constant unit.

`urn`'s `FinitePopulation` is the protocol's non-Gaussian belief, written for `GeoffChurch/REU_Slum_Optimization`'s
screens of optimizer variants over its 302 city blocks, whose gains are heavy-tailed with rare collapses: every unseen
unit is a Polya urn draw from the seen ones (Lo 1988), a unit is one ball holding every arm's outcome (so a hard unit
is hard for every arm), and the arms' means are exact once every unit is seen. An action is a number of units to
observe next, and every draw, now or after an action, is exact through the urn's Dirichlet-multinomial counts rather
than a reweighting of draws (whose effective share fell to 0.006 at 16 blocks there).


`worlds` is the protocol's belief over discrete unknowns, written as what it is: a matrix of possible worlds (one row
each, one column per variable) and their weights, in independent blocks. Conditioning keeps the rows that agree with
what was seen and renormalizes, so it is exact whatever the dependence between variables, and an action (a set of
variables to observe) is valued through `FiniteWorlds`, the thin adapter to `Belief`. `odds` asks, of chances stated
for events over the same rows, whether any distribution gives them (a linear program), which nearest chances would
(another), and the maximum-entropy distribution that gives them, for a consumer with marginals and no generative model.
---

## Boundaries

**Data-agnostic.** The package operates on arrays a caller supplies and knows nothing about any repo's data layout.
Corpus loaders, embedders, translators and run machinery live in the consumers; that boundary is what let one
aggregator serve MT quality control and LLM-judge pooling without modification.

**Dependencies are numpy, scipy and threadpoolctl.** `ratings` needs scipy (sparse Cholesky, L-BFGS-B) and
threadpoolctl (one BLAS thread around a fit), and `models` does for its inference Strategies; importing
`stats`, `panel`, `design` or `viz` loads numpy alone, which `tests/test_layout.py` checks. `viz`'s figure for a paper
(matplotlib) and its verb's YAML spec (pyyaml) are the optional `viz` extra, and nothing else imports them. CI installs the package with only its declared dependencies, so a module importing
anything undeclared fails there. That is a fact about today, not a design commitment: a torch backend for the
panel's batched reductions is a live option.

**Typed.** The package ships `py.typed`, so a consumer's type checker reads its annotations, and CI runs
`mypy --strict` over it first. The jaxtyping shape annotations are enforced at test time under
`pytest --shapecheck` with the `shapecheck` extra installed (`tests/conftest.py`), which CI runs.

## License

MIT; see `LICENSE`.
