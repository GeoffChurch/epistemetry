# kernelcore

**A measurement layer for panels of disagreeing instruments.**

You have $F$ instruments — embedders, LLM judges, annotators, model checkpoints — each producing
a similarity structure over the *same* $C$ items. They disagree. kernelcore turns that
disagreement into a verdict that says three separate things:

- **score** — how anomalous is this item?
- **confidence** — how much competent attention was on it?
- **conflict** — did the competent instruments *disagree*?

The third is the one most pipelines cannot express, and the reason this package exists as a
package.

---

## The capability that needs more than one instrument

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

## conflict ≠ low confidence

A tie means two opposite things and one number cannot say which. Re-pooling `a consumer`'s
stored LLM-judge verdicts through `Consensus` split 20 pairs its 80%-rule called "tie" into **9
genuinely contested** (reliable judges disagree) and **10 uncovered** (the judges were coins on
that case; panel weight 0.33 against another case's 6.78). Opposite situations. A Bradley–Terry
rating, or any single scalar, collapses them.

That split is the most portable thing here, and it is why the package left its home repo.

## What it computes

Five generators over a panel, and one readout. Each answers a different question about the same
data. Three later modules — a pairwise rating model, shrinkage priors and model checks — are shared
by `a consumer` and `a consumer`
(`docs/superpowers/specs/2026-09-25-pairwise-priors-checks-design.md`).

| module | question | key entry points |
|---|---|---|
| `residual` | which (instrument, item) cells disagree with the consensus? | `relational_anomaly`, `coembedding_em`, `EmbedderScorer` |
| `residual` | is this panel's reliability ordering even determined? | `AnomalyResult.identification_gap`, `loo_median` |
| `spectral` | did the outputs collapse toward an attractor, and where is it? | `difference_spectrum` |
| `coherence` | how fast does meaning decay under repeated application? | `CollisionFidelityEstimator`, `half_life`, `mean_pairwise_dispersion` |
| `anchor` | how far is this from a trusted reference, in absolute terms? | `forward_accuracy`, `anchored_confirm` |
| `opinion` | the panel's evidence as a **mergeable object**, not a scalar | `Opinion`, `MomentAcc`, `merge` |
| `aggregate` / `verdict` | reduce a panel to (score, confidence, conflict) | `Consensus`, `WeightedMean`, `Confidence`, `verdict` |
| `pairwise` | which item wins, per instrument, net of order and affinity biases? | `fit`, `PairwiseFit`, `ComparisonData`, `Comparison` |
| `selection` | which comparison would most reduce a target's uncertainty? | `choose`, `score_after`, `level`, `predict` |
| `priors` | how far should a sparse estimate shrink toward its parent? | `pc_rate`, `shrink`, `shrink_chain`, `beta_shrink` |
| `checks` | is the model telling the truth? | `calibration`, `log_score`, `stable_across_starts` |

Three of these are worth calling out as capabilities rather than functions:

**`relational_anomaly`** scores cells, not items. `two_way_spike` requires a cell to look
anomalous from the **instrument margin and the item margin** — a geometric mean of positive
robust-$z$ on both — which kills the "one hard item drags its whole row" failure mode. It is
rank-polymorphic: a batch of panels scores in one call.

**`difference_spectrum`** reads a paired difference field $D = \text{hyp} - \text{gold}$ by an
*uncentered* SVD. $D = \mathbf{1}\bar d^\top + D_c$ splits exactly, because the offset's left
singular vector is uniform and orthogonal to the mean-zero part — so the attractor falls out of
an affine fit instead of being centered away. This sees mean-reversion in the regime where
retrieval saturates at rank-1 and $\cos(\text{hyp},\text{gold}) \approx 1$ hides the shrink.

**`Opinion` and the aggregator family.** The accumulator's *type* is its retention policy, with
no flag anywhere saying so. Statistics with a finite sufficient statistic (mean, $\Sigma w$) use
`MomentAcc` and merge in $O(1)$; order statistics (median, IQR) have no such statistic, so their
accumulator is the exact fiber and merging concatenates. A reader can tell which from the
signature.

## What is measured, and what is not

This package's claims are unusually well-instrumented, which also means its gaps are known rather
than suspected. Both halves belong in the README.

**Earned.** The REAL/ARTIFACT/SPLIT acceptance battery is a standing gate: three named corruption
scenarios with pre-registered AUC bands, a golden hash asserted in-script, and a seed-variance
check. `a consumer`'s `kernelcore_cert/` runs it. The conflict axis reads 0.992 on a
designed 50/50 split and 0.00 on synthetic unanimity.

**Not earned — two open defects and one fixed, in descending severity:**

1. **`confidence` counts correlated instruments as independent evidence — fix available, not yet
   the default.** The 14-embedder panel is worth **7.2** independent members of 14, and injecting
   duplicates makes $\Sigma w$ *rise* (slope +0.516). `kernelcore.redundancy` ships the corrected
   count, validated on three independent tests (a confounding gate, a duplication ladder, and a
   calibration slope of −1.15 with CI [−1.33, −0.97]). It is **opt-in** via
   `Opinion.from_fiber(..., multiplicity=r)` because the estimate has to be built from
   pre-`two_way_spike` discrepancies, which an `Opinion` does not carry — a self-computing version
   fails the gate at 1.5072. Supply `r` and `confidence` becomes $\sum_i w_i/r_i$, carried through
   persistence so a stored Opinion reads back corrected; omit it and the readout is the
   uncorrected $\Sigma w$, which is still the default.
2. **The reliability weight is not validated.** The one held-out test of it — predict a
   held-out judge from the others, weighted vs unweighted — is a null: 0.780 vs 0.773,
   $+0.007 \pm 0.020$. `frame_reliability` is a plug-in $(1-\text{nf})^2$, not a fitted parameter.
3. ~~Every instrument is scored against a consensus containing it.~~ **Fixed in v0.0.3.**
   Leave-one-out is now the default, and the self-inclusive bound is kept as `noise_floor_incl` so
   `identification_gap` can tell you when a panel's reliability ordering is not determined at all.
   The self-inclusive ranking was measurably worse — it recovers a large-panel target at Spearman
   0.465 against 0.693 at F=5. One residual: `coembedding_em(iters>0)` refits its consensus from
   the frames it then scores, and stays self-inclusive; that path ships unused.

**Prior art.** The panel-discrepancy engine is a re-assembly of RSA noise ceilings, multi-view
outlier detection's attribute/class taxonomy, Dawid–Skene reliability estimation, and outlier
ensembles — three of which are strictly more developed. What survives the comparison is the
two-way spike, the (conflict, confidence) readout, and a working implementation.

Full argument and numbers: [the panel LOO-surprise
engine](https://github.com/notes/blob/master/pages/methods/panel-loo-surprise.md)
and [the effective size of a correlated
panel](https://github.com/notes/blob/master/pages/methods/effective-panel-size.md).

## Install and use

```
pip install -e .
```

Every public symbol is reachable from the top level — callers never need to know which submodule
defines a name:

**One panel** — $F$ instruments over the same $C$ items, scored per cell:

```python
from kernelcore import EmbedderScorer, relational_anomaly

scorers = [EmbedderScorer(name, emb) for name, emb in instruments]   # emb: (C, d), L2-normalized
r = relational_anomaly(scorers)
# r.score (F,C)  r.discrepancy (F,C)  r.noise_floor (F,)  r.reliability (F,)  r.consensus (C,C)
# Each frame is scored against the consensus of the OTHERS. r.noise_floor_incl (F,) is the
# self-inclusive bound; r.identification_gap is the width between them -- wide means this
# panel's reliability ordering is not determined, which no single number can tell you.
```

**Many panels** — reduced across instruments to the verdict triple:

```python
from kernelcore import consensus_anomaly

v = consensus_anomaly(scores, noise_floors)   # scores: F arrays of (N,C); noise_floors: (F,N)
# v.score (N,C)   v.confidence (N,)   v.conflict (N,C)
```

**Or store the panel's evidence and read it out later** — `Opinion` is a mergeable object, so
panels pooled from different sources combine lawfully instead of by re-running the reduction:

```python
from kernelcore import Consensus, Opinion, frame_reliability

op = Opinion.from_fiber(scores, frame_reliability(noise_floors))
v  = Consensus().present(op)                  # identical to consensus_anomaly above, exactly
```

## The posterior

`sample(data, Sampling(...))` draws the pairwise model's posterior with a no-U-turn sampler and
returns a `Posterior`, which answers the questions that carry an interval (`percentiles`,
`terms`, `quality_draws`, `predict`) from the draws: an interval is a quantile of the draws, so it
carries the uncertainty of every spread at once. `pairwise.fit` is the mode: it ranks and chooses
and states no interval. Four numbers decide whether to believe a fit: **R-hat** (chains agree), **effective sample size** (enough independent
draws), **divergences** (the sampler did not fall off a cliff in the geometry), and
`spread_prior_mass` (the prior probability of each spread's central 95% posterior interval;
near 0.95 means the data did not move it). `Gate` holds the first three to thresholds.

```python
from kernelcore.diagnostics import Gate
from kernelcore.posterior import Sampling, sample

post = sample(data, Sampling(chains=4, warmup=1000, draws=1000))
assert not Gate().violations(post.diagnostics())      # else: longer chains, not a wider interval
est = post.percentiles(0)                              # {item: Estimate(mean, 2.5%, 97.5%)}
terms = post.terms(0)                                  # order advantage, bonus, four spreads
post.spread_prior_mass(0)                              # near 0.95: the data did not move it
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

## Boundaries

kernelcore is **data-agnostic**: it operates on arrays a caller supplies and knows nothing about
any repo's data layout. Corpus loaders, embedders, translators and run machinery live in the
consumers — that boundary is what let the same aggregator serve MT quality control and LLM-judge
pooling without modification.

Current consumers: `a consumer` (the full surface) and `a consumer`
(`Consensus` + `frame_reliability`, pinned by git rev).

**Dependencies are numpy, scipy and threadpoolctl** — scipy for `pairwise`'s sparse matrices,
Cholesky and L-BFGS-B, and threadpoolctl to run the pairwise fit on one BLAS thread. CI installs
the package with only its declared dependencies, so a module importing
anything undeclared fails there; adding a dependency is a deliberate edit to `pyproject.toml`.
That is a fact about today, not a design commitment — nothing in the concepts above depends on
it, and a torch backend for the batched reductions is a live option.

Only `pairwise`, `selection` and the modules built on them (`posterior`, `candidate`) need scipy, and
the package does not re-export them: import them by name (`from kernelcore.pairwise import fit`,
`from kernelcore.posterior import sample`), and importing `kernelcore`, `priors` or `checks` loads
numpy alone. `nuts`, `diagnostics` and `spread_priors` are numpy-only and are re-exported.

**Typed.** The package ships `py.typed`, so a consumer's type checker reads its annotations, and
CI runs `mypy --strict` over it first. `pairwise` is generic in the caller's labels:
`fit(ComparisonData.of(tocs, judges, comparisons))` is a `PairwiseFit[TocId, JudgeKey]` when
those are the labels' types, and `percentiles` comes back keyed by `TocId`.

**Choosing comparisons** (`kernelcore.selection`). Given a fit, `choose(fit, target,
candidates, k)` returns the k candidate comparisons that most reduce a target's posterior
uncertainty. It is greedy, and it uses the closed-form rank-one update, so no refit is
needed. Candidates may name items, pairs or instruments the fit has not seen: their
parameters enter at their prior. The targets:
- `PercentileVariance(instrument, items)`, whose level is the mean 95% half-width;
- `TopKMisorder(instrument, items, k)`, whose level is the expected number of misordered
  pairs across the cut.

`level(fit, target)` is what a stopping rule compares, and `predict(fit, candidates)` gives
each candidate's win probability. Refit cold with `fit(data)` when the spreads may have moved
(an instrument's data grew), and in between refit only the parameters with
`refit_parameters(data, held)`, which holds `held`'s spreads and is exact given them. A warm
`fit(data, start=previous)` seeds the parameters alone: the spreads always start cold, because
a spread at the floor is a local optimum of the penalized evidence that a warm start never
leaves.

## Design docs

Implementation specs and plans live in `docs/` here (the aggregator-monoid generalization) and in
`a consumer`'s `docs/` (the original Scorer-basis refactor). The *findings* — what is
known, what it cost, what did not work — live in `notes` under
`pages/methods/` and `pages/`.
