"""The panel pipeline's choices as arms on simulated panels with known quality (docs/specs/2026-11-10-panel-evaluation.md,
steps 2 and 3: the plug-in's arms, prototyped here so a dominated arm never reaches the library, and `models.panel_fit`).

Panels are `tests.panel_sim`'s, one per (regime, panel size, seed). Four corruptions are made on each, every one into
`frac` of the cells, each re-scored from scratch:

- `real`: a swap in every embedder (a bad reference);
- `artifact`: a swap in embedder 0, the most reliable in every regime but the homogeneous one;
- `split`: a swap in every other embedder, the two sides spanning the same range of noise;
- `graded`: in every embedder, each cell moved toward another concept by a size drawn from [0.2, 1];
- `artifact_random`: a swap in one embedder drawn at random, the typical artifact where `artifact` is the worst case.
  Added after the first run showed every reliability weight leaking the worst case; drawn last, so the other
  corruptions are unchanged.

A score arm (`PlugIn`) is a scorer, a weight, a score scale and a location, judged on the score's metrics; a conflict
arm (`Disagreeing`) is a scorer, a weight and a conflict (`CONFLICTS`), judged on the conflict's. No conflict reads
the score's scale or location and the score reads no conflict, so the frontier of whole reductions is the product of
the two (step 5; until then the conflict was the inter-quartile width of the score's scaled scores). Scorers: `relational` (`anomaly_from_stack`, today's) and `coembedding` (`coembedding_em` at
`--em-iters` iterations and the geometry's rank, #30). Weights, per (embedder, language), are the library's
(`epistemetry.panel.reduction`) of the scorer's noise floor `nf`: `uniform` (`UNIFORM`); `loading` (`LOADING`,
`r = 1 - nf`, added after step 3); `plugin` (`R_SQUARED`, `r^2`, the only weight before the evaluation); `precision`
(`PRECISION`, `r / max(1 - r^2, 0.02)`); and the same three of the true reliability `t` (as a floor `1 - t`),
`oracle_loading`, `oracle_r2` and `oracle_precision`, ceilings rather than candidates. Until step 5 the prototype's
precision clipped `r` at 0.99 instead, and its oracles clipped `t` likewise.
A further weight, `panel_fit`, is each embedder's fitted reliability (`PanelVerdict.reliability`, its R^2 against the
quality) from the rank-0 `panel_fit` of the relational scores, the same for every language (a per-language fit would
have 40 items); an instrument the fit's `CleanSupport` finds not identified gets weight 0. It is run with the
relational scorer only, whose scores it is fitted to.
Every combination is an arm, read through the library's `consensus_readout` (score) or `Disagreement` (conflict). Scales: `raw` (`RawScores`)
and `percentile` (`WithinFramePercentile`), and a prototype added at step 5, `upper90` and `upper99` (`UpperSpread`
at quantile 0.90 and 0.99). Locations: `median` (`LowerMedian`) and `mean` (`Mean`).

The model arms, `panel_fit/rank0` and `panel_fit/rank1`, fit `models.panel_fit` to the relational scorer's per-cell
scores, an embedders x cells panel (items are the L x C cells), each scenario's panel on its own: the score is the
verdict's posterior mean of the quality, the conflict (rank 1 only) its weight on the residual factor, `None` where the
rule (`IDENTIFICATION`) finds the factor unsupported. Its configuration is `FIT`, below: contamination and item
difficulty both on (an artifact is a contaminated cell; a concept every embedder finds hard is a difficult item), the
scores declared bounded below at 0 (`two_way_spike` is a positive part, and about 60% of its scores are exactly 0), the
residual factor judged by the information criterion (no refits; held-out items cost ten more fits a panel). Each fit
that raises is counted in its row (`failed`) and its metrics are `None`; each that stops at its iteration cap without
meeting its tolerance is counted (`unconverged`), its verdict used as it stands. Coverage (the spec's metric 6) is not
measured: the mode's verdict gives no interval (`NotCalibrated`), and the simulator has no truth on the quality's scale.
Read as exact (no bound declared), every panel tried raised in the posterior's Cholesky (the point mass at 0), so
`UndeclaredStart`, which begins with that fit, is not run either.

A score with no variation over the cells (a fit collapsed to zero loadings, or a weight that vanishes for every frame)
ranks nothing: its AUCs and efficiency are `None`, and the scenarios it happened on are listed in its row
(`degenerate`), for every arm alike; so is a conflict NaN on every cell (no weight anywhere), and a recovery from
weights that do not vary.

Metrics, each per panel:

- `recovery`: Spearman correlation of the weights with the true reliability (undefined for `uniform`);
- `detection`: AUC of the score on `real`'s cells;
- `artifact`, `artifact_random`: AUC of the score on that corruption's cells (0.5 is filtered);
- `conflict`: AUC of the conflict separating `split`'s cells from `real`'s (high is disagreement, not size);
- `conflict_clean`: AUC of the conflict separating `split`'s corrupted cells from its clean ones (high is
  disagreement where the frames agree there is nothing). Added at step 5, when the battery showed percentiles
  separating splits from clean cells worse than raw scores (0.79 against 0.96 on six embedders);
- `seconds`: the arm's wall time per scenario panel, the scorer's plus, for a model arm or the `panel_fit` weight,
  the fit's (each worker runs one panel at a time; run with one BLAS thread per worker, as below, so the workers do
  not oversubscribe the cores); the reductions' cost is negligible beside it;
- `efficiency`: Spearman correlation of the score with the true size over `graded`'s corrupted cells (detection already
  separates them from the clean ones).

The conflicts: the inter-quartile width on each scale (`iqr/...`), and the vote split (`VoteSplit`). Its frames flag
their own top share of cells (`TopShare`) at stated shares (`vote/0.02` to `vote/0.3`), at `CoflaggedShare`'s
estimate and its square root (`vote/coflagged`, `vote/coflagged_root`), and at the share corrupted and its square
root (`vote/true`, `vote/true_root`, from `--frac`, ceilings); or the cells they score above a cut (`AboveScore`,
`vote/cut0.75` to `vote/cut1.25`). The vote's best share depends on how many cells are in error, so the conflicts are
run at `--frac` 0.01, 0.02, 0.03, 0.05, 0.10 and 0.15.

Results go to
`--out` as one JSON row per (regime, size, seed, arm). Printed: each metric's mean and 95% interval over seeds, then
`frontier`'s report, each candidate arm's undominated cells.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python \\
        experiments/panel_evaluation.py --sizes 3 6 14 --seeds 100 --workers 24 --out panel_evaluation.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.stats import rankdata, spearmanr

from epistemetry.panel import (
    AUDITING,
    LOADING,
    PRECISION,
    R_SQUARED,
    UNIFORM,
    AnomalyResult,
    EmbedderScorer,
    FactorWeight,
    FrameScale,
    Location,
    LowerMedian,
    Mean,
    Opinion,
    RawScores,
    Readout,
    WithinFramePercentile,
    anomaly_from_stack,
    coembedding_em,
    AboveScore,
    CoflaggedShare,
    Disagreement,
    InterquartileWidth,
    StatedShare,
    TopShare,
    VoteSplit,
    consensus_readout,
)
import epistemetry.models.panel_fit as pf
from tests.panel_sim import (
    Blind,
    Corrupted,
    Geometry,
    Homogeneous,
    OneExcellent,
    Panel,
    Regime,
    Spread,
    corrupt,
    draw,
)

GEOMETRY = Geometry(languages=12, concepts=40, dim=16, rank=8, language_noise=0.3)
#: The spec's regimes, each embedder's noise and so its true reliability (noise 0.2 is 0.98, 0.7 is 0.80, 1.0 is 0.64,
#: 1.5 is 0.42, 50 is 0).
REGIMES: dict[str, Callable[[int], Regime]] = {
    "homogeneous": lambda F: Homogeneous(level=0.7),
    "spread": lambda F: Spread(low=0.2, high=1.5),
    "one_excellent": lambda F: OneExcellent(best=0.1, rest=1.0),
    "blind": lambda F: Blind(count=1 if F <= 3 else 2, low=0.2, high=1.0, blind=50.0),
}


class Weighting(Protocol):
    """Where an arm's (F, L) weights come from."""

    @property
    def name(self) -> str: ...

    @property
    def oracle(self) -> bool: ...

    def weigh(self, results: list[AnomalyResult], panel: Panel, fitted: _Fit | None) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class Estimated:
    """A library weight of the scorer's own noise floors: what a caller can compute."""

    name: str
    weight: FactorWeight
    oracle: bool = field(default=False, init=False)

    def weigh(self, results: list[AnomalyResult], panel: Panel, fitted: _Fit | None) -> np.ndarray:
        return self.weight.weights(np.stack([r.noise_floor for r in results]))


@dataclass(frozen=True, kw_only=True)
class Oracle:
    """The same library weight of the simulator's true reliability, read as a noise floor `1 - t`: a ceiling."""

    name: str
    weight: FactorWeight
    oracle: bool = field(default=True, init=False)

    def weigh(self, results: list[AnomalyResult], panel: Panel, fitted: _Fit | None) -> np.ndarray:
        return self.weight.weights(1.0 - panel.true_reliability)


@dataclass(frozen=True, kw_only=True)
class FittedReliability:
    """Each embedder's reliability from the scenario's rank-0 `panel_fit`, the same for every language; 0 for an
    instrument the fit's `CleanSupport` finds not identified."""

    name: str = field(default="panel_fit", init=False)
    oracle: bool = field(default=False, init=False)

    def weigh(self, results: list[AnomalyResult], panel: Panel, fitted: _Fit | None) -> np.ndarray:
        if fitted is None:
            raise ValueError("the panel_fit weight needs the scenario's rank-0 fit")
        shape = (len(results), len(results[0].noise_floor))
        return np.broadcast_to(np.nan_to_num(fitted.reliability, nan=0.0)[:, None], shape).copy()


#: The library's named weights, under the names the results carry (`plugin` is `R_SQUARED`, the only weight before).
WEIGHTS: tuple[Weighting, ...] = (
    Estimated(name="uniform", weight=UNIFORM), Estimated(name="loading", weight=LOADING),
    Estimated(name="plugin", weight=R_SQUARED), Estimated(name="precision", weight=PRECISION),
    Oracle(name="oracle_loading", weight=LOADING), Oracle(name="oracle_r2", weight=R_SQUARED),
    Oracle(name="oracle_precision", weight=PRECISION),
)
#: The weights the relational scorer alone is run with: `panel_fit` is fitted to its scores.
RELATIONAL_WEIGHTS: tuple[Weighting, ...] = (FittedReliability(),)
@dataclass(frozen=True, kw_only=True)
class UpperSpread:
    """A prototype scale (step 5): each frame's scores less their median, over the spread from the median to the
    frame's `quantile` (its typical flagged cell). Every frame's top cells land near 1 whatever its sensitivity, as on
    percentiles, while a clean cell's small score stays small rather than being promoted to its rank among the many
    exact zeros. A frame whose spread is 0 keeps its scores less the median."""

    quantile: float

    def rescale(self, values: np.ndarray) -> np.ndarray:
        flat = np.asarray(values, dtype=float).reshape(len(values), -1)
        med = np.nanmedian(flat, axis=1, keepdims=True)
        spread = np.nanquantile(flat, self.quantile, axis=1, keepdims=True) - med
        return ((flat - med) / np.where(spread > 0, spread, 1.0)).reshape(np.shape(values))


SCALES: tuple[tuple[str, FrameScale], ...] = (
    ("raw", RawScores()), ("percentile", WithinFramePercentile()),
    ("upper90", UpperSpread(quantile=0.90)), ("upper99", UpperSpread(quantile=0.99)),
)
LOCATIONS: tuple[tuple[str, Location], ...] = (("median", LowerMedian()), ("mean", Mean()))


class ConflictChoice(Protocol):
    """A conflict to measure, made for the run's corruption share `frac`: only the oracle reads it."""

    @property
    def name(self) -> str: ...

    @property
    def oracle(self) -> bool: ...

    def make(self, frac: float) -> Disagreement: ...


@dataclass(frozen=True, kw_only=True)
class Stated:
    """A conflict as the library states it, whatever the run."""

    name: str
    conflict: Disagreement
    oracle: bool = field(default=False, init=False)

    def make(self, frac: float) -> Disagreement:
        return self.conflict


@dataclass(frozen=True, kw_only=True)
class TrueShare:
    """The vote split at the share the run corrupts raised to `power`, a ceiling for `CoflaggedShare` at that power."""

    name: str
    power: float
    oracle: bool = field(default=True, init=False)

    def make(self, frac: float) -> Disagreement:
        return VoteSplit(flag=TopShare(share=StatedShare(tau=frac ** self.power)))


#: The conflicts (step 5): the inter-quartile width on each scale; the vote split on each frame's top share, at stated
#: shares and at the share `CoflaggedShare` estimates and its square root, and, as ceilings, at the share corrupted
#: and its square root (`vote/true`, `vote/true_root`, from the run's `--frac`); and on each frame's score cut.
CONFLICTS: tuple[ConflictChoice, ...] = (
    *(Stated(name=f"iqr/{n}", conflict=InterquartileWidth(scale=sc)) for n, sc in SCALES),
    *(Stated(name=f"vote/{t:g}", conflict=VoteSplit(flag=TopShare(share=StatedShare(tau=t))))
      for t in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3)),
    Stated(name="vote/coflagged", conflict=VoteSplit(flag=TopShare(share=CoflaggedShare(power=1.0)))),
    Stated(name="vote/coflagged_root", conflict=VoteSplit(flag=TopShare(share=CoflaggedShare(power=0.5)))),
    *(Stated(name=f"vote/cut{c:g}", conflict=VoteSplit(flag=AboveScore(cut=c))) for c in (0.75, 1.0, 1.25)),
    TrueShare(name="vote/true", power=1.0),
    TrueShare(name="vote/true_root", power=0.5),
)
SCENARIOS = ("real", "artifact", "split", "graded", "artifact_random")


@dataclass(frozen=True, kw_only=True)
class PlugIn:
    """A plug-in arm: a scorer's per-frame scores, weighted, then read through the library's readout. It gives the
    score only: the conflict is its own arm (`Disagreeing`), since no conflict reads the score's scale or location."""

    scorer: str
    weight: Weighting
    scale: tuple[str, FrameScale]
    location: tuple[str, Location]

    @property
    def name(self) -> str:
        return f"{self.scorer}/{self.weight.name}/{self.scale[0]}/{self.location[0]}"

    @property
    def oracle(self) -> bool:
        return self.weight.oracle

    def read(self, results: list[AnomalyResult], W: np.ndarray, frac: float) -> dict[str, np.ndarray | None]:
        v = consensus_readout(Opinion.from_fiber([r.score for r in results], W, multiplicity=np.ones(len(results))),
                              readout=Readout(scale=self.scale[1], location=self.location[1],
                                              conflict=InterquartileWidth(scale=RawScores())))
        return {"score": v.score, "conflict": None}


@dataclass(frozen=True, kw_only=True)
class Disagreeing:
    """A conflict arm: a scorer's per-frame scores, weighted, and the conflict alone, as the library's readout gives
    it. Judged on the conflict metrics only; the score's arms are `PlugIn`'s."""

    scorer: str
    weight: Weighting
    conflict: ConflictChoice

    @property
    def name(self) -> str:
        return f"{self.scorer}/{self.weight.name}/{self.conflict.name}"

    @property
    def oracle(self) -> bool:
        return self.weight.oracle or self.conflict.oracle

    def read(self, results: list[AnomalyResult], W: np.ndarray, frac: float) -> dict[str, np.ndarray | None]:
        op = Opinion.from_fiber([r.score for r in results], W, multiplicity=np.ones(len(results)))
        keep = (op.sum_w > 1e-9)[:, None]
        return {"score": None, "conflict": np.where(keep, self.conflict.make(frac).conflict(op.values, op.weights),
                                                     np.nan)}


@dataclass(frozen=True, kw_only=True)
class Fitted:
    """A model arm: `panel_fit` of residual rank `rank` on the relational scorer's per-cell scores."""

    rank: int

    @property
    def name(self) -> str:
        return f"panel_fit/rank{self.rank}"

    @property
    def oracle(self) -> bool:
        return False


Arm = PlugIn | Disagreeing | Fitted
SCORERS = ("relational", "coembedding")

#: The model arms' configuration, the experiment's edge: every result-changing setting of `panel_fit` stated here.
#: Contamination and difficulty at `tests/test_panel_fit.py`'s starts; one deterministic start (the scores' lower
#: bound makes the undeclared start a second, costlier one, not run here); the tests' clean-support share.
NO_FAMILIES = pf.Families(members=())
NOISE = pf.TwoWayContamination(start_rate=0.05, start_spread=1.0)
DIFFICULTY = pf.ItemDifficulty(start_spread=0.5)
SCALE = pf.ScoreScale(lower=0.0, upper=None, resolution=0.0)
IDENTIFICATION = pf.InformationCriterion()
STARTS = (pf.DataStart(),)
SUPPORT = pf.CleanSupport(clean_share=0.05)
MAX_ITERATIONS = 500
TOLERANCE = 1e-6
LEVEL = 0.9          # recorded with the verdict; the mode gives no interval, so it changes nothing read here


def arms() -> list[Arm]:
    plug_in: list[Arm] = [PlugIn(scorer=sc, weight=w, scale=s, location=loc)
                          for sc, w, s, loc in itertools.product(SCORERS, WEIGHTS, SCALES, LOCATIONS)]
    fitted_weight: list[Arm] = [PlugIn(scorer="relational", weight=w, scale=s, location=loc)
                                for w, s, loc in itertools.product(RELATIONAL_WEIGHTS, SCALES, LOCATIONS)]
    disagreeing: list[Arm] = [Disagreeing(scorer=sc, weight=w, conflict=c)
                              for sc, w, c in itertools.product(SCORERS, WEIGHTS, CONFLICTS)]
    disagreeing += [Disagreeing(scorer="relational", weight=w, conflict=c)
                    for w, c in itertools.product(RELATIONAL_WEIGHTS, CONFLICTS)]
    return plug_in + fitted_weight + disagreeing + [Fitted(rank=0), Fitted(rank=1)]


def _auc(score: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    s = np.concatenate([score[positive], score[negative]])
    s = np.where(np.isnan(s), -np.inf, s)
    p = int(positive.sum())
    n = int(negative.sum())
    r = rankdata(s)
    return float((r[:p].sum() - p * (p + 1) / 2) / (p * n))


def _scored(embeddings: Sequence[np.ndarray], scorer: str, em_iters: int) -> list[AnomalyResult]:
    if scorer == "relational":
        return [anomaly_from_stack(G, scope=AUDITING) for G in embeddings]
    return [coembedding_em([EmbedderScorer(frame=str(lang), emb=G[lang]) for lang in range(len(G))],
                           rank=GEOMETRY.rank, iters=em_iters, scope=AUDITING) for G in embeddings]


@dataclass(frozen=True, kw_only=True, eq=False)
class _Fit:
    """One scenario's `panel_fit` readouts, each (L, C) on the cells, or the reason it failed."""

    score: np.ndarray
    conflict: np.ndarray | None      # None: rank 0, or the residual factor not identified
    reliability: np.ndarray          # (F,), NaN for an instrument not identified
    seconds: float
    converged: bool


def _fit(results: list[AnomalyResult], rank: int) -> _Fit | str:
    """`panel_fit` of rank `rank` on the relational scores, and its rank-0 nested fit; or why it raised."""
    S = np.stack([r.score.ravel() for r in results])
    shape = results[0].score.shape
    start = time.perf_counter()
    try:
        panel = pf.Panel.of(scores=S, covariates=np.zeros((S.shape[1], 0)), scales=(SCALE,) * len(S))
        model = pf.Model(residual=rank, families=NO_FAMILIES, noise=NOISE, difficulty=DIFFICULTY)
        fitted = pf.fit(panel, model=model, orientation=pf.LoadingsSumPositive(), identification=IDENTIFICATION,
                        starts=STARTS, support=SUPPORT, max_iterations=MAX_ITERATIONS, tolerance=TOLERANCE)
        v = fitted.verdict(level=LEVEL)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as e:
        return f"{type(e).__name__}: {e}"
    conflict = None if isinstance(v.conflict, pf.NotIdentified) else v.conflict.reshape(shape)
    return _Fit(score=v.score.reshape(shape), conflict=conflict, reliability=v.reliability,
                seconds=time.perf_counter() - start, converged=fitted.selected.record.converged)


def _constant(score: np.ndarray) -> bool:
    """A score with no variation over the cells (or none at all, every cell NaN) ranks nothing: its AUCs are undefined,
    not 0.5, which the artifact metric would read as perfect filtering."""
    finite = score[~np.isnan(score)]
    return len(finite) == 0 or bool(np.ptp(finite) == 0)


def _metrics(out: dict[str, dict[str, np.ndarray | None]], bad: dict[str, Corrupted]) -> dict[str, float | None]:
    real, split = bad["real"].mask, bad["split"].mask
    sc = {s: out[s]["score"] for s in SCENARIOS}
    cr, cs = out["real"]["conflict"], out["split"]["conflict"]
    graded = bad["graded"].mask

    def auc(s: str) -> float | None:
        x = sc[s]
        return None if x is None or _constant(x) else _auc(x, bad[s].mask, ~bad[s].mask)

    g = sc["graded"]
    return {
        "detection": auc("real"),
        "artifact": auc("artifact"),
        "artifact_random": auc("artifact_random"),
        "conflict": (None if cr is None or cs is None or np.isnan(cr).all() or np.isnan(cs).all() else
                     _auc(np.concatenate([cs[split], cr[real]]),
                          np.r_[np.ones(split.sum(), bool), np.zeros(real.sum(), bool)],
                          np.r_[np.zeros(split.sum(), bool), np.ones(real.sum(), bool)])),
        "conflict_clean": (None if cs is None or np.isnan(cs).all() else _auc(cs, split, ~split)),
        "efficiency": (None if g is None or _constant(g) else
                       float(spearmanr(np.nan_to_num(g, nan=-np.inf)[graded], bad["graded"].size[graded]).statistic)),
    }


def _one(job: tuple[str, int, int, float, int]) -> list[dict[str, object]]:
    regime, F, seed, frac, em_iters = job
    rng = np.random.default_rng([seed, F, list(REGIMES).index(regime)])
    panel = draw(rng, geometry=GEOMETRY, noise=REGIMES[regime](F).noise(F))
    cells = int(frac * GEOMETRY.languages * GEOMETRY.concepts)
    frames = {"real": range(F), "artifact": [0], "split": range(0, F, 2), "graded": range(F),
              "artifact_random": [int(np.random.default_rng([seed, F, 99]).integers(F))]}
    bad = {s: corrupt(rng, panel, frames=list(frames[s]), cells=cells,
                      sizes=(0.2, 1.0) if s == "graded" else (1.0, 1.0)) for s in SCENARIOS}
    rows: list[dict[str, object]] = []
    by_scorer: dict[str, dict[str, list[AnomalyResult]]] = {}
    seconds: dict[str, float] = {}
    fits: dict[int, dict[str, _Fit | str]] = {}

    def scored(scorer: str) -> dict[str, list[AnomalyResult]]:
        if scorer not in by_scorer:
            start = time.perf_counter()
            by_scorer[scorer] = {s: _scored(bad[s].embeddings, scorer, em_iters) for s in SCENARIOS}
            seconds[scorer] = (time.perf_counter() - start) / len(SCENARIOS)
        return by_scorer[scorer]

    def fitted(rank: int) -> dict[str, _Fit | str]:
        if rank not in fits:
            fits[rank] = {s: _fit(scored("relational")[s], rank) for s in SCENARIOS}
        return fits[rank]

    for arm in arms():
        out: dict[str, dict[str, np.ndarray | None]] = {}
        failures: list[str] = []
        fit_seconds: list[float] = []
        unconverged = 0
        recovery = []
        if isinstance(arm, Fitted):
            for s, f in fitted(arm.rank).items():
                if isinstance(f, str):
                    failures.append(f"{s}: {f}")
                    out[s] = {"score": None, "conflict": None}
                    continue
                fit_seconds.append(f.seconds)
                unconverged += not f.converged
                out[s] = {"score": f.score, "conflict": f.conflict}
            scorer = "relational"
        else:
            scorer = arm.scorer
            for s in SCENARIOS:
                results = scored(arm.scorer)[s]
                f0: _Fit | None = None
                if isinstance(arm.weight, FittedReliability):
                    got = fitted(0)[s]
                    if isinstance(got, str):
                        failures.append(f"{s}: {got}")
                        out[s] = {"score": None, "conflict": None}
                        continue
                    f0 = got
                    fit_seconds.append(got.seconds)
                    unconverged += not got.converged
                W = arm.weight.weigh(results, panel, f0)
                out[s] = arm.read(results, W, frac)
                if np.ptp(W) > 0:
                    recovery.append(spearmanr(W.ravel(), panel.true_reliability.ravel()).statistic)
        rows.append({
            "regime": regime, "size": F, "seed": seed, "arm": arm.name, "scorer": scorer,
            "seconds": seconds[scorer] + (float(np.mean(fit_seconds)) if fit_seconds else 0.0),
            "failed": failures, "unconverged": unconverged,
            "frac": frac,
            "degenerate": [s for s in SCENARIOS if (x := out[s]["score"]) is not None and _constant(x)],
            "recovery": float(np.mean(recovery)) if recovery else None,
            **_metrics(out, bad),
        })
    return rows


METRICS = ("recovery", "detection", "artifact", "artifact_random", "conflict", "conflict_clean", "efficiency", "seconds")
#: The metrics an arm is judged on, each oriented so larger is better: an artifact's AUC by its distance from 0.5.
#: Recovery is a property of the noise-floor estimate, shared by every weighted arm of a scorer, so it judges nothing.
JUDGED: dict[str, Callable[[float], float]] = {
    "detection": lambda x: x,
    "artifact": lambda x: -abs(x - 0.5),
    "artifact_random": lambda x: -abs(x - 0.5),
    "conflict": lambda x: x,
    "conflict_clean": lambda x: x,
    "efficiency": lambda x: x,
    "seconds": lambda x: -x,
}


#: The fewest seeds on which two arms must both give a metric for `frontier` to compare them on it.
MIN_PAIRED = 10


def frontier(rows: list[dict[str, object]]) -> dict[str, list[tuple[str, int]]]:
    """For each candidate arm (oracles excluded), the (regime, size) cells where no other candidate dominates it.

    B dominates A in a cell when, paired by seed (every arm sees the same panels), B is significantly better on some
    judged metric (the 95% interval of the paired difference excludes 0) and significantly worse on none. Information
    for the spec's decision rule, not a deletion rule: parsimony is an axis no metric here measures, so an arm
    dominated everywhere is kept unless the user deletes it. A metric an arm does not give on a panel (`None`: a model arm's
    conflict where its residual factor is not identified, every metric of a fit that failed) is compared over the seeds
    where both arms give it, and not at all where fewer than `MIN_PAIRED` do: an arm that gives no conflict is neither
    better nor worse on it."""
    candidates = [a.name for a in arms() if not a.oracle]
    cells = sorted({(str(r["regime"]), int(r["size"])) for r in rows},  # type: ignore[call-overload]
                   key=lambda k: (list(REGIMES).index(k[0]), k[1]))
    seeds = 1 + max(int(r["seed"]) for r in rows)  # type: ignore[call-overload]
    table: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    for r in rows:
        key = (str(r["regime"]), int(r["size"]), str(r["arm"]))  # type: ignore[call-overload]
        table.setdefault(key, {m: np.full(seeds, np.nan) for m in JUDGED})
        for m, orient in JUDGED.items():
            value = r[m]
            if value is not None:
                table[key][m][int(r["seed"])] = orient(float(value))  # type: ignore[call-overload, arg-type]

    def better(b: str, a: str, cell: tuple[str, int], m: str) -> int:
        d = table[(*cell, b)][m] - table[(*cell, a)][m]
        d = d[~np.isnan(d)]
        if len(d) < MIN_PAIRED:
            return 0
        half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        return 1 if d.mean() - half > 0 else -1 if d.mean() + half < 0 else 0

    survives: dict[str, list[tuple[str, int]]] = {a: [] for a in candidates}
    for cell in cells:
        for a in candidates:
            if not any(max(signs := [better(b, a, cell, m) for m in JUDGED]) == 1 and min(signs) >= 0
                       for b in candidates if b != a):
                survives[a].append(cell)
    return survives


def summary(rows: list[dict[str, object]]) -> None:
    keys = sorted({(r["regime"], r["size"]) for r in rows}, key=lambda k: (list(REGIMES).index(str(k[0])), k[1]))
    for regime, size in keys:
        print(f"\n== {regime}, {size} embedders")
        print(f"{'arm':44s}" + "".join(f"{m:>18s}" for m in METRICS))
        for arm in arms():
            here = [r for r in rows if r["regime"] == regime and r["size"] == size and r["arm"] == arm.name]
            cells = []
            for m in METRICS:
                x = np.array([r[m] for r in here if r[m] is not None], dtype=float)
                if len(x) == 0:
                    cells.append(f"{'-':>18s}")
                    continue
                half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
                cells.append(f"{x.mean():>11.3f} ±{half:5.3f}")
            failed = sum(1 for r in here if r["failed"])
            unconverged = sum(int(r["unconverged"]) for r in here)  # type: ignore[call-overload]
            degenerate = sum(1 for r in here if r["degenerate"])
            note = (f"  failed {failed} unconverged {unconverged} degenerate {degenerate}"
                    if failed or unconverged or degenerate else "")
            print(f"{arm.name:44s}" + "".join(cells) + note)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--regimes", nargs="+", choices=list(REGIMES), default=list(REGIMES))
    ap.add_argument("--frac", type=float, default=0.03)
    ap.add_argument("--em-iters", type=int, default=4)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    jobs = [(regime, F, seed, args.frac, args.em_iters)
            for regime in args.regimes for F in args.sizes for seed in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for chunk in pool.map(_one, jobs) for row in chunk]
    with open(args.out, "w") as f:
        json.dump(rows, f)
    summary(rows)
    print("\n== the frontier: where each candidate is undominated")
    for arm, cells in frontier(rows).items():
        print(f"{arm:44s} {len(cells):2d}  " + " ".join(f"{r}/{F}" for r, F in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
