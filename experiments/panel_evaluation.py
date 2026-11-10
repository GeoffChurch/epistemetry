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

An arm is a scorer, a weight, a score scale and a location; the conflict is always the weighted inter-quartile width
of the scaled scores. Scorers: `relational` (`anomaly_from_stack`, today's) and `coembedding` (`coembedding_em` at
`--em-iters` iterations and the geometry's rank, #30). Weights, per (embedder, language): `uniform`; `plugin`, today's
`(1 - nf)^2`; `loading`, `r = 1 - nf` itself (the one-factor loading, which keeps the best of three instruments of
reliability 0.98, 0.80 and 0.42 under half the weight, where `r^2` gives it 54%); `precision`, the factor model's `r / (1 - r^2)` with `r = 1 - nf` clipped to [0, 0.99] (a weight of at most 50); and three oracles from the true
reliability `t`, `oracle_loading` (`t`), `oracle_r2` (`t^2`) and `oracle_precision` (`t / (1 - t^2)`), ceilings rather than candidates.
A further weight, `panel_fit`, is each embedder's fitted reliability (`PanelVerdict.reliability`, its R^2 against the
quality) from the rank-0 `panel_fit` of the relational scores, the same for every language (a per-language fit would
have 40 items); an instrument the fit's `CleanSupport` finds not identified gets weight 0. It is run with the
relational scorer only, whose scores it is fitted to.
Every combination of the four is an arm. Scales: `raw` (each embedder's robust z) and `percentile` (each score's rank among its embedder's cells). Locations:
`median` (the weighted lower median, today's) and `mean`.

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
- `seconds`: the arm's wall time per scenario panel, the scorer's plus, for a model arm or the `panel_fit` weight,
  the fit's (each worker runs one panel at a time; run with one BLAS thread per worker, as below, so the workers do
  not oversubscribe the cores); the reductions' cost is negligible beside it;
- `efficiency`: Spearman correlation of the score with the true size over `graded`'s corrupted cells (detection already
  separates them from the clean ones).

The arm `relational/plugin/raw/median` is checked against `consensus_anomaly` exactly on every panel. Results go to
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
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr

from epistemetry.panel import (
    AUDITING,
    AnomalyResult,
    EmbedderScorer,
    IndependentFrames,
    anomaly_from_stack,
    coembedding_em,
    consensus_anomaly,
    frame_reliability,
    weighted_quantile,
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
WEIGHTS = ("uniform", "loading", "plugin", "precision", "oracle_loading", "oracle_r2", "oracle_precision")
#: The weights the relational scorer alone is run with: `panel_fit` is fitted to its scores.
RELATIONAL_WEIGHTS = ("panel_fit",)
SCALES = ("raw", "percentile")
LOCATIONS = ("median", "mean")
SCENARIOS = ("real", "artifact", "split", "graded", "artifact_random")


@dataclass(frozen=True, kw_only=True)
class Reduction:
    """A plug-in arm: a scorer's per-frame scores, weighted, scaled and reduced across frames."""

    scorer: str
    weight: str
    scale: str
    location: str

    @property
    def name(self) -> str:
        return f"{self.scorer}/{self.weight}/{self.scale}/{self.location}"

    @property
    def oracle(self) -> bool:
        return self.weight.startswith("oracle")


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


Arm = Reduction | Fitted
SCORERS = ("relational", "coembedding")
TODAY = Reduction(scorer="relational", weight="plugin", scale="raw", location="median")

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
    plug_in: list[Arm] = [Reduction(scorer=sc, weight=w, scale=s, location=loc)
                          for sc, w, s, loc in itertools.product(SCORERS, WEIGHTS, SCALES, LOCATIONS)]
    fitted_weight: list[Arm] = [Reduction(scorer="relational", weight=w, scale=s, location=loc)
                                for w, s, loc in itertools.product(RELATIONAL_WEIGHTS, SCALES, LOCATIONS)]
    return plug_in + fitted_weight + [Fitted(rank=0), Fitted(rank=1)]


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


def _weights(kind: str, results: list[AnomalyResult], panel: Panel, fitted: _Fit | None) -> np.ndarray:
    """(F, L) the weight of each embedder's scores for each language."""
    nf = np.stack([r.noise_floor for r in results])
    if kind == "panel_fit":
        if fitted is None:
            raise ValueError("the panel_fit weight needs the scenario's rank-0 fit")
        return np.broadcast_to(np.nan_to_num(fitted.reliability, nan=0.0)[:, None], nf.shape).copy()
    if kind == "uniform":
        return np.ones_like(nf)
    if kind == "plugin":
        return frame_reliability(nf)
    r = (np.clip(panel.true_reliability, 0.0, 0.99) if kind.startswith("oracle_")
         else np.clip(1.0 - nf, 0.0, 0.99))
    if kind in ("precision", "oracle_precision"):
        return r / (1.0 - r ** 2)
    if kind in ("loading", "oracle_loading"):
        return r
    if kind == "oracle_r2":
        return r ** 2
    raise ValueError(f"no weight {kind!r}")


def _scaled(kind: str, scores: np.ndarray) -> np.ndarray:
    """(F, L, C) each embedder's scores, raw or as each score's rank among its embedder's own cells."""
    if kind == "raw":
        return scores
    if kind == "percentile":
        F = scores.shape[0]
        flat = scores.reshape(F, -1)
        return (np.stack([rankdata(row) for row in flat]) / flat.shape[1]).reshape(scores.shape)
    raise ValueError(f"no scale {kind!r}")


def _reduced(location: str, S: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(score, conflict), each (L, C), from (F, L, C) scores and (F, L) weights, frames reduced as `consensus_anomaly`
    reduces them."""
    Sf = np.moveaxis(S, 0, -1)                      # (L, C, F)
    Wf = np.moveaxis(W, 0, -1)[:, None, :]          # (L, 1, F)
    keep = (W.sum(0) > 1e-9)[:, None]
    conflict = weighted_quantile(Sf, Wf, 0.75) - weighted_quantile(Sf, Wf, 0.25)
    if location == "median":
        score = weighted_quantile(Sf, Wf, 0.5)
    elif location == "mean":
        Wb = np.broadcast_to(Wf, Sf.shape)
        score = (Sf * Wb).sum(-1) / np.where(keep, Wb.sum(-1), 1.0)
    else:
        raise ValueError(f"no location {location!r}")
    return np.where(keep, score, np.nan), np.where(keep, conflict, np.nan)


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
                if arm.weight == "panel_fit":
                    got = fitted(0)[s]
                    if isinstance(got, str):
                        failures.append(f"{s}: {got}")
                        out[s] = {"score": None, "conflict": None}
                        continue
                    f0 = got
                    fit_seconds.append(got.seconds)
                    unconverged += not got.converged
                W = _weights(arm.weight, results, panel, f0)
                S = _scaled(arm.scale, np.stack([r.score for r in results]))
                score, conflict = _reduced(arm.location, S, W)
                out[s] = {"score": score, "conflict": conflict}
                if arm.weight != "uniform" and np.ptp(W) > 0:
                    recovery.append(spearmanr(W.ravel(), panel.true_reliability.ravel()).statistic)
                if arm == TODAY:
                    v = consensus_anomaly([r.score for r in results], np.stack([r.noise_floor for r in results]),
                                          counting=IndependentFrames())
                    assert np.array_equal(v.score, score, equal_nan=True), "the plug-in arm must be consensus_anomaly"
                    assert np.array_equal(v.conflict, conflict, equal_nan=True)
        rows.append({
            "regime": regime, "size": F, "seed": seed, "arm": arm.name, "scorer": scorer,
            "seconds": seconds[scorer] + (float(np.mean(fit_seconds)) if fit_seconds else 0.0),
            "failed": failures, "unconverged": unconverged,
            "degenerate": [s for s in SCENARIOS if (x := out[s]["score"]) is not None and _constant(x)],
            "recovery": float(np.mean(recovery)) if recovery else None,
            **_metrics(out, bad),
        })
    return rows


METRICS = ("recovery", "detection", "artifact", "artifact_random", "conflict", "efficiency", "seconds")
#: The metrics an arm is judged on, each oriented so larger is better: an artifact's AUC by its distance from 0.5.
#: Recovery is a property of the noise-floor estimate, shared by every weighted arm of a scorer, so it judges nothing.
JUDGED: dict[str, Callable[[float], float]] = {
    "detection": lambda x: x,
    "artifact": lambda x: -abs(x - 0.5),
    "artifact_random": lambda x: -abs(x - 0.5),
    "conflict": lambda x: x,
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
