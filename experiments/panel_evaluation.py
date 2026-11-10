"""The panel pipeline's choices as arms on simulated panels with known quality (docs/specs/2026-11-10-panel-evaluation.md,
step 2: the plug-in's arms, prototyped here so a dominated arm never reaches the library).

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
`(1 - nf)^2`; `precision`, the factor model's `r / (1 - r^2)` with `r = 1 - nf` clipped to [0, 0.99] (a weight of at most 50); and two oracles from the true
reliability `t`, `oracle_r2` (`t^2`) and `oracle_precision` (`t / (1 - t^2)`), ceilings rather than candidates.
Every combination of the four is an arm. Scales: `raw` (each embedder's robust z) and `percentile` (each score's rank among its embedder's cells). Locations:
`median` (the weighted lower median, today's) and `mean`.

Metrics, each per panel:

- `recovery`: Spearman correlation of the weights with the true reliability (undefined for `uniform`);
- `detection`: AUC of the score on `real`'s cells;
- `artifact`, `artifact_random`: AUC of the score on that corruption's cells (0.5 is filtered);
- `conflict`: AUC of the conflict separating `split`'s cells from `real`'s (high is disagreement, not size);
- `seconds`: the scorer's wall time per panel (each worker scores one panel at a time, so workers contend only for
  memory bandwidth); the reductions' cost is negligible beside it;
- `efficiency`: Spearman correlation of the score with the true size over `graded`'s corrupted cells (detection already
  separates them from the clean ones).

The arm `relational/plugin/raw/median` is checked against `consensus_anomaly` exactly on every panel. Results go to
`--out` as one JSON row per (regime, size, seed, arm). Printed: each metric's mean and 95% interval over seeds, then
`frontier`'s verdict, each candidate arm's undominated cells.

    PYTHONPATH=. .venv/bin/python experiments/panel_evaluation.py --sizes 3 6 14 --seeds 100 --workers 24 \\
        --out panel_evaluation.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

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
from tests.panel_sim import Blind, Geometry, Homogeneous, OneExcellent, Panel, Regime, Spread, corrupt, draw

GEOMETRY = Geometry(languages=12, concepts=40, dim=16, rank=8, language_noise=0.3)
#: The spec's regimes, each embedder's noise and so its true reliability (noise 0.2 is 0.98, 0.7 is 0.80, 1.0 is 0.64,
#: 1.5 is 0.42, 50 is 0).
REGIMES: dict[str, Callable[[int], Regime]] = {
    "homogeneous": lambda F: Homogeneous(level=0.7),
    "spread": lambda F: Spread(low=0.2, high=1.5),
    "one_excellent": lambda F: OneExcellent(best=0.1, rest=1.0),
    "blind": lambda F: Blind(count=1 if F <= 3 else 2, low=0.2, high=1.0, blind=50.0),
}
WEIGHTS = ("uniform", "plugin", "precision", "oracle_r2", "oracle_precision")
SCALES = ("raw", "percentile")
LOCATIONS = ("median", "mean")
SCENARIOS = ("real", "artifact", "split", "graded", "artifact_random")


@dataclass(frozen=True, kw_only=True)
class Arm:
    scorer: str
    weight: str
    scale: str
    location: str

    @property
    def name(self) -> str:
        return f"{self.scorer}/{self.weight}/{self.scale}/{self.location}"


SCORERS = ("relational", "coembedding")


def arms() -> list[Arm]:
    return [Arm(scorer=sc, weight=w, scale=s, location=loc)
            for sc, w, s, loc in itertools.product(SCORERS, WEIGHTS, SCALES, LOCATIONS)]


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


def _weights(kind: str, results: list[AnomalyResult], panel: Panel) -> np.ndarray:
    """(F, L) the weight of each embedder's scores for each language."""
    nf = np.stack([r.noise_floor for r in results])
    if kind == "uniform":
        return np.ones_like(nf)
    if kind == "plugin":
        return frame_reliability(nf)
    r = np.clip(1.0 - nf, 0.0, 0.99) if kind == "precision" else np.clip(panel.true_reliability, 0.0, 0.99)
    if kind in ("precision", "oracle_precision"):
        return r / (1.0 - r ** 2)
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
    for arm in arms():
        if arm.scorer not in by_scorer:
            start = time.perf_counter()
            by_scorer[arm.scorer] = {s: _scored(bad[s].embeddings, arm.scorer, em_iters) for s in SCENARIOS}
            seconds[arm.scorer] = (time.perf_counter() - start) / len(SCENARIOS)
        out: dict[str, dict[str, np.ndarray]] = {}
        recovery = []
        for s in SCENARIOS:
            results = by_scorer[arm.scorer][s]
            W = _weights(arm.weight, results, panel)
            S = _scaled(arm.scale, np.stack([r.score for r in results]))
            score, conflict = _reduced(arm.location, S, W)
            out[s] = {"score": score, "conflict": conflict}
            if arm.weight != "uniform":
                recovery.append(spearmanr(W.ravel(), panel.true_reliability.ravel()).statistic)
            if arm == Arm(scorer="relational", weight="plugin", scale="raw", location="median"):
                v = consensus_anomaly([r.score for r in results], np.stack([r.noise_floor for r in results]),
                                      counting=IndependentFrames())
                assert np.array_equal(v.score, score, equal_nan=True), "the plug-in arm must be consensus_anomaly"
                assert np.array_equal(v.conflict, conflict, equal_nan=True)
        real, split = bad["real"].mask, bad["split"].mask
        rows.append({
            "regime": regime, "size": F, "seed": seed, "arm": arm.name, **asdict(arm),
            "seconds": seconds[arm.scorer],
            "recovery": float(np.mean(recovery)) if recovery else None,
            "detection": _auc(out["real"]["score"], real, ~real),
            "artifact": _auc(out["artifact"]["score"], bad["artifact"].mask, ~bad["artifact"].mask),
            "artifact_random": _auc(out["artifact_random"]["score"], bad["artifact_random"].mask,
                                    ~bad["artifact_random"].mask),
            "conflict": _auc(np.concatenate([out["split"]["conflict"][split], out["real"]["conflict"][real]]),
                             np.r_[np.ones(split.sum(), bool), np.zeros(real.sum(), bool)],
                             np.r_[np.zeros(split.sum(), bool), np.ones(real.sum(), bool)]),
            "efficiency": float(spearmanr(np.nan_to_num(out["graded"]["score"], nan=-np.inf)[bad["graded"].mask],
                                          bad["graded"].size[bad["graded"].mask]).statistic),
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


def frontier(rows: list[dict[str, object]]) -> dict[str, list[tuple[str, int]]]:
    """For each candidate arm (oracles excluded), the (regime, size) cells where no other candidate dominates it.

    B dominates A in a cell when, paired by seed (every arm sees the same panels), B is significantly better on some
    judged metric (the 95% interval of the paired difference excludes 0) and significantly worse on none. The spec's
    rule: an arm dominated in every cell is deleted."""
    candidates = [a.name for a in arms() if not a.weight.startswith("oracle")]
    cells = sorted({(str(r["regime"]), int(r["size"])) for r in rows},  # type: ignore[call-overload]
                   key=lambda k: (list(REGIMES).index(k[0]), k[1]))
    table: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    for r in rows:
        key = (str(r["regime"]), int(r["size"]), str(r["arm"]))  # type: ignore[call-overload]
        table.setdefault(key, {m: [] for m in JUDGED})  # type: ignore[misc]
        for m, orient in JUDGED.items():
            table[key][m].append(orient(float(r[m])))  # type: ignore[arg-type, attr-defined]
    for key in table:
        for m in JUDGED:
            table[key][m] = np.asarray(table[key][m])

    def better(b: str, a: str, cell: tuple[str, int], m: str) -> int:
        d = table[(*cell, b)][m] - table[(*cell, a)][m]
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
            print(f"{arm.name:44s}" + "".join(cells))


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
