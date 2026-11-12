"""Eight compositions of `epistemetry.panel.redundancy`'s Strategies on the synthetic battery: what each frame is
regressed on (`LeaveOneOutMean`, `MultiplicityWeightedMean`), how a correlation reads as similarity (`PositivePart`,
`SharedVariance`), and how frames are counted over it (`RowSum`, `MaxDiversityShare`).

Three measurements, each on synthetic panels whose truth is known:

- null: independent frames, n_eff / F after the null correction (1 is right), at F in {5, 14} and 150 / 1000 cells;
- duplication ladder: 6 independent frames plus k exact copies of frame 0 (k = 0..3), and plus one sign-flipped copy
  ("flip"), the corrected confidence sum_i w_i / r_i relative to k = 0 (flat is right: a copy carries no information,
  and neither does a negated one);
- monotonicity: a panel of correlated frames (two latent factors, loadings drawn per frame) grown one frame at a time;
  how often, and by how much, the effective count FALLS when a frame joins (never is right). It reads a correlation
  matrix directly, so the common component does not enter it.

    PYTHONPATH=. .venv/bin/python experiments/redundancy_counts.py --seeds 40 --workers 24
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from epistemetry.panel.redundancy import (LeaveOneOutMean, MaxDiversityShare, MultiplicityWeightedMean, PositivePart,
                                          Redundancy, RowSum, SharedVariance, estimate_multiplicity)
from epistemetry.stats.diversity import ConvexProgram, SubsetSearch

COMMONS = {"loo": LeaveOneOutMean(), "weighted": MultiplicityWeightedMean(rounds=3)}
COUNTS = {
    "positive/sum": (PositivePart(), RowSum()),
    "positive/maxdiv": (PositivePart(), MaxDiversityShare(program=SubsetSearch())),
    "shared/sum": (SharedVariance(), RowSum()),
    "shared/maxdiv": (SharedVariance(), MaxDiversityShare(program=ConvexProgram())),
}
ARMS = {f"{c}/{k}": Redundancy(common=common, reading=reading, count=count)
        for c, common in COMMONS.items() for k, (reading, count) in COUNTS.items()}
"""`loo/positive/sum` is `MEMBER_SUM`."""


def _weights(rng: np.random.Generator, F: int, N: int) -> np.ndarray:
    return np.abs(rng.normal(size=(F, N))) + 0.5


def null(seed: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for F in (5, 14):
        for cells in (150, 1000):
            rng = np.random.default_rng(seed)
            N = 10
            disc = rng.normal(size=(F, N, cells // N))
            w = _weights(rng, F, N)
            for name, arm in ARMS.items():
                r = estimate_multiplicity(disc, w, redundancy=arm)
                out.setdefault(name, {})[f"F{F}/{cells}"] = float((1.0 / r).sum() / F)
    return out


def ladder(seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    F, N, C = 6, 10, 100
    disc = rng.normal(size=(F, N, C))
    w = _weights(rng, F, N)
    out: dict[str, dict[str, float]] = {}
    rungs = {f"k{k}": (np.concatenate([disc, np.repeat(disc[:1], k, axis=0)]),
                       np.concatenate([w, np.repeat(w[:1], k, axis=0)])) for k in range(4)}
    rungs["flip"] = (np.concatenate([disc, -disc[:1]]), np.concatenate([w, w[:1]]))
    for name, arm in ARMS.items():
        conf = {rung: float((wk / estimate_multiplicity(d, wk, redundancy=arm)[:, None]).sum(0).mean())
                for rung, (d, wk) in rungs.items()}
        out[name] = {rung: c / conf["k0"] for rung, c in conf.items() if rung != "k0"}
    return out


def monotone(seed: int) -> dict[str, dict[str, float]]:
    """Grow a correlated panel frame by frame; record the falls of sum_i 1/r_i (undebiased: the algebra's property)."""
    rng = np.random.default_rng(seed)
    F, cells = 10, 2000
    factors = rng.normal(size=(2, cells))
    load = rng.uniform(-1, 1, size=(F, 2)) * rng.uniform(0, 1.5, size=(F, 1))
    x = load @ factors + rng.normal(size=(F, cells))
    K = np.corrcoef(x)
    out: dict[str, dict[str, float]] = {}
    for name, (reading, count) in COUNTS.items():
        arm = Redundancy(common=LeaveOneOutMean(), reading=reading, count=count)
        counts = [float((1.0 / arm.multiplicity_of(K[:m, :m])).sum()) for m in range(1, F + 1)]
        falls = [max(a - b, 0.0) for a, b in zip(counts, counts[1:])]
        out[name] = {"falls": float(sum(f > 1e-9 for f in falls)), "worst_fall": max(falls), "final": counts[-1]}
    return out


def _mean(rows: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, tuple[float, float]]]:
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for name in rows[0]:
        for key in rows[0][name]:
            v = np.array([r[name][key] for r in rows])
            out.setdefault(name, {})[key] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))))
    return out


def _table(title: str, res: dict[str, dict[str, tuple[float, float]]]) -> None:
    keys = list(next(iter(res.values())))
    print(f"\n## {title}\n\n| arm | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys))
    for name, row in res.items():
        print(f"| {name} | " + " | ".join(f"{m:.3f} ± {se:.3f}" for m, se in row.values()) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for title, fn in (("null: n_eff / F, independent frames", null),
                          ("duplication ladder: confidence relative to k = 0", ladder),
                          ("monotonicity: a correlated panel grown one frame at a time (F = 10)", monotone)):
            _table(title, _mean(list(ex.map(fn, range(a.seeds)))))


if __name__ == "__main__":
    main()
