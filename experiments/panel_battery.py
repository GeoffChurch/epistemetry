"""The injection battery on simulated embedder panels: what `tests/test_panel_battery.py`'s exact properties come to
when frames are embeddings that spike by different amounts.

Panels are `tests.panel_sim`'s: concepts sharing a rank-`rank` geometry, each language's references near them, each
embedder's view of those references with its own noise, here evenly from `--noise LOW HIGH` (embedder 0 the best).
Three corruptions, each into `frac` of the (language, concept) cells, swap a reference for the same language's vector
of another concept:

- `real`: in every embedder (a bad reference);
- `artifact`: in embedder 0 only (the best, so the highest weight);
- `split`: in every other embedder, so the two sides span the same range of noise.

Each embedder is scored by `anomaly_from_stack` and the panel reduced by `consensus_anomaly` under
`IndependentFrames`, once under each of `REDUCTIONS`: the presets `BALANCED` and `ROBUST`, the combination that was
the only reduction before the panel evaluation, and `BALANCED`'s score with the vote split at a score cut of 0.75 and
1 as its conflict. Reported per panel size and reduction: the AUC of the consensus
score and of the conflict at the corrupted cells, as median, minimum and maximum over seeds.

    PYTHONPATH=. .venv/bin/python experiments/panel_battery.py --embedders 6 14 --seeds 15 --noise 0.2 1.5
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import rankdata

from epistemetry.panel import (
    AUDITING,
    AboveScore,
    BALANCED,
    LOADING,
    R_SQUARED,
    ROBUST,
    IndependentFrames,
    LowerMedian,
    RawScores,
    InterquartileWidth,
    Readout,
    Reduction,
    VoteSplit,
    anomaly_from_stack,
    consensus_anomaly,
)
from tests.panel_sim import Geometry, Spread, corrupt, draw


#: The reductions the battery is run under, by the name each is reported with.
REDUCTIONS: tuple[tuple[str, Reduction], ...] = (
    ("BALANCED", BALANCED),
    ("ROBUST", ROBUST),
    ("R_SQUARED/raw/median", Reduction(weight=R_SQUARED, readout=Readout(
        scale=RawScores(), location=LowerMedian(), conflict=InterquartileWidth(scale=RawScores())))),
    *((f"LOADING/raw/median/cut{c:g}", Reduction(weight=LOADING, readout=Readout(
        scale=RawScores(), location=LowerMedian(), conflict=VoteSplit(flag=AboveScore(cut=c))))) for c in (0.75, 1.0)),
)


def _auc(score: np.ndarray, mask: np.ndarray) -> float:
    s = np.where(np.isnan(score), -np.inf, score).ravel()
    m = mask.ravel()
    r = rankdata(s)
    return float((r[m].sum() - m.sum() * (m.sum() + 1) / 2) / (m.sum() * (~m).sum()))


def _one_seed(seed: int, *, embedders: int, geometry: Geometry, noise: tuple[float, float],
              frac: float) -> dict[tuple[str, str], tuple[float, float]]:
    rng = np.random.default_rng(seed)
    panel = draw(rng, geometry=geometry, noise=Spread(low=noise[0], high=noise[1]).noise(embedders))
    cells = int(frac * geometry.languages * geometry.concepts)
    out = {}
    for name, frames in (("real", range(embedders)), ("artifact", [0]), ("split", range(0, embedders, 2))):
        bad = corrupt(rng, panel, frames=list(frames), cells=cells, sizes=(1.0, 1.0))
        scored = [anomaly_from_stack(g, scope=AUDITING) for g in bad.embeddings]
        for label, reduction in REDUCTIONS:
            v = consensus_anomaly([r.score for r in scored], np.stack([r.noise_floor for r in scored]),
                                  reduction=reduction, counting=IndependentFrames())
            out[(label, name)] = (_auc(v.score, bad.mask), _auc(v.conflict, bad.mask))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedders", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--languages", type=int, default=12)
    ap.add_argument("--concepts", type=int, default=40)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--language-noise", type=float, default=0.3)
    ap.add_argument("--noise", type=float, nargs=2, required=True, metavar=("LOW", "HIGH"))
    ap.add_argument("--frac", type=float, default=0.03)
    args = ap.parse_args()
    geometry = Geometry(languages=args.languages, concepts=args.concepts, dim=args.dim, rank=args.rank,
                        language_noise=args.language_noise)
    for F in args.embedders:
        runs = [_one_seed(s, embedders=F, geometry=geometry, noise=(args.noise[0], args.noise[1]), frac=args.frac)
                for s in range(args.seeds)]
        for label, _ in REDUCTIONS:
            for name in ("real", "artifact", "split"):
                a = np.array([r[(label, name)] for r in runs])
                print(f"{F:3d} embedders  {label:20s}  {name:8s}  score AUC {np.median(a[:, 0]):.3f} "
                      f"[{a[:, 0].min():.3f}, {a[:, 0].max():.3f}]   conflict AUC {np.median(a[:, 1]):.3f} "
                      f"[{a[:, 1].min():.3f}, {a[:, 1].max():.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
