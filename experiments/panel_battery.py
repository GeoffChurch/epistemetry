"""The injection battery on simulated embedder panels: what `tests/test_panel_battery.py`'s exact properties come to
when frames are embeddings that spike by different amounts.

Each seed draws concepts sharing a rank-`rank` geometry, each language's reference vectors near them (noise 0.3), and
each embedder's view of those references with its own noise (evenly from 0.2 to 0.8). Three corruptions, each into
`frac` of the (language, concept) cells, swap a reference for the same language's vector of another concept:

- `real`: in every embedder (a bad reference);
- `artifact`: in embedder 0 only (its noise is the lowest, so its weight is the highest);
- `split`: in every other embedder, so the two halves span the same range of noise.

Each embedder is scored by `anomaly_from_stack` and the panel reduced by `consensus_anomaly` under
`IndependentFrames`. Reported per panel size: the AUC of the consensus score and of the conflict at the corrupted
cells, as median, minimum and maximum over seeds.

    PYTHONPATH=. .venv/bin/python experiments/panel_battery.py --embedders 6 14 --seeds 15
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import rankdata

from epistemetry.panel import AUDITING, IndependentFrames, anomaly_from_stack, consensus_anomaly


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _auc(score: np.ndarray, mask: np.ndarray) -> float:
    s = np.where(np.isnan(score), -np.inf, score).ravel()
    m = mask.ravel()
    r = rankdata(s)
    return float((r[m].sum() - m.sum() * (m.sum() + 1) / 2) / (m.sum() * (~m).sum()))


def _one_seed(seed: int, *, embedders: int, languages: int, concepts: int, dim: int, rank: int,
              frac: float) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(concepts, rank)) @ rng.normal(size=(rank, dim))
    references = B[None] + 0.3 * rng.normal(size=(languages, concepts, dim))
    panel = [_unit(references + s * rng.normal(size=references.shape)) for s in np.linspace(0.2, 0.8, embedders)]
    k = int(frac * languages * concepts)
    out = {}
    for name, frames in (("real", range(embedders)), ("artifact", [0]), ("split", range(0, embedders, 2))):
        cells = rng.choice(languages * concepts, k, replace=False)
        mask = np.zeros(languages * concepts, bool)
        mask[cells] = True
        mask = mask.reshape(languages, concepts)
        corrupted = [g.copy() for g in panel]
        for cell in cells:
            lang, c = divmod(int(cell), concepts)
            other = (c + 1 + int(rng.integers(concepts - 1))) % concepts
            for e in frames:
                corrupted[e][lang, c] = corrupted[e][lang, other]
        scored = [anomaly_from_stack(g, scope=AUDITING) for g in corrupted]
        v = consensus_anomaly([r.score for r in scored], np.stack([r.noise_floor for r in scored]),
                              counting=IndependentFrames())
        out[name] = (_auc(v.score, mask), _auc(v.conflict, mask))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedders", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--languages", type=int, default=12)
    ap.add_argument("--concepts", type=int, default=40)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--frac", type=float, default=0.03)
    args = ap.parse_args()
    for F in args.embedders:
        runs = [_one_seed(s, embedders=F, languages=args.languages, concepts=args.concepts, dim=args.dim,
                          rank=args.rank, frac=args.frac) for s in range(args.seeds)]
        for name in ("real", "artifact", "split"):
            a = np.array([r[name] for r in runs])
            print(f"{F:3d} embedders  {name:8s}  score AUC {np.median(a[:, 0]):.3f} [{a[:, 0].min():.3f}, "
                  f"{a[:, 0].max():.3f}]   conflict AUC {np.median(a[:, 1]):.3f} [{a[:, 1].min():.3f}, "
                  f"{a[:, 1].max():.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
