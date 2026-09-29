"""Coverage of `kernelcore.pairwise`'s 95% percentile intervals against the posterior's, on
simulated stores (a consumer's docs/specs/2026-09-22-benchmark-design.md §5,
amended 2026-09-28: "Why not the curvature").

Regimes (each `(label, items, judges, comparisons, true offset spread)`; `None` draws the whole
store from the model's prior):

- thin: 12 items, 4 judges, ~40 judgments each, a true offset spread of 1.0;
- less thin: the same at ~120 each;
- no offsets: thin, with a true offset spread of 0;
- prior: 12 items, 4 judges, ~40 each, every term drawn from the prior.

A store's intervals move together, so coverage is reported with a standard error clustered by
store. Run from the repository root:

    python experiments/posterior_coverage.py [stores] [jobs]

and record the output below.

Recorded 2026-09-29 at kernelcore posterior (200 stores, 8 jobs, about twenty minutes). The spec's
table gave curvature (here `integrated`) against the posterior: thin x / y, less thin
0.862 / 0.920, no offsets 0.931 / 0.969, prior 0.889 / 0.947:

    thin: 200 stores, 12 items, 4 judges, 160 comparisons
      plug-in     coverage 0.646 +- 0.006   width 0.294
      integrated  coverage 0.662 +- 0.006   width 0.301
      posterior   coverage 0.883 +- 0.004   width 0.400

    less thin: 200 stores, 12 items, 4 judges, 480 comparisons
      plug-in     coverage 0.867 +- 0.005   width 0.276
      integrated  coverage 0.870 +- 0.005   width 0.277
      posterior   coverage 0.922 +- 0.003   width 0.289

    no offsets: 200 stores, 12 items, 4 judges, 160 comparisons
      plug-in     coverage 0.926 +- 0.006   width 0.289
      integrated  coverage 0.935 +- 0.005   width 0.295
      posterior   coverage 0.966 +- 0.003   width 0.355

    prior: 200 stores, 12 items, 4 judges, 160 comparisons
      plug-in     coverage 0.891 +- 0.007   width 0.302
      integrated  coverage 0.907 +- 0.005   width 0.312
      posterior   coverage 0.947 +- 0.004   width 0.336
"""
from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernelcore.pairwise import INTEGRATED, PLUG_IN, fit  # noqa: E402
from kernelcore.posterior import Sampling, sample  # noqa: E402
from tests.pairwise_sim import data_of, simulate, simulate_from_prior, true_percentiles  # noqa: E402

REGIMES: tuple[tuple[str, int, int, int, float | None], ...] = (
    ("thin", 12, 4, 160, 1.0),
    ("less thin", 12, 4, 480, 1.0),
    ("no offsets", 12, 4, 160, 0.0),
    ("prior", 12, 4, 160, None),
)
WAYS = ("plug-in", "integrated", "posterior")


def one_store(args: tuple[int, int, int, int, float | None]) -> dict[str, tuple[int, int, float]]:
    """(hits, intervals, mean width) per way, for one store."""
    seed, n_item, n_inst, n, offset = args
    rng = np.random.default_rng(seed)
    if offset is None:
        cs, truth = simulate_from_prior(rng, n_item, n_inst, n)
    else:
        cs, truth = simulate(rng, n_item, tuple((float(rng.normal(0, 1.0)), 0.0, 9)
                                                for _ in range(n_inst)), n, su=offset)
    data = data_of(cs, n_item, n_inst)
    fits = {"plug-in": fit(data, PLUG_IN), "integrated": fit(data, INTEGRATED),
            "posterior": sample(data, Sampling(chains=2, warmup=500, draws=500), parallel=False)}
    out: dict[str, tuple[int, int, float]] = {}
    for way, f in fits.items():
        hits = total = 0
        widths: list[float] = []
        for s in range(n_inst):
            if len(f.rated(s)) < 2:
                continue
            est = f.percentiles(s)
            true = true_percentiles(truth, s, [int(t[len("item"):]) for t in est])
            for t, e in est.items():
                hits += int(e.lo <= true[int(t[len("item"):])] <= e.hi)
                total += 1
                widths.append(e.hi - e.lo)
        out[way] = (hits, total, float(np.mean(widths)))
    return out


def main(stores: int, jobs: int) -> None:
    for label, n_item, n_inst, n, offset in REGIMES:
        work = [(1000 * k + 7, n_item, n_inst, n, offset) for k in range(stores)]
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(one_store, work))
        print(f"\n{label}: {stores} stores, {n_item} items, {n_inst} judges, {n} comparisons",
              flush=True)
        for way in WAYS:
            per_store = np.array([r[way][0] / r[way][1] for r in results])
            width = float(np.mean([r[way][2] for r in results]))
            se = float(per_store.std(ddof=1) / math.sqrt(stores))
            print(f"  {way:<11} coverage {per_store.mean():.3f} +- {se:.3f}   width {width:.3f}",
                  flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
