"""Coverage of `kernelcore.pairwise`'s percentile intervals on simulated stores, most of them too
sparse to determine the quality spread, three ways:

- **none**: the quality spread estimated with no prior and plugged in, as at kernelcore 7290493
  (the prior's term subtracted back out of the objective);
- **plug-in**: the Gamma(2, rate 1 / QUALITY_SPREAD_MODE) prior, the most plausible spread
  plugged in (`PLUG_IN`);
- **integrated**: the prior, and the intervals integrated over the spread (`INTEGRATED`).

A store is one instrument's comparisons of `n_item` items drawn by `tests/pairwise_sim.py`, and
the truth is `true_percentiles`: both presentation orders averaged, the order advantage in.
Coverage is clustered by store, since a misjudged spread moves every interval of a store
together, so its standard error is nearer sqrt(p(1-p)/stores) than the count of intervals
suggests.

Run from the repository root, `python experiments/quality_spread_coverage.py [stores]`. The
numbers are recorded in `kernelcore/pairwise.py`'s docstring.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kernelcore.pairwise as P  # noqa: E402
from tests.pairwise_sim import data_of, simulate, true_percentiles  # noqa: E402

WITH_PRIOR = P._penalized_ml


def _no_prior(d: P.Design, h: P._Hyper, th: np.ndarray, quality_spread: float,
              spreads: np.ndarray) -> tuple[float, np.ndarray]:
    """The objective with the quality spread's prior taken back out."""
    f, g = WITH_PRIOR(d, h, th, quality_spread, spreads)
    g = g.copy()
    g[0] += 1.0 - quality_spread / P.QUALITY_SPREAD_MODE
    return f + math.log(quality_spread) - quality_spread / P.QUALITY_SPREAD_MODE, g


#: (label, items, order advantage, comparisons, true quality spread)
REGIMES = (
    ("sparse", 8, 1.0, 12, 1.0),
    ("a strong order advantage", 8, 2.5, 30, 1.0),
    ("a small true spread", 8, 0.5, 30, 0.3),
    ("a large true spread", 12, 0.5, 60, 2.0),
    ("a determined spread", 20, 0.5, 200, 1.0),
)


def main(stores: int) -> None:
    ways = (("none", _no_prior, P.PLUG_IN), ("plug-in", WITH_PRIOR, P.PLUG_IN),
            ("integrated", WITH_PRIOR, P.INTEGRATED))
    for label, n_item, order, n, spread in REGIMES:
        start = time.time()
        rng = np.random.default_rng(11)
        hits: dict[str, list[bool]] = {way: [] for way, _, _ in ways}
        widths: dict[str, list[float]] = {way: [] for way, _, _ in ways}
        for _ in range(stores):
            cs, truth = simulate(rng, n_item, ((order, 0.0, 9),), n, sq=spread)
            data = data_of(cs, n_item, 1)
            for way, objective, grid in ways:
                P._penalized_ml = objective
                f = P.fit(data, grid)
                P._penalized_ml = WITH_PRIOR
                est = f.percentiles(0)
                tru = true_percentiles(truth, 0, [data.items.index(t) for t in est])
                for t, e in est.items():
                    hits[way].append(e.lo <= tru[data.items.index(t)] <= e.hi)
                    widths[way].append(e.hi - e.lo)
        print(f"{label} ({n_item} items, order advantage {order}, {n} comparisons, true spread "
              f"{spread}; {stores} stores; {time.time() - start:.0f} s)")
        for way in hits:
            print(f"    {way:10s} coverage {np.mean(hits[way]):.3f}   mean width {np.mean(widths[way]):.3f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
