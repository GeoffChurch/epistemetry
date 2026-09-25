"""Coverage of `kernelcore.pairwise`'s percentile intervals on simulated stores, most of them too
sparse to determine the quality spread, three ways:

- **none**: the quality spread estimated with no prior, as at kernelcore 7290493 (the prior's
  term subtracted back out of the objective);
- **prior**: the code as it is, with a Gamma(2, rate 1 / QUALITY_SPREAD_MODE) prior;
- **integrated**: the prior, and each interval integrated over the quality spread on a grid in
  its log, weighted by the penalized Laplace marginal likelihood. kernelcore does not do this;
  it is measured here as the alternative.

A store is one instrument's comparisons of `n_item` items drawn by `tests/pairwise_sim.py`, and
the truth is `true_percentiles`: both presentation orders averaged, the order advantage in.
Coverage is clustered by store, since a misjudged spread moves every interval of a store
together, so its standard error is nearer sqrt(p(1-p)/stores) than the count of intervals
suggests.

Run from the repository root, `python experiments/quality_spread_coverage.py [stores]
[integrated stores]`. The numbers are recorded in `kernelcore/pairwise.py`'s docstring.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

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


def _integrated(f: P.PairwiseFit[str, str], rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    """Each item's interval from the mixture over a grid of quality spreads: per node, the
    delta method's normal on the logit scale; weights from the penalized marginal likelihood,
    times the log scale's Jacobian."""
    d = f.design
    counts = np.array([np.bincount(o, minlength=d.n_inst) for (_, _, o) in d.blocks()])
    h = P._Hyper(counts, counts > 0)
    xs = np.linspace(math.log(0.01), math.log(8.0), 36)
    log_weight, nodes = [], []
    th = f.theta
    for x in xs:
        s = math.exp(x)
        prec = d.precision(s, f.spreads)
        th = P.fit_map(d, prec, th)
        value, _ = WITH_PRIOR(d, h, th, s, f.spreads)
        log_weight.append(-value + x)
        node = P.PairwiseFit(f.data, d, th, s, f.spreads, P.Curvature.of(d, d.hessian(th, prec)), 0)
        nodes.append(node.percentiles(0))
    w = np.exp(np.array(log_weight) - max(log_weight))
    w /= w.sum()
    out = {}
    for item in nodes[0]:
        mu = np.array([logit(n[item].value) for n in nodes])
        sd = np.array([(logit(n[item].hi) - logit(n[item].lo)) / (2 * P.Z95) for n in nodes])
        k = rng.choice(len(w), 20000, p=w)
        draws = expit(rng.normal(mu[k], sd[k]))
        out[item] = (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)))
    return out


#: (label, items, order advantage, comparisons, true quality spread)
REGIMES = (
    ("sparse", 8, 1.0, 12, 1.0),
    ("a strong order advantage", 8, 2.5, 30, 1.0),
    ("a small true spread", 8, 0.5, 30, 0.3),
    ("a large true spread", 12, 0.5, 60, 2.0),
    ("a determined spread", 20, 0.5, 200, 1.0),
)


def main(stores: int, integrated_stores: int) -> None:
    for label, n_item, order, n, spread in REGIMES:
        start = time.time()
        rng = np.random.default_rng(11)
        mixing = np.random.default_rng(12)
        hits: dict[str, list[bool]] = {"none": [], "prior": [], "integrated": []}
        widths: dict[str, list[float]] = {"none": [], "prior": [], "integrated": []}
        for store in range(stores):
            cs, truth = simulate(rng, n_item, ((order, 0.0, 9),), n, sq=spread)
            data = data_of(cs, n_item, 1)
            for way, objective in (("none", _no_prior), ("prior", WITH_PRIOR)):
                P._penalized_ml = objective
                f = P.fit(data)
                P._penalized_ml = WITH_PRIOR
                est = f.percentiles(0)
                tru = true_percentiles(truth, 0, [data.items.index(t) for t in est])
                for t, e in est.items():
                    hits[way].append(e.lo <= tru[data.items.index(t)] <= e.hi)
                    widths[way].append(e.hi - e.lo)
                if way == "prior" and store < integrated_stores:
                    for t, (lo, hi) in _integrated(f, mixing).items():
                        hits["integrated"].append(lo <= tru[data.items.index(t)] <= hi)
                        widths["integrated"].append(hi - lo)
        print(f"{label} ({n_item} items, order advantage {order}, {n} comparisons, true spread "
              f"{spread}; {stores} stores, {integrated_stores} integrated; {time.time() - start:.0f} s)")
        for way in hits:
            print(f"    {way:10s} coverage {np.mean(hits[way]):.3f}   mean width {np.mean(widths[way]):.3f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200, int(sys.argv[2]) if len(sys.argv) > 2 else 60)
