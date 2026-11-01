"""Memory and time of valuing a statement's menu under each exact representation of one linear-Gaussian model
(docs/superpowers/specs/2026-11-01-joint-scheduling.md, step 2): p latents, m candidates each loading on them with an
independent error, q decision functionals over the latents, nothing taken yet.

- `factored`: `FactoredGaussian`, the latent belief and the loadings (m x p + p^2).
- `dense-latent`: `LinearGaussian` over the latents, `rows` the loadings and an m x m (diagonal) noise covariance.
- `dense-joint`: `LinearGaussian` over the joint predictive of the m candidates and the q decisions, one
  (m + q) x (m + q) covariance: the "m x m block" a statement first carried.

For each: the belief's bytes, the time to build it (its checks included), the time to value every candidate once
(`kg_star`'s menu: one revision and one Monte Carlo value each) and its peak traced allocation, and the time to
condition on one candidate (`believe`). Valuing is timed on a sample of candidates and scaled to m where the whole menu
would take longer than `--budget` seconds; the table says which.

    OMP_NUM_THREADS=8 .venv/bin/python experiments/statement_representations.py --m 2000 10000 --p 300 --q 5 \\
        --outer 200 --inner 50 --blocks 10 --budget 120
"""
from __future__ import annotations

import argparse
import copy
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np

from epistemetry.design.decide import BestArm, value
from epistemetry.stats.belief import FactoredGaussian, LinearGaussian


@dataclass(frozen=True, kw_only=True)
class Row:
    representation: str
    m: int
    mib: float
    build_s: float
    value_s: float
    sampled: int
    peak_mib: float
    believe_s: float


def _model(*, m: int, p: int, q: int, seed: int) -> tuple[FactoredGaussian, np.ndarray]:
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(p, p)) / np.sqrt(p)
    fac = FactoredGaussian(mean=rng.normal(size=p), cov=L @ L.T + 0.1 * np.eye(p),
                           loadings=rng.normal(size=(m, p)) / np.sqrt(p), noise=rng.uniform(0.1, 1.0, size=m),
                           present=np.zeros(m, dtype=bool))
    return fac, rng.normal(size=(q, p))


def _dense_latent(fac: FactoredGaussian) -> LinearGaussian:
    m = len(fac.noise)
    return LinearGaussian(prior_mean=fac.mean, prior_cov=fac.cov, rows=fac.loadings, values=np.full(m, np.nan),
                          noise_cov=np.diag(fac.noise), present=np.zeros(m, dtype=bool), predecessor=np.full(m, -1))


def _dense_joint(fac: FactoredGaussian, F: np.ndarray) -> tuple[LinearGaussian, np.ndarray]:
    m, q = len(fac.noise), len(F)
    W = np.vstack([fac.loadings, F])
    cov = W @ fac.cov @ W.T
    cov[np.arange(m), np.arange(m)] += fac.noise
    return LinearGaussian(prior_mean=W @ fac.mean, prior_cov=(cov + cov.T) / 2, rows=np.eye(m, m + q),
                          values=np.full(m, np.nan), noise_cov=np.zeros((m, m)), present=np.zeros(m, dtype=bool),
                          predecessor=np.full(m, -1)), np.eye(q, m + q, k=m)


def _bytes(belief: FactoredGaussian | LinearGaussian) -> int:
    """Every array field's bytes (the fields are read off the class: no name is assumed)."""
    return sum(getattr(belief, f.name).nbytes for f in fields(belief))


def _measure(name: str, build: Callable[[], FactoredGaussian | LinearGaussian], *, m: int, functionals: np.ndarray, outer: int, inner: int, blocks: int,
             budget: float) -> Row:
    t = time.perf_counter()
    belief = build()
    build_s = time.perf_counter() - t
    rng = np.random.default_rng(0)
    target = BestArm()

    def one(j: int) -> float:
        take = np.arange(m) == j
        return value(target, belief.revise(take, functionals).draws(copy.deepcopy(rng), outer=outer, inner=inner),
                     blocks=blocks).value

    t = time.perf_counter()
    one(0)
    first = time.perf_counter() - t
    sampled = m if first * m <= budget else max(3, int(budget / max(first, 1e-9) / 10))
    tracemalloc.start()
    t = time.perf_counter()
    for j in range(sampled):
        one(j)
    elapsed = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    t = time.perf_counter()
    belief.believe(np.arange(m) == 1)
    believe_s = time.perf_counter() - t
    return Row(representation=name, m=m, mib=_bytes(belief) / 2**20, build_s=build_s, value_s=elapsed * m / sampled,
               sampled=sampled, peak_mib=peak / 2**20, believe_s=believe_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--m", type=int, nargs="+", required=True)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--outer", type=int, required=True)
    ap.add_argument("--inner", type=int, required=True)
    ap.add_argument("--blocks", type=int, required=True)
    ap.add_argument("--budget", type=float, required=True, help="seconds a whole menu may take before it is sampled")
    args = ap.parse_args()
    print("| representation | m | belief MiB | build s | value menu s | candidates timed | peak traced MiB | "
          "believe one s |")
    print("|---|---|---|---|---|---|---|---|")
    for m in args.m:
        fac, F = _model(m=m, p=args.p, q=args.q, seed=m)
        mc = dict(outer=args.outer, inner=args.inner, blocks=args.blocks, budget=args.budget)
        rows = [_measure("factored", lambda: FactoredGaussian(mean=fac.mean, cov=fac.cov, loadings=fac.loadings,
                                                              noise=fac.noise, present=fac.present),
                         m=m, functionals=F, **mc),  # type: ignore[arg-type]
                _measure("dense-latent", lambda: _dense_latent(fac), m=m, functionals=F, **mc),  # type: ignore[arg-type]
                _measure("dense-joint", lambda: _dense_joint(fac, F)[0], m=m,
                         functionals=np.eye(args.q, m + args.q, k=m), **mc)]  # type: ignore[arg-type]
        for r in rows:
            print(f"| {r.representation} | {r.m} | {r.mib:.1f} | {r.build_s:.3f} | {r.value_s:.2f} | "
                  f"{r.sampled}{'' if r.sampled == m else ' (scaled)'} | {r.peak_mib:.1f} | {r.believe_s:.3f} |",
                  flush=True)


if __name__ == "__main__":
    main()
