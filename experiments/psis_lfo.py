"""PSIS-LFO against refitting every prefix, on simulated tournament stores (GeoffChurch/epistemetry#20's "done when";
docs/superpowers/specs/2026-11-09-psis-lfo.md, "Decided in the build").

A store is `tests.pairwise_sim.tournament_store`'s: a base of tournaments and one held-out tournament, each over its
own items, so every held-out call names items no fit of the base has seen. Two shapes:

- `seen`: the held-out tournament is judged by the instruments that judged the base;
- `new`: by one instrument the base never saw, a new slot of a judge it did (`pooled_by("judge", ...)`).

For each store, `forecasts` under `AboveKHat(threshold)` and under `Always()`, every fit `sample_gated`'s at the stated
sampling and `tests.pairwise_sim.GATE`, so a store with a prefix fit that does not mix raises `NotMixed` and is
reported as left out. Reported per store and pooled per shape: the share of calls refitted (the first call's fit
included), the largest and mean absolute gap in p, the total log-loss of each and their gap, and wall time.

    PYTHONPATH=. .venv/bin/python experiments/psis_lfo.py --shapes seen new --seeds 0 1 2 3 --threshold 0.7 \\
        --tournaments 6 --items 6 --calls 30 --chains 4 --warmup 1000 --draws 1000
"""
from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from functools import partial
from typing import NamedTuple

import numpy as np

from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.lfo import AboveKHat, Always, Forecast, Refit, forecasts
from epistemetry.ratings.pairwise import Comparison
from epistemetry.ratings.posterior import NotMixed, Posterior, sample_gated
from tests.pairwise_sim import GATE, PRIORS, Tournaments, tournament_store

#: The base's four instruments' judges, two slots each.
BASE_JUDGES = ("j0", "j0", "j1", "j1")
#: Each shape's held-out tournament: the instruments that judge it, and the judges of those the base does not hold.
SHAPES: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {"seen": ((0, 1, 2, 3), ()), "new": ((4,), ("j0",))}


class Row(NamedTuple):
    shape: str
    seed: int
    calls: int
    refits: int
    largest_gap: float
    mean_gap: float
    log_loss_exact: float
    log_loss_approximate: float
    seconds_exact: float
    seconds_approximate: float


def store(shape: str, seed: int, *, tournaments: int, items: int, calls: int) -> Tournaments:
    held_out, new_judges = SHAPES[shape]
    return tournament_store(seed, tournaments=tournaments, items=items, calls=calls,
                            judges=(*BASE_JUDGES, *new_judges), base_instruments=(0, 1, 2, 3),
                            held_out_instruments=held_out, quality_spread=1.0, judge_sd=0.5, deviation_spread=0.3,
                            instrument_spread=0.3)


def log_loss(made: Sequence[Forecast]) -> float:
    judged = [(f.p, f.comparison.first_won) for f in made if isinstance(f.comparison, Comparison)]
    return -sum(math.log(p if won == 1.0 else 1.0 - p) for p, won in judged)


def timed(t: Tournaments, sampling: Sampling, refit: Refit) -> tuple[tuple[Forecast, ...], float]:
    fit = partial(sample_gated, sampling=sampling, priors=PRIORS, gate=GATE, check=Posterior.diagnostics)
    start = time.perf_counter()
    made = forecasts(t.data, t.held_out, fit=fit, refit=refit)
    return made, time.perf_counter() - start


def measure(shape: str, seed: int, *, sampling: Sampling, threshold: float, tournaments: int, items: int,
            calls: int) -> Row:
    t = store(shape, seed, tournaments=tournaments, items=items, calls=calls)
    exact, seconds_exact = timed(t, sampling, Always())
    approximate, seconds_approximate = timed(t, sampling, AboveKHat(threshold=threshold))
    gaps = np.abs([a.p - e.p for a, e in zip(approximate, exact, strict=True)])
    return Row(shape=shape, seed=seed, calls=len(exact), refits=sum(f.refitted for f in approximate),
               largest_gap=float(gaps.max()), mean_gap=float(gaps.mean()), log_loss_exact=log_loss(exact),
               log_loss_approximate=log_loss(approximate), seconds_exact=seconds_exact,
               seconds_approximate=seconds_approximate)


def line(label: str, rows: Sequence[Row]) -> str:
    calls, refits = sum(r.calls for r in rows), sum(r.refits for r in rows)
    exact, approximate = sum(r.log_loss_exact for r in rows), sum(r.log_loss_approximate for r in rows)
    mean_gap = sum(r.mean_gap * r.calls for r in rows) / calls
    return (f"| {label} | {calls} | {refits} ({refits / calls:.2f}) | {max(r.largest_gap for r in rows):.4f} | "
            f"{mean_gap:.4f} | {exact:.3f} | {approximate:.3f} | {approximate - exact:+.3f} | "
            f"{sum(r.seconds_exact for r in rows):.0f} | {sum(r.seconds_approximate for r in rows):.0f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shapes", nargs="+", choices=sorted(SHAPES), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--tournaments", type=int, required=True, help="the held-out one included")
    parser.add_argument("--items", type=int, required=True, help="per tournament")
    parser.add_argument("--calls", type=int, required=True, help="per tournament")
    parser.add_argument("--chains", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--draws", type=int, required=True)
    args = parser.parse_args()
    sampling = Sampling(chains=args.chains, warmup=args.warmup, draws=args.draws, target_accept=0.9, max_depth=10,
                        parametrization=NonCentered())
    print("| store | calls | refitted (share) | largest gap in p | mean gap in p | log-loss, exact | approximate | "
          "gap | s, exact | s, approximate |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for shape in args.shapes:
        rows: list[Row] = []
        for seed in args.seeds:
            try:
                rows.append(measure(shape, seed, sampling=sampling, threshold=args.threshold,
                                    tournaments=args.tournaments, items=args.items, calls=args.calls))
            except NotMixed as e:
                print(f"| {shape}, seed {seed} | left out: {e} |", flush=True)
                continue
            print(line(f"{shape}, seed {seed}", rows[-1:]), flush=True)
        if rows:
            print(line(f"**{shape}, pooled**", rows), flush=True)


if __name__ == "__main__":
    main()
