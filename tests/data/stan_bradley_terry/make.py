"""Make the Stan reference beside this file (step 3's plan, D9): a simulated Bradley-Terry store (`data.json`) and
CmdStan's posterior summaries of it under `model.stan` (`summaries.json`), which `tests/test_models_stan_reference.py`
checks epistemetry's NUTS Strategy against. Offline and once; no test runs Stan.

    uv run --with cmdstanpy python tests/data/stan_bradley_terry/make.py

CmdStan itself is found where cmdstanpy looks (`~/.cmdstan`). Each summary is a quantity's posterior mean and its Monte
Carlo standard error, sd / sqrt(bulk ESS) by `epistemetry.stats.diagnostics`, so the two samplers' errors are read the
same way.
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import cmdstanpy
import numpy as np
from scipy.special import expit

from epistemetry.ratings import pairwise
from epistemetry.stats.diagnostics import bulk_effective_sample_size
from epistemetry.stats.priors import PC_RATE

HERE = Path(__file__).parent
#: The priors' constants `tests/bradley_terry_toy.py` states `PRIORS` at, which the test samples under: read from the
#: same record, so the two cannot drift apart.
CONSTANTS = json.loads((HERE.parent / "pairwise_reference" / "reference.json").read_text())["provenance"]["constants"]
SEED = 20261104
N_ITEM, N_INST, N_COMPARISONS = 8, 2, 160
TOPICS = ("algebra", "geometry", "logic")
CHAINS, WARMUP, DRAWS = 4, 2000, 4000


#: A stored comparison's row, in this order: the JSON stores hold rows, and name the order they were written in.
COMPARISON_FIELDS = ("instrument", "first", "second", "first_won", "first_affine", "second_affine")


def comparison(row: Sequence[float]) -> pairwise.Comparison:
    """A stored row as a `Comparison`, each value under its name."""
    instrument, first, second, first_won, first_affine, second_affine = row
    return pairwise.Comparison(instrument=int(instrument), first=int(first), second=int(second), first_won=first_won,
                               first_affine=first_affine, second_affine=second_affine)


def simulate() -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    level = [int(k) for k in rng.integers(len(TOPICS), size=N_ITEM)]
    level[:len(TOPICS)] = range(len(TOPICS))                       # every topic held
    quality = 0.8 * rng.standard_normal(N_ITEM) + 0.6 * rng.standard_normal(len(TOPICS))[level]
    advantage = 0.3 * rng.standard_normal(N_INST)
    affine = rng.integers(2, size=(N_ITEM, N_INST)).astype(float)
    comparisons = []
    for _ in range(N_COMPARISONS):
        a, b = (int(x) for x in rng.choice(N_ITEM, size=2, replace=False))
        s = int(rng.integers(N_INST))
        won = float(rng.random() < expit(quality[a] - quality[b] + advantage[s]))
        comparisons.append([s, a, b, won, float(affine[a, s]), float(affine[b, s])])
    return {"items": [f"t{t}" for t in range(N_ITEM)], "instruments": [f"k{s}" for s in range(N_INST)],
            "factor": {"name": "topic", "levels": list(TOPICS), "level_of": level},
            "comparison_fields": list(COMPARISON_FIELDS),
            "comparisons": sorted(comparisons)}


def stan_data(store: dict[str, object]) -> dict[str, object]:
    cs = [comparison(c) for c in store["comparisons"]]             # type: ignore[union-attr]
    level = store["factor"]["level_of"]                            # type: ignore[index]
    cells = {k: i + 1 for i, k in enumerate(sorted({(t, c.instrument) for c in cs for t in (c.first, c.second)}))}
    pairs = {k: i + 1 for i, k in enumerate(sorted({(min(c.first, c.second), max(c.first, c.second), c.instrument)
                                                   for c in cs}))}
    return {"N": len(cs), "T": N_ITEM, "S": N_INST, "L": len(TOPICS), "U": len(cells), "P": len(pairs),
            "level": [k + 1 for k in level], "first": [c.first + 1 for c in cs], "second": [c.second + 1 for c in cs],
            "inst": [c.instrument + 1 for c in cs],
            "cell_first": [cells[(c.first, c.instrument)] for c in cs],
            "cell_second": [cells[(c.second, c.instrument)] for c in cs],
            "pair": [pairs[(min(c.first, c.second), max(c.first, c.second), c.instrument)] for c in cs],
            "orientation": [1.0 if c.first < c.second else -1.0 for c in cs],
            "affinity": [c.first_affine - c.second_affine for c in cs], "y": [int(c.first_won) for c in cs],
            "pc_rate": float(PC_RATE), "bias_sd": float(CONSTANTS["BIAS_SD"]),
            "mode": float(CONSTANTS["QUALITY_SPREAD_MODE"])}


def summary(draws: np.ndarray) -> dict[str, float]:
    """`draws` (chains, draws): the mean and its Monte Carlo standard error."""
    ess = float(bulk_effective_sample_size(draws[..., None])[0])
    return {"mean": float(draws.mean()), "sd": float(draws.std(ddof=1)),
            "mcse": float(draws.std(ddof=1) / math.sqrt(ess)), "ess": ess}


def main() -> None:
    store = simulate()
    (HERE / "data.json").write_text(json.dumps(store, indent=1) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        stan_file = Path(tmp) / "model.stan"                       # compiled there, so no executable lands here
        stan_file.write_text((HERE / "model.stan").read_text())
        model = cmdstanpy.CmdStanModel(stan_file=str(stan_file))
        t0 = time.monotonic()
        fit = model.sample(data=stan_data(store), chains=CHAINS, iter_warmup=WARMUP, iter_sampling=DRAWS,
                           adapt_delta=0.95, seed=SEED, output_dir=tmp, show_progress=False)
        seconds = time.monotonic() - t0

        # `stan_variable` concatenates the chains in order, so (chains * draws, ...) reshapes to (chains, draws, ...).
        quantities: dict[str, np.ndarray] = {}
        q = fit.stan_variable("q").reshape(CHAINS, DRAWS, -1)
        for t in range(N_ITEM):
            quantities[f"quality[t{t}]"] = q[:, :, t]
        for name, key in (("W", "total"), ("residual", "spread[residual]"), ("factor", "spread[beta[topic]]")):
            quantities[key] = fit.stan_variable(name).reshape(CHAINS, DRAWS)
        for term in "uvwz":
            sig = fit.stan_variable(f"sig_{term}").reshape(CHAINS, DRAWS, N_INST)
            for s in range(N_INST):
                quantities[f"spread[{term}[{s}]]"] = sig[:, :, s]
        for name in ("alpha", "gamma"):
            x = fit.stan_variable(name).reshape(CHAINS, DRAWS, N_INST)
            for s in range(N_INST):
                quantities[f"{name}[{s}]"] = x[:, :, s]
        diverging = int(np.sum(fit.method_variables()["divergent__"]))
        r_hat = float(fit.summary()["R_hat"].max())
    out = {"provenance": {"cmdstan": cmdstanpy.cmdstan_version(), "seed": SEED, "chains": CHAINS, "warmup": WARMUP,
                          "draws": DRAWS, "adapt_delta": 0.95, "seconds": seconds, "divergences": diverging,
                          "r_hat_max": r_hat, "made": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
           "summaries": {k: summary(v) for k, v in quantities.items()}}
    (HERE / "summaries.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["provenance"]))


if __name__ == "__main__":
    main()
