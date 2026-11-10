"""epistemetry's NUTS Strategy over the general model against CmdStan's posterior of the same Bradley-Terry model,
stated independently in `tests/data/stan_bradley_terry/model.stan` and sampled offline by its `make.py` (step 3's plan,
D9): every quantity's posterior mean within 4 combined Monte Carlo standard errors of Stan's. At 4 SE, two-sided, a
quantity exceeds by chance with probability 6.3e-5, and there are 28. Under every parametrization
(docs/superpowers/specs/2026-11-09-partial-centring.md §5): each samples the same posterior."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from epistemetry.models.posterior import Parametrization, Sampling, sample
from epistemetry.ratings import pairwise
from epistemetry.stats.diagnostics import bulk_effective_sample_size
from tests.bradley_terry_toy import COMPARISON_FIELDS, PRIORS, comparison, model_over
from tests.pairwise_sim import PARAMETRIZATIONS

HERE = Path(__file__).parent / "data" / "stan_bradley_terry"
MAX_GAP_SES = 4.0


def _store() -> pairwise.ComparisonData[str, str]:
    store = json.loads((HERE / "data.json").read_text())
    f = store["factor"]
    assert store["comparison_fields"] == list(COMPARISON_FIELDS)
    return pairwise.ComparisonData.of(
        store["items"], store["instruments"], [comparison(c) for c in store["comparisons"]],
        pairwise.Decomposition.categorical((f["name"],), [{f["name"]: f["levels"][k]} for k in f["level_of"]]),
        instrument_decomposition=pairwise.InstrumentDecomposition.independent(len(store["instruments"])))


def _summary(draws: np.ndarray) -> tuple[float, float]:
    ess = float(bulk_effective_sample_size(draws[..., None])[0])
    return float(draws.mean()), float(draws.std(ddof=1) / math.sqrt(ess))


@pytest.mark.slow
@pytest.mark.parametrize("parametrization", sorted(PARAMETRIZATIONS))
def test_nuts_agrees_with_stan(parametrization: str) -> None:
    data = _store()
    model = model_over(data)
    p: Parametrization = PARAMETRIZATIONS[parametrization]
    sampling = Sampling(chains=4, warmup=1000, draws=2000, target_accept=0.95, max_depth=10, parametrization=p)
    draws = sample(model, sampling=sampling, seed=np.random.SeedSequence(20261104), parallel=True)
    assert draws.divergences == 0
    shape = (sampling.chains, sampling.draws)
    spreads = draws.spreads().reshape(*shape, -1)
    effects = draws.effects().reshape(*shape, -1)
    mine: dict[str, np.ndarray] = {}
    for k, name in enumerate(model.spreads):
        mine[f"spread[{name}]"] = spreads[..., k]
    mine["total"] = np.sqrt(spreads[..., 0] ** 2 + spreads[..., 1] ** 2)
    m = pairwise.BradleyTerry.of(data, PRIORS)
    for t, item in enumerate(data.items):
        mine[f"quality[{item}]"] = np.sum([effects[..., c] for c in m.quality_columns(t)], axis=0)
    for s in range(len(data.instruments)):
        (a,), (g,) = m.alpha[s], m.gamma[s]                     # one fixed term each under `independent`
        mine[f"alpha[{s}]"], mine[f"gamma[{s}]"] = effects[..., a], effects[..., g]
    stan = json.loads((HERE / "summaries.json").read_text())["summaries"]
    assert set(mine) == set(stan)
    gaps = {}
    for name, ref in stan.items():
        mean, se = _summary(mine[name])
        gaps[name] = abs(mean - ref["mean"]) / math.hypot(se, ref["mcse"])
    assert max(gaps.values()) <= MAX_GAP_SES, sorted(gaps.items(), key=lambda kv: -kv[1])[:5]
