"""epistemetry's NUTS Strategy over the general model against CmdStan's posterior of the same Bradley-Terry model,
stated independently in `tests/data/stan_bradley_terry/model.stan` and sampled offline by its `make.py` (step 3's plan,
D9): every quantity's posterior mean within 4 combined Monte Carlo standard errors of Stan's. At 4 SE, two-sided, a
quantity exceeds by chance with probability 6.3e-5, and there are 28. Under every parametrization
(docs/superpowers/specs/2026-11-09-partial-centring.md §5): each samples the same posterior."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from epistemetry.models.laplace import LatentModel
from epistemetry.models.posterior import Draws, Parametrization, Sampling, sample
from epistemetry.ratings import pairwise
from epistemetry.stats.diagnostics import bulk_effective_sample_size
from tests.bradley_terry_toy import PRIORS, model_over
from tests.pairwise_sim import PARAMETRIZATIONS

HERE = Path(__file__).parent / "data" / "stan_bradley_terry"
MAX_GAP_SES = 4.0


def _store() -> pairwise.ComparisonData[str, str]:
    store = json.loads((HERE / "data.json").read_text())
    f = store["factor"]
    assert store["comparison_fields"] == list(pairwise.Comparison._fields)
    return pairwise.ComparisonData.of(
        store["items"], store["instruments"], [pairwise.Comparison(*c) for c in store["comparisons"]],
        pairwise.Decomposition.categorical((f["name"],), [{f["name"]: f["levels"][k]} for k in f["level_of"]]),
        instrument_decomposition=pairwise.InstrumentDecomposition.independent(len(store["instruments"])))


def _summary(draws: np.ndarray) -> tuple[float, float]:
    ess = float(bulk_effective_sample_size(draws[..., None])[0])
    return float(draws.mean()), float(draws.std(ddof=1) / math.sqrt(ess))


class Fit(NamedTuple):
    data: pairwise.ComparisonData[str, str]
    model: LatentModel
    sampling: Sampling
    draws: Draws


@pytest.fixture(scope="module")
def fit(request: pytest.FixtureRequest) -> Fit:
    """The fixture's posterior sampled under the parametrization named by the test's parameter."""
    data = _store()
    model = model_over(data)
    p: Parametrization = PARAMETRIZATIONS[request.param]
    sampling = Sampling(chains=4, warmup=1000, draws=2000, target_accept=0.95, max_depth=10, parametrization=p)
    draws = sample(model, sampling=sampling, seed=np.random.SeedSequence(20261104), parallel=True)
    return Fit(data, model, sampling, draws)


#: `FromWarmup` reads the curvature over warmup's draws, where the instruments' spreads are larger than at the mode,
#: so it gives their effects weights of 0.06 to 0.26 (`FromMode` and `Marginal` about 1e-6) while those spreads reach
#: 0.003 at their 1% quantile: a partly centred funnel, 3 divergent transitions in 8000 at 0.95 (the spec's
#: "Decided in the build").
FUNNEL = pytest.mark.xfail(strict=True, reason="FromWarmup partly centres the instruments' near-zero spreads")


@pytest.mark.slow
@pytest.mark.parametrize("fit", [pytest.param(name, marks=FUNNEL) if name == "from_warmup" else name
                                 for name in sorted(PARAMETRIZATIONS)], indirect=True)
def test_nuts_does_not_diverge(fit: Fit) -> None:
    assert fit.draws.divergences == 0


@pytest.mark.slow
@pytest.mark.parametrize("fit", sorted(PARAMETRIZATIONS), indirect=True)
def test_nuts_agrees_with_stan(fit: Fit) -> None:
    data, model, sampling, draws = fit.data, fit.model, fit.sampling, fit.draws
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
