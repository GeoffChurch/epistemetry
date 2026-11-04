"""epistemetry's NUTS Strategy over the general model against CmdStan's posterior of the same Bradley-Terry model,
stated independently in `tests/data/stan_bradley_terry/model.stan` and sampled offline by its `make.py` (step 3's plan,
D9): every quantity's posterior mean within 4 combined Monte Carlo standard errors of Stan's. At 4 SE, two-sided, a
quantity exceeds by chance with probability 6.3e-5, and there are 28."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from epistemetry.models.laplace import LatentModel
from epistemetry.models.lgm import Design
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.posterior import Sampling, sample
from epistemetry.models.spread_priors import JointDivision, PenalizedComplexity, Treatments
from epistemetry.ratings import pairwise
from epistemetry.stats.diagnostics import bulk_effective_sample_size
from epistemetry.stats.priors import PC_RATE
from tests.bradley_terry_toy import bradley_terry, observations

HERE = Path(__file__).parent / "data" / "stan_bradley_terry"
MAX_GAP_SES = 4.0


def _store() -> pairwise.ComparisonData[str, str]:
    store = json.loads((HERE / "data.json").read_text())
    f = store["factor"]
    assert store["comparison_fields"] == list(pairwise.Comparison._fields)
    return pairwise.ComparisonData.of(
        store["items"], store["instruments"], [pairwise.Comparison(*c) for c in store["comparisons"]],
        pairwise.FactorDesign(names=(f["name"],), levels=(tuple(f["levels"]),),
                              level_of=tuple((k,) for k in f["level_of"])))


def _summary(draws: np.ndarray) -> tuple[float, float]:
    ess = float(bulk_effective_sample_size(draws[..., None])[0])
    return float(draws.mean()), float(draws.std(ddof=1) / math.sqrt(ess))


@pytest.mark.slow
def test_nuts_agrees_with_stan() -> None:
    data = _store()
    n_inst = len(data.instruments)
    design = Design.of(bradley_terry(n_inst), observations(data))
    treatments = Treatments(treatments=(
        JointDivision(total="W", residual="residual", factors=("topic_sd",), total_mode=pairwise.QUALITY_SPREAD_MODE,
                      floor=pairwise.SPREAD_FLOOR, cap=pairwise.SPREAD_CAP, start_total=pairwise.QUALITY_SPREAD_START),
        PenalizedComplexity(spreads=tuple(f"{term}[{s}]" for term in "uvwz" for s in range(n_inst)), rate=PC_RATE,
                            floor=pairwise.SPREAD_FLOOR, cap=pairwise.SPREAD_CAP,
                            start_spread=pairwise.SPREAD_START)))
    model = LatentModel.of(design=design, likelihood=BernoulliContrast(y=np.array([c.first_won for c in
                                                                                 data.comparisons])),
                           treatments=treatments)
    sampling = Sampling(chains=4, warmup=1000, draws=2000, target_accept=0.95, max_depth=10)
    draws = sample(model, sampling=sampling, seed=np.random.SeedSequence(20261104), parallel=True)
    assert draws.divergences == 0
    shape = (sampling.chains, sampling.draws)
    spreads = draws.spreads().reshape(*shape, -1)
    effects = draws.effects().reshape(*shape, -1)
    mine: dict[str, np.ndarray] = {}
    for k, name in enumerate(model.spreads):
        mine[f"spread[{name}]"] = spreads[..., k]
    mine["total"] = np.sqrt(spreads[..., 0] ** 2 + spreads[..., 1] ** 2)
    eps, topic = design.factors[0], design.factors[1]
    at = {f.name: model.offsets[k] for k, f in enumerate(design.factors)}
    topic_of = {lv[0]: j for j, lv in enumerate(topic.levels)}
    labels = data.factors.levels[0]
    for j, lv in enumerate(eps.levels):
        t = int(lv[0])
        level = labels[data.factors.level_of[t][0]]
        mine[f"quality[{data.items[t]}]"] = effects[..., at["epsilon"] + j] + effects[..., at["topic"] + topic_of[level]]
    for j, label in enumerate(design.fixed.labels):
        effect, rest = label.split("[", 1)
        s = int(rest.split("=", 1)[1].split("*", 1)[0].rstrip("]"))
        mine[f"{effect}[{s}]"] = effects[..., j]
    stan = json.loads((HERE / "summaries.json").read_text())["summaries"]
    assert set(mine) == set(stan)
    gaps = {}
    for name, ref in stan.items():
        mean, se = _summary(mine[name])
        gaps[name] = abs(mean - ref["mean"]) / math.hypot(se, ref["mcse"])
    assert max(gaps.values()) <= MAX_GAP_SES, sorted(gaps.items(), key=lambda kv: -kv[1])[:5]
