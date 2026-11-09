"""Simulation-based calibration of the posterior: stores drawn from the model's own prior, each
fitted, and the true percentile read against its posterior. If the sampler and the model agree,
the truth is one more draw from the posterior, so its rank among the draws is uniform and a 95%
interval covers it 95% of the time. A gradient that is right and a sampler that mixes can still
disagree about what a comparison means; this is the test that catches that.

The factor model's test does the same for a contrast between two levels of a factor, on stores
drawn from its prior: the total spread, its division by the shares prior, the level effects.

Run with `KC_PYTEST -m slow tests/test_posterior_calibration.py`: a few minutes.
"""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.models.posterior import NonCentered, Sampling
from tests.pairwise_sim import (
    PENALIZED_COMPLEXITY,
    data_of,
    sampled,
    simulate_factors_from_prior,
    simulate_from_prior,
    true_percentiles,
)

N_STORES, N_ITEM, N_INST, N_COMPARISONS, BINS = 40, 8, 2, 130, 5
F_STORES, F_ITEM, F_INST, F_COMPARISONS, F_LEVELS = 60, 8, 1, 120, (2, 3)


@pytest.mark.slow
def test_percentile_intervals_are_calibrated_over_stores_drawn_from_the_prior() -> None:
    rng = np.random.default_rng(20260928)
    hits = 0
    ranks: list[float] = []
    for _ in range(N_STORES):
        comparisons, truth = simulate_from_prior(rng, N_ITEM, N_INST, N_COMPARISONS, spreads=PENALIZED_COMPLEXITY)
        post = sampled(data_of(comparisons, N_ITEM, N_INST), Sampling(chains=2, warmup=300, draws=300,
                                                                      target_accept=0.9, max_depth=10,
                                                                          parametrization=NonCentered()))
        for s in range(N_INST):
            if len(post.rated(s)) < 2:
                continue
            items, draws = post.percentile_draws(s)
            true = true_percentiles(truth, s, [int(t[len("item"):]) for t in items])
            for j, t in enumerate(items):
                x = true[int(t[len("item"):])]
                lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
                hits += int(lo <= x <= hi)
                ranks.append(float(np.mean(draws[:, j] < x)))
    n = len(ranks)
    print(f"percentile coverage {hits}/{n} = {hits / n:.3f}")
    assert n > 300
    assert 0.90 < hits / n < 0.99, hits / n
    share = np.histogram(ranks, bins=BINS, range=(0.0, 1.0))[0] / n * BINS
    assert bool(np.all((share > 0.6) & (share < 1.4))), share.tolist()


@pytest.mark.slow
def test_factor_contrasts_are_calibrated_over_stores_drawn_from_the_prior() -> None:
    rng = np.random.default_rng(20260930)
    hits = 0
    for _ in range(F_STORES):
        data, truth = simulate_factors_from_prior(rng, F_ITEM, F_INST, F_COMPARISONS, F_LEVELS,
                                                  spreads=PENALIZED_COMPLEXITY)
        post = sampled(data, Sampling(chains=2, warmup=300, draws=300, target_accept=0.9, max_depth=10,
                                      parametrization=NonCentered()))
        _, e = post.effect_draws(tuple(f.name for f in data.decomposition.factors)[0])
        lo, hi = np.percentile(e[:, 0] - e[:, 1], [2.5, 97.5])
        hits += int(lo <= truth.beta[0][0] - truth.beta[0][1] <= hi)
    print(f"factor contrast coverage {hits}/{F_STORES} = {hits / F_STORES:.3f}")
    assert 0.88 < hits / F_STORES < 0.99, hits / F_STORES
