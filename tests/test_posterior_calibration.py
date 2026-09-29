"""Simulation-based calibration of the posterior: stores drawn from the model's own prior, each
fitted, and the true percentile read against its posterior. If the sampler and the model agree,
the truth is one more draw from the posterior, so its rank among the draws is uniform and a 95%
interval covers it 95% of the time. A gradient that is right and a sampler that mixes can still
disagree about what a comparison means; this is the test that catches that.

Run with `KC_PYTEST -m slow tests/test_posterior_calibration.py`: about two minutes.
"""
from __future__ import annotations

import numpy as np
import pytest

from kernelcore.posterior import Sampling, sample
from tests.pairwise_sim import data_of, simulate_from_prior, true_percentiles

N_STORES, N_ITEM, N_INST, N_COMPARISONS, BINS = 40, 8, 2, 130, 5


@pytest.mark.slow
def test_percentile_intervals_are_calibrated_over_stores_drawn_from_the_prior() -> None:
    rng = np.random.default_rng(20260928)
    hits = 0
    ranks: list[float] = []
    for _ in range(N_STORES):
        comparisons, truth = simulate_from_prior(rng, N_ITEM, N_INST, N_COMPARISONS)
        post = sample(data_of(comparisons, N_ITEM, N_INST),
                      Sampling(chains=2, warmup=300, draws=300))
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
    assert n > 300
    assert 0.90 < hits / n < 0.99, hits / n
    share = np.histogram(ranks, bins=BINS, range=(0.0, 1.0))[0] / n * BINS
    assert bool(np.all((share > 0.6) & (share < 1.4))), share.tolist()
