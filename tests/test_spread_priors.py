"""The instrument spreads' priors in the pairwise model (`ratings.pairwise.InstrumentSpreads`): the tail the
penalized-complexity rate is named for, pooled draws sharing a population, and pooling at work in a posterior. Their
densities and gradients are the treatments', checked in `tests/test_models_spread_priors.py`."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.posterior import sample
from epistemetry.ratings.pairwise import InstrumentDecomposition
from tests.pairwise_sim import PENALIZED_COMPLEXITY, POOLED, data_of, instrument_spreads_from_prior, priors_with, \
    sampled, simulate

S = 3
INSTRUMENTS = InstrumentDecomposition.independent(S)


def test_its_draws_have_the_tail_it_is_named_for() -> None:
    """P(spread > 1) = 0.05: that is what PC_RATE is."""
    rng = np.random.default_rng(0)
    d = np.stack([instrument_spreads_from_prior(rng, PENALIZED_COMPLEXITY, INSTRUMENTS) for _ in range(5000)])
    assert d.shape == (5000, 4, S)
    assert 0.04 < float(np.mean(d > 1.0)) < 0.06


def test_pooled_draws_share_a_population_and_have_its_centre() -> None:
    rng = np.random.default_rng(2)
    d = np.stack([instrument_spreads_from_prior(rng, POOLED, INSTRUMENTS) for _ in range(10000)])
    assert bool(np.all(d > 0))
    log = np.log(d[:, 0, :])
    assert abs(float(log.mean()) - math.log(0.25)) < 0.1
    assert float(np.corrcoef(log[:, 0], log[:, 1])[0, 1]) > 0.1        # a shared m
    indep = np.log(np.stack([instrument_spreads_from_prior(rng, PENALIZED_COMPLEXITY, INSTRUMENTS) for _ in range(10000)]))
    assert abs(float(np.corrcoef(indep[:, 0, 0], indep[:, 0, 1])[0, 1])) < 0.05


@pytest.mark.slow
def test_pooling_pulls_a_data_poor_instruments_offset_spread_toward_the_population() -> None:
    """Five instruments judge 8 items, about 65 comparisons each, with a true offset spread of 1.2; a sixth
    judged 12 times. Its own data say little about its offsets; the penalized-complexity prior
    says they are small; the pooled prior says they are like its peers'.

    400 comparisons and 2 chains of 200: it held on 25 of 25 redrawn stores there (and with 400 draws), 24 at 250
    and 22 at 150; the pooled fit given the penalized-complexity prior fails it 25 of 25 (2026-11-06)."""
    cs, _ = simulate(np.random.default_rng(3), 8, tuple((0.0, 0.0, 9) for _ in range(6)),
                     400, su=1.2)
    poor = [c for c in cs if c.instrument == 5][:12]
    data = data_of([c for c in cs if c.instrument != 5] + poor, 8, 6)
    s = Sampling(chains=2, warmup=200, draws=200, target_accept=0.9, max_depth=10, parametrization=NonCentered())
    pc = sampled(data, s).terms(5).spreads.quality_offset
    pooled = sample(data, sampling=s, priors=priors_with(POOLED), seed=None).terms(5).spreads.quality_offset
    assert pc is not None and pooled is not None     # six instruments: the offsets are in the model
    assert pooled.value > 1.3 * pc.value, (pooled, pc)
