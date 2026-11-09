"""The factor model sampled (a consumer's benchmark spec §5, decisions 28-36)."""
from __future__ import annotations

import itertools
from collections.abc import Mapping

import numpy as np
import pytest
from scipy.special import expit

import epistemetry.ratings.posterior as posterior
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.pairwise import RESIDUAL, Decomposition, InstrumentDecomposition, factor_spread
from epistemetry.ratings.posterior import Posterior, input_digest, sample_gated
from epistemetry.stats.diagnostics import Diagnostics, diagnose
from tests.pairwise_sim import GATE, PRIORS, factor_store, sampled

SMALL = Sampling(chains=2, warmup=400, draws=400, target_accept=0.9, max_depth=10, parametrization=NonCentered())


#: For an identity over draws: 20 draws after 50 warm-up steps move.
FEW = Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10, parametrization=NonCentered())


@pytest.fixture(scope="module", params=[False, True], ids=["two factors", "three factors"])
def factors_few(request):  # type: ignore[no-untyped-def]
    """`factor_store`'s 150 comparisons sampled for FEW draws, with and without the null third factor: what an
    identity reads, which holds for any draws. Level columns read in reverse, a's levels read out of order once a third
    factor is added, and the null factor's share read in a's place each fail one of them (fault-injected 2026-11-07;
    the last two only with three factors)."""
    data, truth = factor_store(n=150, noise=request.param)
    return data, truth, sampled(data, FEW)


def test_contrasts_cover_the_simulated_truth() -> None:
    """The factor model's recovery in the fast suite. 400 comparisons: every contrast covered on 25 of 25 redrawn
    stores (each sampled at its digest's seed), and level columns read in reverse fail it on 25 of 25 (2026-11-06)."""
    data, truth = factor_store(n=400)
    post = sampled(data, SMALL)
    for f, name in enumerate(("a", "b")):
        _, e = post.effect_draws(name)
        for i, j in itertools.combinations(range(e.shape[1]), 2):
            lo, hi = np.percentile(e[:, i] - e[:, j], [2.5, 97.5])
            assert lo <= truth.beta[f][i] - truth.beta[f][j] <= hi


def test_the_quality_is_the_residual_plus_the_level_effects(factors_few) -> None:  # type: ignore[no-untyped-def]
    data, _, post = factors_few
    rebuilt = post.residual_draws().copy()
    for name in tuple(f.name for f in data.decomposition.factors):
        labels, e = post.effect_draws(name)
        rebuilt += e[:, [labels.index(data.decomposition.levels[t].get(name, "absent")) for t in range(len(data.items))]]
    q = post.quality_draws(0, data.items) - np.column_stack([post._offset(t, 0) for t in range(len(data.items))])
    assert np.allclose(rebuilt, q)


def test_the_shares_are_the_spreads_squared_over_the_total(factors_few) -> None:  # type: ignore[no-untyped-def]
    _, _, post = factors_few
    s = post.share_draws()
    assert np.allclose(s.sum(axis=1), 1.0)
    w2 = post.total_spread_draws() ** 2
    assert np.allclose(s[:, 0] * w2, post.residual_spread_draws() ** 2)
    assert np.allclose(s[:, 1:] * w2[:, None], post.factor_spread_draws() ** 2)


@pytest.mark.slow
def test_a_null_factor_takes_little_of_the_variance() -> None:
    """Read off a fit whose chains mixed. One sampler seed in twenty left a chain stuck, diverging on 368 of its 400
    transitions with the shares inverted (R-hat 2.23); the gate refuses that fit and the retry mixes. Over 40 seeds
    the null factor's median share stayed below `a`'s by 0.18 at the least, and the retry mixed every first fit
    the gate refused. (Both measured on 1500 comparisons. On the 250 it has now it held on 25 of 25 redrawn stores,
    and at 400, 24 at 150 and 23 at 75; the null factor's share read in a's place fails it 25 of 25, 2026-11-06.)"""
    data, _ = factor_store(n=250, noise=True)
    post = sample_gated(data, sampling=SMALL, priors=PRIORS, gate=GATE, check=Posterior.diagnostics)
    s = post.share_draws()
    names = tuple(f.name for f in data.decomposition.factors)
    assert np.median(s[:, 1 + names.index("noise")]) < np.median(s[:, 1 + names.index("a")])


@pytest.mark.slow
def test_adding_a_null_factor_leaves_the_other_contrasts() -> None:
    """Recording one more attribute divides the same total more finely: the other factors'
    contrasts keep their means (each moved at most 0.037 over stores 0 and 2), but their 95%
    intervals WIDEN, so the widths are measured here and not asserted.

    Measured at 4 chains x 2000 draws on `factor_store` 0 and 2, where re-seeding the same
    model moves a width by at most 6%: the null factor widens the contrasts by 8-45% (store 0:
    a0-a1 1.09, a0-a2 1.23, a1-a2 1.08, b0-b1 1.29; store 2: 1.19, 1.45, 1.11, 1.13). A null
    factor balanced within every a x b cell widens them the same (store 0: 1.09, 1.24, 1.08,
    1.29), so it is not confounding with its labels. It is the Dirichlet diluting each factor's
    prior share: over three factors instead of two, each one's prior share of the rest goes
    from Beta(1, 1) to Beta(1, 2), the factors' median spreads fall (0.71 to 0.65) and the
    residual's rises (0.40 to 0.44), and the level contrasts are less pinned down. At this
    test's SMALL sampling, re-seeding alone moves a width ratio to between 0.78 and 1.04.

    The means are asserted on 400 comparisons, not 1500 (the widths above were measured on 1500), to within 0.08:
    over 25 redrawn stores two move a mean by 0.050-0.066 at 400, 800 and 1500 alike, so within 0.05 held on 18, 23
    and 23, and within 0.08 on 25 of 25 at 400. a's level columns read out of order once a third factor is added
    moves one by about 0.7 and fails it on 25 of 25 (fault-injected 2026-11-06). Making the null factor an alias of b
    is not such a fault: the model merges factors that always change together, and it passed 25 of 25."""
    one, _ = factor_store(n=400)
    two, _ = factor_store(n=400, noise=True)
    p1, p2 = sampled(one, SMALL), sampled(two, SMALL)
    ratios = {}
    for name in ("a", "b"):
        (_, e1), (_, e2) = p1.effect_draws(name), p2.effect_draws(name)
        for i, j in itertools.combinations(range(e1.shape[1]), 2):
            c1, c2 = expit(e1[:, i] - e1[:, j]), expit(e2[:, i] - e2[:, j])
            assert abs(float(c1.mean() - c2.mean())) < 0.08
            w1 = float(np.subtract(*np.percentile(c1, [97.5, 2.5])))
            w2 = float(np.subtract(*np.percentile(c2, [97.5, 2.5])))
            ratios[f"{name}{i}-{name}{j}"] = round(w2 / w1, 3)
    print(f"contrast width ratios, with the null factor over without: {ratios}")


def test_a_share_s_prior_mass_is_the_prior_s_probability_of_its_central_interval(factors_few) -> None:  # type: ignore[no-untyped-def]
    """Each share's, the residual's first, over the prior's draws of the shares. A mass taken over the posterior's own
    draws, or over its central 90%, fails it (fault-injected 2026-11-07)."""
    _, _, post = factors_few
    prior, m = post._prior(), post.model
    res = prior[:, m.spread_index(RESIDUAL)]
    fac = prior[:, [m.spread_index(factor_spread(f)) for f in m.factors]]
    total = res ** 2 + np.sum(fac ** 2, axis=1)
    shares = np.column_stack([res ** 2, fac ** 2]) / total[:, None]
    post_shares = post.share_draws()
    want = []
    for j in range(shares.shape[1]):
        lo, hi = np.percentile(post_shares[:, j], [2.5, 97.5])
        want.append(float(np.mean((shares[:, j] >= lo) & (shares[:, j] <= hi))))
    assert post.share_prior_mass() == tuple(want)


@pytest.mark.slow
def test_a_share_the_data_cannot_see_keeps_its_prior_mass() -> None:
    """With few comparisons the posterior of the shares is near the prior, so each share's central 95% interval
    holds about 0.95 of the prior (measured 0.93-0.96 over seeds and 0, 10 or 30 comparisons; a store now holds
    every item in some comparison, so 30)."""
    data, _ = factor_store(n=30)
    mass = sampled(data, SMALL).share_prior_mass()
    assert len(mass) == 1 + len(tuple(f.name for f in data.decomposition.factors))
    assert all(abs(m - 0.95) < 0.04 for m in mass), mass


@pytest.mark.slow
def test_a_share_the_data_determine_has_little_prior_mass() -> None:
    """On 800 comparisons the data pin the residual's share down: its interval holds little of the prior (measured
    0.329; 0.25 on 1500). Under 0.8 on 25 of 25 redrawn stores at 800, 24 at 600 and 1000, 21 at 400; a prior mass
    taken over the posterior's own draws fails it 25 of 25 (2026-11-06)."""
    data, _ = factor_store(n=800)
    post = sampled(data, SMALL)
    mass = post.share_prior_mass()
    assert len(mass) == 1 + len(tuple(f.name for f in data.decomposition.factors))
    assert all(0.0 <= m <= 1.0 for m in mass), mass
    assert mass[0] < 0.8, mass


def test_the_digest_covers_the_factors() -> None:
    data, _ = factor_store(n=100)
    relabelled = type(data).of(data.items, data.instruments, data.comparisons,
                               Decomposition.categorical(tuple(f.name for f in data.decomposition.factors), [{**r, "a": "x" + r["a"]} for r in data.decomposition.levels]),
                               instrument_decomposition=data.instrument_decomposition)
    assert input_digest(data, SMALL, PRIORS) != input_digest(relabelled, SMALL, PRIORS)
    judged = type(data).of(data.items, data.instruments, data.comparisons, data.decomposition,
                           instrument_decomposition=InstrumentDecomposition.pooled_by("judge", ["j0"]))
    assert input_digest(data, SMALL, PRIORS) != input_digest(judged, SMALL, PRIORS)


def test_an_unknown_factor_is_named() -> None:
    data, _ = factor_store(n=100)
    post = sampled(data, Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10,
                                  parametrization=NonCentered()))
    with pytest.raises(ValueError, match="nope"):
        post.effect_draws("nope")


def test_the_diagnostics_read_the_shares_and_the_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    """A factor model's gate reads its shares and its level effects beside what the model without factors has, so
    a fit whose factor part did not mix is not stored. Checked on what `diagnostics` hands `diagnose`. It used to be
    checked as one short run having mixed (no divergence, R-hat under 1.1), which tested chance rather than coverage:
    it read one divergence on one sampler seed in twelve, and passed with the shares left out."""
    data, _ = factor_store()
    post = sampled(data, Sampling(chains=1, warmup=20, draws=8, target_accept=0.9, max_depth=10,
                                  parametrization=NonCentered()))
    read: list[set[str]] = []

    def spy(quantities: Mapping[str, np.ndarray], divergences: int) -> Diagnostics:
        read.append(set(quantities))
        return diagnose(quantities, divergences)

    monkeypatch.setattr(posterior, "diagnose", spy)
    post.diagnostics()
    assert {"total_spread", "sigma", "alpha", "shares", "beta"} <= read[0]
