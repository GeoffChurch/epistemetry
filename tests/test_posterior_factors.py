"""The factor model sampled (a consumer's benchmark spec §5, decisions 28-36)."""
from __future__ import annotations

import itertools
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

import epistemetry.ratings.posterior as posterior
from epistemetry.models.posterior import Sampling
from epistemetry.ratings.posterior import Posterior, input_digest, sample_gated
from epistemetry.ratings.spread_priors import PENALIZED_COMPLEXITY
from epistemetry.stats.diagnostics import Diagnostics, Gate, diagnose
from tests.pairwise_sim import GATE, factor_store, reference_problem_factors, sampled

SMALL = Sampling(chains=2, warmup=400, draws=400, target_accept=0.9, max_depth=10)
REFERENCE = Path(__file__).parent / "data" / "autodiff_gradient_factors.json"


def test_the_gradient_with_factors_equals_an_autodiff_reference() -> None:
    ref = json.loads(REFERENCE.read_text())
    _, model, phi = reference_problem_factors()
    lp, g = model.logp_grad(phi)
    assert abs(lp - ref["logp"]) < 1e-9 * max(1.0, abs(ref["logp"]))
    assert np.allclose(g, ref["grad"], rtol=1e-9, atol=1e-10)


def test_the_gradient_with_factors_equals_finite_differences() -> None:
    _, model, phi = reference_problem_factors()
    _, g = model.logp_grad(phi)
    eps = 1e-6
    for j in range(0, model.dim, 7):
        u = np.zeros(model.dim)
        u[j] = eps
        num = (model.logp_grad(phi + u)[0] - model.logp_grad(phi - u)[0]) / (2 * eps)
        assert abs(num - g[j]) < 1e-5 * max(1.0, abs(g[j]))


@pytest.fixture(scope="module")
def factors_post():  # type: ignore[no-untyped-def]
    data, truth = factor_store()
    return data, truth, sampled(data, SMALL)


def test_contrasts_cover_the_simulated_truth(factors_post) -> None:  # type: ignore[no-untyped-def]
    _, truth, post = factors_post
    for f, name in enumerate(("a", "b")):
        _, e = post.effect_draws(name)
        for i, j in itertools.combinations(range(e.shape[1]), 2):
            lo, hi = np.percentile(e[:, i] - e[:, j], [2.5, 97.5])
            assert lo <= truth.beta[f][i] - truth.beta[f][j] <= hi


def test_the_quality_is_the_residual_plus_the_level_effects(factors_post) -> None:  # type: ignore[no-untyped-def]
    data, _, post = factors_post
    rebuilt = post.residual_draws().copy()
    for f, name in enumerate(data.factors.names):
        _, e = post.effect_draws(name)
        rebuilt += e[:, [row[f] for row in data.factors.level_of]]
    assert np.allclose(rebuilt, post._q)


def test_the_shares_are_the_spreads_squared_over_the_total(factors_post) -> None:  # type: ignore[no-untyped-def]
    _, _, post = factors_post
    s = post.share_draws()
    assert np.allclose(s.sum(axis=1), 1.0)
    w2 = post.total_spread_draws() ** 2
    assert np.allclose(s[:, 0] * w2, post.residual_spread_draws() ** 2)
    assert np.allclose(s[:, 1:] * w2[:, None], post.factor_spread_draws() ** 2)


def test_a_null_factor_takes_little_of_the_variance() -> None:
    """Read off a fit whose chains mixed. One sampler seed in twenty left a chain stuck, diverging on 368 of its 400
    transitions with the shares inverted (R-hat 2.23); the gate refuses that fit and the retry mixes. Over 40 seeds
    the null factor's median share stayed below `a`'s by 0.18 at the least, and the retry mixed every first fit
    the gate refused."""
    data, _ = factor_store(noise=True)
    post = sample_gated(data, sampling=SMALL, prior=PENALIZED_COMPLEXITY, gate=GATE, check=Posterior.diagnostics)
    s = post.share_draws()
    names = data.factors.names
    assert np.median(s[:, 1 + names.index("noise")]) < np.median(s[:, 1 + names.index("a")])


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
    test's SMALL sampling, re-seeding alone moves a width ratio to between 0.78 and 1.04."""
    one, _ = factor_store()
    two, _ = factor_store(noise=True)
    p1, p2 = sampled(one, SMALL), sampled(two, SMALL)
    ratios = {}
    for name in ("a", "b"):
        (_, e1), (_, e2) = p1.effect_draws(name), p2.effect_draws(name)
        for i, j in itertools.combinations(range(e1.shape[1]), 2):
            c1, c2 = expit(e1[:, i] - e1[:, j]), expit(e2[:, i] - e2[:, j])
            assert abs(float(c1.mean() - c2.mean())) < 0.05
            w1 = float(np.subtract(*np.percentile(c1, [97.5, 2.5])))
            w2 = float(np.subtract(*np.percentile(c2, [97.5, 2.5])))
            ratios[f"{name}{i}-{name}{j}"] = round(w2 / w1, 3)
    print(f"contrast width ratios, with the null factor over without: {ratios}")


def test_a_share_the_data_cannot_see_keeps_its_prior_mass() -> None:
    """With no comparisons the posterior is the prior, so each share's central 95% interval
    holds about 0.95 of the prior (measured 0.93-0.96 over seeds and 0, 10 or 30 comparisons)."""
    data, _ = factor_store(n=1)
    blind = type(data).of(data.items, data.instruments, (), data.factors)
    mass = sampled(blind, SMALL).share_prior_mass()
    assert len(mass) == 1 + len(data.factors.names)
    assert all(abs(m - 0.95) < 0.04 for m in mass), mass


def test_a_share_the_data_determine_has_little_prior_mass(factors_post) -> None:  # type: ignore[no-untyped-def]
    """On 1500 comparisons the data pin the residual's share down: its interval holds
    little of the prior (measured 0.375)."""
    data, _, post = factors_post
    mass = post.share_prior_mass()
    assert len(mass) == 1 + len(data.factors.names)
    assert all(0.0 <= m <= 1.0 for m in mass), mass
    assert mass[0] < 0.8, mass


def test_the_digest_covers_the_factors() -> None:
    data, _ = factor_store(n=100)
    relabelled = type(data).of(data.items, data.instruments, data.comparisons,
                               type(data.factors)(names=data.factors.names,
                                                  levels=(("x0", "x1", "x2"), data.factors.levels[1]),
                                                  level_of=data.factors.level_of))
    assert (input_digest(data, SMALL, PENALIZED_COMPLEXITY)
            != input_digest(relabelled, SMALL, PENALIZED_COMPLEXITY))


def test_an_unknown_factor_is_named() -> None:
    data, _ = factor_store(n=100)
    post = sampled(data, Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10))
    with pytest.raises(ValueError, match="nope"):
        post.effect_draws("nope")


def test_the_diagnostics_read_the_shares_and_the_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    """A factor model's gate reads its shares and its level effects beside what the model without factors has, so
    a fit whose factor part did not mix is not stored. Checked on what `diagnostics` hands `diagnose`. It used to be
    checked as one short run having mixed (no divergence, R-hat under 1.1), which tested chance rather than coverage:
    it read one divergence on one sampler seed in twelve, and passed with the shares left out."""
    data, _ = factor_store()
    post = sampled(data, Sampling(chains=1, warmup=20, draws=8, target_accept=0.9, max_depth=10))
    read: list[set[str]] = []

    def spy(quantities: Mapping[str, np.ndarray], divergences: int) -> Diagnostics:
        read.append(set(quantities))
        return diagnose(quantities, divergences)

    monkeypatch.setattr(posterior, "diagnose", spy)
    post.diagnostics()
    assert {"total_spread", "sigma", "alpha", "shares", "beta"} <= read[0]
