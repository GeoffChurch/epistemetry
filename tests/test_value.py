"""The value of information by reweighting posterior draws: against the exact value from
refitting the posterior for each verdict, and on the cases a stop rule depends on."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings.pairwise import Comparison, ComparisonData
from epistemetry.models.posterior import Sampling
from epistemetry.ratings.posterior import Posterior
from epistemetry.ratings.selection import (
    COLLAPSE,
    Contrast,
    ContrastVariance,
    Lookahead,
    PercentileVariance,
    Target,
    TopKMisorder,
    _blocks,
    _effective_share,
    value_of_calls,
)
from tests.pairwise_sim import data_of, factor_store, sampled, simulate

S = Sampling(chains=2, warmup=300, draws=1000, target_accept=0.9, max_depth=10)


#: Every pair of six items but (0, 5), which the store never compares.
PAIRS = [(a, b) for a in range(6) for b in range(a + 1, 6) if (a, b) != (0, 5)]


def _store() -> tuple[list[Comparison], ComparisonData[str, str]]:
    cs, _ = simulate(np.random.default_rng(21), 6, ((0.3, 0.0, 9),), 40, sq=0.8, pairs=PAIRS)
    return cs, data_of(cs, 6, 1)


#: Every contrast of `factor_store`'s two factors.
CONTRASTS = (Contrast("a", "a0", "a1"), Contrast("a", "a0", "a2"),
             Contrast("a", "a1", "a2"), Contrast("b", "b0", "b1"))


def _store_for(which: str) -> tuple[list[Comparison], ComparisonData[str, str]]:
    """The contrast target reads factor effects, so it is valued on a store that has them."""
    if which == "contrast":
        data, _ = factor_store(n=300)
        return list(data.comparisons), data
    return _store()


def _uniform(n: int) -> np.ndarray:
    return np.full((1, n), 1.0 / n)


def _loss_and_se(target: Target[str, str], post: Posterior[str, str]) -> tuple[float, float]:
    x = target.loss_draws(post)
    each = [float(target.losses(x[b], _uniform(b.stop - b.start))[0])
            for b in _blocks(x.shape[0], 10)]
    return (float(target.losses(x, _uniform(x.shape[0]))[0]),
            float(np.std(each, ddof=1) / math.sqrt(len(each))))


def _target(which: str, items: tuple[str, ...]) -> Target[str, str]:
    if which == "contrast":
        return ContrastVariance(instrument="instrument0", items=items, contrasts=CONTRASTS)
    return (PercentileVariance(instrument="instrument0", items=items) if which == "percentile"
            else TopKMisorder(instrument="instrument0", items=items, k=3))


def _refit_agreement(which: str, sampling: Sampling, allowance: float) -> None:
    """The exact value of one comparison: refit the posterior with each of its verdicts and
    average the losses by the verdicts' predictive probabilities. Horizon 1 enumerates both
    verdicts, so the reweighted value carries no pattern error; it must agree with the refit
    within 3 combined standard errors plus `allowance` of the refit value."""
    cs, data = _store_for(which)
    target = _target(which, data.items)
    post = sampled(data, sampling)
    pair = (0, 5)
    cand = Candidate(instrument="instrument0", first=f"item{pair[0]:03d}",
                     second=f"item{pair[1]:03d}", first_affine=0.0, second_affine=0.0)
    look = value_of_calls(post, target, [cand], horizons=(1,), shortlist=1)
    (h,) = look.horizons
    win = float(post.predict([cand])[0])
    now, se_now = _loss_and_se(target, post)
    after = []
    for won in (1.0, 0.0):
        extended = ComparisonData.of(data.items, data.instruments,
                                     [*cs, Comparison(0, pair[0], pair[1], won, 0.0, 0.0)],
                                     data.decomposition)
        after.append(_loss_and_se(target, sampled(extended, sampling)))
    exact = now - (win * after[0][0] + (1 - win) * after[1][0])
    se_exact = math.sqrt(se_now ** 2 + (win * after[0][1]) ** 2 + ((1 - win) * after[1][1]) ** 2)
    print(f"{which} (D={post.n_draws}): reweighted {h.value_per_call:.6f} +- {h.se:.6f}; "
          f"refit {exact:.6f} +- {se_exact:.6f}")
    assert abs(h.value_per_call - exact) <= 3 * math.hypot(h.se, se_exact) + allowance * abs(exact)


@pytest.mark.parametrize("which", [
    "percentile", "top3",
    # ~78 s, and noise-dominated at this size: run with -m slow.
    pytest.param("contrast", marks=pytest.mark.slow)])
def test_the_reweighted_value_agrees_with_refitting_for_each_verdict(which: str) -> None:
    """At test size the refits' own error is large next to the value (percentile: about 85%
    of it), so this catches only gross disagreement; the slow variant below is the oracle. The
    15% allowance is the slow variant's structural term with room for the small sample."""
    _refit_agreement(which, S, 0.15)


@pytest.mark.slow
@pytest.mark.parametrize("which", ["percentile", "top3"])
def test_the_reweighted_value_agrees_with_large_refits(which: str) -> None:
    """The oracle at a size where it can see a bias: 8 chains of 4,000 draws per posterior.
    The 10% allowance is structural, not Monte Carlo: `PercentileVariance` reads a pair's own
    effects (w, z) once the pair is compared, so the refit posteriors -- where (0, 5) has been
    compared -- measure a percentile the reweighted draws cannot, whose effects the store never
    touched. Measured at 16 x 4,000 draws: excluding the new pair's effects moves the refit
    value from 0.000449 to 0.000421, about 6%. TopKMisorder reads no pair effects; it gets the
    same allowance for one test body, and measured 0.068065 vs 0.067771 there."""
    _refit_agreement(which, Sampling(chains=8, warmup=500, draws=4000, target_accept=0.9, max_depth=10), 0.10)


def _seen(cs: list[Comparison], items: tuple[str, ...]) -> list[Candidate[str, str]]:
    """Both orders of every pair the store compares: every effect they touch is in the data, so
    their win probabilities per draw take nothing from a random stream and a test can recompute
    them exactly. (Besides (0, 5), the store never compares (1, 4), by chance.)"""
    pairs = {frozenset((c.first, c.second)) for c in cs}
    return [Candidate(instrument="instrument0", first=items[a], second=items[b],
                      first_affine=0.0, second_affine=0.0)
            for a in range(len(items)) for b in range(len(items))
            if a != b and frozenset((a, b)) in pairs]


def _p(post: Posterior[str, str], picks: list[Candidate[str, str]]) -> np.ndarray:
    return np.clip(post.win_draws(picks, np.random.default_rng(0)), 1e-12, 1.0 - 1e-12)


@pytest.mark.parametrize("which", ["percentile", "top3", "contrast"])
def test_a_short_horizon_is_the_enumeration_of_its_verdict_patterns(which: str) -> None:
    """Horizon 4 is exact: every one of its picks' 16 verdict patterns, each weighted by its
    posterior predictive probability (the mean over draws of its likelihood)."""
    cs, data = _store_for(which)
    target = _target(which, data.items)
    post = sampled(data, S)
    look = value_of_calls(post, target, _seen(cs, data.items))
    h4 = look.horizons[0]
    assert (h4.requested, h4.calls) == (4, 4) and math.isfinite(h4.se)
    p = _p(post, list(look.picks[:4]))
    ys = np.array(list(itertools.product([False, True], repeat=4)))
    lik = np.prod(np.where(ys[:, None, :], p[None], 1.0 - p[None]), axis=2)       # (16, D)
    x = target.loss_draws(post)
    after = float(lik.mean(axis=1) @ target.losses(x, lik / lik.sum(axis=1, keepdims=True)))
    exact = (look.loss_now - after) / 4
    print(f"{which}: horizon 4 {h4.value_per_call:.9f}, enumerated {exact:.9f}")
    assert math.isclose(h4.value_per_call, exact, rel_tol=1e-9)


def test_the_picks_are_not_valued_on_the_patterns_that_chose_them() -> None:
    """The winner's curse: greedy picks scored on the patterns that selected them look better
    than they are (top-3, horizon 8: +58% before the fix, 2.9 reported standard errors). The
    reported value must agree with the same picks re-valued on 4,000 fresh patterns, averaged
    over four seeds. Both read the same draws, so the difference is pattern error alone and
    the reported standard errors (which include the draws' own) are a conservative bound."""
    cs, data = _store()
    target = _target("top3", data.items)
    post = sampled(data, S)
    x = target.loss_draws(post)
    D = x.shape[0]
    diffs, variances = [], []
    for seed in range(4):
        look = value_of_calls(post, target, _seen(cs, data.items), seed=seed)
        h8 = look.horizons[1]
        p = _p(post, list(look.picks[:8]))
        rng = np.random.default_rng(100 + seed)
        truth = rng.integers(0, D, 4000)
        verdicts = rng.random((4000, 8)) < p[truth]
        logw = np.zeros((4000, D))
        for j in range(8):
            logw += np.where(verdicts[:, j:j + 1], np.log(p[:, j])[None], np.log1p(-p[:, j])[None])
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        losses = target.losses(x, w / w.sum(axis=1, keepdims=True))
        fresh = (look.loss_now - float(losses.mean())) / 8
        fresh_se = float(losses.std(ddof=1)) / math.sqrt(4000) / 8
        print(f"seed {seed}: reported {h8.value_per_call:.6f} +- {h8.se:.6f}; "
              f"fresh {fresh:.6f} +- {fresh_se:.6f}")
        diffs.append(h8.value_per_call - fresh)
        variances.append(h8.se ** 2 + fresh_se ** 2)
    assert abs(np.mean(diffs)) <= 3 * math.sqrt(sum(variances)) / len(diffs), diffs


def test_a_pair_judged_many_times_is_worth_less_than_one_never_judged() -> None:
    rng = np.random.default_rng(5)
    q = np.array([0.8, 0.4, 0.0, -0.4, -0.8])
    cs = [Comparison(0, 0, 1, float(rng.random() < 1 / (1 + math.exp(q[1] - q[0]))), 0.0, 0.0)
          for _ in range(40)]
    cs += [Comparison(0, a, b, 1.0, 0.0, 0.0) for a, b in ((1, 2), (2, 3), (3, 4))]
    data = data_of(cs, 5, 1)
    post = sampled(data, S)
    target = PercentileVariance(instrument="instrument0", items=data.items)
    often = Candidate(instrument="instrument0", first="item000", second="item001",
                      first_affine=0.0, second_affine=0.0)
    never = Candidate(instrument="instrument0", first="item000", second="item004",
                      first_affine=0.0, second_affine=0.0)
    v = [value_of_calls(post, target, [c], horizons=(1,), shortlist=1).horizons[0].value_per_call
         for c in (often, never)]
    assert v[0] < v[1], v


def test_values_are_not_negative_beyond_their_error() -> None:
    _, data = _store()
    post = sampled(data, S)
    target = PercentileVariance(instrument="instrument0", items=data.items)
    cands = [Candidate(instrument="instrument0", first=a, second=b, first_affine=0.0,
                       second_affine=0.0) for a in data.items for b in data.items if a != b]
    look = value_of_calls(post, target, cands)
    assert [h.requested for h in look.horizons] == [4, 8, 16]
    for h in look.horizons:
        assert h.value_per_call + 3 * h.se >= 0.0, h


def test_the_picks_are_distinct_and_in_greedy_order() -> None:
    _, data = _store()
    post = sampled(data, S)
    target = PercentileVariance(instrument="instrument0", items=data.items)
    cands = [Candidate(instrument="instrument0", first=a, second=b, first_affine=0.0,
                       second_affine=0.0) for a in data.items for b in data.items if a != b]
    look = value_of_calls(post, target, cands)
    assert isinstance(look, Lookahead)
    assert len(look.picks) == 16 and len(set(look.picks)) == 16
    assert set(look.picks) <= set(cands)
    again = value_of_calls(post, target, cands)
    assert again == look, "a lookahead is a function of the posterior and its inputs"


def test_a_horizon_longer_than_the_candidates_uses_the_calls_there_are() -> None:
    """Review Focus 2."""
    _, data = _store()
    post = sampled(data, S)
    target = PercentileVariance(instrument="instrument0", items=data.items)
    cands = [Candidate(instrument="instrument0", first="item000", second=b, first_affine=0.0,
                       second_affine=0.0) for b in data.items[1:4]]
    look = value_of_calls(post, target, cands)
    assert len(look.picks) == 3
    assert [(h.requested, h.calls) for h in look.horizons] == [(4, 3), (8, 3), (16, 3)]
    assert len({h.value_per_call for h in look.horizons}) == 1
    empty = value_of_calls(post, target, [])
    assert empty.picks == () and all(h.calls == 0 and h.se == math.inf for h in empty.horizons)


def test_collapsed_weights_give_an_infinite_standard_error() -> None:
    """Review Focus 3, at the unit that decides it: Kish's effective share of a weighting, and
    the threshold below which a value's error is infinite."""
    even = np.zeros((1, 100))
    assert abs(float(_effective_share(even)[0]) - 1.0) < 1e-12
    peaked = np.full((1, 100), -50.0)
    peaked[0, :5] = 0.0
    assert float(_effective_share(peaked)[0]) < COLLAPSE


def test_a_horizon_whose_weights_collapse_reports_an_infinite_error() -> None:
    """The guard's wiring: on a thin posterior (twelve comparisons) sixteen informative calls
    leave the draws' mean effective share under `COLLAPSE`, so horizon 16 must not report a
    finite error, while horizon 4 still does."""
    cs, _ = simulate(np.random.default_rng(21), 6, ((0.3, 0.0, 9),), 12, sq=0.8)
    data = data_of(cs, 6, 1)
    post = sampled(data, S)
    target = PercentileVariance(instrument="instrument0", items=data.items)
    cands = [Candidate(instrument="instrument0", first=a, second=b, first_affine=0.0,
                       second_affine=0.0) for a in data.items for b in data.items if a != b]
    h4, _, h16 = value_of_calls(post, target, cands).horizons
    assert h16.calls == 16 and h16.se == math.inf, h16
    assert math.isfinite(h4.se), h4
