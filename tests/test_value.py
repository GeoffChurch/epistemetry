"""The value of information by reweighting posterior draws: against the exact value from
refitting the posterior for each verdict, and on the cases a stop rule depends on."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kernelcore.candidate import Candidate
from kernelcore.pairwise import Comparison, ComparisonData
from kernelcore.posterior import Posterior, Sampling, sample
from kernelcore.selection import (
    COLLAPSE, Lookahead, PercentileVariance, Target, TopKMisorder, _blocks, _effective_share,
    value_of_calls,
)
from tests.pairwise_sim import data_of, simulate

S = Sampling(chains=2, warmup=300, draws=1000)


#: Every pair of six items but (0, 5), which the store never compares.
PAIRS = [(a, b) for a in range(6) for b in range(a + 1, 6) if (a, b) != (0, 5)]


def _store() -> tuple[list[Comparison], ComparisonData[str, str]]:
    cs, _ = simulate(np.random.default_rng(21), 6, ((0.3, 0.0, 9),), 40, sq=0.8, pairs=PAIRS)
    return cs, data_of(cs, 6, 1)


def _uniform(n: int) -> np.ndarray:
    return np.full((1, n), 1.0 / n)


def _loss_and_se(target: Target[str, str], post: Posterior[str, str]) -> tuple[float, float]:
    x = target.loss_draws(post)
    each = [float(target.losses(x[b], _uniform(b.stop - b.start))[0])
            for b in _blocks(x.shape[0], 10)]
    return (float(target.losses(x, _uniform(x.shape[0]))[0]),
            float(np.std(each, ddof=1) / math.sqrt(len(each))))


@pytest.mark.parametrize("which", ["percentile", "top3"])
def test_the_reweighted_value_agrees_with_refitting_for_each_verdict(which: str) -> None:
    """The exact value of one comparison: refit the posterior with each of its verdicts and
    average the losses by the verdicts' predictive probabilities. The reweighted estimate must
    agree within their combined standard error (no spike stands behind the margin: if this
    fails, print both values and report them)."""
    cs, data = _store()
    target: Target[str, str] = (PercentileVariance("instrument0", data.items) if which == "percentile"
                                else TopKMisorder("instrument0", data.items, 3))
    post = sample(data, S)
    pair = (0, 5)
    cand = Candidate(instrument="instrument0", first=f"item{pair[0]:03d}",
                     second=f"item{pair[1]:03d}", first_affine=0.0, second_affine=0.0)
    look = value_of_calls(post, target, [cand], horizons=(1,), patterns=400, shortlist=1)
    (h,) = look.horizons
    win = float(post.predict([cand])[0])
    now, se_now = _loss_and_se(target, post)
    after = []
    for won in (1.0, 0.0):
        extended = ComparisonData.of(data.items, data.instruments,
                                     [*cs, Comparison(0, pair[0], pair[1], won, 0.0, 0.0)])
        after.append(_loss_and_se(target, sample(extended, S)))
    exact = now - (win * after[0][0] + (1 - win) * after[1][0])
    se_exact = math.sqrt(se_now ** 2 + (win * after[0][1]) ** 2 + ((1 - win) * after[1][1]) ** 2)
    print(f"{which}: reweighted {h.value_per_call:.6f} +- {h.se:.6f}; "
          f"refit {exact:.6f} +- {se_exact:.6f}")
    assert abs(h.value_per_call - exact) <= 3 * math.hypot(h.se, se_exact) + 0.15 * abs(exact)


def test_a_pair_judged_many_times_is_worth_less_than_one_never_judged() -> None:
    rng = np.random.default_rng(5)
    q = np.array([0.8, 0.4, 0.0, -0.4, -0.8])
    cs = [Comparison(0, 0, 1, float(rng.random() < 1 / (1 + math.exp(q[1] - q[0]))), 0.0, 0.0)
          for _ in range(40)]
    cs += [Comparison(0, a, b, 1.0, 0.0, 0.0) for a, b in ((1, 2), (2, 3), (3, 4))]
    data = data_of(cs, 5, 1)
    post = sample(data, S)
    target = PercentileVariance("instrument0", data.items)
    often = Candidate(instrument="instrument0", first="item000", second="item001",
                      first_affine=0.0, second_affine=0.0)
    never = Candidate(instrument="instrument0", first="item000", second="item004",
                      first_affine=0.0, second_affine=0.0)
    v = [value_of_calls(post, target, [c], horizons=(1,), shortlist=1).horizons[0].value_per_call
         for c in (often, never)]
    assert v[0] < v[1], v


def test_values_are_not_negative_beyond_their_error() -> None:
    _, data = _store()
    post = sample(data, S)
    target = PercentileVariance("instrument0", data.items)
    cands = [Candidate(instrument="instrument0", first=a, second=b, first_affine=0.0,
                       second_affine=0.0) for a in data.items for b in data.items if a != b]
    look = value_of_calls(post, target, cands)
    assert [h.requested for h in look.horizons] == [4, 8, 16]
    for h in look.horizons:
        assert h.value_per_call + 3 * h.se >= 0.0, h


def test_the_picks_are_distinct_and_in_greedy_order() -> None:
    _, data = _store()
    post = sample(data, S)
    target = PercentileVariance("instrument0", data.items)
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
    post = sample(data, S)
    target = PercentileVariance("instrument0", data.items)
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
