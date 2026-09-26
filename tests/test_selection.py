"""Choosing comparisons (a consumer docs/specs/2026-09-22-benchmark-design.md
§3, amended 2026-09-26): each candidate's effect on a target, in closed form, against a dense
computation of the same Laplace posterior with the candidate's Fisher information added."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import expit, ndtr

from kernelcore.pairwise import (
    PLUG_IN, Z95, Comparison, ComparisonData, Design, GridPoint, PairwiseFit, fit,
)
from kernelcore.selection import (
    Candidate, PercentileVariance, Space, TopKMisorder, choose, level, predict, score_after,
)
from tests.pairwise_sim import data_of, simulate

INST = "instrument0"


def _complete(n: int, seed: int) -> PairwiseFit[str, str]:
    """n items, one instrument, every unordered pair compared (60 draws over the pairs)."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a in range(n) for b in range(n) if a < b]
    cs, _ = simulate(rng, n, ((0.3, 0.0, 9),), 60, pairs=pairs, su=0.3)
    f = fit(data_of(cs, n, 1), PLUG_IN)
    assert len(f.design.pairs) == len(pairs)
    return f


def _candidates(f: PairwiseFit[str, str]) -> list[Candidate[str, str]]:
    return [Candidate(INST, a, b, 0.0, 0.0)
            for a, b in itertools.permutations(f.data.items, 2)]


def _now(f: PairwiseFit[str, str], target: PercentileVariance[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """The target's means and variances now, from the module's own state (a private helper the
    test reads to compare "after" with "before")."""
    from kernelcore.selection import _state
    s = _state(f, target, ())
    return s.means, s.variances


def _dense(f: PairwiseFit[str, str]) -> np.ndarray:
    return np.linalg.inv(f.design.hessian(f.theta, f.design.precision(
        f.quality_spread, f.spreads)).toarray())


def _row(f: PairwiseFit[str, str], c: Candidate[str, str]) -> np.ndarray:
    """The candidate's design row, from `Design.of` on the data with it appended (it names no
    new parameter, so the layout is the fit's)."""
    new = Comparison(0, f.data.items.index(c.first), f.data.items.index(c.second), 1.0, 0.0, 0.0)
    data = ComparisonData.of(f.data.items, f.data.instruments, [*f.data.comparisons, new])
    d = Design.of(data)
    assert d.n == f.design.n
    return d.J.toarray()[list(data.comparisons).index(new)]


def _after(sigma: np.ndarray, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    p = float(expit(x @ theta))
    w = p * (1 - p)
    sx = sigma @ x
    return sigma - w * np.outer(sx, sx) / (1 + w * x @ sx)


def _percentile_gradients(f: PairwiseFit[str, str]) -> np.ndarray:
    def at(th: np.ndarray) -> np.ndarray:
        one = PairwiseFit(f.data, f.design, th, f.quality_spread, f.spreads, f.curvature, 0,
                          (GridPoint(1.0, f.quality_spread, th, f.curvature),))
        est = one.percentiles(0)
        return np.array([est[t].value for t in f.data.items])
    eps = 1e-6
    return np.array([(at(f.theta + eps * u) - at(f.theta - eps * u)) / (2 * eps)
                     for u in np.eye(f.design.n)]).T


def test_percentile_variance_scores_and_picks_as_the_dense_posterior_does() -> None:
    f = _complete(6, 11)
    target = PercentileVariance(INST, f.data.items)
    cands = _candidates(f)
    sigma, G = _dense(f), _percentile_gradients(f)
    rows = [_row(f, c) for c in cands]

    def score(s: np.ndarray) -> float:
        return float(np.mean(np.einsum("ij,jk,ik->i", G, s, G)))

    brute = np.array([score(_after(sigma, x, f.theta)) for x in rows])
    assert np.max(np.abs(score_after(f, target, cands) - brute)) < 1e-9
    assert abs(level(f, target) - float(np.mean(Z95 * np.sqrt(
        np.einsum("ij,jk,ik->i", G, sigma, G))))) < 1e-7
    first = int(np.argmin(brute))
    sigma1 = _after(sigma, rows[first], f.theta)
    second = min((j for j in range(len(cands)) if j != first),
                 key=lambda j: score(_after(sigma1, rows[j], f.theta)))
    assert choose(f, target, cands, 2) == (cands[first], cands[second])


def test_top_k_misorder_scores_as_the_dense_posterior_does() -> None:
    # seed 12 leaves one of the 15 pairs undrawn in 60 comparisons (measured: (2, 3) missing),
    # which fails _complete's own coverage assertion; 18 is the nearest seed that covers all 15.
    f = _complete(6, 18)
    target = TopKMisorder(INST, f.data.items, 2)
    cands = _candidates(f)
    sigma = _dense(f)
    d = f.design
    quality = {t: f.theta[i] + f.theta[d.o_u + d.ts[(i, 0)]] for i, t in enumerate(f.data.items)}
    ranked = sorted(f.data.items, key=lambda t: -quality[t])
    diffs, means = [], []
    for a, b in itertools.product(ranked[:2], ranked[2:]):
        r = np.zeros(d.n)
        ia, ib = f.data.items.index(a), f.data.items.index(b)
        r[ia] += 1
        r[d.o_u + d.ts[(ia, 0)]] += 1
        r[ib] -= 1
        r[d.o_u + d.ts[(ib, 0)]] -= 1
        diffs.append(r)
        means.append(quality[a] - quality[b])
    D, m = np.array(diffs), np.array(means)

    def score(s: np.ndarray) -> float:
        return float(np.sum(ndtr(-m / np.sqrt(np.einsum("ij,jk,ik->i", D, s, D)))))

    brute = np.array([score(_after(sigma, _row(f, c), f.theta)) for c in cands])
    assert np.max(np.abs(score_after(f, target, cands) - brute)) < 1e-9
    assert abs(level(f, target) - score(sigma)) < 1e-9


def test_an_item_nothing_links_is_linked_first() -> None:
    """Spec §3: a item nothing links to has an unbounded uncertainty, so it is linked first."""
    f = _complete(6, 13)
    items = (*f.data.items, "item-new")
    target = PercentileVariance(INST, items)
    cands = [Candidate(INST, a, b, 0.0, 0.0) for a, b in itertools.permutations(items, 2)]
    (pick,) = choose(f, target, cands, 1)
    assert "item-new" in (pick.first, pick.second)


def test_a_new_pair_brings_its_effects_at_the_instruments_spreads() -> None:
    rng = np.random.default_rng(14)
    cs, _ = simulate(rng, 5, ((0.3, 0.0, 9),), 40, pairs=[(0, 1), (1, 2), (2, 3), (3, 4)],
                     sw=0.8)
    f = fit(data_of(cs, 5, 1), PLUG_IN)
    space = Space(f)
    assert space.compared("item000", "item004", INST) is None
    w, z, o = space.pair("item000", "item004", INST)
    prior = space.prior_variances()
    assert prior[w - space.n_fit] == f.spreads[2, 0] ** 2
    assert prior[z - space.n_fit] == f.spreads[3, 0] ** 2
    assert o == 1.0


def test_a_new_instrument_is_scored_from_its_priors() -> None:
    """Review Focus 2: a judge the fit has never seen. Its every parameter is new, and still its
    percentiles' variance falls most for comparisons among the items it will rate."""
    f = _complete(5, 15)
    target = PercentileVariance("judge-new", f.data.items)
    cands = [Candidate("judge-new", a, b, 0.0, 0.0)
             for a, b in itertools.permutations(f.data.items, 2)]
    after = score_after(f, target, cands)
    assert np.all(np.isfinite(after)) and np.all(after <= after.max())
    assert np.all(after < float(target.score(*_now(f, target))))
    assert len(choose(f, target, cands, 3)) == 3


def test_predict_is_the_fits_own_linear_predictor() -> None:
    f = _complete(5, 16)
    c = f.data.comparisons[0]
    cand = Candidate(INST, f.data.items[c.first], f.data.items[c.second], 0.0, 0.0)
    (p,) = predict(f, [cand])
    assert abs(p - float(expit((f.design.J[0] @ f.theta)[0]))) < 1e-12


def test_choose_refuses_a_batch_of_nothing_and_returns_nothing_from_no_candidates() -> None:
    f = _complete(4, 17)
    target = PercentileVariance(INST, f.data.items)
    with pytest.raises(ValueError, match="k"):
        choose(f, target, _candidates(f), 0)
    assert choose(f, target, [], 3) == ()
