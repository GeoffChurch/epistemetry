"""Choosing comparisons (a consumer docs/specs/2026-09-22-benchmark-design.md
§3, amended 2026-09-26): each candidate's effect on a target, in closed form, against a dense
computation of the same Laplace posterior with the candidate's Fisher information added."""
from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import expit, ndtr

from epistemetry.ratings.pairwise import Z95, BradleyTerry, Comparison, ComparisonData, PairwiseFit
from epistemetry.ratings.pairwise import fit as fit_pairwise
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.posterior import Posterior
from epistemetry.ratings.selection import (
    Candidate,
    Contrast,
    ContrastVariance,
    PairwiseBelief,
    PercentileVariance,
    Reading,
    Space,
    TopKMisorder,
    Unrated,
    choose,
    covers,
    level,
    level_reading,
    predict,
    score_after,
    target_diagnostics,
)
from tests.pairwise_sim import FITTING, PRIORS, data_of, factor_store, sampled, simulate


def fit(data: ComparisonData[str, str]) -> PairwiseFit[str, str]:
    return fit_pairwise(data, priors=PRIORS, fitting=FITTING)

INST = "instrument0"


def _complete(n: int, seed: int) -> PairwiseFit[str, str]:
    """n items, one instrument, every unordered pair compared (60 draws over the pairs)."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a in range(n) for b in range(n) if a < b]
    cs, _ = simulate(rng, n, ((0.3, 0.0, 9),), 60, pairs=pairs, su=0.3)
    f = fit(data_of(cs, n, 1))
    assert len(f.model.w) == len(pairs)
    return f


def _candidates(f: PairwiseFit[str, str]) -> list[Candidate[str, str]]:
    return [Candidate(instrument=INST, first=a, second=b, first_affine=0.0, second_affine=0.0)
            for a, b in itertools.permutations(f.data.items, 2)]


def _now(f: PairwiseFit[str, str], target: PercentileVariance[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """The target's means and variances now, from its belief (to compare "after" with "before")."""
    b = PairwiseBelief.of(f, target, ())
    return b.target.means, b.variances()


def _dense(f: PairwiseFit[str, str]) -> np.ndarray:
    """The centered effects' covariance at the mode, D (J^T W J + Q)^-1 D, from the latent design directly."""
    m = f.model.latent
    j = (m.unit @ sp.diags(f.scale)).toarray()
    p = expit(f.mode.eta)
    h = j.T @ ((p * (1 - p))[:, None] * j) + np.diag(m.precision)
    return np.asarray(f.scale[:, None] * np.linalg.inv(h) * f.scale[None, :])


def _row(f: PairwiseFit[str, str], c: Candidate[str, str]) -> np.ndarray:
    """The candidate's row in the centered effects: its verdict's row of the design compiled with it appended (it
    names no new level, so the layout is the fit's)."""
    new = Comparison(instrument=0, first=f.data.items.index(c.first), second=f.data.items.index(c.second),
                     first_won=1.0, first_affine=0.0, second_affine=0.0)
    data = ComparisonData.of(f.data.items, f.data.instruments, [*f.data.comparisons, new],
                             f.data.decomposition, instrument_decomposition=f.data.instrument_decomposition)
    m = BradleyTerry.of(data, PRIORS)
    assert m.latent.offsets == f.model.latent.offsets and m.latent.n == f.model.latent.n
    return np.asarray(m.latent.unit.toarray()[list(data.comparisons).index(new)])


def _at(f: PairwiseFit[str, str], theta: np.ndarray) -> PairwiseFit[str, str]:
    """The fit with its centered effects at `theta`, the spreads and curvature held."""
    return dataclasses.replace(f, mode=f.mode._replace(latent=theta / f.scale))


def _offset_quality(f: PairwiseFit[str, str], t: int) -> dict[int, float]:
    """Item t's quality plus its offset under instrument 0, as columns (u left out with one instrument)."""
    row = {c: 1.0 for c in f.model.quality_columns(t)}
    u = f.model.offset(t, 0)
    if u is not None:
        row[u] = 1.0
    return row


def _after(sigma: np.ndarray, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    p = float(expit(x @ theta))
    w = p * (1 - p)
    sx = sigma @ x
    return sigma - w * np.outer(sx, sx) / (1 + w * x @ sx)


def _percentile_gradients(f: PairwiseFit[str, str]) -> np.ndarray:
    """The mode's percentiles as `PercentileVariance` reads them, differentiated numerically."""
    target = PercentileVariance(instrument=INST, items=f.data.items)

    def at(th: np.ndarray) -> np.ndarray:
        one = _at(f, th)
        return target.functionals(one, Space(one)).means
    eps = 1e-6
    return np.array([(at(f.theta + eps * u) - at(f.theta - eps * u)) / (2 * eps)
                     for u in np.eye(f.model.latent.n)]).T


def test_percentile_variance_scores_and_picks_as_the_dense_posterior_does() -> None:
    f = _complete(6, 11)
    target = PercentileVariance(instrument=INST, items=f.data.items)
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
    target = TopKMisorder(instrument=INST, items=f.data.items, k=2)
    cands = _candidates(f)
    sigma = _dense(f)
    quality = {t: sum(f.theta[c] for c in _offset_quality(f, i)) for i, t in enumerate(f.data.items)}
    ranked = sorted(f.data.items, key=lambda t: -quality[t])
    diffs, means = [], []
    for a, b in itertools.product(ranked[:2], ranked[2:]):
        r = np.zeros(f.model.latent.n)
        for col in _offset_quality(f, f.data.items.index(a)):
            r[col] += 1
        for col in _offset_quality(f, f.data.items.index(b)):
            r[col] -= 1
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
    target = PercentileVariance(instrument=INST, items=items)
    cands = [Candidate(instrument=INST, first=a, second=b, first_affine=0.0, second_affine=0.0)
             for a, b in itertools.permutations(items, 2)]
    (pick,) = choose(f, target, cands, 1)
    assert "item-new" in (pick.first, pick.second)


def test_a_new_pair_brings_its_effects_at_the_instruments_spreads() -> None:
    rng = np.random.default_rng(14)
    cs, _ = simulate(rng, 5, ((0.3, 0.0, 9),), 40, pairs=[(0, 1), (1, 2), (2, 3), (3, 4)],
                     sw=0.8)
    f = fit(data_of(cs, 5, 1))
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
    target = PercentileVariance(instrument="judge-new", items=f.data.items)
    cands = [Candidate(instrument="judge-new", first=a, second=b, first_affine=0.0, second_affine=0.0)
             for a, b in itertools.permutations(f.data.items, 2)]
    after = score_after(f, target, cands)
    assert np.all(np.isfinite(after)) and np.all(after <= after.max())
    assert np.all(after < float(target.score(*_now(f, target))))
    assert len(choose(f, target, cands, 3)) == 3


def test_predict_is_the_fits_own_linear_predictor() -> None:
    f = _complete(5, 16)
    c = f.data.comparisons[0]
    cand = Candidate(instrument=INST, first=f.data.items[c.first], second=f.data.items[c.second], first_affine=0.0,
                     second_affine=0.0)
    (p,) = predict(f, [cand])
    assert abs(p - float(expit((f.model.latent.unit[0] @ f.theta)[0]))) < 1e-12


def test_choose_refuses_a_batch_of_nothing_and_returns_nothing_from_no_candidates() -> None:
    f = _complete(4, 17)
    target = PercentileVariance(instrument=INST, items=f.data.items)
    with pytest.raises(ValueError, match="k"):
        choose(f, target, _candidates(f), 0)
    assert choose(f, target, [], 3) == ()


#: For a test whose claim holds for any draws (a refusal of an unrated item): the sampler only has to run.
TINY = Sampling(chains=1, warmup=20, draws=8, target_accept=0.9, max_depth=10, parametrization=NonCentered())
Rich = tuple[ComparisonData[str, str], Posterior[str, str]]


@pytest.fixture(scope="module")
def rich() -> Rich:
    """Eight items, 400 judgments, sampled once for the module rather than by each of its eight tests. Its size is
    the top-k test's, which misses the 24-of-25 standard at every size tried (see it); the percentile curvature
    check alone passes 25/25, its fault caught 25/25, down to one chain of 100."""
    cs, _ = simulate(np.random.default_rng(11), 8, ((0.3, 0.0, 9),), 400, sq=0.4)
    data = data_of(cs, 8, 1)
    return data, sampled(data, Sampling(chains=2, warmup=300, draws=300, target_accept=0.9, max_depth=10,
                                        parametrization=NonCentered()))


def test_the_percentile_level_is_the_mean_half_width_of_the_draws(rich: Rich) -> None:
    data, post = rich
    items = data.items
    _, d = post.percentile_draws(0, items)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    got = PercentileVariance(instrument="instrument0", items=items).posterior_level(post)
    assert abs(got - float(np.mean((hi - lo) / 2))) < 1e-12


def test_the_percentile_level_agrees_with_the_curvature_where_the_data_are_plentiful(rich: Rich) -> None:
    data, post = rich
    target = PercentileVariance(instrument="instrument0", items=data.items)
    mode = level(fit(data), target)
    assert 0.6 < target.posterior_level(post) / mode < 1.6


def test_the_top_k_level_is_the_expected_misordered_pairs_of_the_draws(rich: Rich) -> None:
    data, post = rich
    items, k = data.items, 3
    q = post.quality_draws(0, items)
    order = np.argsort(-q.mean(axis=0), kind="stable")
    expect = sum(float(np.mean(q[:, j] > q[:, i])) for i in order[:k] for j in order[k:])
    assert abs(TopKMisorder(instrument="instrument0", items=items, k=k).posterior_level(post) - expect) < 1e-12
    mode = level(fit(data), TopKMisorder(instrument="instrument0", items=items, k=k))
    # Over the store's seed 11 and 24 others (2026-11-05) this ratio passes 23/25 (0.95 to 2.28), and a posterior
    # twice too wide about its means is caught 20/25; neither rate moves with the sampler (one chain of 50 to two of
    # 300), so the misses are the stores' and the size is kept.
    assert 0.5 < expect / mode < 2.0


def test_a_level_is_infinite_while_an_item_is_unrated(rich: Rich) -> None:
    """An item the instrument never compared (another did) is not one whose rating is uncertain but one that
    has none, so no level is met. So is an instrument the fit has not seen."""
    data, post = rich
    cs = [Comparison(instrument=0, first=a, second=b,
                     first_won=1.0, first_affine=0.0, second_affine=0.0) for a, b in ((0, 1), (1, 2), (2, 3), (0, 3))]
    cs += [Comparison(instrument=1, first=a, second=b,
                      first_won=1.0, first_affine=0.0, second_affine=0.0)
           for a, b in ((3, 4), (4, 5), (5, 0))]   # rated by the other only
    sparse = sampled(data_of(cs, 6, 2), TINY)
    items = tuple(f"item{i:03d}" for i in range(6))            # items 4 and 5 are unrated
    assert PercentileVariance(instrument="instrument0", items=items).posterior_level(sparse) == math.inf
    assert TopKMisorder(instrument="instrument0", items=items, k=2).posterior_level(sparse) == math.inf
    assert PercentileVariance(instrument="nobody", items=data.items).posterior_level(post) == math.inf
    assert TopKMisorder(instrument="nobody", items=data.items, k=2).posterior_level(post) == math.inf


def _uniform(n: int) -> np.ndarray:
    return np.full((1, n), 1.0 / n)


def test_a_percentile_loss_is_the_mean_weighted_variance(rich: Rich) -> None:
    data, post = rich
    t = PercentileVariance(instrument="instrument0", items=data.items)
    x = t.loss_draws(post)
    assert x.shape == (post.n_draws, len(data.items))
    assert abs(float(t.losses(x, _uniform(post.n_draws))[0]) - float(np.mean(x.var(axis=0)))) < 1e-12
    w = np.random.default_rng(0).random(post.n_draws)
    w /= w.sum()
    mean = w @ x
    expect = float(np.mean(w @ (x - mean) ** 2))
    assert abs(float(t.losses(x, w[None])[0]) - expect) < 1e-12


def test_a_top_k_loss_is_the_expected_misorders_under_the_weights(rich: Rich) -> None:
    data, post = rich
    t = TopKMisorder(instrument="instrument0", items=data.items, k=3)
    q = t.loss_draws(post)
    assert abs(float(t.losses(q, _uniform(post.n_draws))[0]) - t.posterior_level(post)) < 1e-12
    w = np.random.default_rng(1).random(post.n_draws)
    w /= w.sum()
    order = np.argsort(-(w @ q), kind="stable")
    expect = sum(float(w @ (q[:, j] > q[:, i])) for i in order[:3] for j in order[3:])
    assert abs(float(t.losses(q, w[None])[0]) - expect) < 1e-12


def test_a_level_reading_is_the_posterior_level_with_a_batch_means_error(rich: Rich) -> None:
    data, post = rich
    for t in (PercentileVariance(instrument="instrument0", items=data.items),
              TopKMisorder(instrument="instrument0", items=data.items, k=3)):
        r = level_reading(post, t)
        assert isinstance(r, Reading)
        assert abs(r.value - t.posterior_level(post)) < 1e-12
        assert 0.0 < r.se < math.inf


def test_an_unrated_item_is_named_and_its_level_is_infinite() -> None:
    cs = [Comparison(instrument=0, first=a, second=b,
                     first_won=1.0, first_affine=0.0, second_affine=0.0) for a, b in ((0, 1), (1, 2), (2, 3), (0, 3))]
    cs += [Comparison(instrument=1, first=a, second=b,
                      first_won=1.0, first_affine=0.0, second_affine=0.0)
           for a, b in ((3, 4), (4, 5), (5, 0))]   # rated by the other only
    post = sampled(data_of(cs, 6, 2), TINY)
    t = PercentileVariance(instrument="instrument0", items=tuple(f"item{i:03d}" for i in range(6)))
    assert not covers(post, t)
    with pytest.raises(Unrated, match="item004"):
        t.loss_draws(post)
    assert level_reading(post, t) == Reading(math.inf, 0.0)


def test_target_diagnostics_read_only_the_target_draws(rich: Rich) -> None:
    data, post = rich
    d = target_diagnostics(post, PercentileVariance(instrument="instrument0", items=data.items))
    assert d.r_hat_worst.startswith("target") and d.ess_worst.startswith("target")
    assert d.divergences == post.divergences


def _factor_fit() -> PairwiseFit[str, str]:
    data, _ = factor_store(n=400)
    return fit(data)


CONTRASTS = (Contrast("a", "a0", "a1"), Contrast("a", "a0", "a2"),
             Contrast("a", "a1", "a2"), Contrast("b", "b0", "b1"))


def test_a_quality_is_its_residual_and_its_levels() -> None:
    f = _factor_fit()
    space = Space(f)
    row = space.quality("item005")                   # levels a2, b1
    m = f.model
    assert row == {int(m.epsilon[5]): 1.0, m.levels["a"]["a2"]: 1.0, m.levels["b"]["b1"]: 1.0}
    assert abs(space.value(row) - f.quality(5)) < 1e-12


def test_percentiles_read_the_factor_effects() -> None:
    f = _factor_fit()
    target = PercentileVariance(instrument=INST, items=f.data.items)
    means = target.functionals(f, Space(f)).means
    for j, t in enumerate(f.data.items):
        direct = np.mean([f.win_probability(0, t, r) for r in f.data.items if r != t])
        assert abs(means[j] - direct) < 1e-12


def test_contrast_variance_weighs_each_factor_equally() -> None:
    target = ContrastVariance(instrument=INST, items=tuple(f"item{i:03d}" for i in range(12)), contrasts=CONTRASTS)
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert target.score(np.zeros(4), v) == pytest.approx(0.5 * 2.0 + 0.5 * 4.0)


def test_contrast_variance_scores_as_the_dense_posterior_does() -> None:
    f = _factor_fit()
    target = ContrastVariance(instrument=INST, items=f.data.items, contrasts=CONTRASTS)
    cands = _candidates(f)[:20]
    sigma = _dense(f)
    G = np.zeros((len(CONTRASTS), f.model.latent.n))
    for r, con in enumerate(CONTRASTS):
        ca, cb = f.model.levels[con.factor][con.a], f.model.levels[con.factor][con.b]
        p = float(expit(f.theta[ca] - f.theta[cb]))
        G[r, ca], G[r, cb] = p * (1 - p), -p * (1 - p)
    w = np.array([1 / 6, 1 / 6, 1 / 6, 1 / 2])

    def score(s: np.ndarray) -> float:
        return float(w @ np.einsum("ij,jk,ik->i", G, s, G))

    brute = np.array([score(_after(sigma, _row(f, c), f.theta)) for c in cands])
    assert np.max(np.abs(score_after(f, target, cands) - brute)) < 1e-9


def test_a_contrast_level_is_the_weighted_half_width_of_the_draws() -> None:
    """An identity, so any posterior shows it. At 100 judgments and one chain of 20 draws it passed on 25 of 25
    `factor_store` seeds (0, 200-223), and half-widths averaged without the factors' weights failed 25 of 25."""
    data, _ = factor_store(n=100)
    post = sampled(data, Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10,
                                  parametrization=NonCentered()))
    target = ContrastVariance(instrument=INST, items=data.items, contrasts=CONTRASTS)
    x = target.loss_draws(post)
    assert x.shape == (post.n_draws, 4)
    lo, hi = np.percentile(x, [2.5, 97.5], axis=0)
    w = np.array([1 / 6, 1 / 6, 1 / 6, 1 / 2])
    assert target.posterior_level(post) == pytest.approx(float(w @ ((hi - lo) / 2)))


def test_a_contrast_target_needs_a_contrast_and_names_an_unknown_level() -> None:
    with pytest.raises(ValueError, match="contrast"):
        ContrastVariance(instrument=INST, items=("item000", "item001"), contrasts=())
    with pytest.raises(ValueError, match=r"Contrast\(factor='a', a='a0', b='a1'\) and "
                       r"Contrast\(factor='a', a='a1', b='a0'\) are the same pair"):
        ContrastVariance(instrument=INST, items=("item000", "item001"),
                         contrasts=(Contrast("a", "a0", "a1"), Contrast("a", "a1", "a0")))
    data, _ = factor_store(n=100)
    post = sampled(data, Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10,
                                  parametrization=NonCentered()))
    with pytest.raises(ValueError, match="a9"):
        ContrastVariance(instrument=INST, items=data.items, contrasts=(Contrast("a", "a0", "a9"),)).loss_draws(post)
