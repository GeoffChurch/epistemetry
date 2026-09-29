"""`sample` and `Posterior`, on simulated stores."""
from __future__ import annotations

import numpy as np
import pytest

from kernelcore.candidate import Candidate
from kernelcore.diagnostics import Gate
from kernelcore.pairwise import PLUG_IN, Comparison, ComparisonData, fit
from kernelcore.posterior import Posterior, Sampling, sample
from tests.pairwise_sim import data_of, simulate

SMALL = Sampling(chains=2, warmup=300, draws=300)


@pytest.fixture(scope="module")
def rich() -> tuple[ComparisonData[str, str], Posterior[str, str]]:
    """Two instruments over ten items, 2,500 judgments: plenty."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 10, ((0.4, 0.0, 9), (0.0, 0.0, 9)), 2500, su=0.3, sv=0.2)
    data = data_of(cs, 10, 2)
    return data, sample(data, Sampling(chains=2, warmup=400, draws=400))


def test_a_fit_is_a_function_of_its_inputs() -> None:
    cs, _ = simulate(np.random.default_rng(0), 6, ((0.3, 0.0, 9),), 60)
    data = data_of(cs, 6, 1)
    a, b = sample(data, SMALL), sample(data, SMALL)
    assert a.digest == b.digest
    assert np.array_equal(a.percentile_draws(0)[1], b.percentile_draws(0)[1])
    c = sample(data, Sampling(chains=2, warmup=300, draws=301))
    assert c.digest != a.digest and c.sampling.draws == 301


def test_it_agrees_with_the_curvature_fit_where_the_data_are_plentiful(rich) -> None:  # type: ignore[no-untyped-def]
    data, post = rich
    lap = fit(data, PLUG_IN)
    for s in range(2):
        p, q = post.percentiles(s), lap.percentiles(s)
        assert set(p) == set(q)
        assert max(abs(p[t].value - q[t].value) for t in p) < 0.02
        wp = float(np.mean([p[t].hi - p[t].lo for t in p]))
        wq = float(np.mean([q[t].hi - q[t].lo for t in q]))
        assert 0.7 < wp / wq < 1.4


def test_one_judgment_leaves_the_pair_undetermined() -> None:
    post = sample(data_of([Comparison(0, 0, 1, 1.0, 0.0, 0.0)], 2, 1), SMALL)
    for e in post.percentiles(0).values():
        assert 0.0 < e.lo < e.value < e.hi < 1.0
        assert e.hi - e.lo > 0.5


def test_an_instrument_that_never_compared_across_affinity_has_no_bonus() -> None:
    grp = np.array([0] * 6 + [1] * 6)
    cs, _ = simulate(np.random.default_rng(4), 12, ((0.0, 1.0, 0), (0.0, 0.0, 9)), 800, group=grp)
    post = sample(data_of(cs, 12, 2), SMALL)
    assert post.terms(1).affinity_bonus is None
    bonus = post.terms(0).affinity_bonus
    assert bonus is not None and bonus.lo < bonus.value < bonus.hi and abs(bonus.value - 1.0) < 0.7


def test_the_order_advantage_is_recovered_within_its_interval() -> None:
    cs, _ = simulate(np.random.default_rng(5), 8, ((0.8, 0.0, 9),), 1500)
    t = sample(data_of(cs, 8, 1), SMALL).terms(0)
    assert t.order_advantage.lo < 0.8 < t.order_advantage.hi
    assert abs(t.order_advantage.value - 0.8) < 0.35
    for sp in t.spreads:
        assert sp.lo is not None and sp.hi is not None and sp.lo <= sp.value <= sp.hi


def test_the_prior_mass_marks_a_spread_the_data_did_not_move() -> None:
    """Every pair judged about once: nothing can be learned about a pair's own deviation. Large
    true offsets seen by both instruments many times: the offsets' spread is pinned far from
    where the prior puts its mass."""
    cs, _ = simulate(np.random.default_rng(6), 12, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 130)
    sparse = sample(data_of(cs, 12, 2), SMALL)
    assert sparse.spread_prior_mass(0)[2] > 0.8
    cs, _ = simulate(np.random.default_rng(7), 8, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 700, su=2.0)
    rich_offsets = sample(data_of(cs, 8, 2), SMALL)
    assert rich_offsets.spread_prior_mass(0)[0] < 0.5


def test_predict_draws_unseen_effects_from_their_prior(rich) -> None:  # type: ignore[no-untyped-def]
    data, post = rich
    pct = post.percentiles(0)
    best = max(pct, key=lambda t: pct[t].value)
    worst = min(pct, key=lambda t: pct[t].value)
    p_seen, p_unseen = post.predict([
        Candidate(instrument="instrument0", first=best, second=worst, first_affine=0.0,
                  second_affine=0.0),
        Candidate(instrument="instrument0", first="item998", second="item999", first_affine=0.0,
                  second_affine=0.0)])
    assert p_seen > 0.7 and abs(p_unseen - 0.5) < 0.15
    with pytest.raises(ValueError, match="instrument"):
        post.predict([Candidate(instrument="nobody", first=best, second=worst, first_affine=0.0,
                                second_affine=0.0)])


def test_the_gate_refuses_an_under_run_chain_and_passes_an_adequate_one(rich) -> None:  # type: ignore[no-untyped-def]
    data, post = rich
    short = sample(data, Sampling(chains=2, warmup=20, draws=8))
    assert Gate().violations(short.diagnostics())
    assert Gate(r_hat_max=1.1, ess_min=50.0).violations(post.diagnostics()) == []


def test_a_percentile_needs_two_items_and_they_must_be_rated(rich) -> None:  # type: ignore[no-untyped-def]
    _, post = rich
    with pytest.raises(ValueError, match="share of the others"):
        post.percentile_draws(0, ("item000",))
    with pytest.raises(ValueError, match="not rated"):
        post.percentile_draws(0, ("item000", "item999"))


def test_unseen_effects_are_drawn_once_per_effect(rich) -> None:  # type: ignore[no-untyped-def]
    """Two candidates naming the same unseen item share its draw, so a batch's verdicts are
    jointly the posterior predictive's: the same candidate twice gives the same column.
    FAULT INJECTION: drawing unseen effects per candidate, as `predict` did before -> the two
    columns differ."""
    _, post = rich
    c = Candidate(instrument="instrument0", first="item998", second="item000", first_affine=0.0,
                  second_affine=0.0)
    w = post.win_draws([c, c], np.random.default_rng(0))
    assert w.shape == (post.n_draws, 2)
    assert np.array_equal(w[:, 0], w[:, 1])


def test_predict_is_the_mean_of_the_win_draws(rich) -> None:  # type: ignore[no-untyped-def]
    _, post = rich
    cs = [Candidate(instrument="instrument0", first="item000", second="item001",
                    first_affine=0.0, second_affine=0.0),
          Candidate(instrument="instrument1", first="item002", second="item998",
                    first_affine=1.0, second_affine=0.0)]
    rng = np.random.default_rng(int(post.digest[8:16], 16))
    assert np.allclose(post.predict(cs), post.win_draws(cs, rng).mean(axis=0))
