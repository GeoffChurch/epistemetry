"""`sample` and `Posterior`, on simulated stores."""
from __future__ import annotations

import math
from typing import assert_type

import numpy as np
import pytest
from scipy.special import expit

from epistemetry.ratings.candidate import Candidate
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.pairwise import (
    TERMS, Comparison, ComparisonData, Estimate, Decomposition, InstrumentDecomposition, fit, instrument_spread,
)
from epistemetry.ratings.posterior import NotMixed, Posterior, rebuilt, sample, sample_gated
from epistemetry.ratings.selection import PercentileVariance, Space
from epistemetry.stats.diagnostics import Diagnostics, Gate
from tests.pairwise_sim import FITTING, GATE, PRIORS, data_of, sampled, simulate, true_percentiles

SMALL = Sampling(chains=2, warmup=300, draws=300, target_accept=0.9, max_depth=10, parametrization=NonCentered())
#: For a test whose claim holds for any draws (an identity, a lookup, a refusal): the sampler only has to run.
TINY = Sampling(chains=1, warmup=20, draws=8, target_accept=0.9, max_depth=10, parametrization=NonCentered())
#: For an identity over draws that must differ from one another (an interval's ends): 20 draws after 50 warm-up steps
#: move, where TINY's 8 can all be the first.
FEW = Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10, parametrization=NonCentered())


@pytest.fixture(scope="module")
def every_term() -> Posterior[str, str]:
    """Two instruments, every term of the model in play: an order advantage, an affinity bonus that instrument 0 earns
    across the affinity groups, offsets, sensitivities and pair terms. Sampled for FEW draws, so what reads it is an
    identity, a lookup or a refusal, which holds for any draws."""
    grp = np.array([0] * 4 + [1] * 4)
    cs, _ = simulate(np.random.default_rng(11), 8, ((0.6, 1.0, 0), (-0.4, 0.0, 9)), 300,
                     su=0.5, sv=0.5, sw=0.5, sz=0.5, group=grp)
    post = sampled(data_of(cs, 8, 2), FEW)
    m = post.model
    assert not m.left_out and m.w and m.z and m.v and m.u
    return post


def _eta(post: Posterior[str, str], d: int, i: int, x: int, y: int) -> float:
    """The linear predictor of item x shown first against item y by instrument i under draw d, the affinity bonus left
    out, written from the model's definition: qualities, offsets, the order advantage, x's sensitivity, and the pair's
    terms, w signed by which of the two is the lower index."""
    m, e = post.model, post._eff[d]
    lo, hi = min(x, y), max(x, y)
    kw, kz = m.w.get((lo, hi, i)), m.z.get((lo, hi, i))
    pair = (0.0 if kw is None else (1.0 if x == lo else -1.0) * e[kw]) + (0.0 if kz is None else e[kz])
    return float(post._q[d, x] + post._offset(x, i)[d] - post._q[d, y] - post._offset(y, i)[d] + e[list(m.alpha[i])].sum()
                 + post._sensitivity(x, i)[d] + pair)


def test_a_percentile_is_the_mean_win_over_the_others_both_orders_averaged_and_the_bonus_left_out(every_term) -> None:  # type: ignore[no-untyped-def]
    """Draw by draw and pair by pair, against `_percentile_block`'s vectorized blocks. A percentile read from the
    shown-first order alone, or one that keeps the affinity bonus, is 0.26 or 0.27 off here (fault-injected
    2026-11-07); the plain Bradley-Terry identity below zeroes both terms, so it cannot see either."""
    post = every_term
    for i in range(2):
        items, drawn = post.percentile_draws(i)
        idx = [post.data.items.index(t) for t in items]
        want = np.array([[np.mean([0.5 * (expit(_eta(post, d, i, t, r)) + 1.0 - expit(_eta(post, d, i, r, t)))
                                   for r in idx if r != t]) for t in idx] for d in range(post.n_draws)])
        assert float(np.max(np.abs(drawn - want))) < 1e-12


def test_a_seen_pair_s_win_draws_are_its_linear_predictor_with_the_bonus(every_term) -> None:  # type: ignore[no-untyped-def]
    """A candidate whose items and pair the data hold reads every term from the draws, the bonus included at the
    candidates' affinity flags. A prediction that draws a seen pair's terms from their prior, ignoring the fitted
    ones, is 0.26 off here (fault-injected 2026-11-07)."""
    post = every_term
    m = post.model
    seen = sorted(m.w)[:6]
    assert len(seen) == 6
    cands = [Candidate(instrument=post.data.instruments[s], first=post.data.items[b], second=post.data.items[a],
                       first_affine=float(b < 4), second_affine=float(a < 4)) for a, b, s in seen]
    drawn = post.win_draws(cands, np.random.default_rng(0), new={}, covariates={})
    for n, (a, b, s) in enumerate(seen):
        bonus = post._eff[:, list(m.gamma[s])].sum(axis=1) * (cands[n].first_affine - cands[n].second_affine)
        want = expit(np.array([_eta(post, d, s, b, a) for d in range(post.n_draws)]) + bonus)
        assert float(np.max(np.abs(drawn[:, n] - want))) < 1e-12


def test_a_spread_s_prior_mass_is_the_prior_s_probability_of_its_central_interval(every_term) -> None:  # type: ignore[no-untyped-def]
    """Over FEW's 20 draws the intervals have width. A mass taken over the posterior's own draws, or over its central
    90%, is 0.20 or 0.18 off here (fault-injected 2026-11-07)."""
    post = every_term
    prior = post._prior()
    for i in range(2):
        want = []
        for k in range(len(TERMS)):
            lo, hi = np.percentile(post._sig[:, k, i], [2.5, 97.5])
            p = prior[:, post.model.spread_index(instrument_spread(k, i))]
            want.append(float(np.mean((p >= lo) & (p <= hi))))
        assert post.spread_prior_mass(i) == tuple(want)


@pytest.fixture(scope="module")
def rich() -> tuple[ComparisonData[str, str], Posterior[str, str]]:
    """Two instruments over ten items, 2,000 judgments: plenty. Over 25 redrawn stores (each sampled at its digest's
    seed), agreement with the mode (to 0.02) held on 24 at 2,000 and at 1,500 and 19 at 1,000; `predict`'s seen and
    unseen pairs on 25 of 25 at 1,000. A percentile that reads only the shown-first order fails agreement on 25 of 25
    (2026-11-06)."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 10, ((0.4, 0.0, 9), (0.0, 0.0, 9)), 2000, su=0.3, sv=0.2)
    data = data_of(cs, 10, 2)
    return data, sampled(data, Sampling(chains=2, warmup=400, draws=400, target_accept=0.9, max_depth=10,
                                        parametrization=NonCentered()))


def test_a_fit_is_a_function_of_its_inputs() -> None:
    """Two chains of 8 draws, so each chain's own seed is exercised: a sampler seeded at random fails the equality, and
    a digest that ignores `draws` fails the inequality (both fault-injected 2026-11-05)."""
    cs, _ = simulate(np.random.default_rng(0), 6, ((0.3, 0.0, 9),), 60)
    data = data_of(cs, 6, 1)
    short = Sampling(chains=2, warmup=20, draws=8, target_accept=0.9, max_depth=10, parametrization=NonCentered())
    a, b = sampled(data, short), sampled(data, short)
    assert a.digest == b.digest
    assert np.array_equal(a.percentile_draws(0)[1], b.percentile_draws(0)[1])
    c = sampled(data, Sampling(chains=2, warmup=20, draws=9, target_accept=0.9, max_depth=10,
                               parametrization=NonCentered()))
    assert c.digest != a.digest and c.sampling.draws == 9


@pytest.mark.slow
def test_it_agrees_with_the_fit_at_the_mode_where_the_data_are_plentiful(rich) -> None:  # type: ignore[no-untyped-def]
    data, post = rich
    mode = fit(data, priors=PRIORS, fitting=FITTING)
    for s in range(2):
        target = PercentileVariance(instrument=f"instrument{s}", items=mode.rated(s))
        at_mode = target.functionals(mode, Space(mode)).means
        drawn = post.percentile_draws(s, mode.rated(s))[1].mean(axis=0)
        assert float(np.max(np.abs(at_mode - drawn))) < 0.02


def test_one_judgment_leaves_the_pair_undetermined() -> None:
    """One judgment under one instrument: the design leaves out all four instrument terms (u reads the residual's rows;
    v, w and z sit at one level, the order advantage's), and every readout still answers: no spread and no prior mass
    for a term the model does not hold, and the diagnostics over what it kept."""
    post = sampled(data_of([Comparison(instrument=0, first=0, second=1,
                                       first_won=1.0, first_affine=0.0, second_affine=0.0)], 2, 1), SMALL)
    assert post.model.left_out == frozenset(range(4))
    for e in post.percentiles(0).values():
        assert 0.0 < e.lo < e.value < e.hi < 1.0
        assert e.hi - e.lo > 0.5
    assert post.terms(0).spreads == (None, None, None, None)
    assert post.spread_prior_mass(0) == (None, None, None, None)
    assert math.isfinite(post.diagnostics().r_hat_max)


def test_an_instrument_that_never_compared_across_affinity_has_no_bonus() -> None:
    """Which instruments have a bonus is the data's design, not the draws'; that the bonus is recovered is
    `test_removing_the_affinity_bonus_moves_percentiles_as_simulated`'s (slow)."""
    grp = np.array([0] * 6 + [1] * 6)
    cs, _ = simulate(np.random.default_rng(4), 12, ((0.0, 1.0, 0), (0.0, 0.0, 9)), 800, group=grp)
    post = sampled(data_of(cs, 12, 2), TINY)
    assert post.terms(1).affinity_bonus is None
    bonus = post.terms(0).affinity_bonus
    assert bonus is not None and bonus.lo <= bonus.value <= bonus.hi


def test_the_order_advantage_is_recovered_within_its_interval() -> None:
    """350 comparisons: it held on 25 of 25 redrawn stores there and at 250, 23 at 500 and 22 at 180 (the interval
    misses the truth now and then at any size), and the order advantage taken with the wrong sign fails it 25 of 25
    (2026-11-06)."""
    cs, _ = simulate(np.random.default_rng(5), 8, ((0.8, 0.0, 9),), 350)
    t = sampled(data_of(cs, 8, 1), SMALL).terms(0)
    assert t.order_advantage.lo < 0.8 < t.order_advantage.hi
    assert abs(t.order_advantage.value - 0.8) < 0.35
    # one instrument: its quality offsets would read the residual's rows, so the design leaves them out
    assert t.spreads.quality_offset is None
    for sp in t.spreads[1:]:
        assert sp is not None and sp.lo <= sp.value <= sp.hi


def _mixed(data: ComparisonData[str, str]) -> Posterior[str, str]:
    """`data`'s posterior as a consumer gets one: used only if its chains mixed (`sample_gated`)."""
    return sample_gated(data, sampling=SMALL, priors=PRIORS, gate=GATE, check=Posterior.diagnostics)


@pytest.mark.slow
def test_the_prior_mass_marks_a_spread_the_data_did_not_move() -> None:
    """One spread, intransitivity (a pair's own deviation), unmoved and then moved. Every pair judged about once:
    nothing can be learned about a pair's own deviation, and the spread's interval keeps the prior's mass (0.906 at
    the least over 200 sampler seeds). Large deviations, each pair judged about a dozen times by each instrument: the
    spread is pinned far from where the prior puts it (0.043 at 4 chains of 1000 draws; 0.042 median, 0.048 at most
    over 100 seeds at SMALL, both on 700 comparisons). On the 1,200 it has now, about twenty a pair, it held on 25 of
    25 redrawn stores; on 23 at 1,500 and 900 and 21 at 700. Every failure at 1,200 and above, and one at 700 and at
    900, was `NotMixed`: about one moved store in 25 the gate refuses after its retry. A prior mass taken over the
    posterior's own draws fails it 25 of 25 (2026-11-06).

    The moved store used to be large quality offsets seen by two instruments, read at index 0, and that spread is
    not pinned: the shared quality absorbs the instruments' mean offset and the data fix only the sum of their offset
    variances (correlation -0.47 between the two), so instrument 0's interval reaches down to 0.12 and its prior
    mass reads 0.69 at 8 chains of 1000 draws. It passed only where 2 chains of 300 draws never reached that tail,
    which depends on the CPU's floating-point path: every CI run on one runner type read 0.7755."""
    cs, _ = simulate(np.random.default_rng(6), 12, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 130)
    unmoved = _mixed(data_of(cs, 12, 2)).spread_prior_mass(0)[2]
    assert unmoved is not None and unmoved > 0.8
    cs, _ = simulate(np.random.default_rng(7), 8, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 1200, sw=2.0)
    moved = _mixed(data_of(cs, 8, 2)).spread_prior_mass(0)[2]
    assert moved is not None and moved < 0.1


@pytest.mark.slow
def test_predict_draws_unseen_effects_from_their_prior(rich) -> None:  # type: ignore[no-untyped-def]
    data, post = rich
    pct = post.percentiles(0)
    best = max(pct, key=lambda t: pct[t].value)
    worst = min(pct, key=lambda t: pct[t].value)
    p_seen, p_unseen = post.predict([
        Candidate(instrument="instrument0", first=best, second=worst, first_affine=0.0,
                  second_affine=0.0),
        Candidate(instrument="instrument0", first="item998", second="item999", first_affine=0.0,
                  second_affine=0.0)], new={}, covariates={})
    assert p_seen > 0.7 and abs(p_unseen - 0.5) < 0.15


def test_predict_names_an_instrument_not_in_the_data(every_term) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="instrument"):
        every_term.predict([Candidate(instrument="nobody", first="item000", second="item001", first_affine=0.0,
                                      second_affine=0.0)], new={}, covariates={})


def test_the_gate_refuses_an_under_run_chain(every_term) -> None:  # type: ignore[no-untyped-def]
    """Two chains of 8 draws: no effective sample size reaches the gate's 100. A gate that passes everything fails it
    (2026-11-06)."""
    short = sampled(every_term.data, Sampling(chains=2, warmup=20, draws=8, target_accept=0.9, max_depth=10,
                                              parametrization=NonCentered()))
    assert GATE.violations(short.diagnostics())


@pytest.mark.slow
def test_the_gate_passes_an_adequate_chain(rich) -> None:  # type: ignore[no-untyped-def]
    """Adequate is 2 chains of 300 warmup and 500 draws on the rich store: the default gate passed it on 25 of 25
    redrawn stores of 2,000 and of 1,500, 23 of 25 of 2,500 (2026-11-06)."""
    data, _ = rich
    adequate = sampled(data, Sampling(chains=2, warmup=300, draws=500, target_accept=0.9, max_depth=10,
                                      parametrization=NonCentered()))
    assert GATE.violations(adequate.diagnostics()) == []


def test_a_percentile_needs_two_items_and_they_must_be_rated(every_term) -> None:  # type: ignore[no-untyped-def]
    post = every_term
    with pytest.raises(ValueError, match="share of the others"):
        post.percentile_draws(0, ("item000",))
    with pytest.raises(ValueError, match="not rated"):
        post.percentile_draws(0, ("item000", "item999"))


def test_unseen_effects_are_drawn_once_per_effect(every_term) -> None:  # type: ignore[no-untyped-def]
    """Two candidates naming the same unseen item share its draw, so a batch's verdicts are
    jointly the posterior predictive's: the same candidate twice gives the same column.
    FAULT INJECTION: drawing unseen effects per candidate, as `predict` did before -> the two
    columns differ."""
    post = every_term
    c = Candidate(instrument="instrument0", first="item998", second="item000", first_affine=0.0,
                  second_affine=0.0)
    w = post.win_draws([c, c], np.random.default_rng(0), new={}, covariates={})
    assert w.shape == (post.n_draws, 2)
    assert np.array_equal(w[:, 0], w[:, 1])


def test_predict_is_the_mean_of_the_win_draws(every_term) -> None:  # type: ignore[no-untyped-def]
    post = every_term
    cs = [Candidate(instrument="instrument0", first="item000", second="item001",
                    first_affine=0.0, second_affine=0.0),
          Candidate(instrument="instrument1", first="item002", second="item998",
                    first_affine=1.0, second_affine=0.0)]
    rng = np.random.default_rng(int(post.digest[8:16], 16))
    assert np.allclose(post.predict(cs, new={}, covariates={}), post.win_draws(cs, rng, new={}, covariates={}).mean(axis=0))


def test_under_plain_bradley_terry_it_is_the_plain_percentile() -> None:
    """Defined without the model, so with every other term zero it is plain Bradley-Terry's:
    each item's mean over the others of expit(q_a - q_b), in every draw. The terms are zeroed in
    the draws themselves."""
    cs, _ = simulate(np.random.default_rng(3), 12, ((0.0, 0.0, 9),), 400)
    post = sampled(data_of(cs, 12, 1), TINY)
    others = np.ones(post._eff.shape[1], dtype=bool)
    others[post.model.epsilon] = False
    post._eff[:, others] = 0.0                               # every term but quality zeroed
    post._sig[:] = 0.0                                       # an unread sensitivity's prior draw too
    items, drawn = post.percentile_draws(0)
    q = post._q[:, [post.data.items.index(t) for t in items]]
    n = len(items)
    plain = np.stack([(expit(q[:, [a]] - q).sum(axis=1) - 0.5) / (n - 1) for a in range(n)], axis=1)
    assert float(np.max(np.abs(drawn - plain))) < 1e-12


@pytest.mark.slow
def test_removing_the_affinity_bonus_moves_percentiles_as_simulated() -> None:
    """Measured earlier: bonus 1.491 for a true 1.5; mean error to the bonus-free truth 0.027, to the
    biased one 0.117. On 2,500 comparisons and 2 chains of 200, not 4,000 and SMALL. Over 25 redrawn stores the bonus
    read 1.59 on average with a standard deviation of 0.19 (1.20 to 1.92; 0.12 at 4,000), so it is asserted within
    0.5: that held on 25 of 25 there and at 3,000, 24 at 2,000, where within 0.3 held on 20 at 2,500 and 24 at 4,000.
    A percentile that keeps the bonus fails it 25 of 25 (2026-11-06)."""
    rng = np.random.default_rng(6)
    grp = np.array([0] * 20 + [1] * 20)
    cs, truth = simulate(rng, 40, ((0.0, 1.5, 0), (0.0, 0.0, 1), (0.0, 0.0, 2)), 2500, group=grp)
    post = sampled(data_of(cs, 40, 3), Sampling(chains=2, warmup=200, draws=200, target_accept=0.9, max_depth=10,
                                                parametrization=NonCentered()))
    bonus = post.terms(0).affinity_bonus
    assert bonus is not None and abs(bonus.value - 1.5) < 0.5
    est = {post.data.items.index(t): e.value for t, e in post.percentiles(0).items()}
    rated = sorted(est)
    clean = true_percentiles(truth, 0, rated)
    q = truth.q
    biased = {t: np.mean([expit(q[t] - q[r] + 1.5 * (float(grp[t] == 0) - float(grp[r] == 0)))
                          for r in rated if r != t]) for t in rated}
    to_clean = np.mean([abs(est[t] - clean[t]) for t in rated])
    to_biased = np.mean([abs(est[t] - biased[t]) for t in rated])
    assert to_clean < to_biased / 2


@pytest.mark.slow
def test_a_pair_compared_many_times_converges_to_its_observed_rate() -> None:
    """Measured earlier: fitted 0.786, observed 0.800, the qualities alone predict 0.383. The fitted
    rate is the posterior predictive of the pair, both presentation orders averaged."""
    rng = np.random.default_rng(4)
    cs, truth = simulate(rng, 20, ((0.0, 0.0, 9),), 1500)
    extra = []
    for k in range(400):
        a, b = (0, 1) if k % 2 == 0 else (1, 0)
        zero_wins = rng.random() < 0.8
        extra.append(Comparison(instrument=0, first=a, second=b,
                                first_won=float(zero_wins) if a == 0 else float(not zero_wins),
                                first_affine=0.0, second_affine=0.0))
    data = data_of(cs + extra, 20, 1)
    post = sampled(data, SMALL)
    pair = [c for c in cs + extra if {c.first, c.second} == {0, 1}]
    observed = np.mean([c.first_won if c.first == 0 else 1 - c.first_won for c in pair])
    first, second = data.items[0], data.items[1]
    shown_first, shown_second = post.predict([
        Candidate(instrument="instrument0", first=first, second=second, first_affine=0.0,
                  second_affine=0.0),
        Candidate(instrument="instrument0", first=second, second=first, first_affine=0.0,
                  second_affine=0.0)], new={}, covariates={})
    fitted = 0.5 * (shown_first + 1.0 - shown_second)
    assert abs(fitted - observed) < 0.05
    assert abs(fitted - expit(truth.q[0] - truth.q[1])) > 0.2


def test_an_instrument_that_rated_two_items_still_gets_percentiles() -> None:
    rng = np.random.default_rng(9)
    cs, _ = simulate(rng, 10, ((0.0, 0.0, 9), (0.0, 0.0, 8)), 300)
    cs = [c for c in cs if c.instrument == 0] + [Comparison(instrument=1, first=0, second=1,
                                                            first_won=1.0, first_affine=0.0, second_affine=0.0)]
    est = sampled(data_of(cs, 10, 2), TINY).percentiles(1)      # strict intervals: 25 of 25 sampler seeds
    assert len(est) == 2
    for e in est.values():
        assert 0.0 < e.value < 1.0 and e.lo < e.value < e.hi


def test_labels_are_opaque_and_looked_up_by_label() -> None:
    """Items and instruments are whatever hashable labels the caller chose, and come back typed
    as the caller's (the `assert_type`s are checked by mypy, which CI runs over this file)."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 6, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 300)
    items = tuple(("q", k) for k in range(6))
    instruments = (("grader", "a"), ("grader", "b"))
    post = sampled(ComparisonData.of(items, instruments, cs, Decomposition.none(len(items)),
                                     instrument_decomposition=InstrumentDecomposition.independent(len(instruments))),
                   TINY)
    assert_type(post, Posterior[tuple[str, int], tuple[str, str]])
    i = post.index(("grader", "b"))
    assert i == 1 and post.count(i) == sum(1 for c in cs if c.instrument == 1)
    pct = post.percentiles(i)
    assert_type(pct, dict[tuple[str, int], Estimate])
    assert set(post.rated(i)) == set(pct) <= set(items)


def test_a_percentile_needs_two_rated_items_and_names_the_instrument() -> None:
    cs = [Comparison(instrument=0, first=0, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0),
          Comparison(instrument=1, first=1, second=0, first_won=0.0, first_affine=0.0, second_affine=0.0)]
    post = sampled(data_of(cs, 2, 2), TINY)
    with pytest.raises(ValueError, match="instrument1"):
        post.percentile_draws(1, ["item000"])


# --- sample_gated: a fit is used only if its chains mixed ---------------------------------------


def _tiny_data() -> ComparisonData[str, str]:
    return data_of([Comparison(instrument=0, first=0, second=1,
                               first_won=1.0, first_affine=0.0, second_affine=0.0)], 2, 1)


def _diagnosed(r_hat: float) -> Diagnostics:
    return Diagnostics(r_hat_max=r_hat, r_hat_worst="sigma[0]", ess_min=1e9, ess_worst="sigma[0]", divergences=0)


def test_a_fit_that_passes_its_gate_is_returned_as_sampled() -> None:
    post = sample_gated(_tiny_data(), sampling=TINY, priors=PRIORS, gate=GATE,
                        check=lambda p: _diagnosed(1.0))
    assert post.sampling == TINY


def test_a_fit_that_fails_its_gate_is_sampled_again_at_twice_the_length() -> None:
    post = sample_gated(_tiny_data(), sampling=TINY, priors=PRIORS, gate=GATE,
                        check=lambda p: _diagnosed(2.0 if p.sampling == TINY else 1.0))
    assert post.sampling == TINY.longer()


def test_a_fit_that_fails_twice_is_refused_naming_what_failed() -> None:
    with pytest.raises(NotMixed, match=r"R-hat 2\.000 exceeds 1\.05 \(sigma\[0\]\)") as refused:
        sample_gated(_tiny_data(), sampling=TINY, priors=PRIORS, gate=GATE,
                     check=lambda p: _diagnosed(2.0))
    assert refused.value.violations == ("R-hat 2.000 exceeds 1.05 (sigma[0])",)


def test_every_sampler_setting_is_stated() -> None:
    """Each changes a fit, so the caller states it where it is configured: no default answers for a caller that forgot
    one (the required-parameter rule)."""
    with pytest.raises(TypeError):
        Sampling(chains=2, warmup=20, draws=8)                                   # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Gate()                                                                   # type: ignore[call-arg]
    data = data_of([Comparison(instrument=0, first=0, second=1,
                               first_won=1.0, first_affine=0.0, second_affine=0.0)], 2, 1)
    with pytest.raises(TypeError):
        sample(data, sampling=TINY, seed=None)                                   # type: ignore[call-arg]
    with pytest.raises(TypeError):
        sample(data, TINY, PRIORS, seed=None)                                    # type: ignore[call-arg]


def test_a_posterior_is_rebuilt_from_its_draws_without_sampling(every_term: Posterior[str, str]) -> None:
    """A fit is a function of its inputs, so its draws can be kept as a cache keyed by its digest: rebuilt from them,
    the posterior is the one sampled, every readout to the last digit."""
    again = rebuilt(every_term.data, priors=PRIORS, draws=every_term.draws())
    assert again.digest == every_term.digest and again.n_draws == every_term.n_draws
    assert again.percentiles(0) == every_term.percentiles(0)
    assert again.diagnostics() == every_term.diagnostics()
    np.testing.assert_array_equal(again.residual_draws(), every_term.residual_draws())


def test_draws_of_another_model_are_refused(every_term: Posterior[str, str]) -> None:
    with pytest.raises(ValueError, match="this model has"):
        rebuilt(_tiny_data(), priors=PRIORS, draws=every_term.draws())
