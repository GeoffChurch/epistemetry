"""`AdoptKeepAskByStake`: `AdoptKeepAsk`'s calls judged by what a wrong call loses, the arm's net value |g - r c| at
each rate of the owner's bracket, averaged over the bracket's weighted rate points; an ask is free and queued, the
owner answering it at the true rate from the screen's posterior means (GeoffChurch/reblock's realized loss, its item
7)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.design.decide import (ADOPT, ASK, KEEP, Action, AdoptKeepAsk, AdoptKeepAskByStake, Evidence,
                                       StandardErrors, Valuation, ValueOfInformation, kg_star, recorded)
from epistemetry.stats.urn import FinitePopulation

ENDS = AdoptKeepAskByStake(rates=(0.01, 0.1), weights=(0.5, 0.5), uses=1.0)


def _draws(*rows: tuple[list[float], list[float]]) -> np.ndarray:
    """One draw per row: the arms' gains, then their extra costs."""
    return np.array([gains + extras for gains, extras in rows])


def test_the_risk_is_each_rate_s_bayes_loss_averaged_over_the_bracket() -> None:
    # One arm, two draws (gain 2 or -0.2, 10 more cost). At 0.01 its net value is 1.9 or -0.3: mean 0.8, so adopt,
    # losing 0.3 in half the draws (0.15). At 0.1 it is 1 or -1.2: mean -0.1, so keep, losing 1 in half (0.5).
    draws = _draws(([2.0], [10.0]), ([-0.2], [10.0]))
    assert float(ENDS.risk(draws)) == pytest.approx(0.5 * 0.15 + 0.5 * 0.5)


def test_the_risk_sums_over_arms() -> None:
    one = _draws(([2.0], [10.0]), ([-0.2], [10.0]))
    other = _draws(([0.3], [1.0]), ([0.1], [3.0]))
    both = np.hstack([one[:, :1], other[:, :1], one[:, 1:], other[:, 1:]])
    assert float(ENDS.risk(both)) == pytest.approx(float(ENDS.risk(one)) + float(ENDS.risk(other)))


def test_the_rates_are_weighted() -> None:
    draws = _draws(([2.0], [10.0]), ([-0.2], [10.0]))
    skewed = AdoptKeepAskByStake(rates=(0.01, 0.1), weights=(0.9, 0.1), uses=1.0)
    assert float(skewed.risk(draws)) == pytest.approx(0.9 * 0.15 + 0.1 * 0.5)


def test_a_call_that_turns_on_the_rate_is_asked() -> None:
    # gain 2 for 10 more: worth it at 0.1 (2 > 1) and at 0.01; gain 0.5: at 0.01 only; gain -0.1: never
    exact = _draws(([2.0, 0.5, -0.1], [10.0, 10.0, 10.0]))
    np.testing.assert_array_equal(ENDS.decide(exact), [ADOPT, ASK, KEEP])
    # known exactly, an asked arm loses nothing: the owner answers at the true rate
    assert float(ENDS.risk(exact)) == 0.0


def test_on_decisive_data_it_calls_as_adopt_keep_ask_does() -> None:
    """With the bracket's ends among its rate points, an exactly known arm gets AdoptKeepAsk's call (the net value
    is linear in the rate, so a call holds over the bracket exactly when it holds at both ends)."""
    zero_one = AdoptKeepAsk(low=0.01, high=0.1, price=1.0)          # its price is not read: only its calls are
    inner = AdoptKeepAskByStake(rates=(0.01, 0.03, 0.1), weights=(0.25, 0.5, 0.25), uses=1.0)
    for gains, extras in (([2.0, 0.5, -0.1], [10.0, 10.0, 10.0]), ([0.0, -0.5], [-10.0, -10.0])):
        exact = _draws((gains, extras))
        np.testing.assert_array_equal(inner.decide(exact), zero_one.decide(exact))
    rng = np.random.default_rng(0)
    decisive = np.column_stack([rng.uniform(1.5, 2.5, 500), rng.uniform(5.0, 10.0, 500)])   # worth it at every rate
    np.testing.assert_array_equal(inner.decide(decisive), zero_one.decide(decisive))
    assert inner.decide(decisive)[0] == ADOPT


def test_a_tie_in_the_mean_keeps() -> None:
    # no extra cost and a mean gain of exactly zero: the net value's mean is 0 at every rate
    np.testing.assert_array_equal(ENDS.decide(_draws(([1.0], [0.0]), ([-1.0], [0.0]))), [KEEP])


def test_regret_is_zero_when_every_draw_agrees_with_the_decision() -> None:
    draws = _draws(([2.0, -1.0], [10.0, 5.0]), ([3.0, -2.0], [10.0, 1.0]))     # adopt and keep at every rate
    np.testing.assert_array_equal(ENDS.decide(draws), [ADOPT, KEEP])
    np.testing.assert_array_equal(ENDS.regret(draws), [0.0, 0.0])


def test_regret_is_a_draw_s_loss_and_its_mean_the_risk() -> None:
    draws = _draws(([2.0], [10.0]), ([-0.2], [10.0]))
    # the decision is adopt at 0.01, keep at 0.1: the first draw loses 0 at 0.01 and 1 at 0.1, the second 0.3 and 0
    np.testing.assert_allclose(ENDS.regret(draws), [0.5 * 1.0, 0.5 * 0.3])
    rng = np.random.default_rng(1)
    many = np.concatenate([rng.normal(0.3, 0.5, (3, 400, 1)), rng.normal(5.0, 2.0, (3, 400, 1))], axis=-1)
    np.testing.assert_allclose(ENDS.regret(many).mean(-1), ENDS.risk(many), rtol=1e-12, atol=1e-15)


def test_it_vectorizes_over_leading_axes() -> None:
    rng = np.random.default_rng(2)
    draws = np.concatenate([rng.normal(0.4, 0.6, (5, 300, 2)), rng.normal(6.0, 2.0, (5, 300, 2))], axis=-1)
    assert ENDS.risk(draws).shape == (5,)
    np.testing.assert_allclose(ENDS.risk(draws), [float(ENDS.risk(d)) for d in draws])
    assert ENDS.regret(draws).shape == (5, 300)


def test_the_rates_and_weights_are_validated() -> None:
    Points = tuple[tuple[float, ...], tuple[float, ...]]
    bad_rates: list[Points] = [((0.1, 0.01), (0.5, 0.5)), ((0.0, 0.1), (0.5, 0.5)), ((0.01, float("inf")), (0.5, 0.5)),
                               ((0.01, 0.01), (0.5, 0.5)), ((), ())]
    for rates, weights in bad_rates:
        with pytest.raises(ValueError, match="rates"):
            AdoptKeepAskByStake(rates=rates, weights=weights, uses=1.0)
    bad_weights: list[Points] = [((0.01, 0.1), (0.5, 0.6)), ((0.01, 0.1), (1.0, 0.0)), ((0.01, 0.1), (1.0,)),
                                 ((0.01, 0.1), (0.5, float("nan")))]
    for rates, weights in bad_weights:
        with pytest.raises(ValueError, match="weights"):
            AdoptKeepAskByStake(rates=rates, weights=weights, uses=1.0)
    with pytest.raises(ValueError, match="gains"):
        ENDS.risk(np.zeros((10, 3)))
    for uses in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="uses"):
            AdoptKeepAskByStake(rates=(0.01, 0.1), weights=(0.5, 0.5), uses=uses)


def test_the_risk_is_the_loss_over_every_use_the_call_governs() -> None:
    draws = _draws(([2.0], [10.0]), ([-0.2], [10.0]))
    ten = AdoptKeepAskByStake(rates=(0.01, 0.1), weights=(0.5, 0.5), uses=10.0)
    assert float(ten.risk(draws)) == pytest.approx(10 * float(ENDS.risk(draws)))
    np.testing.assert_allclose(ten.regret(draws), 10 * ENDS.regret(draws))
    np.testing.assert_array_equal(ten.decide(draws), ENDS.decide(draws))


def test_its_price_is_the_weighted_mean_rate() -> None:
    skewed = AdoptKeepAskByStake(rates=(0.01, 0.1), weights=(0.9, 0.1), uses=820.0)
    assert skewed.price == pytest.approx(0.9 * 0.01 + 0.1 * 0.1)


def test_stopping_at_its_price_stops_when_the_owner_expects_to_lose_by_measuring() -> None:
    """A measurement's expected utility to the owner is its value (the loss it removes over the uses, in gain) less
    its cost at the true rate, whose expectation over the bracket is the cost times the mean rate: so
    `ValueOfInformation` on evidence at the target's own price is met exactly when every measurement's is
    negative."""
    target = AdoptKeepAskByStake(rates=(0.01, 0.1), weights=(0.5, 0.5), uses=820.0)
    rule = ValueOfInformation(margin=StandardErrors(k=0.0))
    for value, cost in ((10.0, 100.0), (10.0, 200.0), (60.0, 1000.0), (54.0, 1000.0)):
        evidence = Evidence(valuations=(Valuation(label="+1", value=value, se=0.0, cost=cost),), level=math.nan,
                            level_se=math.nan, price=target.price, draws=np.zeros((1, 2)))
        assert rule.met_reading(recorded(rule.reading(evidence))) == (value - target.price * cost < 0)


def test_seeing_the_whole_population_is_worth_the_risk_now() -> None:
    """Its value is in the gain's units: a measurement that settles every arm is worth what a call now would lose."""
    rng = np.random.default_rng(3)
    seen = np.column_stack([rng.normal(0.5, 0.8, 12), rng.normal(10.0, 1.0, 12)])   # break-even inside the bracket
    b = FinitePopulation(population=60, observed=seen)
    now = float(ENDS.risk(b.draw(np.eye(2), np.random.default_rng(4), draws=200000)))
    _, vals = kg_star(b, np.eye(2), ENDS, [Action(label=f"+{h}", take=h, cost=1.0) for h in (4, 48)],
                      rng=np.random.default_rng(5), outer=4000, inner=20, blocks=10)
    assert 0.0 < vals[0].value < vals[1].value
    assert abs(vals[1].value - now) < 3 * vals[1].se
