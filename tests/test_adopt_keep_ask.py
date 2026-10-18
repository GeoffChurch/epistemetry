"""`AdoptKeepAsk`: adopt an arm when its gain is worth its extra cost at every rate in a bracket, keep the base when
at none, and ask the owner when the call turns on the rate (GeoffChurch/REU_Slum_Optimization's seqscreen calls)."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.design.decide import ADOPT, ASK, KEEP, Action, AdoptKeepAsk, kg_star
from epistemetry.stats.urn import FinitePopulation

#: The price the targets here state; no stop here compares a value per cost against it.
UNREAD = 1.0

T = AdoptKeepAsk(low=0.01, high=0.1, price=UNREAD)


def _exact(gains: list[float], extras: list[float]) -> np.ndarray:
    return np.array([gains + extras])                     # one draw: the arms' gains, then their extra costs


def test_the_call_holds_at_every_rate_or_is_asked() -> None:
    # gain 2 for 10 more: worth it at 0.1 (2 > 1) and at 0.01; gain 0.5: worth it at 0.01 only; gain -0.1: never
    np.testing.assert_array_equal(T.decide(_exact([2.0, 0.5, -0.1], [10.0, 10.0, 10.0])), [ADOPT, ASK, KEEP])


def test_a_cheaper_arm_that_loses_nothing_is_adopted_and_one_that_loses_is_asked() -> None:
    # 10 cheaper: gain 0 is worth it at every rate; a loss of 0.5 is repaid at 0.1 (by 1) but not at 0.01 (by 0.1)
    np.testing.assert_array_equal(T.decide(_exact([0.0, -0.5], [-10.0, -10.0])), [ADOPT, ASK])


def test_the_decision_is_each_arm_s_likeliest_call_and_the_risk_its_miss_probability() -> None:
    rng = np.random.default_rng(0)
    gains = rng.normal(0.6, 0.3, size=(4000, 1))
    draws = np.hstack([gains, np.full((4000, 1), 10.0)])
    adopt, keep = (gains[:, 0] > 1.0).mean(), (gains[:, 0] < 0.1).mean()
    probs = [keep, 1 - adopt - keep, adopt]
    assert T.decide(draws)[0] == [KEEP, ASK, ADOPT][int(np.argmax(probs))]
    assert float(T.risk(draws)) == pytest.approx(1 - max(probs))
    np.testing.assert_allclose(T.regret(draws[None]).mean(-1), T.risk(draws[None]), atol=1e-12)


def test_the_bracket_must_be_ordered_and_the_functionals_paired() -> None:
    for low, high in ((0.1, 0.01), (-0.1, 0.1), (0.1, float("inf"))):
        with pytest.raises(ValueError, match="bracket"):
            AdoptKeepAsk(low=low, high=high, price=UNREAD)
    with pytest.raises(ValueError, match="gains"):
        T.risk(np.zeros((10, 3)))


def test_it_values_more_units_on_the_urn() -> None:
    """A unit's gain and extra cost are two columns of one ball, so they stay paired through the urn."""
    rng = np.random.default_rng(1)
    seen = np.column_stack([rng.normal(1.0, 0.5, 12), rng.normal(10.0, 1.0, 12)])      # near adopt's edge, 0.1 x 10
    b = FinitePopulation(population=100, observed=seen)
    _, vals = kg_star(b, np.eye(2), T, [Action(label=f"+{h}", take=h, cost=1.0) for h in (2, 20, 88)],
                      rng=np.random.default_rng(2), outer=400, inner=100, blocks=10)
    assert vals[0].value < vals[1].value < vals[2].value
