"""`epistemetry.stats.corp`: the CORP reliability curve and score decomposition, on cases worked by hand."""
from __future__ import annotations

import math

import numpy as np
import pytest

from scipy.optimize import isotonic_regression
from scipy.special import xlogy

from epistemetry.stats.corp import corp, log_loss, pav


def test_pav_pools_the_violators_and_the_scores_split_exactly() -> None:
    """Outcomes 0, 1, 0, 1 at 0.2, 0.4, 0.6, 0.8: the middle pair violates the order and pools to
    1/2. Brier: score 0.2, recalibrated 0.125, climatology 0.25. Log: the recalibrated calls at 0
    and 1 score 0 (0 log 0), the pooled pair log 2 each."""
    r = corp(p=np.array([0.2, 0.4, 0.6, 0.8]), outcome=np.array([0.0, 1.0, 0.0, 1.0]))
    np.testing.assert_allclose(r.curve.recalibrated, [0.0, 0.5, 0.5, 1.0])
    assert r.calls == 4 and r.base_rate == 0.5
    assert r.brier.score == pytest.approx(0.2)
    assert (r.brier.mcb, r.brier.dsc, r.brier.unc) == pytest.approx((0.075, 0.125, 0.25))
    assert r.log.unc == pytest.approx(math.log(2))
    assert r.log.dsc == pytest.approx(math.log(2) / 2)
    for d in (r.log, r.brier):
        assert d.score == pytest.approx(d.mcb - d.dsc + d.unc)


def test_equal_forecasts_are_one_point_weighted_by_their_calls() -> None:
    """Two calls at 0.5 (one won) and one at 0.3 (won): the points are 1 at 0.3 and 1/2 at 0.5
    with weight 2, which violate the order and pool to 2/3 at both."""
    r = corp(p=np.array([0.5, 0.3, 0.5]), outcome=np.array([1.0, 1.0, 0.0]))
    np.testing.assert_array_equal(r.curve.p, [0.3, 0.5])
    np.testing.assert_array_equal(r.curve.n, [1, 2])
    np.testing.assert_allclose(r.curve.recalibrated, [2 / 3, 2 / 3])
    assert r.brier.dsc == pytest.approx(0.0, abs=1e-15)   # recalibrated to the base rate


def test_terms_are_non_negative_and_a_calibrated_forecast_has_no_mcb() -> None:
    """Over random forecasts MCB and DSC are never negative; outcomes drawn at the forecast leave
    little MCB, and the forecast replaced by its own recalibration leaves none."""
    rng = np.random.default_rng(0)
    p = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < p).astype(np.float64)
    for q in (p, p ** 3, np.full_like(p, 0.5)):
        r = corp(p=q, outcome=y)
        for d in (r.log, r.brier):
            assert d.mcb >= -1e-12 and d.dsc >= -1e-12
            assert d.score == pytest.approx(d.mcb - d.dsc + d.unc)
    assert corp(p=p, outcome=y).brier.mcb < 0.01
    assert corp(p=p ** 3, outcome=y).brier.mcb > 0.05
    fit = corp(p=p, outcome=y)
    recal = fit.curve.recalibrated[np.searchsorted(fit.curve.p, p)]
    again = corp(p=recal, outcome=y)
    assert again.brier.mcb == pytest.approx(0.0, abs=1e-12)
    assert again.log.mcb == pytest.approx(0.0, abs=1e-12)


def test_a_certain_forecast_proved_wrong_scores_infinity() -> None:
    assert corp(p=np.array([1.0, 0.5]), outcome=np.array([0.0, 1.0])).log.score == math.inf


@pytest.mark.parametrize(("p", "y"), [([0.5], [0.5]), ([1.2], [1.0]), ([0.5, 0.5], [1.0]), ([], [])])
def test_refuses_what_is_not_a_forecast_and_an_outcome(p: list[float], y: list[float]) -> None:
    with pytest.raises(ValueError, match="corp:"):
        corp(p=np.array(p), outcome=np.array(y))


def test_pav_and_the_log_score_agree_with_scipy() -> None:
    """The numpy PAV against scipy's isotonic regression, and 0 log 0 against `xlogy`, on random
    weighted values with ties and on outcomes at the bounds."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = rng.integers(0, 6, size=40) / 5.0
        w = rng.integers(1, 4, size=40).astype(np.float64)
        np.testing.assert_allclose(pav(v, weights=w),
                                   isotonic_regression(v, weights=w, increasing=True).x, atol=1e-12)
    p = np.array([0.0, 0.3, 1.0, 0.7, 1.0, 0.0])
    y = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(log_loss(p, y), -(xlogy(y, p) + xlogy(1.0 - y, 1.0 - p)),
                                   rtol=1e-15)
