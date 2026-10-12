"""Adaptive inference beside the decisions (docs/superpowers/specs/2026-10-11-decision-layer-design.md §4, step 6):
the decision record a ledger keeps, audit probabilities, and the active-inference (AIPW) estimator that stays
unbiased when units are stopped early on a forecast and a randomised share is audited to completion."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.design.adaptive import Decision, active_inference_mean, audit_probability, audit_share_for_information
from epistemetry.design.decide import Valuation


def test_audit_share_for_information() -> None:
    """n_eff / n = 1 / (1 + (1/pi - 1) rho^2) >= keep  <=>  pi >= rho^2 / (rho^2 + 1/keep - 1)."""
    assert audit_share_for_information(0.5, keep=0.8) == pytest.approx(0.5)
    assert audit_share_for_information(0.2, keep=0.8) == pytest.approx(0.04 / 0.29)
    assert audit_share_for_information(0.0, keep=0.8) == 0.0
    with pytest.raises(ValueError):
        audit_share_for_information(0.3, keep=1.0)


def test_audit_probability_scales_with_uncertainty_and_cost_and_respects_its_floor() -> None:
    p = audit_probability(residual_sd=1.0, remaining_cost=100.0, scale=1.0, floor=0.1)
    assert p == pytest.approx(0.1)
    assert audit_probability(residual_sd=4.0, remaining_cost=100.0, scale=1.0, floor=0.1) == pytest.approx(0.4)
    assert audit_probability(residual_sd=40.0, remaining_cost=1.0, scale=1.0, floor=0.1) == 1.0
    with pytest.raises(ValueError):
        audit_probability(residual_sd=1.0, remaining_cost=0.0, scale=1.0, floor=0.1)
    with pytest.raises(ValueError):
        audit_probability(residual_sd=1.0, remaining_cost=1.0, scale=1.0, floor=0.0)


def test_active_inference_is_unbiased_where_trusting_the_forecasts_is_not() -> None:
    """Units stopped on a biased forecast; audit coins with propensities that depend on the forecast's uncertainty.
    Over many campaigns each standard error's 95% interval covers its own estimand ~95% of the time (the campaign's
    mean through the audit coins; the population's, 1.0, through the units too); the forecast mean is off by the
    forecaster's bias."""
    rng = np.random.default_rng(0)
    n, reps = 400, 2000
    cover, cover_pop, naive = [], [], []
    for _ in range(reps):
        y = rng.normal(1.0, 1.0, n)
        sd = rng.uniform(0.2, 1.5, n)
        yhat = y + 0.3 + sd * rng.standard_normal(n)              # the forecaster is biased by +0.3
        pi = np.array([audit_probability(residual_sd=s, remaining_cost=4.0, scale=0.5, floor=0.1) for s in sd])
        audited = rng.random(n) < pi
        e = active_inference_mean(predictions=yhat, audited=audited, truths=np.where(audited, y, np.nan),
                                  propensities=pi)
        cover.append(abs(e.mean - y.mean()) <= 1.96 * e.se_campaign)
        cover_pop.append(abs(e.mean - 1.0) <= 1.96 * e.se_population)
        naive.append(float(yhat.mean() - y.mean()))
    assert abs(np.mean(naive) - 0.3) < 0.01                   # trusting the forecasts inherits their bias
    assert 0.93 <= float(np.mean(cover)) <= 0.97, np.mean(cover)
    assert 0.93 <= float(np.mean(cover_pop)) <= 0.97, np.mean(cover_pop)


def test_active_inference_centres_on_the_campaign_mean() -> None:
    rng = np.random.default_rng(1)
    n, reps = 300, 3000
    diffs = []
    for _ in range(reps):
        y = rng.normal(0.0, 1.0, n)
        yhat = y - 0.5 + 0.8 * rng.standard_normal(n)
        pi = np.full(n, 0.25)
        audited = rng.random(n) < pi
        e = active_inference_mean(predictions=yhat, audited=audited, truths=np.where(audited, y, np.nan),
                                  propensities=pi)
        diffs.append(e.mean - y.mean())
    d = np.array(diffs)
    assert abs(d.mean()) < 4 * d.std() / math.sqrt(reps)


def test_active_inference_refuses_an_audit_without_its_truth_or_a_zero_propensity() -> None:
    yhat = np.zeros(3)
    with pytest.raises(ValueError, match="truth"):
        active_inference_mean(predictions=yhat, audited=np.array([True, False, False]),
                              truths=np.array([np.nan, np.nan, np.nan]), propensities=np.full(3, 0.5))
    with pytest.raises(ValueError, match="propensit"):
        active_inference_mean(predictions=yhat, audited=np.array([True, False, False]),
                              truths=np.array([1.0, np.nan, np.nan]), propensities=np.array([0.5, 0.0, 0.5]))


def test_a_decision_round_trips_through_json() -> None:
    d = Decision(step=3, action="continue arm a to 40", propensity=1.0, rng_seed=17, state_digest="abc123",
                 valuations=(Valuation(label="40", value=0.01, se=0.002, cost=120.0),),
                 reading={"value_per_cost[40]": 8.3e-5, "value_per_cost_se[40]": None})
    assert Decision.from_json(d.to_json()) == d
    import json
    json.dumps(d.to_json())                                       # JSON-native
