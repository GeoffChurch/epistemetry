"""The model checks (epistemetry.stats.checks): calibration on a calibrated and a miscalibrated
simulation, the log score's closed forms, stability on a convex and a bimodal problem, the PIT
and its shares, and grouped held-out folds."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit, logit

from epistemetry.stats.checks import (LOG_SCORE_CLIP, calibration, held_out_folds, log_score, pit, pit_shares,
                                     stable_across_starts)


def _draw(p: np.ndarray, seed: int) -> np.ndarray:
    return (np.random.default_rng(seed).random(p.shape) < p).astype(float)


def test_a_calibrated_simulation_lies_on_the_diagonal() -> None:
    """100,000 outcomes drawn at their predicted rate: each bin of 10,000 has a binomial sd of
    at most 0.005, so 0.02 is four of them."""
    p = np.random.default_rng(0).random(100_000)
    bins = calibration(p, _draw(p, 1))
    assert len(bins) == 10 and all(b.n == 10_000 for b in bins)
    assert all(abs(b.mean_predicted - b.mean_observed) < 0.02 for b in bins)


def test_an_overconfident_simulation_lies_off_it() -> None:
    """Outcomes drawn at half the predicted log-odds: the extreme bins' predictions overshoot."""
    p = np.random.default_rng(0).random(100_000)
    bins = calibration(p, _draw(expit(0.5 * logit(p)), 1))
    assert bins[0].mean_observed - bins[0].mean_predicted > 0.1
    assert bins[-1].mean_predicted - bins[-1].mean_observed > 0.1


def test_bins_are_equal_count_and_ordered_by_prediction() -> None:
    p = np.random.default_rng(2).random(103)
    bins = calibration(p, _draw(p, 3), bins=4)
    assert [b.n for b in bins] == [26, 26, 26, 25]
    assert all(b.lo <= b.mean_predicted <= b.hi for b in bins)
    assert all(a.hi <= b.lo for a, b in zip(bins, bins[1:]))
    assert bins[0].lo == p.min() and bins[-1].hi == p.max()


def test_fewer_predictions_than_bins_give_one_bin_each() -> None:
    bins = calibration(np.array([0.2, 0.9]), np.array([0.0, 1.0]))
    assert [(b.n, b.mean_predicted, b.mean_observed) for b in bins] == [(1, 0.2, 0.0), (1, 0.9, 1.0)]


def test_calibration_rejects_what_is_not_a_probability() -> None:
    with pytest.raises(ValueError):
        calibration(np.array([1.2]), np.array([1.0]))
    with pytest.raises(ValueError):
        calibration(np.array([]), np.array([]))


def test_log_score_closed_forms() -> None:
    assert log_score(np.full(4, 0.5), np.array([0.0, 1.0, 1.0, 0.0])) == pytest.approx(math.log(0.5))
    assert log_score(np.array([0.8, 0.8]), np.array([1.0, 0.0])) == pytest.approx(
        0.5 * (math.log(0.8) + math.log(0.2)))


def test_one_confident_miss_is_finite() -> None:
    assert log_score(np.array([0.0]), np.array([1.0])) == pytest.approx(math.log(LOG_SCORE_CLIP))
    assert log_score(np.array([1.0]), np.array([1.0])) == pytest.approx(math.log1p(-LOG_SCORE_CLIP))


def _minimize_from(objective: Callable[[np.ndarray], float]) -> Callable[[float], OptimizeResult]:
    return lambda x0: minimize(objective, np.array([x0]), method="BFGS")


def test_a_convex_problem_is_stable_across_starts() -> None:
    fit_from = _minimize_from(lambda x: float((x[0] - 3.0) ** 2))
    s = stable_across_starts(fit_from, [-10.0, 0.0, 10.0], lambda r: float(r.x[0]), 1e-4)
    assert s.agreed and s.spread < 1e-4 and len(s.summaries) == 3


def test_a_bimodal_problem_is_not() -> None:
    """(x^2 - 1)^2 has minima at -1 and +1, and each start finds the one on its side."""
    fit_from = _minimize_from(lambda x: float((x[0] ** 2 - 1.0) ** 2))
    s = stable_across_starts(fit_from, [-2.0, 2.0], lambda r: float(r.x[0]), 1e-2)
    assert not s.agreed and s.spread == pytest.approx(2.0, abs=1e-3)
    assert s.summaries[0] == pytest.approx(-1.0, abs=1e-3) and s.summaries[1] == pytest.approx(1.0, abs=1e-3)


def test_an_array_summary_reports_its_widest_component() -> None:
    s = stable_across_starts(lambda k: np.array([1.0, k]), [0.0, 0.5], lambda v: v, 0.4)
    assert not s.agreed and s.spread == 0.5


def test_a_nan_summary_never_agrees() -> None:
    s = stable_across_starts(lambda k: k, [1.0, float("nan")], lambda v: v, 10.0)
    assert not s.agreed


def test_one_start_is_not_a_check() -> None:
    with pytest.raises(ValueError):
        stable_across_starts(lambda k: k, [1.0], lambda v: v, 1.0)


def test_held_out_folds_keep_a_group_together_and_are_seeded() -> None:
    groups = [f"g{i % 37}" for i in range(500)]
    folds = held_out_folds(groups, k=5, seed=7)
    assert set(folds) == set(groups) and set(folds.values()) == set(range(5))
    assert folds == held_out_folds(list(reversed(groups)), k=5, seed=7)
    assert folds != held_out_folds(groups, k=5, seed=8)


def test_pit_and_its_shares() -> None:
    assert pit(np.array([0.0, 1.0, 2.0, 3.0]), 2.5) == 0.75
    np.testing.assert_allclose(pit_shares(np.array([0.1, 0.3, 0.5, 0.7, 0.9]), bins=5), 0.2)
