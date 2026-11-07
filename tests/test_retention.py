"""`stats.retention`: each retained form is a monoid under merging chains, and merging is exact."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from epistemetry.stats.retention import (
    KeepMeanCovariance, KeepMoments, KeepSample, MeanCovariance, Moments, Retention, Sample,
)

NAMES = ("a", "b", "c")


def _chains(seed: int, c: int, d: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(c, d, 3)) @ np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 2.0]])


def _moments(r: Moments) -> tuple[np.ndarray, ...]:
    return r.mean, r.m2


def _mean_cov(r: MeanCovariance) -> tuple[np.ndarray, ...]:
    return r.mean, r.comoment


def _sample(r: Sample) -> tuple[np.ndarray, ...]:
    return (r.chains,)


#: each form with what it holds, read by its declared fields
FORMS = [(KeepMoments(), Moments, _moments), (KeepMeanCovariance(), MeanCovariance, _mean_cov),
         (KeepSample(), Sample, _sample)]


@pytest.mark.parametrize(("keep", "form", "held"), FORMS)
def test_merging_two_runs_chains_retains_what_one_run_over_all_of_them_would(
        keep: Retention[Any], form: Any, held: Callable[[Any], tuple[np.ndarray, ...]]) -> None:
    x, y = _chains(0, 2), _chains(1, 3)
    merged, whole = keep.retain(NAMES, x).merge(keep.retain(NAMES, y)), keep.retain(NAMES, np.concatenate([x, y]))
    assert isinstance(merged, form) and merged.count == whole.count == 250
    for m, w in zip(held(merged), held(whole), strict=True):
        np.testing.assert_allclose(m, w, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("keep", "form", "held"), FORMS)
def test_empty_is_the_identity_on_both_sides(keep: Retention[Any], form: Any,
                                             held: Callable[[Any], tuple[np.ndarray, ...]]) -> None:
    x = keep.retain(NAMES, _chains(2, 2))
    for merged in (form.empty(NAMES).merge(x), x.merge(form.empty(NAMES))):
        assert merged.count == x.count
        for m, w in zip(held(merged), held(x), strict=True):
            np.testing.assert_array_equal(m, w)


def test_the_retained_moments_are_the_draws_moments() -> None:
    x = _chains(3, 4)
    flat = x.reshape(-1, 3)
    np.testing.assert_allclose(Moments.of(NAMES, x).variance(), flat.var(axis=0, ddof=1))
    mc = MeanCovariance.of(NAMES, x)
    np.testing.assert_allclose(mc.covariance(), np.cov(flat.T))
    w = np.array([1.0, -1.0, 0.0])
    mean, var = mc.contrast(w)
    assert mean == pytest.approx((flat @ w).mean()) and var == pytest.approx((flat @ w).var(ddof=1))


def test_draws_of_other_quantities_or_chains_of_other_lengths_do_not_merge() -> None:
    with pytest.raises(ValueError, match="different quantities"):
        Moments.of(NAMES, _chains(0, 1)).merge(Moments.of(("a", "b", "d"), _chains(0, 1)))
    with pytest.raises(ValueError, match="chains of 50 and 20 draws"):
        Sample.of(NAMES, _chains(0, 1)).merge(Sample.of(NAMES, _chains(0, 1, d=20)))
