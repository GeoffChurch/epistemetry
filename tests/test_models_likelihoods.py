"""The Gaussian likelihood's variance Strategy (the latent-model spec, §3): known per observation, or a declared
function of hyperparameters and per-observation covariates, its parameters fitted with the spreads (consumer's seed noise,
floor^2 + peak^2 * bump(level), is one)."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from epistemetry.models.likelihoods import BernoulliContrast, KnownVariance, VarianceFunction


def test_a_known_variance_is_its_values_whatever_theta() -> None:
    v = KnownVariance(values=np.array([0.1, 0.2, 0.3]))
    assert v.hyperparameters == ()
    assert v.size == 3
    assert np.array_equal(v.variance({}), [0.1, 0.2, 0.3])


@pytest.mark.parametrize("bad", [[0.1, 0.0], [0.1, -1.0], [0.1, np.nan], [0.1, np.inf]])
def test_a_known_variance_must_be_positive_and_finite(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        KnownVariance(values=np.array(bad))


def _bump(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> np.ndarray:
    peak = np.where(np.isnan(cov["peak"]), theta["shared_peak"], cov["peak"])
    return (theta["floor"] ** 2 + peak ** 2 * np.exp(-(cov["level"] - theta["at"]) ** 2 / (2 * theta["width"] ** 2))
            + cov["extra"])


def _bump_jacobian(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    shared = np.isnan(cov["peak"])
    peak = np.where(shared, theta["shared_peak"], cov["peak"])
    past = cov["level"] - theta["at"]
    bump = peak ** 2 * np.exp(-past ** 2 / (2 * theta["width"] ** 2))
    return {"at": bump * past / theta["width"] ** 2, "floor": np.full(len(past), 2 * theta["floor"]),
            "shared_peak": np.where(shared, 2 * bump / peak, 0.0), "width": bump * past ** 2 / theta["width"] ** 3}


def _function() -> VarianceFunction:
    return VarianceFunction(hyperparameters=("at", "floor", "shared_peak", "width"),
                            covariates={"level": np.array([0.1, 0.4, 0.9]), "peak": np.array([0.03, np.nan, 0.1]),
                                        "extra": np.array([0.0, 0.0, 0.002])},
                            function=_bump, jacobian=_bump_jacobian)


def test_a_variance_function_reads_its_hyperparameters_and_covariates() -> None:
    v = _function()
    theta = {"at": 0.4, "floor": 0.008, "shared_peak": 0.107, "width": 0.124}
    got = v.variance(theta)
    level, peak = np.array([0.1, 0.4, 0.9]), np.array([0.03, 0.107, 0.1])
    want = 0.008 ** 2 + peak ** 2 * np.exp(-(level - 0.4) ** 2 / (2 * 0.124 ** 2)) + np.array([0.0, 0.0, 0.002])
    assert np.allclose(got, want, rtol=1e-15)
    assert v.size == 3


def test_a_variance_function_sees_only_its_own_hyperparameters() -> None:
    seen: list[set[str]] = []

    def record(theta: Mapping[str, float], cov: Mapping[str, np.ndarray]) -> np.ndarray:
        seen.append(set(theta))
        return np.full(2, theta["s"] ** 2)

    v = VarianceFunction(hyperparameters=("s",), covariates={"x": np.zeros(2)}, function=record,
                         jacobian=lambda theta, cov: {"s": np.full(2, 2 * theta["s"])})
    v.variance({"s": 0.5, "a_spread": 1.0})
    assert seen == [{"s"}]


def test_a_variance_function_refuses_a_variance_that_is_not_positive_and_finite() -> None:
    v = VarianceFunction(hyperparameters=("s",), covariates={"x": np.zeros(2)},
                         function=lambda theta, cov: np.array([theta["s"], -1.0]),
                         jacobian=lambda theta, cov: {"s": np.array([1.0, 0.0])})
    with pytest.raises(ValueError, match="positive and finite"):
        v.variance({"s": 1.0})


def test_a_variance_function_refuses_the_wrong_shape() -> None:
    v = VarianceFunction(hyperparameters=("s",), covariates={"x": np.zeros(2)},
                         function=lambda theta, cov: np.ones(3), jacobian=lambda theta, cov: {"s": np.zeros(3)})
    with pytest.raises(ValueError, match="one variance per observation"):
        v.variance({"s": 1.0})


def test_a_variance_function_needs_covariates_of_one_length() -> None:
    with pytest.raises(ValueError, match="one length"):
        VarianceFunction(hyperparameters=("s",), covariates={"a": np.zeros(2), "b": np.zeros(3)},
                         function=lambda theta, cov: np.ones(2), jacobian=lambda theta, cov: {"s": np.zeros(2)})
    with pytest.raises(ValueError, match="at least one covariate"):
        VarianceFunction(hyperparameters=("s",), covariates={}, function=lambda theta, cov: np.ones(2),
                         jacobian=lambda theta, cov: {"s": np.zeros(2)})
    with pytest.raises(ValueError, match="twice"):
        VarianceFunction(hyperparameters=("s", "s"), covariates={"a": np.zeros(2)},
                         function=lambda theta, cov: np.ones(2), jacobian=lambda theta, cov: {"s": np.zeros(2)})


# -- the Bernoulli contrast (step 3, D2) -------------------------------------------------------------------------------

def test_the_bernoulli_contrast_s_derivatives_are_its_log_density_s() -> None:
    """Each derivative by central differences of the one below, and the density normalized (the two verdicts'
    probabilities sum to one)."""
    rng = np.random.default_rng(0)
    eta = 3.0 * rng.standard_normal(50)
    lik = BernoulliContrast(y=rng.integers(0, 2, 50).astype(float))
    d = lik.derivatives(eta, theta={})
    h = 1e-5
    up, down = lik.derivatives(eta + h, theta={}), lik.derivatives(eta - h, theta={})
    fd1 = (lik.log_density(eta + h, theta={}) - lik.log_density(eta - h, theta={})) / (2 * h)
    assert np.allclose(d.first, fd1, rtol=1e-7, atol=1e-9)
    assert np.allclose(d.second, (up.first - down.first) / (2 * h), rtol=1e-7, atol=1e-9)
    assert np.allclose(d.third, (up.second - down.second) / (2 * h), rtol=1e-6, atol=1e-9)
    ones = BernoulliContrast(y=np.ones(50)).log_density(eta, theta={})
    zeros = BernoulliContrast(y=np.zeros(50)).log_density(eta, theta={})
    assert np.allclose(np.exp(ones) + np.exp(zeros), 1.0, rtol=1e-14)


def test_the_bernoulli_contrast_refuses_a_tie_and_a_mismatched_predictor() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        BernoulliContrast(y=np.array([0.0, 0.5]))
    with pytest.raises(ValueError, match="one linear predictor per verdict"):
        BernoulliContrast(y=np.array([0.0, 1.0])).log_density(np.zeros(3), theta={})
