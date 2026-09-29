"""R-hat and effective sample size, on chains whose answers are known."""
from __future__ import annotations

import numpy as np
import pytest

from kernelcore.diagnostics import (
    Diagnostics, Gate, diagnose, effective_sample_size, split_r_hat,
)


def ar1(rng: np.random.Generator, chains: int, n: int, phi: float) -> np.ndarray:
    x = np.empty((chains, n))
    x[:, 0] = rng.standard_normal(chains)
    noise = rng.standard_normal((chains, n)) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + noise[:, t]
    return x


def test_independent_draws_have_an_effective_size_near_their_number() -> None:
    x = np.random.default_rng(0).standard_normal((4, 1000))
    assert 3000 < float(effective_sample_size(x)) < 5500
    assert float(split_r_hat(x)) < 1.02


def test_an_autocorrelated_chain_has_the_size_its_autocorrelation_predicts() -> None:
    """AR(1) with phi = 0.9: n (1 - phi) / (1 + phi) = 4000 / 19 = 211."""
    x = ar1(np.random.default_rng(1), 4, 1000, 0.9)
    assert 120 < float(effective_sample_size(x)) < 330


def test_chains_in_different_places_have_a_large_r_hat() -> None:
    x = np.random.default_rng(2).standard_normal((4, 500)) + np.arange(4)[:, None] * 3.0
    assert float(split_r_hat(x)) > 1.5


def test_a_chain_that_drifts_is_caught_by_splitting_it() -> None:
    """One chain, two halves: a trend makes the halves disagree."""
    x = np.random.default_rng(3).standard_normal((1, 1000)) + np.linspace(0, 6, 1000)
    assert float(split_r_hat(x)) > 1.5


def test_trailing_axes_are_kept_and_a_constant_quantity_is_fine() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3, 400, 5, 2))
    x[:, :, 0, 0] = 7.0
    r, e = split_r_hat(x), effective_sample_size(x)
    assert r.shape == e.shape == (5, 2)
    assert r[0, 0] == 1.0 and e[0, 0] == 3 * 400


def test_diagnose_names_the_worst_quantity_and_the_gate_reads_it() -> None:
    rng = np.random.default_rng(5)
    good = rng.standard_normal((4, 500, 3))
    bad = ar1(rng, 4, 500, 0.99)[:, :, None]
    d = diagnose({"good": good, "bad": bad}, divergences=2)
    assert d.ess_worst == "bad[0]" and d.divergences == 2
    problems = Gate().violations(d)
    assert any("bad[0]" in p and "effective" in p for p in problems)
    assert any("divergent" in p for p in problems)
    assert Gate(r_hat_max=10.0, ess_min=1.0, max_divergences=2).violations(d) == []
    assert isinstance(d, Diagnostics)


def test_a_non_finite_quantity_fails_the_gate_by_name() -> None:
    rng = np.random.default_rng(6)
    good = rng.standard_normal((4, 500, 3))
    bad = rng.standard_normal((4, 500, 2))
    bad[1, 200, 1] = np.nan
    d = diagnose({"good": good, "bad": bad}, divergences=0)
    assert d.r_hat_worst == "bad[1]" and d.ess_worst == "bad[1]"
    assert np.isinf(d.r_hat_max) and d.ess_min == 0.0
    problems = Gate().violations(d)
    assert any("bad[1]" in p and "R-hat" in p for p in problems)
    assert any("bad[1]" in p and "effective" in p for p in problems)
    inf = rng.standard_normal((2, 100))
    inf[0, 3] = np.inf
    assert np.isinf(float(split_r_hat(inf))) and float(effective_sample_size(inf)) == 0.0


def test_a_constant_that_is_not_exactly_representable_is_constant() -> None:
    for c in (1 / 3, 0.001, 123.456):
        x = np.full((4, 500), c)
        assert float(split_r_hat(x)) == 1.0 and float(effective_sample_size(x)) == 4 * 500
    d = diagnose({"pinned": np.full((4, 500, 2), 1 / 3)}, divergences=0)
    assert Gate().violations(d) == []


def test_chains_shorter_than_four_draws_raise() -> None:
    for draws in (0, 1, 2, 3):
        x = np.zeros((2, draws))
        with pytest.raises(ValueError, match="at least 4 draws"):
            split_r_hat(x)
        with pytest.raises(ValueError, match="at least 4 draws"):
            effective_sample_size(x)


def test_two_chains_of_eight_draws_are_handled() -> None:
    x = np.random.default_rng(7).standard_normal((2, 8, 3))
    r, e = split_r_hat(x), effective_sample_size(x)
    assert r.shape == e.shape == (3,)
    assert np.isfinite(r).all() and np.isfinite(e).all() and (e > 0).all()
    assert diagnose({"q": x}, divergences=0).divergences == 0
