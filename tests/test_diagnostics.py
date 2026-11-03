"""R-hat and effective sample size, on chains whose answers are known."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pytest

from epistemetry.stats.diagnostics import (
    Diagnostics,
    Gate,
    _normal_quantile,
    _ranks,
    _split_r_hat,
    diagnose,
    bulk_effective_sample_size,
    effective_sample_size,
    r_hat,
)

#: The gate a stored rating must pass (a consumer's).
GATE = Gate(r_hat_max=1.05, ess_min=100.0, max_divergences=0)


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
    assert float(r_hat(x)) < 1.02


def test_an_autocorrelated_chain_has_the_size_its_autocorrelation_predicts() -> None:
    """AR(1) with phi = 0.9: n (1 - phi) / (1 + phi) = 4000 / 19 = 211."""
    x = ar1(np.random.default_rng(1), 4, 1000, 0.9)
    assert 120 < float(effective_sample_size(x)) < 330


def test_chains_in_different_places_have_a_large_r_hat() -> None:
    x = np.random.default_rng(2).standard_normal((4, 500)) + np.arange(4)[:, None] * 3.0
    assert float(r_hat(x)) > 1.5


def test_a_chain_that_drifts_is_caught_by_splitting_it() -> None:
    """One chain, two halves: a trend makes the halves disagree."""
    x = np.random.default_rng(3).standard_normal((1, 1000)) + np.linspace(0, 6, 1000)
    assert float(r_hat(x)) > 1.5


def test_trailing_axes_are_kept_and_a_constant_quantity_is_fine() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3, 400, 5, 2))
    x[:, :, 0, 0] = 7.0
    r, e = r_hat(x), effective_sample_size(x)
    assert r.shape == e.shape == (5, 2)
    assert r[0, 0] == 1.0 and e[0, 0] == 3 * 400


def test_diagnose_names_the_worst_quantity_and_the_gate_reads_it() -> None:
    rng = np.random.default_rng(5)
    good = rng.standard_normal((4, 500, 3))
    bad = ar1(rng, 4, 500, 0.99)[:, :, None]
    d = diagnose({"good": good, "bad": bad}, divergences=2)
    assert d.ess_worst == "bad[0]" and d.divergences == 2
    problems = GATE.violations(d)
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
    problems = GATE.violations(d)
    assert any("bad[1]" in p and "R-hat" in p for p in problems)
    assert any("bad[1]" in p and "effective" in p for p in problems)
    inf = rng.standard_normal((2, 100))
    inf[0, 3] = np.inf
    assert np.isinf(float(r_hat(inf))) and float(effective_sample_size(inf)) == 0.0


def test_a_constant_that_is_not_exactly_representable_is_constant() -> None:
    for c in (1 / 3, 0.001, 123.456):
        x = np.full((4, 500), c)
        assert float(r_hat(x)) == 1.0 and float(effective_sample_size(x)) == 4 * 500
    d = diagnose({"pinned": np.full((4, 500, 2), 1 / 3)}, divergences=0)
    assert GATE.violations(d) == []


def test_chains_shorter_than_four_draws_raise() -> None:
    for draws in (0, 1, 2, 3):
        x = np.zeros((2, draws))
        with pytest.raises(ValueError, match="at least 4 draws"):
            r_hat(x)
        with pytest.raises(ValueError, match="at least 4 draws"):
            effective_sample_size(x)


def test_two_chains_of_eight_draws_are_handled() -> None:
    x = np.random.default_rng(7).standard_normal((2, 8, 3))
    r, e = r_hat(x), effective_sample_size(x)
    assert r.shape == e.shape == (3,)
    assert np.isfinite(r).all() and np.isfinite(e).all() and (e > 0).all()
    assert diagnose({"q": x}, divergences=0).divergences == 0


def test_the_normal_quantile_matches_the_standard_library() -> None:
    p = np.concatenate([np.linspace(1e-6, 0.02, 50), np.linspace(0.02, 0.98, 200),
                        np.linspace(0.98, 1.0 - 1e-6, 50)])
    ref = np.array([NormalDist().inv_cdf(float(v)) for v in p])
    assert float(np.max(np.abs(_normal_quantile(p) - ref))) < 1e-8


def test_ranks_average_ties_down_each_column() -> None:
    x = np.array([[3.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 5.0]])
    assert _ranks(x).tolist() == [[4.0, 2.0], [1.5, 2.0], [3.0, 2.0], [1.5, 4.0]]


def test_chains_that_differ_only_in_scale_fail_the_folded_r_hat() -> None:
    """Measured while writing the plan: plain split R-hat 1.0002, folded 1.184."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 1000))
    x[2:] *= 3.0
    assert float(_split_r_hat(x)) < 1.01
    assert float(r_hat(x)) > 1.1


def test_a_heavy_tailed_sample_that_mixed_passes() -> None:
    x = np.random.default_rng(1).standard_cauchy((4, 1000))
    assert float(r_hat(x)) < 1.02
    assert float(effective_sample_size(x)) > 2000


def test_a_tail_visited_in_runs_lowers_the_effective_size() -> None:
    """The top 5% of each chain moved into one block: the bulk barely changes, the tail
    indicator is autocorrelated, and the smaller of the two is reported."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 1000))
    y = x.copy()
    for c in range(4):
        top = np.argsort(y[c])[-50:]
        rest = np.delete(y[c], top)
        y[c] = np.concatenate([rest[:475], np.sort(y[c, top]), rest[475:]])
    assert float(effective_sample_size(y)) < 0.3 * float(effective_sample_size(x))


def test_the_bulk_effective_sample_size_is_the_tailless_one() -> None:
    """Never below `effective_sample_size`, which is the smaller of it and the tail's; near the draw count for
    independent draws; the full sample for a constant and nothing for a non-finite quantity."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 500, 3))
    x[:, :, 2] = 1.0
    bulk = bulk_effective_sample_size(x)
    assert np.all(bulk >= effective_sample_size(x))
    assert 1500 < bulk[0] < 2600 and bulk[2] == pytest.approx(2000)
    x[0, 0, 1] = np.nan
    assert bulk_effective_sample_size(x)[1] == 0.0
