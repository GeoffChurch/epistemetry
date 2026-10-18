"""The factor model at the mode (a consumer's benchmark spec §5, decisions
28-36): the design, the evidence over the shares, recovery and shrinkage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from epistemetry.ratings.pairwise import (
    Comparison,
    ComparisonData,
    Design,
    FactorDesign,
    _Hyper,
    _penalized_ml,
    _start_theta,
    _unpack,
    fit,
    fit_map,
    refit_parameters,
)
from tests.pairwise_sim import data_of, factor_store, simulate

NO_FACTOR_FIT = Path(__file__).parent / "data" / "no_factor_fit.json"


def test_without_factors_the_fit_is_exactly_the_one_before() -> None:
    ref = json.loads(NO_FACTOR_FIT.read_text())
    cs, _ = simulate(np.random.default_rng(11), 10, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 400,
                     su=0.3, sw=0.2)
    f = fit(data_of(cs, 10, 2))
    assert np.allclose(f.theta, ref["theta"], rtol=0.0, atol=1e-9)
    assert abs(f.quality.total - ref["total_spread"]) < 1e-9
    assert f.quality.residual == f.quality.total and f.quality.factors.shape == (0,)
    assert np.allclose(f.spreads, ref["spreads"], rtol=0.0, atol=1e-9)
    assert f.evaluations == ref["evaluations"]


def test_a_factor_design_checks_itself() -> None:
    with pytest.raises(ValueError, match="repeat"):
        FactorDesign(names=("a", "a"), levels=(("x", "y"), ("x", "y")), level_of=((0, 0), (1, 1)))
    with pytest.raises(ValueError, match="level"):
        FactorDesign(names=("a",), levels=(("x", "y"),), level_of=((0,), (2,)))
    with pytest.raises(ValueError, match="held by no item"):
        FactorDesign(names=("a",), levels=(("x", "y", "z"),), level_of=((0,), (1,)))
    with pytest.raises(ValueError, match="items"):
        ComparisonData.of(("i0", "i1", "i2"), ("s",), [],
                          FactorDesign(names=("a",), levels=(("x", "y"),), level_of=((0,), (1,))))


def test_shared_levels_cancel_in_the_design() -> None:
    design = FactorDesign(names=("a",), levels=(("x", "y"),), level_of=((0,), (0,), (1,)))
    data = ComparisonData.of(("i0", "i1", "i2"), ("s",),
                             [Comparison(0, 0, 1, 1.0, 0.0, 0.0), Comparison(0, 0, 2, 1.0, 0.0, 0.0)],
                             design)
    d = Design.of(data)
    lo, hi = d.factor_blocks()[0]
    same, other = d.J.toarray()[:, lo:hi]
    assert same.tolist() == [0.0, 0.0] and other.tolist() == [1.0, -1.0]


def test_the_marginal_likelihood_gradient_is_exact_with_factors() -> None:
    data, _ = factor_store(n=200)
    d = Design.of(data)
    counts = np.array([np.bincount(owner, minlength=d.n_inst) for (_, _, owner) in d.blocks()])
    h = _Hyper(counts, counts > 0, len(data.factors.names))
    rng = np.random.default_rng(5)
    x = np.concatenate([[0.1], rng.normal(0.0, 0.5, 2), np.log(np.full(int(h.free.sum()), 0.3))])

    def value(at: np.ndarray) -> tuple[float, np.ndarray]:
        scales, spreads = _unpack(d, h, at)
        th = fit_map(d, d.precision(scales, spreads), np.zeros(d.n))
        return _penalized_ml(d, h, th, at)

    _, g = value(x)
    eps = 1e-5
    num = np.array([(value(x + eps * u)[0] - value(x - eps * u)[0]) / (2 * eps)
                    for u in np.eye(len(x))])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-5)


def test_factor_effects_are_recovered() -> None:
    data, truth = factor_store()
    f = fit(data)
    for block, true in zip(f.design.factor_blocks(), truth.beta, strict=True):
        got = f.theta[block[0]:block[1]]
        assert np.allclose(got - got.mean(), true - true.mean(), atol=0.35)


def test_a_null_factor_leaves_the_other_factors() -> None:
    """Adding a factor with no effect does not move a real factor's contrasts: factor `a`'s
    centered effects, fitted with and without the null factor on the same comparisons, differ by
    at most a tenth of `a`'s range.

    It does not assert that the null factor shrinks, because at the mode it barely does. The data
    cannot determine a two-level factor's spread, so the prior holds it near an equal share: its
    spread stayed at 0.50-0.68 of `a`'s over six seeds, and its effects were shrunk only
    0.69-0.91x relative to the realized group imbalance of the residuals. The posterior's wide
    contrast carries that uncertainty; the mode does not. What the shared prior on the spreads
    guarantees (a consumer's benchmark spec §5, decision 36) is that a factor
    added does not move the others, and that is what this test pins. Measured over seeds 0-5,
    the largest change was 0.033 of `a`'s range."""
    plain, _ = factor_store()
    noisy, _ = factor_store(noise=True)
    assert plain.comparisons == noisy.comparisons

    def centered_a(data: ComparisonData[str, str]) -> np.ndarray:
        f = fit(data)
        lo, hi = f.design.factor_blocks()[data.factors.index("a")]
        effects = f.theta[lo:hi]
        return np.asarray(effects - effects.mean())

    without, with_null = centered_a(plain), centered_a(noisy)
    assert float(np.max(np.abs(with_null - without))) <= 0.1 * float(np.ptp(without))


def test_the_win_probability_includes_the_factor_effects() -> None:
    data, _ = factor_store()
    f = fit(data)
    # item002 holds a2 and item000 holds a0; both hold b0
    assert f.win_probability(0, "item002", "item000") > 0.7


def test_refit_parameters_holds_the_spreads_of_the_same_factors_only() -> None:
    data, _ = factor_store(n=300)
    f = fit(data)
    same = refit_parameters(data, f)
    assert same.quality.total == f.quality.total
    assert np.array_equal(same.quality.factors, f.quality.factors)
    other, _ = factor_store(n=300, noise=True)
    with pytest.raises(ValueError, match="factors"):
        refit_parameters(other, f)


def test_a_warm_start_carries_each_level_by_its_label() -> None:
    data, _ = factor_store(n=300)
    f = fit(data)
    d = Design.of(data)
    th = _start_theta(d, data, f)
    lo, hi = d.factor_blocks()[0]
    assert np.array_equal(th[lo:hi], f.theta[lo:hi])
