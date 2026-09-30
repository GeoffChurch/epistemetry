"""The factor model at the mode (a consumer's benchmark spec §5, decisions
28-36): the design, the evidence over the shares, recovery and shrinkage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kernelcore.pairwise import (
    Comparison, ComparisonData, Design, FactorDesign, _Hyper, _penalized_ml, _start_theta, _unpack,
    fit, fit_map, refit_parameters,
)
from tests.pairwise_sim import data_of, factor_store, simulate

NO_FACTOR_FIT = Path(__file__).parent / "data" / "no_factor_fit.json"


def test_without_factors_the_fit_is_exactly_the_one_before() -> None:
    ref = json.loads(NO_FACTOR_FIT.read_text())
    cs, _ = simulate(np.random.default_rng(11), 10, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 400,
                     su=0.3, sw=0.2)
    f = fit(data_of(cs, 10, 2))
    assert np.allclose(f.theta, ref["theta"], rtol=0.0, atol=1e-9)
    assert abs(f.quality.total - ref["quality_spread"]) < 1e-9
    assert f.quality.residual == f.quality.total and f.quality.factors.shape == (0,)
    assert np.allclose(f.spreads, ref["spreads"], rtol=0.0, atol=1e-9)
    assert f.evaluations == ref["evaluations"]


def test_a_factor_design_checks_itself() -> None:
    with pytest.raises(ValueError, match="repeat"):
        FactorDesign(("a", "a"), (("x", "y"), ("x", "y")), ((0, 0), (1, 1)))
    with pytest.raises(ValueError, match="level"):
        FactorDesign(("a",), (("x", "y"),), ((0,), (2,)))
    with pytest.raises(ValueError, match="held by no item"):
        FactorDesign(("a",), (("x", "y", "z"),), ((0,), (1,)))
    with pytest.raises(ValueError, match="items"):
        ComparisonData.of(("i0", "i1", "i2"), ("s",), [],
                          FactorDesign(("a",), (("x", "y"),), ((0,), (1,))))


def test_shared_levels_cancel_in_the_design() -> None:
    design = FactorDesign(("a",), (("x", "y"),), ((0,), (0,), (1,)))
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


def test_a_null_factor_shrinks() -> None:
    """A factor with no effect has its realized level effects shrunk toward zero: their range is
    under a tenth of a real factor's. It reads the effects, not the spread. A two-level factor's
    superpopulation spread is prior-dominated: at the mode the Dirichlet(1) shares hold it near
    an equal share, and moving it from 0.336 to 0.08 cost 1.7 nats on this store. The
    finite-population effects are what the data identify, and what the spec takes as the
    headline (a consumer's benchmark spec §5 and §6.2, following Gelman 2005,
    "Analysis of variance -- why it is more important than ever"; ruled 2026-09-30, when the
    spread's version of this test failed with ratios 0.50-0.68 over six seeds)."""
    data, _ = factor_store(noise=True)
    f = fit(data)
    blocks = dict(zip(data.factors.names, f.design.factor_blocks(), strict=True))

    def effect_range(name: str) -> float:
        lo, hi = blocks[name]
        return float(np.ptp(f.theta[lo:hi]))

    assert effect_range("noise") < 0.1 * effect_range("a")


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
