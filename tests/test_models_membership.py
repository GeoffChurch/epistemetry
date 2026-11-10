"""Membership in the declarations: a factor reads the rows it declares, each weighted, and Bradley-Terry's
declarations compile to composed factors that read both items of a verdict."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.models.declarations import (
    Composed, Composite, Constant, Declarations, Factor, Itself, Observation, Read,
)
from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, Own
from epistemetry.models.likelihoods import KnownVariance
from tests.bradley_terry_toy import FIRST, bradley_terry, observations, theta_at, toy


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bradley_terry_declarations_compile_to_the_pairwise_factors(seed: int) -> None:
    """Every term but the pair term reads both items of a verdict, so is composed; the pair term reads its own row."""
    data = toy(seed)
    new = Design.of(bradley_terry(len(data.instruments)), observations(data))
    assert new.names == ("epsilon", "topic", "u", "v", "w", "z")
    assert [type(f.composition) is Own for f in new.factors] == [False] * 5 + [True]


def test_covariance_is_the_composed_incidence_through_each_factor() -> None:
    """Design.covariance is sum_F J_F K_F J_F^T with J_F the composed readings at their spreads (identity kernels,
    so K_F = I)."""
    data = toy(3)
    design = Design.of(bradley_terry(len(data.instruments)), observations(data))
    theta = theta_at(design, np.random.default_rng(4))
    want = sum(np.asarray((f.observed(theta) @ f.observed(theta).T).toarray()) for f in design.factors)
    assert np.allclose(design.covariance(theta), want, rtol=1e-13, atol=1e-13)


def test_a_composed_factor_with_its_own_row_at_weight_one_is_the_plain_factor() -> None:
    data = toy(5)
    decl = bradley_terry(len(data.instruments))
    z = decl.factors[-1]
    assert isinstance(z, Factor)
    as_composed = Composed(factor=z, reads=(Read(of=Itself(), weight=Constant(value=1.0)),))
    other = Declarations(attributes=decl.attributes, implications=(), nestings=(),
                         factors=(*decl.factors[:-1], as_composed), fixed=decl.fixed, covariates=decl.covariates)
    obs = observations(data)
    theta = theta_at(Design.of(decl, obs), np.random.default_rng(6))
    plain, composed = Design.of(decl, obs).factors[-1], Design.of(other, obs).factors[-1]
    assert plain.levels == composed.levels
    assert (plain.observed(theta) - composed.observed(theta)).nnz == 0


def test_the_exact_path_refuses_a_composed_factor() -> None:
    data = toy(0)
    design = Design.of(bradley_terry(len(data.instruments)), observations(data))
    with pytest.raises(ValueError, match="composed from several"):
        ExactGaussian.of(design=design, observed=np.arange(design.units), y=np.zeros(design.units),
                         noise=KnownVariance(values=np.ones(design.units)), folding=CarryAll(), hyperpriors=())
    with pytest.raises(ValueError, match="composed from several"):
        design.aliasing(threshold=0.9)


def test_refusals() -> None:
    data = toy(0)
    decl = bradley_terry(len(data.instruments))
    obs = observations(data)
    with pytest.raises(ValueError, match="both record"):
        clash = Composite(levels=obs[0].levels, covariates=obs[0].covariates,
                          members={**obs[0].members, "first": {**obs[0].members["first"], "instrument": "0"}})
        Design.of(decl, [clash, *obs[1:]])
    with pytest.raises(ValueError, match="has no members"):
        Design.of(decl, [Observation(levels=obs[0].levels, covariates=obs[0].covariates), *obs[1:]])
    with pytest.raises(ValueError, match="no member 'second'"):
        Design.of(decl, [Composite(levels=obs[0].levels, covariates=obs[0].covariates,
                                   members={"first": obs[0].members["first"]}), *obs[1:]])
    with pytest.raises(ValueError, match="twice"):
        Composed(factor=decl.factors[-1], reads=(Read(of=FIRST, weight=Constant(value=1.0)),  # type: ignore[arg-type]
                                                Read(of=FIRST, weight=Constant(value=-1.0))))
    with pytest.raises(ValueError, match="at least one read"):
        Composed(factor=decl.factors[-1], reads=())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-zero"):
        Constant(value=0.0)
    with pytest.raises(ValueError, match="not declared"):
        Declarations(attributes=decl.attributes, implications=(), nestings=(), factors=decl.factors, fixed=(),
                     covariates=("affinity",))
