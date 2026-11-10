"""A factor read with a signed weight per group of units, its loading (the panel-evaluation spec, §6: a factor-analytic
covariance lambda_f lambda_g k(i, i') between two instruments' readings of one shared factor).

A loading is a grouped spread whose values may be negative: an instrument whose scale runs against the shared quality
(an error count) reads it with a negative weight. With every value positive it is the grouped spread exactly, bit for
bit; with signs, the covariance between two groups' readings carries the product of their signs."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.models.declarations import (
    Categorical, Declarations, Factor, FixedEffect, Flat, GroupedSpread, Loading, NotApplicable, Observation, Part,
    PerLevel, Raw, Spread,
)
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, FoldCheapest
from epistemetry.models.likelihoods import KnownVariance

INSTRUMENTS = ("a", "b", "c")
ITEMS = ("i0", "i1", "i2", "i3")


def _declarations(spread: Loading | GroupedSpread) -> Declarations:
    return Declarations(
        attributes=(Categorical(name="instrument", absent=NotApplicable()),
                    Categorical(name="item", absent=NotApplicable())),
        implications=(), nestings=(),
        factors=(Factor(name="quality", parts=(Part(attribute="item", kernel=Identity()),), spread=spread, centering=Raw()),),
        fixed=(FixedEffect(name="offset", columns=PerLevel(attribute="instrument"), prior=Flat()),), covariates=())


def _units() -> list[Observation]:
    return [Observation(levels={"instrument": f, "item": i}, covariates={}) for f in INSTRUMENTS for i in ITEMS]


def _names(prefix: str) -> tuple[tuple[str, str], ...]:
    return tuple((f, f"{prefix}[{f}]") for f in INSTRUMENTS)


def test_a_loading_with_positive_values_is_the_grouped_spread_bit_for_bit() -> None:
    theta = {"lambda[a]": 0.7, "lambda[b]": 1.3, "lambda[c]": 0.2}
    loading = Design.of(_declarations(Loading(by="instrument", names=_names("lambda"))), _units())
    grouped = Design.of(_declarations(GroupedSpread(by="instrument", names=_names("lambda"))), _units())
    assert np.array_equal(loading.covariance(theta), grouped.covariance(theta))


def test_a_signed_loading_carries_the_product_of_the_signs() -> None:
    theta = {"lambda[a]": 0.7, "lambda[b]": -1.3, "lambda[c]": 0.2}
    design = Design.of(_declarations(Loading(by="instrument", names=_names("lambda"))), _units())
    cov = design.covariance(theta)
    lam = np.repeat([theta[f"lambda[{f}]"] for f in INSTRUMENTS], len(ITEMS))
    same_item = np.equal.outer(np.tile(np.arange(len(ITEMS)), len(INSTRUMENTS)),
                               np.tile(np.arange(len(ITEMS)), len(INSTRUMENTS)))
    assert np.allclose(cov, np.outer(lam, lam) * same_item, rtol=0, atol=1e-15)


def test_a_grouped_spread_still_refuses_a_negative_value_and_a_loading_a_non_finite_one() -> None:
    grouped = Design.of(_declarations(GroupedSpread(by="instrument", names=_names("s"))), _units())
    with pytest.raises(ValueError, match="non-negative"):
        grouped.covariance({"s[a]": 0.7, "s[b]": -1.3, "s[c]": 0.2})
    loading = Design.of(_declarations(Loading(by="instrument", names=_names("lambda"))), _units())
    with pytest.raises(ValueError, match="finite"):
        loading.covariance({"lambda[a]": 0.7, "lambda[b]": math.nan, "lambda[c]": 0.2})


def test_a_name_is_a_loading_or_a_spread_never_both() -> None:
    with pytest.raises(ValueError, match="both a loading and a spread"):
        Declarations(
            attributes=(Categorical(name="instrument", absent=NotApplicable()),
                        Categorical(name="item", absent=NotApplicable())),
            implications=(), nestings=(),
            factors=(Factor(name="quality", parts=(Part(attribute="item", kernel=Identity()),),
                            spread=Loading(by="instrument", names=_names("lambda")), centering=Raw()),
                     Factor(name="other", parts=(Part(attribute="instrument", kernel=Identity()),),
                            spread=Spread(name="lambda[a]"), centering=Raw())),
            fixed=(), covariates=())


def test_a_loading_names_each_group_once() -> None:
    with pytest.raises(ValueError, match="twice"):
        Loading(by="instrument", names=(("a", "x"), ("a", "y")))


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
def test_the_exact_path_over_a_signed_loading_matches_the_dense_restricted_likelihood(
        folding: CarryAll | FoldCheapest) -> None:
    theta = {"lambda[a]": 0.7, "lambda[b]": -1.3, "lambda[c]": 0.2}
    design = Design.of(_declarations(Loading(by="instrument", names=_names("lambda"))), _units())
    rng = np.random.default_rng(5)
    m = design.units
    y = rng.normal(size=m)
    noise = rng.uniform(0.2, 0.6, m)
    model = ExactGaussian.of(design=design, observed=np.arange(m), y=y, noise=KnownVariance(values=noise),
                             folding=folding, hyperpriors=())
    sigma = design.covariance(theta) + np.diag(noise)
    x = design.fixed.x
    si = np.linalg.inv(sigma)
    beta = np.linalg.solve(x.T @ si @ x, x.T @ si @ y)
    r = y - x @ beta
    p = x.shape[1]
    dense = -0.5 * ((m - p) * math.log(2 * math.pi) + np.linalg.slogdet(sigma)[1]
                    + np.linalg.slogdet(x.T @ si @ x)[1] + r @ si @ r)
    assert model.restricted(theta) == pytest.approx(dense, rel=1e-12)
    assert np.allclose(model.gls(theta), beta, rtol=1e-10, atol=1e-12)
