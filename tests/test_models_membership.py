"""Membership in the declarations (the latent-model spec, §1; step 3's plan, D1): a factor reads the rows it declares,
each weighted, and Bradley-Terry's declarations compile to the design `ratings.pairwise` builds by hand."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from epistemetry.models.declarations import (
    AbsentLevel, ByCovariate, Categorical, Composed, Composite, Constant, Declarations, Factor, FixedEffect,
    GroupedSpread, Itself, Member, Normal, NotApplicable, Observation, Part, PerLevel, PerLevelTimes, Read, Spread,
)
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, Own
from epistemetry.models.likelihoods import KnownVariance
from epistemetry.ratings import pairwise

BIAS_SD = 0.5
FIRST = Member(name="first")
SECOND = Member(name="second")
CONTRAST = (Read(of=FIRST, weight=Constant(value=1.0)), Read(of=SECOND, weight=Constant(value=-1.0)))


def _toy(seed: int) -> pairwise.ComparisonData[str, str]:
    rng = np.random.default_rng(seed)
    n_item, n_inst = 7, 3
    topics = ("algebra", "geometry", "logic")
    level_of = tuple((int(k),) for k in (0, 1, 2, 0, 1, 2, 0))
    comparisons = []
    for _ in range(40):
        a, b = rng.choice(n_item, size=2, replace=False)
        comparisons.append(pairwise.Comparison(
            instrument=int(rng.integers(n_inst)), first=int(a), second=int(b), first_won=float(rng.integers(2)),
            first_affine=float(rng.integers(2)), second_affine=float(rng.integers(2))))
    return pairwise.ComparisonData.of(
        [f"t{t}" for t in range(n_item)], [f"k{s}" for s in range(n_inst)], comparisons,
        pairwise.FactorDesign(names=("topic",), levels=(topics,), level_of=level_of))


def _grouped(name: str, n_inst: int) -> GroupedSpread:
    return GroupedSpread(by="instrument", names=tuple((str(s), f"{name}[{s}]") for s in range(n_inst)))


def _bradley_terry(n_inst: int) -> Declarations:
    """The pairwise model's terms as declarations (the plan's D1 table)."""
    item = Part(attribute="item", kernel=Identity())
    instrument = Part(attribute="instrument", kernel=Identity())
    pair = Part(attribute="pair", kernel=Identity())
    return Declarations(
        attributes=(Categorical(name="item", absent=NotApplicable()),
                    Categorical(name="topic", absent=NotApplicable()),
                    Categorical(name="instrument", absent=AbsentLevel()),
                    Categorical(name="pair", absent=AbsentLevel())),
        implications=(), nestings=(),
        factors=(
            Composed(factor=Factor(name="epsilon", parts=(item,), spread=Spread(name="residual")), reads=CONTRAST),
            Composed(factor=Factor(name="topic", parts=(Part(attribute="topic", kernel=Identity()),),
                                   spread=Spread(name="topic_sd")), reads=CONTRAST),
            Composed(factor=Factor(name="u", parts=(item, instrument), spread=_grouped("u", n_inst)), reads=CONTRAST),
            Composed(factor=Factor(name="v", parts=(item, instrument), spread=_grouped("v", n_inst)),
                     reads=(Read(of=FIRST, weight=Constant(value=1.0)),)),
            Composed(factor=Factor(name="w", parts=(pair, instrument), spread=_grouped("w", n_inst)),
                     reads=(Read(of=Itself(), weight=ByCovariate(name="orientation")),)),
            Factor(name="z", parts=(pair, instrument), spread=_grouped("z", n_inst)),
        ),
        fixed=(FixedEffect(name="alpha", columns=PerLevel(attribute="instrument"), prior=Normal(sd=BIAS_SD)),
               FixedEffect(name="gamma", columns=PerLevelTimes(attribute="instrument", covariate="affinity"),
                           prior=Normal(sd=BIAS_SD))),
        covariates=("orientation", "affinity"))


def _observations(data: pairwise.ComparisonData[str, str]) -> list[Composite]:
    topic = data.factors.levels[0]

    def member(t: int) -> dict[str, str]:
        return {"item": str(t), "topic": topic[data.factors.level_of[t][0]]}

    out = []
    for c in data.comparisons:
        lo, hi = min(c.first, c.second), max(c.first, c.second)
        out.append(Composite(levels={"instrument": str(c.instrument), "pair": f"{lo}|{hi}"},
                             covariates={"orientation": 1.0 if c.first == lo else -1.0,
                                         "affinity": c.first_affine - c.second_affine},
                             members={"first": member(c.first), "second": member(c.second)}))
    return out


def _theta(design: Design, rng: np.random.Generator | None) -> dict[str, float]:
    return {h: 1.0 if rng is None else float(rng.uniform(0.3, 2.0)) for h in design.hyperparameters}


def _column_map(old: pairwise.Design, new: Design) -> dict[tuple[str, int], int]:
    """(block, column in it) of the new design -> the old design's column, by label: the stated map."""
    out: dict[tuple[str, int], int] = {}
    for j, label in enumerate(new.fixed.labels):
        effect, rest = label.split("[", 1)
        s = int(rest.split("=", 1)[1].split("*", 1)[0].rstrip("]"))
        out[("fixed", j)] = (old.o_a if effect == "alpha" else old.o_g) + s
    topic = old.factors.levels[0]
    for f in new.factors:
        for j, lv in enumerate(f.levels):
            if f.name == "epsilon":
                out[(f.name, j)] = int(lv[0])
            elif f.name == "topic":
                out[(f.name, j)] = old.o_b + topic.index(lv[0])
            elif f.name in ("u", "v"):
                out[(f.name, j)] = (old.o_u if f.name == "u" else old.o_v) + old.ts[(int(lv[0]), int(lv[1]))]
            else:
                lo, hi = (int(x) for x in lv[0].split("|"))
                out[(f.name, j)] = (old.o_w if f.name == "w" else old.o_z) + old.pairs[(lo, hi, int(lv[1]))]
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bradley_terry_declarations_compile_to_the_pairwise_design(seed: int) -> None:
    """J, column for column under the label map, at unit spreads: every term's reads, signs and the affinity's
    weights, a topic both items share cancelling. The old design's v columns for an item never shown first under an
    instrument read no verdict, so the new design does not hold them."""
    data = _toy(seed)
    old = pairwise.Design.of(data)
    new = Design.of(_bradley_terry(len(data.instruments)), _observations(data))
    assert new.names == ("epsilon", "topic", "u", "v", "w", "z")
    assert [type(f.composition) is Own for f in new.factors] == [False] * 5 + [True]
    theta = _theta(new, None)
    cmap = _column_map(old, new)
    assert len(set(cmap.values())) == len(cmap)
    got = np.zeros(old.J.shape)
    blocks = [("fixed", sp.csr_matrix(new.fixed.x))] + [(f.name, f.observed(theta)) for f in new.factors]
    for name, block in blocks:
        for j in range(block.shape[1]):
            got[:, cmap[(name, j)]] = block[:, j].toarray().ravel()
    want = old.J.toarray()
    assert np.array_equal(got, want)
    unmapped = sorted(set(range(old.n)) - set(cmap.values()))
    assert all(old.o_v <= k < old.o_b for k in unmapped)
    assert not want[:, unmapped].any()
    shown_first = {(c.first, c.instrument) for c in data.comparisons}
    assert len(unmapped) == len(old.ts) - len(shown_first)


def test_covariance_is_the_composed_incidence_through_each_factor() -> None:
    """Design.covariance is sum_F J_F K_F J_F^T with J_F the composed readings at their spreads (identity kernels,
    so K_F = I)."""
    data = _toy(3)
    design = Design.of(_bradley_terry(len(data.instruments)), _observations(data))
    theta = _theta(design, np.random.default_rng(4))
    want = sum(np.asarray((f.observed(theta) @ f.observed(theta).T).toarray()) for f in design.factors)
    assert np.allclose(design.covariance(theta), want, rtol=1e-13, atol=1e-13)


def test_a_composed_factor_with_its_own_row_at_weight_one_is_the_plain_factor() -> None:
    data = _toy(5)
    decl = _bradley_terry(len(data.instruments))
    z = decl.factors[-1]
    assert isinstance(z, Factor)
    as_composed = Composed(factor=z, reads=(Read(of=Itself(), weight=Constant(value=1.0)),))
    other = Declarations(attributes=decl.attributes, implications=(), nestings=(),
                         factors=(*decl.factors[:-1], as_composed), fixed=decl.fixed, covariates=decl.covariates)
    obs = _observations(data)
    theta = _theta(Design.of(decl, obs), np.random.default_rng(6))
    plain, composed = Design.of(decl, obs).factors[-1], Design.of(other, obs).factors[-1]
    assert plain.levels == composed.levels
    assert (plain.observed(theta) - composed.observed(theta)).nnz == 0


def test_the_exact_path_refuses_a_composed_factor() -> None:
    data = _toy(0)
    design = Design.of(_bradley_terry(len(data.instruments)), _observations(data))
    with pytest.raises(ValueError, match="composed from several"):
        ExactGaussian.of(design=design, observed=np.arange(design.units), y=np.zeros(design.units),
                         noise=KnownVariance(values=np.ones(design.units)), folding=CarryAll())
    with pytest.raises(ValueError, match="composed from several"):
        design.aliasing(threshold=0.9)


def test_refusals() -> None:
    data = _toy(0)
    decl = _bradley_terry(len(data.instruments))
    obs = _observations(data)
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
