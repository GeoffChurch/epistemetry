"""A toy Bradley-Terry store and the pairwise model's terms declared over it (step 3's plan, D1's table): what the
membership, Laplace and posterior tests check the general model against `epistemetry.ratings.pairwise` with."""
from __future__ import annotations

import numpy as np

from epistemetry.models.declarations import (
    AbsentLevel, ByCovariate, Categorical, Composed, Composite, Constant, Declarations, Factor, FixedEffect,
    GroupedSpread, Itself, Member, Normal, NotApplicable, Part, PerLevel, PerLevelTimes, Read, Spread,
)
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import Design
from epistemetry.ratings import pairwise

BIAS_SD = pairwise.BIAS_SD
FIRST = Member(name="first")
SECOND = Member(name="second")
CONTRAST = (Read(of=FIRST, weight=Constant(value=1.0)), Read(of=SECOND, weight=Constant(value=-1.0)))


def toy(seed: int) -> pairwise.ComparisonData[str, str]:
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


def grouped(name: str, n_inst: int) -> GroupedSpread:
    return GroupedSpread(by="instrument", names=tuple((str(s), f"{name}[{s}]") for s in range(n_inst)))


def bradley_terry(n_inst: int) -> Declarations:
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
            Composed(factor=Factor(name="u", parts=(item, instrument), spread=grouped("u", n_inst)), reads=CONTRAST),
            Composed(factor=Factor(name="v", parts=(item, instrument), spread=grouped("v", n_inst)),
                     reads=(Read(of=FIRST, weight=Constant(value=1.0)),)),
            Composed(factor=Factor(name="w", parts=(pair, instrument), spread=grouped("w", n_inst)),
                     reads=(Read(of=Itself(), weight=ByCovariate(name="orientation")),)),
            Factor(name="z", parts=(pair, instrument), spread=grouped("z", n_inst)),
        ),
        fixed=(FixedEffect(name="alpha", columns=PerLevel(attribute="instrument"), prior=Normal(sd=BIAS_SD)),
               FixedEffect(name="gamma", columns=PerLevelTimes(attribute="instrument", covariate="affinity"),
                           prior=Normal(sd=BIAS_SD))),
        covariates=("orientation", "affinity"))


def observations(data: pairwise.ComparisonData[str, str]) -> list[Composite]:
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


def theta_at(design: Design, rng: np.random.Generator | None) -> dict[str, float]:
    return {h: 1.0 if rng is None else float(rng.uniform(0.3, 2.0)) for h in design.hyperparameters}


def column_map(old: pairwise.Design, new: Design) -> dict[tuple[str, int], int]:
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
