"""A toy Bradley-Terry store and the pairwise model's terms declared over it (step 3's plan, D1's table), and the
record of what the old hand-built Bradley-Terry code gave on three such stores (`data/pairwise_reference/`, made by its
`make.py` before step 3's task 7 deleted that code): what the membership, Laplace and posterior tests check the
general model against."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from epistemetry.models.declarations import (
    AbsentLevel, ByCovariate, Categorical, Composed, Composite, Constant, Declarations, Factor, FixedEffect,
    GroupedSpread, Itself, Member, Normal, NotApplicable, Part, PerLevel, PerLevelTimes, Read, Spread,
)
from epistemetry.models.kernels import Identity
from epistemetry.models.laplace import LatentModel
from epistemetry.models.lgm import Design
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.spread_priors import JointDivision, PenalizedComplexity, Treatments
from epistemetry.ratings import pairwise

REFERENCE: dict[str, Any] = json.loads((Path(__file__).parent / "data" / "pairwise_reference" /
                                         "reference.json").read_text())
#: The old code's constants, as the record states them.
CONSTANTS: Mapping[str, float] = REFERENCE["provenance"]["constants"]
BIAS_SD = CONSTANTS["BIAS_SD"]
FLOOR, CAP = CONSTANTS["SPREAD_FLOOR"], CONSTANTS["SPREAD_CAP"]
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


class OldLayout(NamedTuple):
    """The old design's column layout, as recorded: blocks q (items), alpha, gamma, u, v (per rated item x
    instrument), beta (per factor level), w, z (per compared pair x instrument)."""

    o_a: int
    o_g: int
    o_u: int
    o_v: int
    o_b: int
    o_w: int
    o_z: int
    n: int
    ts: Mapping[tuple[int, int], int]
    pairs: Mapping[tuple[int, int, int], int]
    topic: tuple[str, ...]


def recorded(seed: int) -> dict[str, Any]:
    out: dict[str, Any] = REFERENCE["stores"][str(seed)]
    return out


def store(seed: int) -> pairwise.ComparisonData[str, str]:
    """The recorded toy store."""
    r = recorded(seed)["store"]
    f = r["factors"]
    return pairwise.ComparisonData.of(
        r["items"], r["instruments"], [pairwise.Comparison(*c) for c in r["comparisons"]],
        pairwise.FactorDesign(names=tuple(f["names"]), levels=tuple(tuple(lv) for lv in f["levels"]),
                              level_of=tuple(tuple(row) for row in f["level_of"])))


def old_layout(seed: int) -> OldLayout:
    r = recorded(seed)
    lay = r["layout"]
    return OldLayout(o_a=lay["o_a"], o_g=lay["o_g"], o_u=lay["o_u"], o_v=lay["o_v"], o_b=lay["o_b"], o_w=lay["o_w"],
                     o_z=lay["o_z"], n=lay["n"], ts={(t, s): k for k, (t, s) in enumerate(lay["ts"])},
                     pairs={(lo, hi, s): k for k, (lo, hi, s) in enumerate(lay["pairs"])},
                     topic=tuple(r["store"]["factors"]["levels"][0]))


def old_j(seed: int) -> np.ndarray:
    """The old design's J, dense."""
    r = recorded(seed)
    j = r["J"]
    out = np.zeros((len(r["store"]["comparisons"]), r["layout"]["n"]))
    np.add.at(out, (np.array(j["rows"]), np.array(j["cols"])), np.array(j["values"]))
    return out


def column_map(old: OldLayout, new: Design) -> dict[tuple[str, int], int]:
    """(block, column in it) of the new design -> the old design's column, by label: the stated map."""
    out: dict[tuple[str, int], int] = {}
    for j, label in enumerate(new.fixed.labels):
        effect, rest = label.split("[", 1)
        s = int(rest.split("=", 1)[1].split("*", 1)[0].rstrip("]"))
        out[("fixed", j)] = (old.o_a if effect == "alpha" else old.o_g) + s
    for f in new.factors:
        for j, lv in enumerate(f.levels):
            if f.name == "epsilon":
                out[(f.name, j)] = int(lv[0])
            elif f.name == "topic":
                out[(f.name, j)] = old.o_b + old.topic.index(lv[0])
            elif f.name in ("u", "v"):
                out[(f.name, j)] = (old.o_u if f.name == "u" else old.o_v) + old.ts[(int(lv[0]), int(lv[1]))]
            else:
                lo, hi = (int(x) for x in lv[0].split("|"))
                out[(f.name, j)] = (old.o_w if f.name == "w" else old.o_z) + old.pairs[(lo, hi, int(lv[1]))]
    return out


def new_to_old(new: Design, old: OldLayout) -> np.ndarray:
    """Each new latent column's old column (fixed columns first, then each factor's levels)."""
    cmap = column_map(old, new)
    return np.array([cmap[("fixed", j)] for j in range(len(new.fixed.labels))]
                    + [cmap[(f.name, j)] for f in new.factors for j in range(len(f.levels))], dtype=np.int64)


def treatments(n_inst: int) -> Treatments:
    """The old fit's priors as treatments, at its constants: the joint division of the quality's total over the
    residual and the topic, and a penalized-complexity prior on each instrument's four spreads."""
    return Treatments(treatments=(
        JointDivision(total="W", residual="residual", factors=("topic_sd",), total_mode=CONSTANTS["QUALITY_SPREAD_MODE"],
                      floor=FLOOR, cap=CAP, start_total=CONSTANTS["QUALITY_SPREAD_START"]),
        PenalizedComplexity(spreads=tuple(f"{term}[{s}]" for term in "uvwz" for s in range(n_inst)),
                            rate=CONSTANTS["PC_RATE"], floor=FLOOR, cap=CAP, start_spread=CONSTANTS["SPREAD_START"])))


def model_over(data: pairwise.ComparisonData[str, str]) -> LatentModel:
    """Bradley-Terry over a store, under the old fit's priors."""
    design = Design.of(bradley_terry(len(data.instruments)), observations(data))
    y = np.array([c.first_won for c in data.comparisons])
    return LatentModel.of(design=design, likelihood=BernoulliContrast(y=y), treatments=treatments(len(data.instruments)))
