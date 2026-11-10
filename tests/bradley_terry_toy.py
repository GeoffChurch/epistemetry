"""A toy Bradley-Terry store and the pairwise model's terms declared over it (step 3's plan, D1's table), and the
record of what the old hand-built Bradley-Terry code gave on three such stores (`data/pairwise_reference/`, made by its
`make.py` before step 3's task 7 deleted that code): what the membership, Laplace and posterior tests check the
general model against."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from epistemetry.models.declarations import Declarations
from epistemetry.models.laplace import LatentModel
from epistemetry.models.lgm import Design
from epistemetry.models.spread_priors import Treatments
from epistemetry.ratings import pairwise

REFERENCE: dict[str, Any] = json.loads((Path(__file__).parent / "data" / "pairwise_reference" /
                                         "reference.json").read_text())
#: The old code's constants, as the record states them.
CONSTANTS: Mapping[str, float] = REFERENCE["provenance"]["constants"]
BIAS_SD = CONSTANTS["BIAS_SD"]
FLOOR, CAP = CONSTANTS["SPREAD_FLOOR"], CONSTANTS["SPREAD_CAP"]
FIRST = pairwise.FIRST
#: The old fit's priors, at its constants: the joint division of the quality's total over the residual and the topic,
#: and a penalized-complexity prior on each instrument's four spreads.
PRIORS = pairwise.Priors(
    instruments=pairwise.InstrumentPriors(bias_sd=BIAS_SD, rate=CONSTANTS["PC_RATE"], floor=FLOOR, cap=CAP,
                                          start_spread=CONSTANTS["SPREAD_START"]),
    quality=pairwise.QualityPrior(total_mode=CONSTANTS["QUALITY_SPREAD_MODE"], floor=FLOOR, cap=CAP,
                                  start_total=CONSTANTS["QUALITY_SPREAD_START"]),
    spreads=pairwise.PenalizedComplexitySpreads(rate=CONSTANTS["PC_RATE"], floor=FLOOR, cap=CAP,
                                                start_spread=CONSTANTS["SPREAD_START"]))
TOPIC = pairwise.factor_spread("topic")

#: A stored comparison's row, in this order: the JSON stores hold rows, and name the order they were written in.
COMPARISON_FIELDS = ("instrument", "first", "second", "first_won", "first_affine", "second_affine")


def comparison(row: Sequence[float]) -> pairwise.Comparison:
    """A stored row as a `Comparison`, each value under its name."""
    instrument, first, second, first_won, first_affine, second_affine = row
    return pairwise.Comparison(instrument=int(instrument), first=int(first), second=int(second), first_won=first_won,
                               first_affine=first_affine, second_affine=second_affine)


def toy(seed: int) -> pairwise.ComparisonData[str, str]:
    rng = np.random.default_rng(seed)
    n_item, n_inst = 7, 3
    topics = ("algebra", "geometry", "logic")
    comparisons = []
    for _ in range(40):
        a, b = rng.choice(n_item, size=2, replace=False)
        comparisons.append(pairwise.Comparison(
            instrument=int(rng.integers(n_inst)), first=int(a), second=int(b), first_won=float(rng.integers(2)),
            first_affine=float(rng.integers(2)), second_affine=float(rng.integers(2))))
    used_items = sorted({t for c in comparisons for t in (c.first, c.second)})
    used_inst = sorted({c.instrument for c in comparisons})
    if len(used_items) != n_item or len(used_inst) != n_inst:
        raise ValueError(f"toy store {seed} leaves an item or an instrument out; pick another seed")
    return pairwise.ComparisonData.of(
        [f"t{t}" for t in range(n_item)], [f"k{s}" for s in range(n_inst)], comparisons,
        pairwise.Decomposition.categorical(("topic",), [{"topic": topics[k]} for k in (0, 1, 2, 0, 1, 2, 0)]),
        instrument_decomposition=pairwise.InstrumentDecomposition.independent(n_inst))


def bradley_terry(n_inst: int) -> Declarations:
    """The pairwise model's terms over the toy's one factor, as `ratings.pairwise` declares them."""
    return pairwise.declarations(pairwise.Decomposition.categorical(("topic",), []),
                                 pairwise.InstrumentDecomposition.independent(n_inst), bias_sd=BIAS_SD)


observations = pairwise.observations


def treatments(n_inst: int) -> Treatments:
    """The old fit's priors as the treatments over the toy's spreads."""
    return Treatments(treatments=(
        PRIORS.quality.treatment(("topic",)),
        PRIORS.spreads.treatment(pairwise.InstrumentDecomposition.independent(n_inst).resolved()),
        PRIORS.instruments.treatment(())))


def model_over(data: pairwise.ComparisonData[str, str]) -> LatentModel:
    """Bradley-Terry over a store, under the old fit's priors."""
    return pairwise.BradleyTerry.of(data, PRIORS).latent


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
    levels = [{name: f["levels"][k][row[k]] for k, name in enumerate(f["names"])} for row in f["level_of"]]
    return pairwise.ComparisonData.of(
        r["items"], r["instruments"], [comparison(c) for c in r["comparisons"]],
        pairwise.Decomposition.categorical(f["names"], levels),
        instrument_decomposition=pairwise.InstrumentDecomposition.independent(len(r["instruments"])))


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

