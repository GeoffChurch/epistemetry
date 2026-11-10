"""A toy Bradley-Terry store and the pairwise model's terms declared over it, under fixed priors: what the
membership, Laplace, posterior and Stan-reference tests build their models from."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from epistemetry.models.declarations import Declarations
from epistemetry.models.laplace import LatentModel
from epistemetry.models.lgm import Design
from epistemetry.models.spread_priors import Treatments
from epistemetry.ratings import pairwise
from epistemetry.stats.priors import PC_RATE

#: The toy's prior constants: each fixed instrument term's sd (logit scale), every spread's floor, cap and start, and
#: the quality total's start and its mode under the joint division.
BIAS_SD = 2.0
FLOOR, CAP = 0.001, 10.0
SPREAD_START = 0.1
QUALITY_SPREAD_START = 1.0
QUALITY_SPREAD_MODE = 1.0
FIRST = pairwise.FIRST
#: The toy's priors: the joint division of the quality's total over the residual and the topic, and a
#: penalized-complexity prior on each instrument's four spreads.
PRIORS = pairwise.Priors(
    instruments=pairwise.InstrumentPriors(bias_sd=BIAS_SD, rate=PC_RATE, floor=FLOOR, cap=CAP,
                                          start_spread=SPREAD_START),
    quality=pairwise.QualityPrior(total_mode=QUALITY_SPREAD_MODE, floor=FLOOR, cap=CAP,
                                  start_total=QUALITY_SPREAD_START),
    spreads=pairwise.PenalizedComplexitySpreads(rate=PC_RATE, floor=FLOOR, cap=CAP, start_spread=SPREAD_START))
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
    """The toy's priors as the treatments over its spreads."""
    return Treatments(treatments=(
        PRIORS.quality.treatment(("topic",)),
        PRIORS.spreads.treatment(pairwise.InstrumentDecomposition.independent(n_inst).resolved()),
        PRIORS.instruments.treatment(())))


def model_over(data: pairwise.ComparisonData[str, str]) -> LatentModel:
    """Bradley-Terry over a store, under the toy's priors."""
    return pairwise.BradleyTerry.of(data, PRIORS).latent


def theta_at(design: Design, rng: np.random.Generator | None) -> dict[str, float]:
    return {h: 1.0 if rng is None else float(rng.uniform(0.3, 2.0)) for h in design.hyperparameters}
