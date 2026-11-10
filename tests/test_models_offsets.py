"""Shifted parts: an ordered attribute each group of units reads moved by the group's own offset, the offsets
hyperparameters under a normal prior fitted with the rest (consumer's venues, each at its own place along the size
curves its factors share: a free shift per venue raised its REML by 66.5 over none).

With every offset at 0 a shifted part is the plain one; an offset is the same as moving the group's coordinates in
the declarations; the groups split the levels; the prior's log density is the normal one and the fit adds it to the
restricted log-likelihood, reporting the two apart; a planted shift is recovered by the fit; and the declarations
and designs a shift cannot read are refused."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pytest
from scipy.stats import norm

from epistemetry.models.declarations import (
    AbsentLevel, Categorical, Declarations, Factor, FixedEffect, Flat, Intercept, NotApplicable, Observation, Ordered,
    Part, Raw, ShiftedPart, Spread,
)
from epistemetry.models.kernels import Coordinate, Exponential, Identity, Log2, SquaredExponential, Table
from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, FoldCheapest, fit_reml
from epistemetry.models.likelihoods import KnownVariance


def cat(name: str) -> Categorical:
    return Categorical(name=name, absent=AbsentLevel())


def size_part(*, shifted: bool, kernel: SquaredExponential | Exponential) -> Part | ShiftedPart:
    if shifted:
        return ShiftedPart(attribute="size", kernel=kernel, by="venue", offsets="shift", prior="shift_sd")
    return Part(attribute="size", kernel=kernel)


def _declarations(*, shifted: bool, coordinate: Coordinate) -> Declarations:
    """consumer's cell factors in small: an arm's curve over size (its group not a part), the arm-and-venue interaction
    over size (its group a part), a seed draw Markov in size, and the venue; every size part shifted by venue or
    none."""
    se = SquaredExponential(length="size_length")
    return Declarations(
        attributes=(cat("arm"), cat("venue"), cat("seed"), Ordered(name="size", coordinate=coordinate,
                                                                 absent=AbsentLevel())),
        implications=(), nestings=(),
        factors=(Factor(name="arm", parts=(Part(attribute="arm", kernel=Identity()),
                                           size_part(shifted=shifted, kernel=se)),
                        spread=Spread(name="arm_sd"), centering=Raw()),
                 Factor(name="interaction", parts=(Part(attribute="arm", kernel=Identity()),
                                                   Part(attribute="venue", kernel=Identity()),
                                                   size_part(shifted=shifted, kernel=se)),
                        spread=Spread(name="interaction_sd"), centering=Raw()),
                 Factor(name="draw", parts=(Part(attribute="venue", kernel=Identity()),
                                            Part(attribute="seed", kernel=Identity()),
                                            size_part(shifted=shifted, kernel=Exponential(length="draw_length"))),
                        spread=Spread(name="draw_sd"), centering=Raw()),
                 Factor(name="venue", parts=(Part(attribute="venue", kernel=Identity()),),
                        spread=Spread(name="venue_sd"), centering=Raw())),
        fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),), covariates=())


def units(rows: Sequence[Mapping[str, str]]) -> list[Observation]:
    return [Observation(levels=dict(r), covariates={}) for r in rows]


ROWS = [{"arm": a, "venue": v, "size": z, "seed": s}
        for a in ("a", "b") for v in ("v1", "v2", "v3") for z in ("2", "8", "32") for s in ("1", "2")
        if not (a == "b" and v == "v3" and z == "32")]
THETA = {"arm_sd": 0.3, "interaction_sd": 0.07, "draw_sd": 0.05, "venue_sd": 0.2, "size_length": 1.6,
         "draw_length": 2.0}
OFFSETS = ("shift[venue=v1]", "shift[venue=v2]", "shift[venue=v3]")


def test_a_shifted_part_at_zero_offsets_is_the_plain_part() -> None:
    """Exactly: every offset 0 adds 0.0 to each coordinate, so each kernel reads the plain part's numbers, and the
    shifted factor's extra levels (split by venue) hold the same entries."""
    plain = Design.of(_declarations(shifted=False, coordinate=Log2()), units(ROWS))
    shifted = Design.of(_declarations(shifted=True, coordinate=Log2()), units(ROWS))
    zero = {**THETA, "shift_sd": 0.5, **{o: 0.0 for o in OFFSETS}}
    assert np.array_equal(shifted.covariance(zero), plain.covariance(THETA))
    assert shifted.names == plain.names


def _moved(rows: Sequence[Mapping[str, str]], offset: Mapping[str, float],
           base: Mapping[str, float]) -> tuple[list[dict[str, str]], Table]:
    """`rows` with each unit's size relabeled to its venue's moved coordinate, and the table placing those labels."""
    moved = [{**r, "size": f"{r['size']}@{r['venue']}"} for r in rows]
    table = Table(values=tuple(sorted({(f"{z}@{v}", base[z] + offset[v]) for z in base for v in offset})))
    return moved, table


def test_an_offset_moves_its_group_s_coordinates() -> None:
    """Setting each venue's offset equals declaring its units at coordinates moved by it, with plain parts."""
    base = {"2": 1.0, "8": 3.0, "32": 5.0}
    offset = {"v1": -0.3, "v2": 0.7, "v3": 1.9}
    shifted = Design.of(_declarations(shifted=True, coordinate=Table(values=tuple(base.items()))), units(ROWS))
    moved_rows, table = _moved(ROWS, offset, base)
    moved = Design.of(_declarations(shifted=False, coordinate=table), units(moved_rows))
    theta = {**THETA, "shift_sd": 0.5, **{f"shift[venue={v}]": d for v, d in offset.items()}}
    assert np.array_equal(shifted.covariance(theta), moved.covariance(THETA))
    assert not np.allclose(shifted.covariance(theta), shifted.covariance({**theta, "shift[venue=v2]": 0.0}))


def test_the_groups_split_the_levels() -> None:
    rows = [{"arm": "a", "venue": "v1", "size": "8", "seed": "1"},
            {"arm": "a", "venue": "v2", "size": "8", "seed": "1"}]
    arm = Design.of(_declarations(shifted=True, coordinate=Log2()), units(rows)).factors[0]
    assert arm.name == "arm" and arm.parts == ("arm", "size")      # the size part stays: two coordinates in a group
    assert arm.levels == (("a", "8", "venue=v1"), ("a", "8", "venue=v2"))
    assert arm.level_of.tolist() == [0, 1]
    theta = {"size_length": 1.0, "shift[venue=v1]": 0.0, "shift[venue=v2]": 1.0}
    assert arm.correlation(theta)[0, 1] == pytest.approx(math.exp(-0.5))
    # with a plain part the two units are one level, so the factor separates nothing and is left out
    assert "arm" not in Design.of(_declarations(shifted=False, coordinate=Log2()), units(rows)).names


def test_the_design_declares_each_group_s_offset_and_the_prior_sd() -> None:
    """One family of offsets, tied across the three factors that name it."""
    design = Design.of(_declarations(shifted=True, coordinate=Log2()), units(ROWS))
    assert set(design.hyperparameters) == {*THETA, "shift_sd", *OFFSETS}
    assert set(design.used) == set(design.hyperparameters)
    assert dict(design.offsets) == {o: "shift_sd" for o in OFFSETS}


def _model(design: Design, observed: np.ndarray, *, folding: CarryAll | FoldCheapest) -> ExactGaussian:
    y = np.random.default_rng(3).normal(0.4, 0.2, len(observed))
    noise = KnownVariance(values=np.random.default_rng(5).uniform(0.001, 0.004, len(observed)))
    return ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=folding, hyperpriors=())


def _dense_reml(model: ExactGaussian, theta: Mapping[str, float]) -> float:
    o = model.observed
    s = model.design.covariance(theta)[np.ix_(o, o)] + np.diag(model.noise.variance({}))
    x = model.design.fixed.x[o]
    si = np.linalg.inv(s)
    xsx = x.T @ si @ x
    r = model.y - x @ np.linalg.solve(xsx, x.T @ si @ model.y)
    return float(-0.5 * ((len(o) - x.shape[1]) * math.log(2 * math.pi) + np.linalg.slogdet(s)[1]
                         + np.linalg.slogdet(xsx)[1] + r @ si @ r))


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
def test_the_restricted_likelihood_reads_the_offsets(folding: CarryAll | FoldCheapest) -> None:
    design = Design.of(_declarations(shifted=True, coordinate=Log2()), units(ROWS))
    model = _model(design, np.arange(len(ROWS)), folding=folding)
    theta = {**THETA, "shift_sd": 0.5, "shift[venue=v1]": -0.4, "shift[venue=v2]": 0.6, "shift[venue=v3]": 1.3}
    assert model.restricted(theta) == pytest.approx(_dense_reml(model, theta), rel=1e-12)


@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()])
def test_the_cells_covariance_reads_the_offsets_bit_for_bit(folding: CarryAll | FoldCheapest) -> None:
    """A shifted part moved by its group's offset, added at the cell pairs alone: each carried factor's whole `cross`
    summed, bit for bit (`test_models_exact`'s check, over offsets)."""
    model = _model(Design.of(_declarations(shifted=True, coordinate=Log2()), units(ROWS)), np.arange(len(ROWS)),
                   folding=folding)
    theta = {**THETA, "shift_sd": 0.5, "shift[venue=v1]": -0.4, "shift[venue=v2]": 0.6, "shift[venue=v3]": 1.3}
    dt, _ = model._split(theta)
    want = np.zeros((len(model.representative),) * 2)
    for f in model.carried:
        want += f.cross(dt, model.representative, model.representative)
    got = model._cell_covariance(dt)
    assert np.array_equal(got, want) and np.array_equal(np.signbit(got), np.signbit(want))


def test_the_log_prior_is_the_offsets_normal_density() -> None:
    design = Design.of(_declarations(shifted=True, coordinate=Log2()), units(ROWS))
    model = _model(design, np.arange(len(ROWS)), folding=FoldCheapest())
    d = {"shift[venue=v1]": -0.4, "shift[venue=v2]": 0.6, "shift[venue=v3]": 1.3}
    theta = {**THETA, "shift_sd": 0.8, **d}
    assert model.log_prior(theta).value == pytest.approx(float(np.sum(norm.logpdf(list(d.values()), scale=0.8))),
                                                         rel=1e-14)


def test_an_offset_no_observation_reads_is_left_out_of_the_prior() -> None:
    """v3 is held by targets only: its offset is declared (the targets' posterior reads it), but the likelihood does
    not read it, so integrating it out is exact and its density is left out."""
    design = Design.of(_declarations(shifted=True, coordinate=Log2()), units(ROWS))
    observed = np.array([u for u, r in enumerate(ROWS) if r["venue"] != "v3"])
    model = _model(design, observed, folding=FoldCheapest())
    assert "shift[venue=v3]" in design.hyperparameters and set(model.offsets) == set(OFFSETS[:2])
    theta = {**THETA, "shift_sd": 0.8, "shift[venue=v1]": -0.4, "shift[venue=v2]": 0.6, "shift[venue=v3]": 0.0}
    far = {**theta, "shift[venue=v3]": 2.5}
    assert model.restricted(far) == model.restricted(theta)
    assert model.log_prior(far).value == model.log_prior(theta).value
    assert model.log_prior(theta).value == pytest.approx(float(np.sum(norm.logpdf([-0.4, 0.6], scale=0.8))),
                                                         rel=1e-14)


def test_a_design_without_shifts_has_no_prior() -> None:
    design = Design.of(_declarations(shifted=False, coordinate=Log2()), units(ROWS))
    model = _model(design, np.arange(len(ROWS)), folding=FoldCheapest())
    assert dict(design.offsets) == {} and model.log_prior(THETA).value == 0.0


# -- the fit ----------------------------------------------------------------------------------------------------------

PLANTED = 1.5


def _bump(x: np.ndarray) -> np.ndarray:
    return 0.3 * np.exp(-(x - 2.75) ** 2 / (2 * 0.8 ** 2))


def _curves() -> ExactGaussian:
    """Two venues observing one smooth curve over log2 size, v2's units sitting PLANTED further along it than their
    sizes say: v1 sees log size 0 to 4 of the curve, v2 1.5 to 5.5."""
    d = Declarations(attributes=(cat("venue"), Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())),
                     implications=(), nestings=(),
                     factors=(Factor(name="curve", parts=(ShiftedPart(attribute="size",
                                                                      kernel=SquaredExponential(length="length"),
                                                                      by="venue", offsets="shift", prior="shift_sd"),),
                                     spread=Spread(name="curve_sd"), centering=Raw()),),
                     fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),), covariates=())
    logs = np.arange(17) / 4
    rows = [{"venue": v, "size": repr(float(2 ** x))} for v in ("v1", "v2") for x in logs]
    truth = np.concatenate([_bump(logs), _bump(logs + PLANTED)])
    noise = np.full(len(rows), 0.01 ** 2)
    y = 0.4 + truth + np.random.default_rng(11).normal(0.0, 0.01, len(rows))
    return ExactGaussian.of(design=Design.of(d, units(rows)), observed=np.arange(len(rows)), y=y,
                            noise=KnownVariance(values=noise), folding=FoldCheapest(), hyperpriors=())


def test_the_fit_recovers_a_planted_shift() -> None:
    model = _curves()
    v1, v2 = "shift[venue=v1]", "shift[venue=v2]"
    start = {"curve_sd": 0.3, "length": 1.0, "shift_sd": 1.0, v1: 0.0, v2: 0.0}
    lower = {"curve_sd": 1e-3, "length": 0.1, "shift_sd": 1e-2, v1: -4.0, v2: -4.0}
    upper = {"curve_sd": 10.0, "length": 10.0, "shift_sd": 10.0, v1: 4.0, v2: 4.0}
    fit = fit_reml(model, start=start, lower=lower, upper=upper,
                   log_scale=frozenset({"curve_sd", "length", "shift_sd"}), max_iterations=500)
    assert fit.theta[v2] - fit.theta[v1] == pytest.approx(PLANTED, abs=0.05)
    assert fit.reml == model.restricted(fit.theta) and fit.log_prior == model.log_prior(fit.theta).value
    unshifted = {**fit.theta, v1: 0.0, v2: 0.0}
    assert fit.reml + fit.log_prior > model.restricted(unshifted) + model.log_prior(unshifted).value


def test_the_fit_needs_a_positive_floor_under_the_prior_sd() -> None:
    model = _curves()
    names = model.hyperparameters
    with pytest.raises(ValueError, match="shift_sd"):
        fit_reml(model, start={h: 0.5 for h in names}, lower={h: 0.0 for h in names}, upper={h: 2.0 for h in names},
                 log_scale=frozenset(), max_iterations=5)


# -- refusals ---------------------------------------------------------------------------------------------------------

def _one(part: Part | ShiftedPart, *attributes: Categorical | Ordered) -> Declarations:
    return Declarations(attributes=attributes, implications=(), nestings=(),
                        factors=(Factor(name="f", parts=(part,), spread=Spread(name="s"), centering=Raw()),), fixed=(), covariates=())


SIZE = Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())


def shift(attribute: str, *, by: str = "venue", kernel: SquaredExponential | Identity = SquaredExponential(length="l"),
          offsets: str = "shift", prior: str = "shift_sd") -> ShiftedPart:
    return ShiftedPart(attribute=attribute, kernel=kernel, by=by, offsets=offsets, prior=prior)


def test_a_shift_moves_an_ordered_attribute_by_a_declared_categorical_one() -> None:
    with pytest.raises(ValueError, match="categorical"):
        _one(shift("arm", kernel=Identity()), cat("arm"), cat("venue"))
    with pytest.raises(ValueError, match="venue"):
        _one(shift("size"), SIZE)
    with pytest.raises(ValueError, match="ordered"):
        _one(shift("size", by="v"), SIZE, Ordered(name="v", coordinate=Log2(), absent=AbsentLevel()))


def test_one_family_of_offsets_shifts_one_attribute_by_one_group_under_one_prior() -> None:
    v = Ordered(name="V", coordinate=Log2(), absent=AbsentLevel())
    for other in (shift("V"), shift("size", by="arm"), shift("size", prior="other_sd")):
        with pytest.raises(ValueError, match="offsets 'shift'"):
            Declarations(attributes=(SIZE, v, cat("venue"), cat("arm")), implications=(), nestings=(),
                         factors=(Factor(name="f", parts=(shift("size"),), spread=Spread(name="s"), centering=Raw()),
                                  Factor(name="g", parts=(other,), spread=Spread(name="t"), centering=Raw())),
                         fixed=(), covariates=())
    with pytest.raises(ValueError, match=r"\["):
        shift("size", offsets="shift[x")


def test_a_unit_the_factor_applies_to_must_record_its_group() -> None:
    d = _one(shift("size"), SIZE, Categorical(name="venue", absent=NotApplicable()))
    with pytest.raises(ValueError, match="venue"):
        Design.of(d, units([{"size": "2", "venue": "v1"}, {"size": "8"}]))
    # where the factor does not apply (its size is absent and not applicable), nothing reads the group
    apart = Ordered(name="size", coordinate=Log2(), absent=NotApplicable())
    design = Design.of(_one(shift("size"), apart, cat("venue")),
                       units([{"size": "2", "venue": "v1"}, {"size": "8", "venue": "v1"}, {}]))
    assert design.factors[0].level_of.tolist() == [0, 1, -1]


def test_an_offset_another_hyperparameter_spells_is_refused() -> None:
    d = Declarations(attributes=(SIZE, cat("venue")), implications=(), nestings=(),
                     factors=(Factor(name="f", parts=(shift("size"),), spread=Spread(name="shift[venue=v1]"), centering=Raw()),),
                     fixed=(), covariates=())
    with pytest.raises(ValueError, match=r"shift\[venue=v1\]"):
        Design.of(d, units([{"size": "2", "venue": "v1"}, {"size": "8", "venue": "v2"}]))


def test_theta_must_give_finite_offsets_and_a_positive_prior_sd() -> None:
    design = Design.of(_one(shift("size"), SIZE, cat("venue")),
                       units([{"size": "2", "venue": "v1"}, {"size": "8", "venue": "v2"}]))
    theta = {"s": 0.3, "l": 1.0, "shift_sd": 0.5, "shift[venue=v1]": 0.0, "shift[venue=v2]": 0.2}
    design.covariance(theta)
    with pytest.raises(ValueError, match="finite"):
        design.covariance({**theta, "shift[venue=v2]": math.nan})
    with pytest.raises(ValueError, match="shift_sd"):
        design.covariance({**theta, "shift_sd": 0.0})
