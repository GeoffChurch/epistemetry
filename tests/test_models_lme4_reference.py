"""The exact Gaussian path against lme4 (the latent-model spec, §9: "on small cases each library can express, the
exact Gaussian path's REML fit matches lme4's (categorical factors only)").

The fixture `tests/data/lme4/` holds six synthetic cases (`make_cases.py`) and lme4's REML fits of them
(`fit_lme4.R`, recorded once offline; its README says how), so nothing here needs R. Each case is declared in
`epistemetry.models` as lme4's formula reads it: each `(1|g)` a factor with an identity kernel and its own spread,
`(1|a:b)` the joint factor of a and b, the residual a fitted spread through a `VarianceFunction`, the intercept and
any slope flat-prior fixed columns (REML restricts them out, as lme4 does).

At lme4's optimum, tight:
- the restricted log-likelihood: lme4's REMLcrit is -2 times it, with the (n - p) log(2 pi) constant and no
  log|X^T X| term, which is `ExactGaussian.restricted`'s convention exactly;
- the fixed effects (the GLS estimate) and the fitted values;
- every level's conditional mode, read off the posterior mean at target units that hold only that level's
  attributes (an absent attribute is a level of its own with no data, so it adds nothing).

From a start of our own, to the optimizer's tolerance: `fit_reml` reaches lme4's REML and its spreads.
"""
from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from epistemetry.models.declarations import (
    AbsentLevel, Categorical, Covariate, Declarations, Factor, FixedEffect, Flat, Intercept, Observation, Part,
    Raw, Spread,
)
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import CarryAll, Design, ExactGaussian, FoldCheapest, fit_reml
from epistemetry.models.likelihoods import VarianceFunction

DATA = Path(__file__).parent / "data" / "lme4"
CASES = ("one_factor", "crossed", "crossed_interaction", "nested", "unbalanced", "fixed_effect")

#: Each case's grouping factors as lme4 names them, and whether it has the slope on x.
GROUPS: dict[str, tuple[tuple[str, ...], bool]] = {
    "one_factor": (("a",), False),
    "crossed": (("a", "b"), False),
    "crossed_interaction": (("a", "b", "a:b"), False),
    "nested": (("a", "a:b"), False),
    "unbalanced": (("a", "b"), False),
    "fixed_effect": (("a", "b"), True),
}

RESIDUAL = "residual_sd"

#: At lme4's optimum: the restricted log-likelihood (relative), the fixed effects, fitted values and conditional modes
#: (absolute). Both sides solve the same linear algebra in double precision; measured 2026-10-17 (lme4 2.0.6), the
#: worst case agrees to 1.9e-15 relative and 8e-14 absolute, so these bounds sit about two orders above it.
REML_RTOL = 1e-12
LINEAR_ATOL = 1e-11

#: Our own fit against lme4's: L-BFGS-B with finite differences (as consumer's fit runs) stopped within 7.2e-9 of lme4's
#: REML on these cases and within a relative 4.7e-5 of its spreads (a flat likelihood moves the argument more than the
#: value); the bounds sit about ten times above.
FIT_REML_ATOL = 1e-7
FIT_SPREAD_RTOL = 5e-4


def spread_name(group: str) -> str:
    return "sd_" + group.replace(":", "_")


def _record(case: str) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((DATA / "fits" / f"{case}.json").read_text())
    return record


def _rows(case: str) -> list[dict[str, str]]:
    with (DATA / "cases" / f"{case}.csv").open() as f:
        return list(csv.DictReader(f))


def _declarations(groups: Sequence[str], slope: bool) -> Declarations:
    attributes = sorted({a for g in groups for a in g.split(":")})
    factors = tuple(Factor(name=g, parts=tuple(Part(attribute=a, kernel=Identity()) for a in g.split(":")),
                           spread=Spread(name=spread_name(g)), centering=Raw())
                    for g in groups)
    fixed = [FixedEffect(name="(Intercept)", columns=Intercept(), prior=Flat())]
    if slope:
        fixed.append(FixedEffect(name="x", columns=Covariate(name="x"), prior=Flat()))
    return Declarations(attributes=tuple(Categorical(name=a, absent=AbsentLevel()) for a in attributes),
                        implications=(), nestings=(), factors=factors, fixed=tuple(fixed),
                        covariates=("x",) if slope else ())


def _targets(groups: Sequence[str], record: Mapping[str, Any]) -> list[dict[str, str]]:
    """One target unit per level of every grouping factor, holding only that level's attributes: (a = a1),
    (b = b1), (a = a1, b = b1) for a joint level."""
    out: list[dict[str, str]] = []
    for g in groups:
        parts = g.split(":")
        for label in record["ranef"][g]:
            out.append(dict(zip(parts, label.split(":"), strict=True)))
    return out


class Case:
    """One case declared in `epistemetry.models`, with the units the conditional modes are read at."""

    def __init__(self, name: str, *, folding: CarryAll | FoldCheapest) -> None:
        self.name = name
        self.record = _record(name)
        self.groups, slope = GROUPS[name]
        rows = _rows(name)
        attributes = sorted({a for g in self.groups for a in g.split(":")})
        observed = [{a: r[a] for a in attributes} for r in rows]
        self.target_levels = _targets(self.groups, self.record)
        units = [Observation(levels=lv, covariates={"x": float(r["x"])} if slope else {})
                 for lv, r in zip(observed, rows, strict=True)]
        units += [Observation(levels=lv, covariates={"x": 0.0} if slope else {}) for lv in self.target_levels]
        design = Design.of(_declarations(self.groups, slope), units)
        m = len(rows)
        self.observed = np.arange(m)
        self.targets = np.arange(m, len(units))
        noise = VarianceFunction(hyperparameters=(RESIDUAL,), covariates={"one": np.ones(m)},
                                 function=lambda th, cov: th[RESIDUAL] ** 2 * cov["one"],
                                 jacobian=lambda th, cov: {RESIDUAL: 2 * th[RESIDUAL] * cov["one"]})
        self.model = ExactGaussian.of(design=design, observed=self.observed,
                                      y=np.array([float(r["y"]) for r in rows]), noise=noise, folding=folding, hyperpriors=())

    def lme4_theta(self) -> dict[str, float]:
        theta = {spread_name(g): float(self.record["sd"][g]) for g in self.groups}
        theta[RESIDUAL] = float(self.record["sigma"])
        return theta

    def modes(self, theta: Mapping[str, float]) -> dict[str, dict[str, float]]:
        """Every level's conditional mode at `theta` (the fixed columns at their GLS estimate), from the posterior
        mean at the target units: a unit reading levels l of its factors has mean intercept + the sum of their modes,
        so a joint level's mode is its unit's mean less its parts' (and the intercept once per part beyond one)."""
        beta = self.model.gls(theta)
        mean, _ = self.model.posterior(theta, beta=beta, targets=self.targets)
        intercept = float(beta[0])
        at = {tuple(sorted(lv.items())): float(mu) for lv, mu in zip(self.target_levels, mean, strict=True)}
        out: dict[str, dict[str, float]] = {}
        for g in self.groups:
            parts = g.split(":")
            out[g] = {}
            for label in self.record["ranef"][g]:
                levels = dict(zip(parts, label.split(":"), strict=True))
                value = at[tuple(sorted(levels.items()))] - intercept
                # A joint level's unit also reads its parts' main factors, where the case declares them.
                for p in parts if len(parts) > 1 else ():
                    if p in self.groups:
                        value -= at[((p, levels[p]),)] - intercept
                out[g][label] = value
        return out


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("folding", [CarryAll(), FoldCheapest()], ids=["carry_all", "fold_cheapest"])
def test_restricted_likelihood_matches_lme4s_reml_criterion(case: str, folding: CarryAll | FoldCheapest) -> None:
    c = Case(case, folding=folding)
    assert -2.0 * c.model.restricted(c.lme4_theta()) == pytest.approx(c.record["reml_crit"], rel=REML_RTOL)


@pytest.mark.parametrize("case", CASES)
def test_fixed_effects_and_fitted_values_match_lme4(case: str) -> None:
    c = Case(case, folding=CarryAll())
    theta = c.lme4_theta()
    beta = c.model.gls(theta)
    np.testing.assert_allclose(beta, [c.record["fixef"][k] for k in c.record["fixef"]], rtol=0, atol=LINEAR_ATOL)
    fitted, _ = c.model.posterior(theta, beta=beta, targets=c.observed)
    np.testing.assert_allclose(fitted, c.record["fitted"], rtol=0, atol=LINEAR_ATOL)


@pytest.mark.parametrize("case", CASES)
def test_conditional_modes_match_lme4s_ranef(case: str) -> None:
    c = Case(case, folding=CarryAll())
    ours = c.modes(c.lme4_theta())
    for g in c.groups:
        labels = list(c.record["ranef"][g])
        np.testing.assert_allclose([ours[g][k] for k in labels], [c.record["ranef"][g][k] for k in labels],
                                   rtol=0, atol=LINEAR_ATOL, err_msg=f"{case}: {g}")


@pytest.mark.parametrize("case", CASES)
def test_reml_fit_reaches_lme4s_optimum(case: str) -> None:
    c = Case(case, folding=FoldCheapest())
    names = c.model.hyperparameters
    fit = fit_reml(c.model, start={h: 1.0 for h in names}, lower={h: 1e-4 for h in names},
                   upper={h: 10.0 for h in names}, log_scale=frozenset(names), max_iterations=500)
    assert fit.converged, fit.message
    assert fit.reml == pytest.approx(-c.record["reml_crit"] / 2.0, abs=FIT_REML_ATOL)
    lme4 = c.lme4_theta()
    for h in names:
        assert fit.theta[h] == pytest.approx(lme4[h], rel=FIT_SPREAD_RTOL), h
    assert math.isfinite(fit.reml)
