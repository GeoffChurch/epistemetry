"""A group of spreads' exchangeable log-normal prior (`hyperpriors.ExchangeableLogNormal`), and a model's hyperpriors
in the REML fit (`ExactGaussian.of(hyperpriors=)`, `ExactGaussian.placed`, `fit_reml`)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from epistemetry.models.hyperpriors import ExchangeableLogNormal, HyperPrior, LogPrior
from epistemetry.models.lgm import ExactGaussian, FoldCheapest, fit_reml
from tests import test_models_exact as exact
from tests import test_models_offsets as offsets
from tests.test_models_reml_gradient import assert_gradient, central_differences, on_search_scale

GROUP = ("arm_sd", "venue_sd", "interaction_sd")
START = {"arm_sd": 0.1, "venue_sd": 0.1, "interaction_sd": 0.1, "size_length": 1.0}
LOWER = {"arm_sd": 1e-3, "venue_sd": 1e-3, "interaction_sd": 1e-4, "size_length": 0.3}
UPPER = {"arm_sd": 2.0, "venue_sd": 2.0, "interaction_sd": 2.0, "size_length": 10.0}


def test_the_density_is_the_members_integrated_over_their_shared_scale() -> None:
    """The closed form is the integral over mu of prod_p N(l_p; mu, tau^2): the density of the log sds with a flat
    prior on their shared location."""
    prior = ExchangeableLogNormal(name="g", spreads=("a", "b", "c", "d"), tau=0.7)
    theta = {"a": 0.004, "b": 0.006, "c": 0.099, "d": 0.005}
    logs = [math.log(theta[s]) for s in prior.spreads]
    integral, _ = quad(lambda mu: math.prod(norm.pdf(v, mu, 0.7) for v in logs), -20.0, 10.0, points=[np.mean(logs)])
    assert prior.log_prior(theta).value == pytest.approx(math.log(integral), abs=1e-9)


def test_its_gradient_is_its_density_s_differences() -> None:
    prior = ExchangeableLogNormal(name="g", spreads=("a", "b", "c"), tau=0.5)
    theta = {"a": 0.2, "b": 0.03, "c": 1.4}
    got = prior.log_prior(theta)
    assert isinstance(got, LogPrior) and set(got.gradient) == set(prior.spreads)
    want = central_differences(lambda t: prior.log_prior(t).value, theta, log_scale=prior.log_scale)
    ours = on_search_scale(got.gradient, theta, log_scale=prior.log_scale)
    assert all(abs(ours[s] - want[s]) < 1e-8 for s in theta)


def test_a_common_scale_is_the_data_s_alone_and_one_member_is_not_shrunk() -> None:
    prior = ExchangeableLogNormal(name="g", spreads=("a", "b", "c"), tau=1.0)
    theta = {"a": 0.2, "b": 0.03, "c": 1.4}
    scaled = {s: 37.0 * v for s, v in theta.items()}
    assert prior.log_prior(scaled).value == pytest.approx(prior.log_prior(theta).value, abs=1e-12)
    alone = ExchangeableLogNormal(name="g", spreads=("a",), tau=1.0).log_prior({"a": 0.2})
    assert alone.value == 0.0 and alone.gradient == {"a": 0.0}


def test_it_is_a_hyperprior_and_refuses_what_it_cannot_state() -> None:
    assert isinstance(ExchangeableLogNormal(name="g", spreads=("a",), tau=1.0), HyperPrior)
    for spreads, tau in (((), 1.0), (("a", "a"), 1.0), (("a",), 0.0), (("a",), math.inf)):
        with pytest.raises(ValueError):
            ExchangeableLogNormal(name="g", spreads=spreads, tau=tau)
    with pytest.raises(ValueError, match="positive"):
        ExchangeableLogNormal(name="g", spreads=("a", "b"), tau=1.0).log_prior({"a": 0.0, "b": 1.0})


def test_an_unseen_member_sits_at_the_fitted_members_geometric_mean() -> None:
    prior = ExchangeableLogNormal(name="g", spreads=("a", "b", "c"), tau=1.0)
    placed = prior.placed({"a": 0.01, "b": 0.1, "c": 1.0, "other": 5.0}, members=("new",))
    assert placed == {"new": pytest.approx(0.1)}
    assert prior.placed({"a": 1.0}, members=()) == {}
    with pytest.raises(ValueError, match="held by the fit"):
        prior.placed({"a": 1.0, "b": 2.0}, members=("b",))
    with pytest.raises(ValueError, match="none of group"):
        prior.placed({"other": 1.0}, members=("new",))


def test_the_fit_draws_a_group_s_spreads_together() -> None:
    """With the three spreads of the simulated model in one group, a tight tau pulls them toward one another (their
    log spread narrows) where the free fit sets each apart; the gradient the fit reads is the density's."""
    free_model, _ = exact._simulated()
    free = fit_reml(free_model, start=START, lower=LOWER, upper=UPPER, log_scale=frozenset(START), max_iterations=200)
    model, _ = exact._simulated(hyperpriors=(ExchangeableLogNormal(name="g", spreads=GROUP, tau=0.1),))
    assert_gradient(model, START | {"venue_sd": 0.3, "interaction_sd": 0.02}, log_scale=frozenset(START))
    fit = fit_reml(model, start=START, lower=LOWER, upper=UPPER, log_scale=frozenset(START), max_iterations=200)
    assert fit.converged
    assert fit.log_prior == pytest.approx(model.log_prior(fit.theta).value)
    alone = ExchangeableLogNormal(name="g", spreads=GROUP, tau=0.1)
    assert fit.log_prior == pytest.approx(alone.log_prior(fit.theta).value)

    def spread(theta: dict[str, float]) -> float:
        return float(np.std([math.log(theta[s]) for s in GROUP]))

    assert spread(fit.theta) < 0.5 * spread(free.theta)


def test_the_fit_needs_a_member_on_the_log_scale() -> None:
    model, _ = exact._simulated(hyperpriors=(ExchangeableLogNormal(name="g", spreads=GROUP, tau=1.0),))
    with pytest.raises(ValueError, match="log scale"):
        fit_reml(model, start=START, lower=LOWER, upper=UPPER, log_scale=frozenset({"arm_sd", "venue_sd"}),
                 max_iterations=5)


def test_the_model_refuses_a_hyperprior_it_cannot_hold() -> None:
    model, _ = exact._simulated()
    fields = dict(design=model.design, observed=model.observed, y=model.y, noise=model.noise,
                  folding=FoldCheapest())
    with pytest.raises(ValueError, match="neither the design nor the noise"):
        ExactGaussian.of(**fields, hyperpriors=(ExchangeableLogNormal(name="g", spreads=("arm_sd", "nope"), tau=1.0),))
    with pytest.raises(ValueError, match="two hyperpriors are named"):
        ExactGaussian.of(**fields, hyperpriors=(ExchangeableLogNormal(name="g", spreads=("arm_sd",), tau=1.0),
                                                ExchangeableLogNormal(name="g", spreads=("venue_sd",), tau=1.0)))
    with pytest.raises(ValueError, match="two hyperpriors state"):
        ExactGaussian.of(**fields, hyperpriors=(ExchangeableLogNormal(name="g", spreads=("arm_sd", "venue_sd"),
                                                                      tau=1.0),
                                                ExchangeableLogNormal(name="h", spreads=("venue_sd",), tau=1.0)))
    shifted = offsets._curves()
    own = sorted({h for o, sd in shifted.design.offsets.items() for h in (o, sd)})[:1]
    with pytest.raises(ValueError, match="their own prior"):
        ExactGaussian.of(design=shifted.design, observed=shifted.observed, y=shifted.y, noise=shifted.noise,
                         folding=FoldCheapest(),
                         hyperpriors=(ExchangeableLogNormal(name="g", spreads=tuple(own), tau=1.0),))


def test_the_model_places_what_a_fit_did_not_hold_from_every_member_it_fitted() -> None:
    """A round's model holding a member its fit did not is given it by the fit's hyperprior of the group's name, from
    every member the fit measured: one the round does not declare counts. A name neither the model declares nor a
    fitted hyperprior reads, a hyperparameter no hyperprior places, and a group the fit has no prior for are refused."""
    model, truth = exact._simulated(hyperpriors=(ExchangeableLogNormal(name="g", spreads=GROUP, tau=1.0),))
    fit_prior = ExchangeableLogNormal(name="g", spreads=("arm_sd", "venue_sd", "gone_sd"), tau=1.0)
    theta = {h: v for h, v in truth.items() if h != "interaction_sd"} | {"gone_sd": 0.8}
    placed = model.placed(theta, fitted=(fit_prior,))
    center = (truth["arm_sd"] * truth["venue_sd"] * 0.8) ** (1 / 3)
    assert set(placed) == set(model.hyperparameters)
    assert placed["interaction_sd"] == pytest.approx(center)
    assert all(placed[h] == truth[h] for h in model.hyperparameters if h != "interaction_sd")
    assert model.placed(truth, fitted=()) == truth
    with pytest.raises(ValueError, match="no hyperprior places"):
        model.placed({h: v for h, v in truth.items() if h != "size_length"}, fitted=(fit_prior,))
    with pytest.raises(ValueError, match="neither this model declares"):
        model.placed(truth | {"nope": 1.0}, fitted=(fit_prior,))
    with pytest.raises(ValueError, match="no fitted hyperprior is named"):
        model.placed(theta, fitted=(ExchangeableLogNormal(name="other", spreads=("gone_sd",), tau=1.0),))
    with pytest.raises(ValueError, match="two fitted hyperpriors"):
        model.placed(theta, fitted=(fit_prior, fit_prior))
