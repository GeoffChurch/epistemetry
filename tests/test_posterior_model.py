"""The model's log posterior: its gradient, and its density against an independent evaluation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit

from epistemetry.ratings.pairwise import BIAS_SD, QUALITY_SPREAD_MODE, Design
from epistemetry.ratings.posterior import Model
from epistemetry.ratings.spread_priors import PENALIZED_COMPLEXITY
from epistemetry.stats.priors import PC_RATE
from tests.pairwise_sim import data_of, reference_problem, simulate

REFERENCE = Path(__file__).parent / "data" / "autodiff_gradient.json"


def _model() -> tuple[Model, Design]:
    rng = np.random.default_rng(0)
    cs, _ = simulate(rng, 8, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 200, sw=0.3, su=0.3)
    d = Design.of(data_of(cs, 8, 2))
    return Model(d, PENALIZED_COMPLEXITY), d


def test_the_gradient_is_exact() -> None:
    m, _ = _model()
    rng = np.random.default_rng(1)
    phi = m.start(rng) + 0.3 * rng.standard_normal(m.dim)
    _, g = m.logp_grad(phi)
    eps = 1e-6
    num = np.array([(m.logp_grad(phi + eps * e)[0] - m.logp_grad(phi - eps * e)[0]) / (2 * eps)
                    for e in np.eye(m.dim)])
    assert np.max(np.abs(num - g)) < 1e-5 * max(1.0, float(np.max(np.abs(g))))


def test_the_density_equals_an_independent_evaluation_up_to_a_constant() -> None:
    """Bernoulli likelihood, standard-normal z, Gamma(2) on the quality spread, exponential on
    the others, and each spread's log-scale Jacobian; scipy.stats supplies every density."""
    m, d = _model()
    S = d.n_inst

    def direct(phi: np.ndarray) -> float:
        sq, u, z = math.exp(phi[0]), phi[1:1 + m.n_u], phi[1 + m.n_u:]
        sig = np.exp(u).reshape(4, S)
        scale = np.empty(d.n)
        scale[:d.n_item] = sq
        scale[d.o_a:d.o_u] = BIAS_SD
        for k, (a, b, owner) in enumerate(d.blocks()):
            scale[a:b] = sig[k][owner]
        p = expit(d.J @ (scale * z))
        return float(stats.bernoulli.logpmf(d.y, p).sum() + stats.norm.logpdf(z).sum()
                     + stats.gamma.logpdf(sq, a=2.0, scale=QUALITY_SPREAD_MODE) + phi[0]
                     + stats.expon.logpdf(sig, scale=1.0 / PC_RATE).sum() + u.sum())

    rng = np.random.default_rng(2)
    a, b = (m.start(rng) + 0.2 * rng.standard_normal(m.dim) for _ in range(2))
    assert abs((m.logp_grad(b)[0] - m.logp_grad(a)[0]) - (direct(b) - direct(a))) < 1e-8


def test_a_start_has_a_finite_density_and_gradient() -> None:
    m, _ = _model()
    lp, g = m.logp_grad(m.start(np.random.default_rng(3)))
    assert math.isfinite(lp) and bool(np.all(np.isfinite(g))) and g.shape == (m.dim,)


def test_the_gradient_equals_an_autodiff_reference() -> None:
    """`experiments/autodiff_reference.py` states the model again in JAX from a dense design
    matrix and differentiates it; this compares that gradient with `Model.logp_grad` at the same
    point of the same problem. If `simulate` or `Design` change what this problem is, the file
    is regenerated, and `dim` and `phi` below say so."""
    ref = json.loads(REFERENCE.read_text())
    _, model, phi = reference_problem()
    assert model.dim == ref["dim"] and np.allclose(phi, ref["phi"])
    lp, g = model.logp_grad(phi)
    assert abs(lp - ref["logp"]) < 1e-9 * max(1.0, abs(ref["logp"]))
    assert np.max(np.abs(g - np.array(ref["grad"]))) < 1e-9 * max(1.0, float(np.max(np.abs(g))))
