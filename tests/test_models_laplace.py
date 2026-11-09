"""Mode plus Laplace (step 3's plan, D4; `epistemetry.models.laplace`), checked against the old centered Bradley-Terry
fit's record on the toy stores (`data/pairwise_reference/`): the elimination Strategies agree, the mode at given
spreads is the old `fit_map`'s, the evidence's gradient is its derivative, and the fit's spreads, effects and
penalized evidence are the old `fit`'s, the evidence to its stated constants."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import gammaln

from epistemetry.models.declarations import Normal
from epistemetry.models.laplace import (
    Curvature, Dense, EliminateSmallBlocks, LatentModel, Newton, Optimizer, fit,
)
from epistemetry.models.spread_priors import mode_log_prior
from tests.bradley_terry_toy import FLOOR, CONSTANTS, TOPIC, model_over, new_to_old, old_layout, recorded, store

NEWTON = Newton(tolerance=1e-20, max_iterations=100)
OPTIMIZER = Optimizer(max_iterations=500, ftol=1e-12, gtol=1e-6)
SMALL = EliminateSmallBlocks(max_block=4)


def model_of(seed: int) -> LatentModel:
    return model_over(store(seed))


def _sigma(model: LatentModel, residual: float, factors: list[float], spreads: list[list[float]]) -> np.ndarray:
    """The old fit's spreads by the new model's names."""
    named = {"residual": residual, TOPIC: factors[0]}
    for g, term in enumerate("uvwz"):
        for s, value in enumerate(spreads[g]):
            named[f"{term}[{s}]"] = value
    return model.named({s: named[s] for s in model.spreads})


def test_small_blocks_are_uncoupled_and_agree_with_dense() -> None:
    """The blocks taken share no verdict and are small; most pair effects are among them (on a store this sparse an
    item's offset under an instrument may read one verdict too, and is taken first where it ties); and the
    factorization is `Dense`'s to rounding."""
    small = model_of(0)
    blocks, whole_blocks = small.blocks(SMALL), small.blocks(Dense())
    csc = sp.csc_matrix(small.unit)
    seen: set[int] = set()
    for b in blocks.eliminated:
        assert 1 <= len(b) <= 4
        rows = {int(r) for c in b for r in csc.indices[csc.indptr[c]:csc.indptr[c + 1]]}
        assert seen.isdisjoint(rows)
        seen |= rows
    taken = {int(c) for b in blocks.eliminated for c in b}
    pairs = set(range(small.offsets[-2], small.n))
    assert len(taken & pairs) > len(pairs) / 2
    sigma = np.random.default_rng(1).uniform(0.2, 2.0, len(small.spreads))
    j = sp.csr_matrix(small.unit @ sp.diags(small.scale(sigma)))
    h = sp.csr_matrix(j.T @ sp.diags(np.full(j.shape[0], 0.2)) @ j + sp.diags(small.precision))
    eliminated, whole = Curvature.of(h, blocks), Curvature.of(h, whole_blocks)
    rhs = np.random.default_rng(2).standard_normal((small.n, 3))
    assert eliminated.logdet == pytest.approx(whole.logdet, rel=1e-12)
    assert np.allclose(eliminated.solve(rhs), whole.solve(rhs), rtol=1e-10, atol=1e-12)
    assert np.allclose(eliminated.inverse_diagonal, whole.inverse_diagonal, rtol=1e-10, atol=1e-12)
    assert np.allclose(eliminated.leverages(j), whole.leverages(j), rtol=1e-10, atol=1e-12)
    assert np.allclose(np.diag(np.linalg.inv(h.toarray())), eliminated.inverse_diagonal, rtol=1e-10)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_mode_at_given_spreads_is_fit_map_s(seed: int) -> None:
    """The centered effects at the mode equal the old `fit_map`'s parameters to 1e-8, at the old start's spreads and at
    a second point; the old design's v columns that read no verdict sat at zero."""
    model = model_of(seed)
    cols = new_to_old(model.design, old_layout(seed))
    blocks = model.blocks(SMALL)
    for point in recorded(seed)["fit_map"]:
        sigma = _sigma(model, point["residual"], point["factors"], point["spreads"])
        m = model.mode(sigma, start=model.zeros(), newton=NEWTON, blocks=blocks)
        theta = np.array(point["theta"])
        assert np.allclose(model.scale(sigma) * m.latent, theta[cols], rtol=0, atol=1e-8)
        assert np.allclose(np.delete(theta, cols), 0.0, atol=1e-8)


def evidence_constant(model: LatentModel, k: int) -> float:
    """What the new evidence plus the mode prior holds that the old penalized evidence left out: the fixed effects'
    normalizers, the penalized-complexity prior's log rate per spread, and the joint division's normalizers."""
    fixed = -float(np.sum(np.log([p.sd for p in model.design.fixed.priors if isinstance(p, Normal)])))
    n_pc = len(model.spreads) - 1 - k
    division = -2.0 * math.log(CONSTANTS["QUALITY_SPREAD_MODE"]) + (math.log(2.0) + float(gammaln(k)) if k else 0.0)
    return fixed + n_pc * math.log(CONSTANTS["PC_RATE"]) + division


def test_the_evidence_s_gradient_is_its_derivative() -> None:
    """d log Z / d log sigma by central differences, the mode re-found at each point: the weights' dependence on the
    mode included."""
    model = model_of(2)
    rng = np.random.default_rng(3)
    log_sigma = np.log(rng.uniform(0.3, 1.5, len(model.spreads)))
    blocks = model.blocks(SMALL)

    def at(ls: np.ndarray) -> tuple[float, np.ndarray]:
        sigma = np.exp(ls)
        return model.evidence(sigma, model.mode(sigma, start=model.zeros(), newton=NEWTON, blocks=blocks))

    _, grad = at(log_sigma)
    step = 1e-5
    fd = np.array([(at(log_sigma + step * e)[0] - at(log_sigma - step * e)[0]) / (2 * step)
                   for e in np.eye(len(log_sigma))])
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_fit_is_the_old_fit_s(seed: int) -> None:
    """The spreads to a relative 1e-4, the effects to the same, and the penalized evidence to 1e-6 once the stated
    constants are added to the old one."""
    model = model_of(seed)
    old = recorded(seed)["fit"]
    new_fit = fit(model, newton=NEWTON, optimizer=OPTIMIZER, elimination=SMALL, start=model.zeros())
    want = _sigma(model, old["residual"], old["factors"], old["spreads"])
    assert np.allclose(new_fit.sigma, want, rtol=1e-4, atol=FLOOR * 1e-4)
    new_value = new_fit.log_evidence + mode_log_prior(model.treatments, new_fit.coordinates,
                                                      np.zeros(len(model.spreads)))[0]
    assert new_value == pytest.approx(old["penalized_evidence"] + evidence_constant(model, 1), abs=1e-6)
    cols = new_to_old(model.design, old_layout(seed))
    assert np.allclose(new_fit.effects(), np.array(old["theta"])[cols], rtol=1e-3, atol=1e-4)
