"""Mode plus Laplace (step 3's plan, D4; `epistemetry.models.laplace`), checked against `epistemetry.ratings.pairwise`'s
centred fit on toy Bradley-Terry stores while that code still exists: the elimination Strategies agree, the mode at
given spreads is `fit_map`'s, the evidence is `_evidence`'s to its stated constants and its gradient is its
derivative, and the fit's spreads and evidence are `fit`'s."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import gammaln

from epistemetry.models.declarations import Normal
from epistemetry.models.laplace import (
    Curvature, Dense, EliminateSmallBlocks, LatentModel, Newton, Optimiser, fit,
)
from epistemetry.models.lgm import Design
from epistemetry.models.likelihoods import BernoulliContrast
from epistemetry.models.spread_priors import JointDivision, PenalizedComplexity, Treatments, mode_log_prior
from epistemetry.ratings import pairwise
from epistemetry.stats.priors import PC_RATE
from tests.bradley_terry_toy import bradley_terry, column_map, observations, toy

NEWTON = Newton(tolerance=1e-20, max_iterations=100)
OPTIMISER = Optimiser(max_iterations=500, ftol=1e-12, gtol=1e-6)


def _treatments(n_inst: int) -> Treatments:
    return Treatments(treatments=(
        JointDivision(total="W", residual="residual", factors=("topic_sd",), total_mode=pairwise.QUALITY_SPREAD_MODE,
                      floor=pairwise.SPREAD_FLOOR, cap=pairwise.SPREAD_CAP, start_total=pairwise.QUALITY_SPREAD_START),
        PenalizedComplexity(spreads=tuple(f"{term}[{s}]" for term in "uvwz" for s in range(n_inst)), rate=PC_RATE,
                            floor=pairwise.SPREAD_FLOOR, cap=pairwise.SPREAD_CAP,
                            start_spread=pairwise.SPREAD_START)))


def _model(seed: int, elimination: EliminateSmallBlocks | Dense) -> tuple[pairwise.ComparisonData[str, str],
                                                                          LatentModel]:
    data = toy(seed)
    design = Design.of(bradley_terry(len(data.instruments)), observations(data))
    y = np.array([c.first_won for c in data.comparisons])
    return data, LatentModel.of(design=design, likelihood=BernoulliContrast(y=y),
                                treatments=_treatments(len(data.instruments)), elimination=elimination)


def _old_columns(model: LatentModel, old: pairwise.Design) -> np.ndarray:
    """Each new latent column's old column, by the label map."""
    cmap = column_map(old, model.design)
    out = [cmap[("fixed", j)] for j in range(len(model.design.fixed.labels))]
    for f in model.design.factors:
        out.extend(cmap[(f.name, j)] for j in range(len(f.levels)))
    return np.array(out, dtype=np.int64)


def _sigma(model: LatentModel, scales: pairwise.QualityScales, spreads: np.ndarray) -> np.ndarray:
    """The old fit's spreads by the new model's names."""
    named = {"residual": scales.residual, "topic_sd": float(scales.factors[0])}
    for g, term in enumerate("uvwz"):
        for s in range(spreads.shape[1]):
            named[f"{term}[{s}]"] = float(spreads[g, s])
    return model.named({s: named[s] for s in model.spreads})


def test_small_blocks_are_uncoupled_and_agree_with_dense() -> None:
    """The blocks taken share no verdict and are small; most pair effects are among them (on a store this sparse an
    item's offset under an instrument may read one verdict too, and is taken first where it ties); and the
    factorisation is `Dense`'s to rounding."""
    _, small = _model(0, EliminateSmallBlocks(max_block=4))
    _, dense = _model(0, Dense())
    csc = sp.csc_matrix(small.unit)
    seen: set[int] = set()
    for b in small.blocks.eliminated:
        assert 1 <= len(b) <= 4
        rows = {int(r) for c in b for r in csc.indices[csc.indptr[c]:csc.indptr[c + 1]]}
        assert seen.isdisjoint(rows)
        seen |= rows
    taken = {int(c) for b in small.blocks.eliminated for c in b}
    pairs = set(range(small.offsets[-2], small.n))
    assert len(taken & pairs) > len(pairs) / 2
    sigma = np.random.default_rng(1).uniform(0.2, 2.0, len(small.spreads))
    j = sp.csr_matrix(small.unit @ sp.diags(small.scale(sigma)))
    h = sp.csr_matrix(j.T @ sp.diags(np.full(j.shape[0], 0.2)) @ j + sp.diags(small.precision))
    eliminated, whole = Curvature.of(h, small.blocks), Curvature.of(h, dense.blocks)
    rhs = np.random.default_rng(2).standard_normal((small.n, 3))
    assert eliminated.logdet == pytest.approx(whole.logdet, rel=1e-12)
    assert np.allclose(eliminated.solve(rhs), whole.solve(rhs), rtol=1e-10, atol=1e-12)
    assert np.allclose(eliminated.inverse_diagonal, whole.inverse_diagonal, rtol=1e-10, atol=1e-12)
    assert np.allclose(eliminated.leverages(j), whole.leverages(j), rtol=1e-10, atol=1e-12)
    assert np.allclose(np.diag(np.linalg.inv(h.toarray())), eliminated.inverse_diagonal, rtol=1e-10)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_mode_at_given_spreads_is_fit_map_s(seed: int) -> None:
    """The centred effects at the mode equal `fit_map`'s parameters to 1e-8, at the old start's spreads and at a
    second point; the old design's v columns that read no verdict sit at zero."""
    data, model = _model(seed, EliminateSmallBlocks(max_block=4))
    old = pairwise.Design.of(data)
    cols = _old_columns(model, old)
    k = len(data.factors.names)
    rng = np.random.default_rng(seed)
    for log_total, coords, spreads in (
            (math.log(pairwise.QUALITY_SPREAD_START), np.zeros(k), np.full((4, old.n_inst), pairwise.SPREAD_START)),
            (math.log(1.3), np.array([0.4]), rng.uniform(0.05, 2.0, (4, old.n_inst)))):
        scales = pairwise._scales(log_total, coords, k)
        th = pairwise.fit_map(old, old.precision(scales, spreads), np.zeros(old.n))
        m = model.mode(_sigma(model, scales, spreads), start=model.zeros(), newton=NEWTON)
        effects = model.scale(_sigma(model, scales, spreads)) * m.latent
        assert np.allclose(effects, th[cols], rtol=0, atol=1e-8)
        assert np.allclose(np.delete(th, cols), 0.0, atol=1e-8)


def _evidence_constant(model: LatentModel, k: int) -> float:
    """What the new evidence plus the mode prior holds that `pairwise._evidence` leaves out: the fixed effects'
    normalisers, the penalized-complexity prior's log rate per spread, and the joint division's normalisers."""
    fixed = -float(np.sum(np.log([p.sd for p in model.design.fixed.priors if isinstance(p, Normal)])))
    n_pc = len(model.spreads) - 1 - k
    division = -2.0 * math.log(pairwise.QUALITY_SPREAD_MODE) + (math.log(2.0) + float(gammaln(k)) if k else 0.0)
    return fixed + n_pc * math.log(PC_RATE) + division


def test_the_evidence_s_gradient_is_its_derivative() -> None:
    """d log Z / d log sigma by central differences, the mode re-found at each point: the weights' dependence on the
    mode included."""
    _, model = _model(2, EliminateSmallBlocks(max_block=4))
    rng = np.random.default_rng(3)
    log_sigma = np.log(rng.uniform(0.3, 1.5, len(model.spreads)))

    def at(ls: np.ndarray) -> tuple[float, np.ndarray]:
        sigma = np.exp(ls)
        return model.evidence(sigma, model.mode(sigma, start=model.zeros(), newton=NEWTON))

    _, grad = at(log_sigma)
    step = 1e-5
    fd = np.array([(at(log_sigma + step * e)[0] - at(log_sigma - step * e)[0]) / (2 * step)
                   for e in np.eye(len(log_sigma))])
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_fit_is_pairwise_fit_s(seed: int) -> None:
    """The spreads to a relative 1e-4, the effects to the same, and the penalized evidence to 1e-6 once the stated
    constants are added to the old one."""
    data, model = _model(seed, EliminateSmallBlocks(max_block=4))
    old_fit = pairwise.fit(data)
    new_fit = fit(model, newton=NEWTON, optimiser=OPTIMISER, start=model.zeros())
    want = _sigma(model, old_fit.quality, old_fit.spreads)
    assert np.allclose(new_fit.sigma, want, rtol=1e-4, atol=pairwise.SPREAD_FLOOR * 1e-4)
    d = old_fit.design
    counts = np.array([np.bincount(owner, minlength=d.n_inst) for (_, _, owner) in d.blocks()])
    h = pairwise._Hyper(counts, counts > 0, len(data.factors.names))
    rho = old_fit.quality.residual ** 2 / old_fit.quality.total ** 2
    pi = old_fit.quality.factors ** 2 / (old_fit.quality.total ** 2 - old_fit.quality.residual ** 2)
    coords = np.concatenate([[math.log(rho / (1 - rho))], np.log(pi[:-1] / pi[-1])])
    x = np.concatenate([[math.log(old_fit.quality.total)], coords, np.log(old_fit.spreads[h.free])])
    old_value = -pairwise._penalized_ml(d, h, old_fit.theta, x)[0]
    new_value = new_fit.log_evidence + mode_log_prior(model.treatments, new_fit.coordinates,
                                                      np.zeros(len(model.spreads)))[0]
    assert new_value == pytest.approx(old_value + _evidence_constant(model, 1), abs=1e-6)
    cols = _old_columns(model, d)
    assert np.allclose(new_fit.effects(), old_fit.theta[cols], rtol=1e-3, atol=1e-4)
