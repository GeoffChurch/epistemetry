"""Mode plus Laplace (`epistemetry.models.laplace`) on the toy Bradley-Terry stores: the elimination Strategies
agree, and the evidence's gradient is its derivative."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from epistemetry.models.laplace import Curvature, Dense, EliminateSmallBlocks, LatentModel, Newton
from tests.bradley_terry_toy import model_over, toy

NEWTON = Newton(tolerance=1e-20, max_iterations=100)
SMALL = EliminateSmallBlocks(max_block=4)


def model_of(seed: int) -> LatentModel:
    return model_over(toy(seed))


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
