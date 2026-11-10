"""The pairwise model as an `epistemetry.stats.belief.Belief` (step 7, stage 2): the Laplace belief at a fit over a
`Space` that holds a target's functionals and a pool of candidate comparisons, each read as sqrt(w) x with unit noise
at its Fisher weight w = p(1 - p). Checked against the dense inverse of the same Laplace Hessian, as the selection
tests check `score_after` and `choose`."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.special import expit

from epistemetry.design.decide import Action, LevelSet, kg_star
import scipy.sparse as sp

from epistemetry.ratings.pairwise import BradleyTerry, Comparison, ComparisonData, PairwiseFit, fit
from epistemetry.ratings.selection import Candidate, PairwiseBelief, PercentileVariance
from tests.pairwise_sim import FITTING, PRIORS, data_of, simulate

INST = "instrument0"


def _complete(n: int, seed: int) -> PairwiseFit[str, str]:
    """Every pair compared, under the instrument the candidates name and a second one (with one instrument the
    design leaves u out, and the candidates would name new parameters)."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a in range(n) for b in range(n) if a < b]
    cs, _ = simulate(rng, n, ((0.3, 0.0, 9), (0.0, 0.0, 9)), 120, pairs=pairs, su=0.3)
    f = fit(data_of(cs, n, 2), priors=PRIORS, fitting=FITTING)
    assert len([k for k in f.model.w if k[2] == 0]) == len(pairs)
    assert all((t, 0) in f.model.v for t in range(n))         # every item shown first under the candidates' one
    return f


def _dense(f: PairwiseFit[str, str]) -> np.ndarray:
    """The centered effects' covariance at the mode, D (J^T W J + Q)^-1 D, from the latent design directly."""
    m = f.model.latent
    j = (m.unit @ sp.diags(f.scale)).toarray()
    p = expit(f.mode.eta)
    h = j.T @ ((p * (1 - p))[:, None] * j) + np.diag(m.precision)
    return np.asarray(f.scale[:, None] * np.linalg.inv(h) * f.scale[None, :])


def _row(f: PairwiseFit[str, str], c: Candidate[str, str]) -> np.ndarray:
    """The candidate's row in the centered effects: its verdict's row of the design compiled with it added, whose
    columns are the fit's (no level is new)."""
    new = Comparison(instrument=0, first=f.data.items.index(c.first), second=f.data.items.index(c.second),
                     first_won=1.0, first_affine=0.0, second_affine=0.0)
    data = ComparisonData.of(f.data.items, f.data.instruments, [*f.data.comparisons, new], f.data.decomposition,
                             instrument_decomposition=f.data.instrument_decomposition)
    m = BradleyTerry.of(data, PRIORS)
    assert m.latent.offsets == f.model.latent.offsets and m.latent.n == f.model.latent.n
    return np.asarray(m.latent.unit.toarray()[list(data.comparisons).index(new)])


def _setup() -> tuple[PairwiseFit[str, str], PairwiseBelief[str, str], np.ndarray, np.ndarray]:
    """A complete fit (every candidate names only the fit's parameters), its belief, the dense covariance, and the
    candidates' rows scaled by sqrt(w)."""
    f = _complete(5, 21)
    cands = [Candidate(instrument=INST, first=a, second=b, first_affine=0.0, second_affine=0.0)
             for a, b in itertools.permutations(f.data.items, 2)]
    b = PairwiseBelief.of(f, PercentileVariance(instrument=INST, items=f.data.items), cands)
    assert b.space.n == b.space.n_fit
    rows = np.array([_row(f, c) for c in cands])
    p = expit(rows @ f.theta)
    return f, b, _dense(f), rows * np.sqrt(p * (1 - p))[:, None]


def _conditioned(sigma: np.ndarray, rows: np.ndarray) -> np.ndarray:
    a = sigma @ rows.T
    return sigma - a @ np.linalg.solve(rows @ a + np.eye(len(rows)), a.T)


def test_moments_are_the_dense_laplace_posterior() -> None:
    f, b, sigma, _ = _setup()
    F = np.random.default_rng(0).normal(size=(3, f.model.latent.n))
    center, cov = b.moments(F)
    np.testing.assert_allclose(center, F @ f.theta, atol=1e-10)
    np.testing.assert_allclose(cov, F @ sigma @ F.T, atol=1e-9)


def test_a_batch_revises_as_dense_conditioning_on_its_scaled_rows() -> None:
    f, b, sigma, scaled = _setup()
    F = np.random.default_rng(1).normal(size=(3, f.model.latent.n))
    take = np.zeros(len(scaled), dtype=bool)
    take[[0, 5, 9]] = True
    rv = b.revise(take, F)
    np.testing.assert_allclose(rv.cov_now, F @ sigma @ F.T, atol=1e-9)
    np.testing.assert_allclose(rv.cov_after, F @ _conditioned(sigma, scaled[take]) @ F.T, atol=1e-9)


def test_believing_a_batch_keeps_the_mean_and_takes_its_covariance_after() -> None:
    f, b, sigma, scaled = _setup()
    F = np.random.default_rng(2).normal(size=(3, f.model.latent.n))
    take = np.zeros(len(scaled), dtype=bool)
    take[[1, 2]] = True
    believed = b.believe(take)
    center, cov = believed.moments(F)
    np.testing.assert_allclose(center, F @ f.theta, atol=1e-10)
    np.testing.assert_allclose(cov, b.revise(take, F).cov_after, atol=1e-9)
    assert believed.adds(~take) and not believed.adds(take)


def test_variance_drops_are_each_candidate_alone_on_the_targets_functionals() -> None:
    _, b, _, scaled = _setup()
    believed = b.believe(np.arange(len(scaled)) == 3)          # after one pick, as `choose` reads them
    R = believed.target_rows()
    now = np.diag(believed.moments(R)[1])
    drops = believed.variance_drops()
    for j in (0, 7, 12):
        one = np.arange(len(scaled)) == j
        np.testing.assert_allclose(drops[:, j], now - np.diag(believed.revise(one, R).cov_after), atol=1e-10)
    np.testing.assert_allclose(believed.variances(), now, atol=1e-10)


def test_kg_star_values_comparisons_on_the_pairwise_belief() -> None:
    """The decision layer reads the pairwise model through the protocol: a cheaper copy of one comparison wins. The
    call is whether the first item is above the second, its threshold at their contrast's mean, so the comparison of
    the two is worth something (under `BestArm` one of the two led in every draw, its value was 0 up to rounding, and
    which copy won was the sign of -1.4e-15)."""
    f, b, _, scaled = _setup()
    space_cols = [b.space.quality(t) for t in f.data.items[:2]]
    F = np.zeros((2, f.model.latent.n))
    for i, row in enumerate(space_cols):
        for col, c in row.items():
            F[i, col] = c
    contrast = F[:1] - F[1:]
    center, _ = b.moments(contrast)
    one = np.arange(len(scaled)) == 0                      # the first candidate compares the first two items
    acts = [Action(label="dear", take=one, cost=2.0), Action(label="cheap", take=one, cost=1.0)]
    pick, vals = kg_star(b, contrast, LevelSet(threshold=float(center[0])), acts,
                         rng=np.random.default_rng(3), outer=400, inner=200, blocks=10)
    assert pick.label == "cheap" and vals[1].value > 4 * vals[1].se


def test_draws_are_the_laplace_belief_s_gaussian() -> None:
    f, b, _, _ = _setup()
    F = np.random.default_rng(5).normal(size=(2, f.model.latent.n))
    center, cov = b.moments(F)
    d = b.draw(F, np.random.default_rng(6), draws=200_000)
    np.testing.assert_allclose(d.mean(0), center, atol=4 * np.sqrt(np.diag(cov) / 200_000).max())
    # a covariance's Monte Carlo error is about sqrt(var_i var_j / draws)
    np.testing.assert_allclose(np.cov(d.T), cov, rtol=0.0, atol=4 * np.diag(cov).max() / np.sqrt(200_000))
