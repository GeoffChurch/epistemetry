"""The joint pairwise model's fit, on simulated data.

Ported with a consumer's prototype (its plan
`docs/superpowers/plans/2026-09-25-benchmark-5-joint-model.md`, Task 2). The thresholds
are the prototype's, measured on this code: a failure means the code is wrong, not the threshold.
"""
from __future__ import annotations

import numpy as np
import pytest
import threadpoolctl

from kernelcore.pairwise import (SPREAD_START, ComparisonData, Curvature, Design, PairwiseFit,
                                 QualityScales, _Hyper, _penalized_ml, _start_theta, _unpack, fit,
                                 fit_map, refit_parameters)
from tests.pairwise_sim import data_of, simulate


def _alone(spread: float) -> QualityScales:
    """A quality spread with no factors to divide it: the residual's is the total."""
    return QualityScales(spread, spread, np.empty(0))


def test_the_gradient_and_hessian_are_exact() -> None:
    rng = np.random.default_rng(0)
    cs, _ = simulate(rng, 10, ((0.3, 0.5, 0), (-0.2, 0.0, 1), (0.0, 0.0, 1)), 300)
    d = Design.of(data_of(cs, 10, 3))
    th = rng.normal(0, 0.4, d.n)
    prec = d.precision(_alone(1.3), np.full((4, 3), 0.5))
    f, g = d.objective(th, prec)
    eps = 1e-6
    num_g = np.array([(d.objective(th + eps * e, prec)[0] - d.objective(th - eps * e, prec)[0]) / (2 * eps)
                      for e in np.eye(d.n)])
    num_h = np.array([(d.objective(th + eps * e, prec)[1] - d.objective(th - eps * e, prec)[1]) / (2 * eps)
                      for e in np.eye(d.n)])
    assert np.max(np.abs(num_g - g)) < 1e-5
    assert np.max(np.abs(num_h - d.hessian(th, prec).toarray())) < 1e-5


def test_the_schur_elimination_is_exact() -> None:
    rng = np.random.default_rng(0)
    cs, _ = simulate(rng, 10, ((0.3, 0.5, 0), (-0.2, 0.0, 1)), 300, sw=0.5)
    d = Design.of(data_of(cs, 10, 2))
    th = rng.normal(0, 0.4, d.n)
    H = d.hessian(th, d.precision(_alone(1.0), np.full((4, 2), 0.5)))
    c = Curvature.of(d, H)
    r = rng.normal(size=d.n)
    dense = H.toarray()
    assert np.max(np.abs(np.linalg.solve(dense, r) - c.solve(r))) < 1e-8
    assert np.max(np.abs(np.diag(np.linalg.inv(dense)) - c.inverse_diagonal)) < 1e-8
    assert abs(np.linalg.slogdet(dense)[1] - c.logdet) < 1e-8


def test_the_marginal_likelihood_gradient_is_exact() -> None:
    """In the log spreads, priors included, with the optimum refitted at each perturbation:
    the gradient L-BFGS-B is handed includes how the optimum moves with the spreads. The step
    is 1e-3 because the value carries noise of order 1e-8 from where Newton stops (the log
    determinant moves with theta at first order), which a 1e-5 step amplifies to 3e-3."""
    rng = np.random.default_rng(0)
    cs, _ = simulate(rng, 10, ((0.3, 0.5, 0), (-0.2, 0.0, 1)), 300, sw=0.5, su=0.3)
    d = Design.of(data_of(cs, 10, 2))
    counts = np.array([np.bincount(owner, minlength=d.n_inst) for (_, _, owner) in d.blocks()])
    h = _Hyper(counts, counts > 0, 0)
    x = np.concatenate([[np.log(0.7)], rng.normal(np.log(0.3), 0.3, int(h.free.sum()))])

    def value(x: np.ndarray) -> tuple[float, np.ndarray]:
        scales, spreads = _unpack(d, h, x)
        prec = d.precision(scales, spreads)
        return _penalized_ml(d, h, fit_map(d, prec, np.zeros(d.n)), x)

    _, grad = value(x)
    eps = 1e-3
    numeric = np.array([(value(x + eps * e)[0] - value(x - eps * e)[0]) / (2 * eps)
                        for e in np.eye(len(x))])
    assert np.max(np.abs(numeric - grad)) < 1e-5


def test_plain_bradley_terry_data_shrink_every_spread_to_the_floor() -> None:
    """Prototype: every spread 0.001 (the floor), order advantage 0.337 for a true 0.3."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 40, ((0.3, 0.0, 0), (0.0, 0.0, 1)), 3000)
    f = fit(data_of(cs, 40, 2))
    assert np.all(f.spreads <= 0.01)
    assert abs(f.theta[f.design.o_a] - 0.3) < 0.2


def test_known_terms_are_recovered() -> None:
    """Prototype: order advantage 0.766/-0.486 (true 0.8/-0.4), affinity bonus 1.19 (true
    1.0), quality correlation 0.87."""
    rng = np.random.default_rng(1)
    cs, truth = simulate(rng, 60, ((0.8, 1.0, 0), (-0.4, 0.0, 1)), 4000, su=0.4, sv=0.3)
    f = fit(data_of(cs, 60, 2))
    d, th = f.design, f.theta
    assert abs(th[d.o_a] - 0.8) < 0.15 and abs(th[d.o_a + 1] + 0.4) < 0.15
    assert abs(th[d.o_g] - 1.0) < 0.35
    assert np.corrcoef(th[: d.n_item], truth.q)[0, 1] > 0.8


def test_intransitivity_and_the_pair_order_effect_are_measured() -> None:
    """Prototype: intransitivity spread 0.829 (true 1.0), pair order spread 0.481 (true 0.5)."""
    rng = np.random.default_rng(2)
    n = 16
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    cs, _ = simulate(rng, n, ((0.2, 0.0, 9),), 4800, sw=1.0, sz=0.5, pairs=pairs)
    f = fit(data_of(cs, n, 1))
    assert 0.6 < f.spreads[2, 0] < 1.3
    assert 0.3 < f.spreads[3, 0] < 0.8


def test_a_fit_is_a_function_of_its_comparisons() -> None:
    rng = np.random.default_rng(7)
    cs, _ = simulate(rng, 25, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 1200, sw=0.5)
    a = fit(data_of(cs, 25, 2))
    b = fit(data_of(list(reversed(cs)), 25, 2))
    assert np.array_equal(a.theta, b.theta) and np.array_equal(a.spreads, b.spreads)
    assert a.quality.total == b.quality.total


def test_leverages_equal_the_dense_quadratic_forms() -> None:
    """x H^-1 x^T for every row of the design, from the Schur blocks, against a dense inverse."""
    rng = np.random.default_rng(0)
    cs, _ = simulate(rng, 10, ((0.3, 0.5, 0), (-0.2, 0.0, 1)), 300, sw=0.5)
    d = Design.of(data_of(cs, 10, 2))
    th = rng.normal(0, 0.4, d.n)
    H = d.hessian(th, d.precision(_alone(1.0), np.full((4, 2), 0.5)))
    c = Curvature.of(d, H)
    dense = np.linalg.inv(H.toarray())
    J = d.J.toarray()
    want = np.einsum("ij,jk,ik->i", J, dense, J)
    assert np.max(np.abs(c.leverages(d.J) - want)) < 1e-10
    Hd, nr = H.toarray(), d.o_w
    schur = Hd[:nr, :nr] - Hd[:nr, nr:] @ np.linalg.inv(Hd[nr:, nr:]) @ Hd[nr:, :nr]
    assert np.max(np.abs(c.s_inverse - np.linalg.inv(schur))) < 1e-8


def test_a_fit_runs_on_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the caller's thread count: the thread count changes a result's last digits
    (97 against 108 outer evaluations on consumer's store of 2026-09-25). FAULT INJECTION:
    drop the decorator from `fit` and this sees the caller's 8."""
    seen: list[int] = []
    real = Design.objective

    def watched(self: Design, th: np.ndarray, prec: np.ndarray) -> tuple[float, np.ndarray]:
        seen.extend(i["num_threads"] for i in threadpoolctl.threadpool_info()
                    if i["user_api"] == "blas")
        return real(self, th, prec)

    monkeypatch.setattr(Design, "objective", watched)
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 8, ((0.3, 0.0, 9),), 80)
    with threadpoolctl.threadpool_limits(limits=8):
        fit(data_of(cs, 8, 1))
    assert seen and set(seen) == {1}


def _neg_evidence(f: PairwiseFit[str, str]) -> float:
    """Minus the penalized evidence at `f`'s spreads and parameters."""
    d = f.design
    counts = np.array([np.bincount(owner, minlength=d.n_inst) for (_, _, owner) in d.blocks()])
    h = _Hyper(counts, counts > 0, 0)
    x = np.concatenate([[np.log(f.quality.total)], np.log(f.spreads[h.free])])
    return _penalized_ml(d, h, f.theta, x)[0]


def test_a_warm_start_reaches_the_cold_optimum() -> None:
    """The case that refuted restarting a start's floored spreads only where their instrument's
    data grew. Instrument 1's first fit sees 8 comparisons, and every spread goes to the floor:
    with one instrument's data, u cannot be told from q. Instrument 1 then gains ~290
    comparisons with a real u (su=1) while instrument 0's data do not change, and the cold fit
    lifts BOTH u spreads, 0.70 and 1.10. A start from the floor stayed at 0.001 for instrument 0
    (the floor is a local optimum of the penalized evidence), 4.6e-4 of the evidence short; the
    spreads now start cold, so warm and cold agree to the optimizer's tolerance."""
    rng = np.random.default_rng(1)
    cs, _ = simulate(rng, 20, ((0.3, 0.0, 0), (0.0, 0.0, 1)), 600, su=1.0)
    early = [c for c in cs if c.instrument == 0] + [c for c in cs if c.instrument == 1][:8]
    first = fit(data_of(early, 20, 2))
    assert np.allclose(first.spreads, first.spreads.min())       # all at the floor
    later = data_of(cs, 20, 2)
    cold, warm = fit(later), fit(later, start=first)
    assert cold.spreads[0].min() > 0.5                           # both u spreads left the floor
    assert np.max(np.abs(np.log(warm.spreads) - np.log(cold.spreads))) < 1e-6
    assert abs(np.log(warm.quality.total) - np.log(cold.quality.total)) < 1e-6
    assert abs(_neg_evidence(warm) - _neg_evidence(cold)) < 1e-9 * abs(_neg_evidence(cold))


def test_a_warm_start_maps_parameters_by_label_and_flips_a_reoriented_pair() -> None:
    """The items listed in reverse: every item's index changes, so every pair's orientation
    flips, and w must change sign with it. z does not."""
    rng = np.random.default_rng(2)
    cs, _ = simulate(rng, 6, ((0.3, 0.0, 9),), 200, sw=0.8)
    first = fit(data_of(cs, 6, 1))
    n = 6
    flipped = ComparisonData.of(tuple(reversed(first.data.items)), first.data.instruments,
                                [c._replace(first=n - 1 - c.first, second=n - 1 - c.second)
                                 for c in cs])
    d = Design.of(flipped)
    th = _start_theta(d, flipped, first)
    for (lo, hi, s), k in d.pairs.items():
        old = first.design.pairs[(n - 1 - hi, n - 1 - lo, s)]
        assert th[d.o_w + k] == -first.theta[first.design.o_w + old]
        assert th[d.o_z + k] == first.theta[first.design.o_z + old]
    for t in range(n):
        assert th[t] == first.theta[n - 1 - t]


def test_refit_parameters_holds_the_spreads_and_is_exact_given_them() -> None:
    """On its own data it reproduces the fit; on more data it is the MAP at the held spreads,
    and an instrument the held fit never saw starts at SPREAD_START."""
    rng = np.random.default_rng(4)
    cs, _ = simulate(rng, 20, ((0.3, 0.5, 0), (0.0, 0.0, 1), (0.1, 0.0, 1)), 700, sw=0.3, su=0.3)
    f = fit(data_of([c for c in cs[:500] if c.instrument != 2], 20, 2))
    same = refit_parameters(f.data, f)
    assert np.max(np.abs(same.theta - f.theta)) < 1e-8
    assert np.array_equal(same.spreads, f.spreads) and same.quality.total == f.quality.total
    assert same.evaluations == 0

    later = data_of(cs, 20, 3)
    more = refit_parameters(later, f)
    assert np.array_equal(more.spreads[:, :2], f.spreads)
    assert np.all(more.spreads[:, 2] == SPREAD_START)
    d = Design.of(later)
    exact = fit_map(d, d.precision(f.quality, more.spreads), np.zeros(d.n))
    assert np.max(np.abs(more.theta - exact)) < 1e-8
    # An instrument `held` lists but that compared nothing has floor spreads there, which are
    # no estimate: it starts at SPREAD_START too.
    listed = fit(data_of([c for c in cs[:500] if c.instrument != 2], 20, 3))
    assert listed.count(2) == 0
    assert np.all(refit_parameters(later, listed).spreads[:, 2] == SPREAD_START)
