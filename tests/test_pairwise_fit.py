"""The joint pairwise model's fit, on simulated data.

Ported with a consumer's prototype (its plan
`docs/superpowers/plans/2026-09-25-benchmark-5-joint-model.md`, Task 2). The thresholds
are the prototype's, measured on this code: a failure means the code is wrong, not the threshold.
The arithmetic under the fit (the objective's derivatives, the elimination, the evidence's
gradient, the leverages) is the general model's, checked in `tests/test_models_laplace.py`; its
agreement with the hand-built fit this replaced, in `tests/data/pairwise_reference/`.
"""
from __future__ import annotations

import numpy as np
import pytest
import threadpoolctl

from epistemetry.models.laplace import LatentModel
from epistemetry.ratings.pairwise import ComparisonData, Decomposition, PairwiseFit, fit, refit_parameters
from tests.pairwise_sim import FITTING, PENALIZED_COMPLEXITY, PRIORS, data_of, simulate


def _fit(data: ComparisonData[str, str]) -> PairwiseFit[str, str]:
    return fit(data, priors=PRIORS, fitting=FITTING)


def test_plain_bradley_terry_data_shrink_every_spread_to_the_floor() -> None:
    """Prototype: every spread 0.001 (the floor), order advantage 0.337 for a true 0.3."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 40, ((0.3, 0.0, 0), (0.0, 0.0, 1)), 3000)
    f = _fit(data_of(cs, 40, 2))
    assert np.all(f.spreads <= 0.01)
    assert abs(f.order_advantage(0) - 0.3) < 0.2


def test_known_terms_are_recovered() -> None:
    """Prototype: order advantage 0.766/-0.486 (true 0.8/-0.4), affinity bonus 1.19 (true
    1.0), quality correlation 0.87."""
    rng = np.random.default_rng(1)
    cs, truth = simulate(rng, 60, ((0.8, 1.0, 0), (-0.4, 0.0, 1)), 4000, su=0.4, sv=0.3)
    f = _fit(data_of(cs, 60, 2))
    m, th = f.model, f.theta
    assert abs(f.order_advantage(0) - 0.8) < 0.15 and abs(f.order_advantage(1) + 0.4) < 0.15
    assert abs(f.affinity_bonus(0) - 1.0) < 0.35
    assert np.corrcoef(th[m.epsilon], truth.q)[0, 1] > 0.8


def test_intransitivity_and_the_pair_order_effect_are_measured() -> None:
    """Prototype: intransitivity spread 0.829 (true 1.0), pair order spread 0.481 (true 0.5)."""
    rng = np.random.default_rng(2)
    n = 16
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    cs, _ = simulate(rng, n, ((0.2, 0.0, 9),), 4800, sw=1.0, sz=0.5, pairs=pairs)
    f = _fit(data_of(cs, n, 1))
    assert 0.6 < f.spreads[2, 0] < 1.3
    assert 0.3 < f.spreads[3, 0] < 0.8


def test_a_fit_is_a_function_of_its_comparisons() -> None:
    rng = np.random.default_rng(7)
    cs, _ = simulate(rng, 25, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 1200, sw=0.5)
    a = _fit(data_of(cs, 25, 2))
    b = _fit(data_of(list(reversed(cs)), 25, 2))
    assert np.array_equal(a.theta, b.theta) and np.array_equal(a.spreads, b.spreads)
    assert a.total == b.total


def test_a_fit_runs_on_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the caller's thread count: the thread count changes a result's last digits
    (97 against 108 outer evaluations on consumer's store of 2026-09-25). FAULT INJECTION:
    drop the decorator from `fit` and this sees the caller's 8."""
    seen: list[int] = []
    real = LatentModel.evidence

    def watched(self: LatentModel, sigma: np.ndarray, m: object) -> tuple[float, np.ndarray]:
        seen.extend(i["num_threads"] for i in threadpoolctl.threadpool_info()
                    if i["user_api"] == "blas")
        return real(self, sigma, m)  # type: ignore[arg-type]

    monkeypatch.setattr(LatentModel, "evidence", watched)
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 8, ((0.3, 0.0, 9),), 80)
    with threadpoolctl.threadpool_limits(limits=8):
        _fit(data_of(cs, 8, 1))
    assert seen and set(seen) == {1}


def test_a_fit_starts_cold_and_leaves_a_floor_a_warm_start_would_keep() -> None:
    """The case that refuted restarting a previous fit's floored spreads. Instrument 1's first fit sees 8
    comparisons, and every spread goes to the floor: with one instrument's data, u cannot be told from q. Instrument
    1 then gains ~290 comparisons with a real u (su=1) while instrument 0's data do not change, and the cold fit lifts
    BOTH u spreads. A start from the floor stayed at 0.001 for instrument 0 (the floor is a local optimum of the
    penalized evidence), so a fit has no warm start."""
    rng = np.random.default_rng(1)
    cs, _ = simulate(rng, 20, ((0.3, 0.0, 0), (0.0, 0.0, 1)), 600, su=1.0)
    early = [c for c in cs if c.instrument == 0] + [c for c in cs if c.instrument == 1][:8]
    first = _fit(data_of(early, 20, 2))
    assert np.allclose(first.spreads, first.spreads.min())       # all at the floor
    assert _fit(data_of(cs, 20, 2)).spreads[0].min() > 0.5       # both u spreads left it


def test_refit_parameters_holds_the_spreads_and_is_exact_given_them() -> None:
    """On its own data it reproduces the fit; on more data it is the mode at the held spreads,
    and an instrument the held fit never saw starts at the stated start."""
    rng = np.random.default_rng(4)
    cs, _ = simulate(rng, 20, ((0.3, 0.5, 0), (0.0, 0.0, 1), (0.1, 0.0, 1)), 700, sw=0.3, su=0.3)
    f = _fit(data_of([c for c in cs[:500] if c.instrument != 2], 20, 2))
    same = refit_parameters(f.data, f, fitting=FITTING)
    assert np.max(np.abs(same.theta - f.theta)) < 1e-8
    assert np.array_equal(same.spreads, f.spreads) and same.total == f.total
    assert same.evaluations == 0

    later = data_of(cs, 20, 3)
    more = refit_parameters(later, f, fitting=FITTING)
    assert np.array_equal(more.spreads[:, :2], f.spreads)
    assert np.all(more.spreads[:, 2] == PENALIZED_COMPLEXITY.start_spread)
    latent = more.model.latent
    exact = latent.mode(more.sigma, start=latent.zeros(), newton=FITTING.newton,
                        blocks=latent.blocks(FITTING.elimination))
    assert np.max(np.abs(more.mode.latent - exact.latent)) < 1e-12


def test_refit_parameters_refuses_other_factors() -> None:
    rng = np.random.default_rng(4)
    cs, _ = simulate(rng, 6, ((0.3, 0.5, 0),), 200)
    f = _fit(data_of(cs, 6, 1))
    other = ComparisonData.of(f.data.items, f.data.instruments, f.data.comparisons,
                              Decomposition.categorical(("g",), [{"g": "a" if t % 2 else "b"} for t in range(6)]),
                              instrument_decomposition=f.data.instrument_decomposition)
    with pytest.raises(ValueError, match="holds the factors' spreads"):
        refit_parameters(other, f, fitting=FITTING)


def test_an_item_or_instrument_in_no_comparison_is_refused() -> None:
    """Nothing could be said of it: the model holds no effect for it."""
    rng = np.random.default_rng(4)
    cs, _ = simulate(rng, 6, ((0.3, 0.5, 0),), 200)
    with pytest.raises(ValueError, match="made no comparison"):
        data_of(cs, 6, 2)
    with pytest.raises(ValueError, match="in no comparison"):
        data_of([c for c in cs if 5 not in (c.first, c.second)], 6, 1)
