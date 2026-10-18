"""The recalibration layer (docs/superpowers/specs/2026-10-11-decision-layer-design.md §1 and §3, step 3): pools of
standardized errors and revisions from held-out groups, and recalibrated draws (the PIT and the grouped folds it
uses are model checks, tested in test_checks.py). The synthetic generator reproduces the failure measured on
a consumer's learning curves: spike-and-slab errors shared by the units of one arm, against which a Gaussian
predictive with the right variance is still miscalibrated."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.stats.belief import GaussianRevision
from epistemetry.design.calibrate import ErrorPool, RevisionPool, recalibrated_draws
from epistemetry.design.decide import ThreeWay, location_scale, value
from epistemetry.stats.checks import held_out_folds, pit, pit_shares

#: The price the targets here state; no stop here compares a value per cost against it.
UNREAD = 1.0

SPIKE_SD, SLAB_P = 0.3, 0.1
SLAB_SD = math.sqrt((1 - (1 - SLAB_P) * SPIKE_SD ** 2) / SLAB_P)      # unit variance overall


def _spike_slab(rng: np.random.Generator, size: tuple[int, ...]) -> np.ndarray:
    slab = rng.random(size) < SLAB_P
    return np.where(slab, SLAB_SD, SPIKE_SD) * rng.standard_normal(size)


def _arm_means(seed: int, groups: int, arms: int, seeds: int, rho: float) -> list[tuple[str, float, float, float]]:
    """(group, truth, centre, scale) for each arm's mean over its seeds: unit errors sqrt(rho) U_arm + sqrt(1 - rho)
    W_unit, both spike-and-slab with unit variance, so the arm mean's error has sd sqrt(rho + (1 - rho) / seeds)."""
    rng = np.random.default_rng(seed)
    sd = math.sqrt(rho + (1 - rho) / seeds)
    out = []
    for g in range(groups):
        centre = rng.normal(size=arms)
        U = _spike_slab(rng, (arms,))
        W = _spike_slab(rng, (arms, seeds))
        truth = centre + math.sqrt(rho) * U + math.sqrt(1 - rho) * W.mean(1)
        out += [(f"g{g}", float(t), float(c), sd) for t, c in zip(truth, centre)]
    return out


def test_a_gaussian_with_the_right_variance_is_miscalibrated_and_the_recalibrated_pool_is_not() -> None:
    rows = _arm_means(0, groups=600, arms=4, seeds=5, rho=0.55)
    folds = held_out_folds([r[0] for r in rows], k=5, seed=0)
    rng = np.random.default_rng(1)
    gauss, recal = [], []
    for fold in range(5):
        train = [r for r in rows if folds[r[0]] != fold]
        pool = ErrorPool.build([("arm_mean", t, c, s) for _, t, c, s in train], fallback={}, min_count=50)
        for _, t, c, s in (r for r in rows if folds[r[0]] == fold):
            gauss.append(pit(c + s * rng.standard_normal(4000), t))
            recal.append(pit(c + s * pool.draws("arm_mean", rng, 4000), t))
    g, r = pit_shares(np.array(gauss), bins=5), pit_shares(np.array(recal), bins=5)
    assert g[2] > 0.3, g                                 # the spike piles the truth into the middle quintile
    assert np.all(np.abs(r - 0.2) < 0.03), r


def test_error_pool_follows_declared_fallbacks_and_refuses_an_undeclared_gap() -> None:
    rows = [("fine", 1.0, 0.0, 1.0)] * 3 + [("coarse", float(x), 0.0, 1.0) for x in range(60)]
    pool = ErrorPool.build(rows, fallback={"fine": "coarse"}, min_count=50)
    assert len(pool.pool("fine")) == 60                  # 3 < 50: the declared coarser key's 60
    with pytest.raises(ValueError, match="no pool"):
        ErrorPool.build(rows, fallback={}, min_count=50).pool("fine")
    with pytest.raises(ValueError, match="no pool"):
        pool.pool("never seen")


def test_error_pool_standardizes() -> None:
    pool = ErrorPool.build([("k", 3.0, 1.0, 2.0)] * 60, fallback={}, min_count=50)
    np.testing.assert_allclose(pool.pool("k"), 1.0)
    with pytest.raises(ValueError, match="scale"):
        ErrorPool.build([("k", 3.0, 1.0, 0.0)], fallback={}, min_count=1)


def test_a_standard_normal_pool_reproduces_the_gaussian_value() -> None:
    """Revisions drawn as N(0, shift / s^2) with the scale ratio sqrt(after) / s, and N(0, 1) errors after, are the
    Gaussian revision: the recalibrated value matches the Gaussian one."""
    centre, now, after = 0.3, 0.09, 0.02
    s = math.sqrt(now)
    rng = np.random.default_rng(2)
    rev_rows = [("k", centre, s, centre + math.sqrt(now - after) * z, math.sqrt(after))
                for z in rng.standard_normal(20000)]
    err_rows = [("k", float(z), 0.0, 1.0) for z in rng.standard_normal(20000)]
    revisions = RevisionPool.build(rev_rows, fallback={}, min_count=50)
    errors = ErrorPool.build(err_rows, fallback={}, min_count=50)
    target = ThreeWay(margin=0.5, price=UNREAD)
    c, sc, inner = recalibrated_draws(np.array([centre]), np.array([s]), revision_keys=["k"], error_keys=["k"],
                                      revisions=revisions, errors=errors, rng=np.random.default_rng(3), outer=4000,
                                      inner=400)
    v_recal = value(target, location_scale(c, sc, inner), blocks=20)
    rev = GaussianRevision(centre=np.array([centre]), cov_now=np.array([[now]]), cov_after=np.array([[after]]),
                           shift_cov=np.array([[now - after]]))
    v_gauss = value(target, rev.draws(np.random.default_rng(4), outer=4000, inner=400), blocks=20)
    assert abs(v_recal.value - v_gauss.value) < 4 * math.hypot(v_recal.se, v_gauss.se) + 3e-3
