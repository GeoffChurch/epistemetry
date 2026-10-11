"""The recalibration layer (docs/superpowers/specs/2026-10-11-decision-layer-design.md §1 and §3, step 3): pools of
standardized errors and revisions from held-out groups, recalibrated draws, and the calibration utilities. The
synthetic generator reproduces the failure measured on a consumer's learning curves: spike-and-slab errors
shared by the units of one arm, against which a Gaussian predictive with the right variance is still miscalibrated."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kernelcore.belief import GaussianRevision
from kernelcore.calibrate import ErrorPool, RevisionPool, held_out_folds, pit, pit_shares, recalibrated_draws
from kernelcore.decide import ThreeWay, gaussian_draws, value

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
    target = ThreeWay(margin=0.5)
    c, sc, inner = recalibrated_draws(np.array([centre]), np.array([s]), revision_keys=["k"], error_keys=["k"],
                                      revisions=revisions, errors=errors, rng=np.random.default_rng(3), outer=4000,
                                      inner=400)
    v_recal = value(target, c, sc, inner, blocks=20)
    rev = GaussianRevision(centre=np.array([centre]), cov_now=np.array([[now]]), cov_after=np.array([[after]]),
                           shift_cov=np.array([[now - after]]))
    gc, gs, gi = gaussian_draws(rev, np.random.default_rng(4), outer=4000, inner=400)
    v_gauss = value(target, gc, gs, gi, blocks=20)
    assert abs(v_recal.value - v_gauss.value) < 4 * math.hypot(v_recal.se, v_gauss.se) + 3e-3


def test_held_out_folds_keep_a_group_together_and_are_seeded() -> None:
    groups = [f"g{i % 37}" for i in range(500)]
    folds = held_out_folds(groups, k=5, seed=7)
    assert set(folds) == set(groups) and set(folds.values()) == set(range(5))
    assert folds == held_out_folds(list(reversed(groups)), k=5, seed=7)
    assert folds != held_out_folds(groups, k=5, seed=8)


def test_pit_and_its_shares() -> None:
    assert pit(np.array([0.0, 1.0, 2.0, 3.0]), 2.5) == 0.75
    np.testing.assert_allclose(pit_shares(np.array([0.1, 0.3, 0.5, 0.7, 0.9]), bins=5), 0.2)
