"""The reliability scope (`epistemetry.panel.scope`) and the first-order readouts (`epistemetry.panel.first_order`).

The scope is the shrinkage strength lambda of each instrument's per-group noise floor toward its pooled one,
resolved once by the caller: `AUDITING` (lambda 0) and `POOLING` (lambda 1) reproduce the per-group and the pooled
floors bit for bit, and every lambda between is their stated mix. The expected floors below are computed the way
GeoffChurch/a benchmark computed them when it measured the trade-off (`results/explore_scope.md`), from public
primitives, so the library is checked against the very numbers the presets were chosen on.
"""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.panel import first_order as fo
from epistemetry.panel import (
    AUDITING,
    POOLING,
    FirstOrderAnomaly,
    LowerTail,
    ReliabilityScope,
    first_order_anomaly,
    frame_reliability,
    loo_median,
    SquaredExcess,
    TailFraction,
    lower_tail,
    relational_anomaly,
    row_discrepancy_loo,
    two_way_spike,
    weighted_pearson_rows,
)


def _panel(seed: int, F: int = 7, N: int = 40, C: int = 9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(N, C))
    noise = np.linspace(0.3, 1.5, F)[:, None, None]
    z = q[None] + noise * rng.normal(size=(F, N, C))
    return (z - z.mean(axis=(1, 2), keepdims=True)) / z.std(axis=(1, 2), keepdims=True)


def _bench_floors(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The per-group and global floors as the bench's prototype computed them."""
    F, N, C = z.shape
    ref = loo_median(z, axis=0)
    group = 1.0 - weighted_pearson_rows(z[..., None, :], ref, np.ones_like(ref))[..., 0]
    b = ref.reshape(F, -1)
    pooled = 1.0 - weighted_pearson_rows(z.reshape(F, 1, -1), b, np.ones_like(b))[:, 0]
    return group, np.repeat(pooled[:, None], N, axis=1)


# -- the scope ----------------------------------------------------------------------------------------------------------

def test_presets_are_pinned_to_their_strengths() -> None:
    assert POOLING == ReliabilityScope(strength=1.0)
    assert AUDITING == ReliabilityScope(strength=0.0)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_a_strength_outside_the_unit_interval_is_refused(bad: float) -> None:
    with pytest.raises(ValueError):
        ReliabilityScope(strength=bad)


def test_the_strength_is_required_and_keyword_only() -> None:
    with pytest.raises(TypeError):
        ReliabilityScope()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ReliabilityScope(0.5)  # type: ignore[call-arg]


def test_a_mix_is_the_stated_linear_one() -> None:
    g, p = np.array([[0.2, 0.4], [0.6, 0.8]]), np.array([[0.5], [0.1]])
    np.testing.assert_array_equal(ReliabilityScope(strength=0.25).floor(group=g, pooled=p), 0.75 * g + 0.25 * p)


# -- the first-order form -----------------------------------------------------------------------------------------------

def test_auditing_reproduces_the_per_group_floor_bit_for_bit() -> None:
    z = _panel(0)
    group, _ = _bench_floors(z)
    r = first_order_anomaly(z, scope=AUDITING)
    np.testing.assert_array_equal(r.noise_floor, group)
    np.testing.assert_array_equal(r.reliability, frame_reliability(group))


def test_pooling_reproduces_the_global_floor_bit_for_bit() -> None:
    z = _panel(1)
    _, pooled = _bench_floors(z)
    np.testing.assert_array_equal(first_order_anomaly(z, scope=POOLING).noise_floor, pooled)


def test_an_intermediate_strength_mixes_the_two_floors() -> None:
    z = _panel(2)
    group, pooled = _bench_floors(z)
    r = first_order_anomaly(z, scope=ReliabilityScope(strength=0.75))
    np.testing.assert_allclose(r.noise_floor, 0.25 * group + 0.75 * pooled, rtol=0, atol=1e-15)


def test_the_cell_readout_is_the_spike_of_the_leave_one_out_residual() -> None:
    z = _panel(3)
    F, N, C = z.shape
    r = first_order_anomaly(z, scope=AUDITING)
    disc = np.abs(z - loo_median(z, axis=0))
    np.testing.assert_array_equal(r.discrepancy, disc)
    np.testing.assert_array_equal(r.score, two_way_spike(disc.reshape(F, N * C)).reshape(F, N, C))
    assert isinstance(r, FirstOrderAnomaly)


def test_the_self_inclusive_bound_is_scoped_alike() -> None:
    z = _panel(4)
    F, N, C = z.shape
    ref = np.broadcast_to(np.median(z, axis=0), z.shape)
    group = 1.0 - weighted_pearson_rows(z[..., None, :], ref, np.ones_like(ref))[..., 0]
    np.testing.assert_array_equal(first_order_anomaly(z, scope=AUDITING).noise_floor_incl, group)
    r = first_order_anomaly(z, scope=POOLING)
    np.testing.assert_array_equal(r.identification_gap, r.noise_floor - r.noise_floor_incl)


def test_noisier_instruments_read_less_reliable_at_either_preset() -> None:
    z = _panel(5)
    for scope in (AUDITING, POOLING):
        rel = first_order_anomaly(z, scope=scope).reliability.mean(axis=1)
        assert np.all(np.diff(rel) < 0), (scope, rel)


# -- the relational form ------------------------------------------------------------------------------------------------

def _kernels(z: np.ndarray) -> np.ndarray:
    d = z[..., :, None] - z[..., None, :]
    return np.moveaxis(np.exp(-(d ** 2) / 2.0), 0, 1)   # (N, F, C, C): a batch of N panels


def test_relational_auditing_is_the_per_panel_floor() -> None:
    k = _kernels(_panel(6))
    r = relational_anomaly(k, scope=AUDITING)
    np.testing.assert_array_equal(r.noise_floor, np.median(row_discrepancy_loo(k), axis=-1))


def test_relational_pooling_is_each_frames_median_over_the_batch() -> None:
    k = _kernels(_panel(7))
    disc = row_discrepancy_loo(k)                               # (N, F, C)
    pooled = np.median(np.moveaxis(disc, -2, 0).reshape(disc.shape[-2], -1), axis=-1)
    r = relational_anomaly(k, scope=POOLING)
    np.testing.assert_array_equal(r.noise_floor, np.broadcast_to(pooled, r.noise_floor.shape))


def test_on_a_single_panel_every_scope_is_the_same_floor() -> None:
    k = _kernels(_panel(8))[0]                                  # (F, C, C): no batch, so no groups to pool over
    a = relational_anomaly(k, scope=AUDITING)
    np.testing.assert_array_equal(relational_anomaly(k, scope=POOLING).noise_floor, a.noise_floor)
    np.testing.assert_allclose(relational_anomaly(k, scope=ReliabilityScope(strength=0.4)).noise_floor, a.noise_floor,
                               rtol=0, atol=1e-15)


# -- the lower-tail readout ---------------------------------------------------------------------------------------------

def _grouped_panel(seed: int, F: int, N: int, C: int) -> np.ndarray:
    """Groups that differ in quality, as real ones do: a ceiling then binds in the good groups only."""
    rng = np.random.default_rng(seed)
    q = 1.5 * rng.normal(size=(N, 1)) + rng.normal(size=(N, C))
    z = q[None] + np.linspace(0.3, 1.0, F)[:, None, None] * rng.normal(size=(F, N, C))
    return (z - z.mean(axis=(1, 2), keepdims=True)) / z.std(axis=(1, 2), keepdims=True)


def _ceiling(z: np.ndarray, f: int, fraction: float) -> np.ndarray:
    out = z.copy()
    out[f] = np.minimum(out[f], np.quantile(out[f], 1 - fraction))
    return (out - out.mean(axis=(1, 2), keepdims=True)) / out.std(axis=(1, 2), keepdims=True)


def test_lower_tail_finds_a_ceiling_instrument() -> None:
    for seed in range(4):
        z = _ceiling(_grouped_panel(seed, F=8, N=120, C=10), f=2, fraction=0.6)
        lt = lower_tail(z, resamples=100, seed=0, threshold=0.0, statistic=SquaredExcess())
        assert isinstance(lt, LowerTail)
        assert int(np.argmax(lt.suspicion)) == 2, (seed, lt.suspicion)
        assert np.all(np.isfinite(lt.suspicion)) and lt.suspicion.max() < 10.0


def test_lower_tail_is_deterministic_in_its_seed_and_its_settings_are_required() -> None:
    z = _panel(10)
    a = lower_tail(z, resamples=50, seed=3, threshold=0.0, statistic=SquaredExcess())
    b = lower_tail(z, resamples=50, seed=3, threshold=0.0, statistic=SquaredExcess())
    np.testing.assert_array_equal(a.suspicion, b.suspicion)
    with pytest.raises(TypeError):
        lower_tail(z, resamples=50, seed=3, threshold=0.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        lower_tail(z, resamples=50, seed=3, statistic=SquaredExcess())  # type: ignore[call-arg]


def test_lower_tail_deviation_is_standardised_by_the_bootstrap_variance() -> None:
    z = _panel(11)
    lt = lower_tail(z, resamples=80, seed=1, threshold=0.0, statistic=SquaredExcess())
    ref = loo_median(z, axis=0)
    rho = weighted_pearson_rows(z[..., None, :], ref, np.ones_like(ref))[..., 0]
    zhat = np.arctanh(np.clip(rho, -1 + 1e-6, 1 - 1e-6))
    expected = (zhat - lt.level[:, None] - lt.group[None, :]) / np.sqrt(lt.variance)
    np.testing.assert_allclose(lt.deviation, expected, rtol=0, atol=1e-12)


def test_the_two_way_fit_recovers_simulated_components() -> None:
    rng = np.random.default_rng(13)
    F, N = 10, 3000
    tau = np.linspace(0.05, 0.6, F)
    mu = rng.normal(1.0, 0.3, F)
    v = rng.uniform(0.05, 0.3, (F, N))
    z = (mu[:, None] + 0.4 * rng.normal(size=(1, N)) + tau[:, None] * rng.normal(size=(F, N))
         + np.sqrt(v) * rng.normal(size=(F, N)))
    fit = fo._two_way_fit(z, v, np.ones((F, N), dtype=bool))
    assert abs(np.sqrt(fit.group_var) - 0.4) < 0.03
    assert np.corrcoef(np.sqrt(fit.heterogeneity), tau)[0, 1] > 0.98
    np.testing.assert_allclose(fit.level - fit.level.mean(), mu - mu.mean(), atol=0.03)


def test_the_threshold_only_counts_deviations_beyond_it() -> None:
    z = _panel(12)
    for stat in (SquaredExcess(), TailFraction()):
        t0 = lower_tail(z, resamples=40, seed=0, threshold=0.0, statistic=stat)
        t2 = lower_tail(z, resamples=40, seed=0, threshold=2.0, statistic=stat)
        np.testing.assert_array_equal(t0.deviation, t2.deviation)
        assert np.all(t2.suspicion <= t0.suspicion)
    d = t0.deviation
    np.testing.assert_allclose(lower_tail(z, resamples=40, seed=0, threshold=1.0, statistic=SquaredExcess()).suspicion,
                               np.nanmean(np.maximum(-d - 1.0, 0.0) ** 2, axis=1))
    np.testing.assert_allclose(lower_tail(z, resamples=40, seed=0, threshold=1.0, statistic=TailFraction()).suspicion,
                               np.nanmean(np.where(np.isfinite(d), (d < -1.0).astype(float), np.nan), axis=1))
