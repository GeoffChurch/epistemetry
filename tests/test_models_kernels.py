"""A kernel per (factor, attribute) (the latent-model spec, §2.3; §2.5 for the seed draw's two kernels)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.models.kernels import (
    Exponential, FinitePoolNesting, Identity, Log2, SquaredExponential, Table,
)


def test_identity_relates_equal_levels_only() -> None:
    k = Identity().matrix(np.array([0.0, 1.0, 0.0]), np.array([0.0, 2.0]), theta={})
    assert k.tolist() == [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]
    assert Identity().hyperparameters == ()


def test_squared_exponential_is_consumers_size_kernel() -> None:
    """consumer's `size_kernel`: exp(-(log2 a - log2 b)^2 / (2 l^2)) on the log2 coordinate."""
    a, b = np.log2([2.0, 16.0]), np.log2([4.0, 128.0])
    k = SquaredExponential(length="size_length").matrix(a, b, theta={"size_length": 1.5})
    want = np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * 1.5 ** 2))
    assert np.allclose(k, want)
    assert SquaredExponential(length="size_length").hyperparameters == ("size_length",)


def test_exponential_decays_with_distance() -> None:
    k = Exponential(length="draw_length").matrix(np.array([0.0]), np.array([0.0, 1.0, 3.0]),
                                                 theta={"draw_length": 2.0})
    assert np.allclose(k, [[1.0, math.exp(-0.5), math.exp(-1.5)]])


def test_a_length_must_be_positive() -> None:
    with pytest.raises(ValueError, match="size_length"):
        SquaredExponential(length="size_length").matrix(np.zeros(1), np.zeros(1), theta={"size_length": 0.0})


def test_finite_pool_nesting_is_the_nested_draws_correlation() -> None:
    """Nested prefixes of one shuffled pool of Z: corr = sqrt((1/z2 - 1/Z) / (1/z1 - 1/Z)) for z1 < z2, 0.51 between
    64 and 128 MiB of a 200 MiB pool (spec §2.5); with no pool it is sqrt(z1/z2) = exp(-|d ln z| / 2)."""
    k = FinitePoolNesting(pool=200.0)
    m = k.matrix(np.log2([64.0, 128.0]), np.log2([64.0, 128.0]), theta={})
    assert np.allclose(np.diag(m), 1.0) and np.allclose(m, m.T)
    assert m[0, 1] == pytest.approx(math.sqrt((1 / 128 - 1 / 200) / (1 / 64 - 1 / 200)))
    assert round(float(m[0, 1]), 2) == 0.51
    far = FinitePoolNesting(pool=1e12).matrix(np.log2([2.0]), np.log2([8.0]), theta={})
    assert far[0, 0] == pytest.approx(math.sqrt(2 / 8), rel=1e-6)


def test_finite_pool_nesting_refuses_a_size_at_or_past_the_pool() -> None:
    with pytest.raises(ValueError, match="pool"):
        FinitePoolNesting(pool=128.0).matrix(np.log2([128.0]), np.log2([64.0]), theta={})


def test_finite_pool_nesting_reads_only_a_log2_coordinate() -> None:
    FinitePoolNesting(pool=200.0).check(Log2())
    with pytest.raises(ValueError, match="Log2"):
        FinitePoolNesting(pool=200.0).check(Table(values=(("a", 0.0),)))


def test_identity_is_for_categorical_attributes_and_the_others_for_ordered_ones() -> None:
    Identity().check(None)
    with pytest.raises(ValueError, match="categorical"):
        Identity().check(Log2())
    with pytest.raises(ValueError, match="ordered"):
        SquaredExponential(length="l").check(None)


@pytest.mark.parametrize("kernel", [SquaredExponential(length="l"), Exponential(length="l"),
                                    FinitePoolNesting(pool=200.0)])
def test_an_absent_level_is_held_apart_from_every_coordinate(kernel: SquaredExponential) -> None:
    """A held-apart level (spec §2.1) relates to itself and to no coordinate."""
    a = np.array([np.nan, 3.0])
    m = kernel.matrix(a, a, theta={"l": 1.0})
    assert m[0, 0] == 1.0 and m[0, 1] == 0.0 and m[1, 0] == 0.0 and m[1, 1] == 1.0


def test_coordinates() -> None:
    assert Log2().of("16") == 4.0 and Log2().of("0.5") == -1.0
    with pytest.raises(ValueError, match="cap90"):
        Log2().of("cap90")
    assert Table(values=(("row_max", 0.0), ("cap90", 0.9))).of("cap90") == 0.9
    with pytest.raises(ValueError, match="cap95"):
        Table(values=(("row_max", 0.0),)).of("cap95")
