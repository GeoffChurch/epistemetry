"""epistemetry.stats.worlds and epistemetry.stats.odds: a belief over finitely many worlds, and stated chances."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from epistemetry.design.decide import LogScore, replicated, value
from epistemetry.stats.odds import coherent, maximum_entropy, nearest, support
from epistemetry.stats.worlds import (Block, FiniteWorlds, answers, chances, condition, covariance, determined,
                                      marginals)


def cube(k: int) -> np.ndarray:
    return np.array(list(itertools.product((0.0, 1.0), repeat=k)))


def random_block(rng: np.random.Generator, variables: list[int], *, zero: int) -> Block:
    """Every 0/1 world over the variables, `zero` of them weighing nothing."""
    values = cube(len(variables))
    w = rng.random(len(values))
    w[rng.choice(len(values), size=zero, replace=False)] = 0.0
    return Block(variables=np.array(variables), values=values, weights=w / w.sum())


def test_a_block_is_its_matrix_and_weights() -> None:
    b = random_block(np.random.default_rng(0), [0, 1, 2], zero=2)
    brute_mean = sum(w * x for w, x in zip(b.weights, b.values))
    brute_cov = sum(w * np.outer(x - brute_mean, x - brute_mean) for w, x in zip(b.weights, b.values))
    assert np.allclose(marginals(b), brute_mean) and np.allclose(covariance(b), brute_cov)
    both = (b.values[:, 0] * b.values[:, 1])[:, None]
    assert np.allclose(chances(b, both), [sum(w for w, x in zip(b.weights, b.values) if x[0] == x[1] == 1)])


def test_conditioning_is_bayes_and_answers_are_exact() -> None:
    b = random_block(np.random.default_rng(1), [0, 1, 2], zero=0)
    seen = answers(b, np.array([0, 2]))
    assert np.isclose(seen.chances.sum(), 1.0) and len(seen.chances) == 4
    for row, chance in zip(seen.values, seen.chances):
        after = condition(b, np.array([0, 2]), row)
        joint = sum(w for w, x in zip(b.weights, b.values) if x[0] == row[0] and x[2] == row[1] and x[1] == 1)
        assert np.isclose(marginals(after)[1], joint / chance)
    with pytest.raises(ValueError, match="chance 0"):
        condition(Block(variables=np.array([0]), values=np.array([[0.0], [1.0]]), weights=np.array([1.0, 0.0])),
                  np.array([0]), np.array([1.0]))


def test_the_blocks_must_partition_the_variables() -> None:
    b = Block(variables=np.array([0]), values=np.array([[0.0], [1.0]]), weights=np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="exactly one block"):
        FiniteWorlds(blocks=(b, b))
    with pytest.raises(ValueError, match="sum to 1"):
        Block(variables=np.array([0]), values=np.array([[0.0], [1.0]]), weights=np.array([0.5, 0.6]))


def two_blocks() -> FiniteWorlds:
    rng = np.random.default_rng(2)
    # Block A: x0 and x2 equal in every world of positive weight; x3 is always 1 (determined).
    a = Block(variables=np.array([0, 2, 3]), values=np.array([[0, 0, 1], [1, 1, 1], [1, 0, 1]], dtype=float),
              weights=np.array([0.3, 0.7, 0.0]))
    return FiniteWorlds(blocks=(a, random_block(rng, [1, 4], zero=0)))


def test_moments_and_draws_agree() -> None:
    b = two_blocks()
    f = np.eye(b.n)
    mean, cov = b.moments(f)
    x = b.draw(f, np.random.default_rng(3), draws=200_000)
    assert np.allclose(x.mean(0), mean, atol=0.005) and np.allclose(np.cov(x.T), cov, atol=0.005)
    assert cov[0, 1] == 0.0  # independent blocks


def test_adds_is_whether_the_action_can_tell_anything() -> None:
    b = two_blocks()
    assert not b.adds(frozenset({3})) and b.adds(frozenset({0})) and b.adds(frozenset({3, 4}))
    assert determined(b.blocks[0]).tolist() == [False, False, True]
    with pytest.raises(ValueError, match="no variables"):
        b.adds(frozenset({9}))


def test_a_revision_conditions_exactly_on_common_random_numbers() -> None:
    b = two_blocks()
    f = np.eye(b.n)
    after = b.revise(frozenset({0}), f).draws(np.random.default_rng(4), outer=4000, inner=50)
    # Each outer draw sees one answer for x0, and x2 equals it in every inner draw (they are equal in every world).
    assert (after[:, :, 0] == after[:, :1, 0]).all() and (after[:, :, 2] == after[:, :, 0]).all()
    # The other block is untouched: the same inner draws whatever was observed.
    assert (after[:, :, [1, 4]] == after[:1, :, [1, 4]]).all()
    # Pooled over the outer draws, the draws are the belief now.
    assert np.allclose(after.reshape(-1, b.n).mean(0), b.moments(f)[0], atol=0.02)


def test_an_uninformative_observation_is_worth_exactly_nothing_and_an_informative_one_its_entropy() -> None:
    b = two_blocks()
    f = np.eye(b.n)[[0, 2]]  # read x0 and x2
    rng = np.random.default_rng(5)
    nothing = value(LogScore(), replicated(b.revise(frozenset({3}), f), rng, outer=64, inner=64, replicates=4))
    assert nothing.value == 0.0
    whole = value(LogScore(), replicated(b.revise(frozenset({0}), f), rng, outer=512, inner=64, replicates=8))
    entropy = -(0.3 * np.log2(0.3) + 0.7 * np.log2(0.7)) * 2  # x0 and x2, both settled by seeing x0
    assert abs(whole.value - entropy) < 0.05


def test_believe_is_refused_and_the_representation_is_exact() -> None:
    with pytest.raises(NotImplementedError):
        two_blocks().believe(frozenset({0}))
    assert two_blocks().representation().exact


def test_coherence_support_and_nearest() -> None:
    # Two exclusive events (no world has both): chances 0.9 and 0.9 are incoherent.
    worlds = np.array([[1, 0], [0, 1], [0, 0]], dtype=float)
    assert not coherent(worlds, np.array([0.9, 0.9]))
    near = nearest(worlds, np.array([0.9, 0.9]))
    assert np.isclose(np.abs(near.moved).sum(), 0.8) and near.chances.sum() <= 1 + 1e-9
    assert np.allclose(near.weights @ worlds, near.chances)
    # Coherent, with an implied zero: chances summing to 1 leave the third world no weight.
    assert support(worlds, np.array([0.4, 0.6])).tolist() == [True, True, False]


def test_maximum_entropy_of_marginals_on_a_full_cube_is_independence() -> None:
    values = cube(3)
    p = np.array([0.2, 0.5, 0.9])
    fit = maximum_entropy(values, p, tolerance=1e-10)
    independent = np.prod(np.where(values == 1, p, 1 - p), axis=1)
    assert fit.worst < 1e-8 and np.allclose(fit.weights, independent, atol=1e-7)


def test_maximum_entropy_with_hard_constraints_and_certain_chances() -> None:
    # Worlds that break a rule (x0 implies x1) are absent; x2 is certain.
    values = np.array([w for w in cube(3) if not (w[0] == 1 and w[1] == 0)])
    fit = maximum_entropy(values, np.array([0.3, 0.6, 1.0]), tolerance=1e-10)
    assert fit.worst < 1e-8 and (fit.weights[values[:, 2] == 0] == 0).all()
    with pytest.raises(ValueError, match="incoherent"):
        maximum_entropy(values, np.array([0.7, 0.6, 1.0]), tolerance=1e-10)  # x0 implies x1, so P(x0) <= P(x1)
