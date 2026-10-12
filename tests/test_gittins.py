"""Weitzman's Pandora's-box index (`GittinsIndex`, the decision-layer spec's §2): a unit's reservation value from its
predictive draws, and the screening policy that opens units in decreasing index while one beats the best value found
(Weitzman, Econometrica 1979). The policy's optimality is checked against an exhaustive search on small instances."""
from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Sequence

import numpy as np
import pytest

from epistemetry.design.decide import GittinsIndex, pandora_index


def test_a_two_point_unit_has_its_closed_form() -> None:
    # X is 0 or 10 with equal probability: E[(X - s)^+] = (10 - s) / 2 equals the cost 1 at s = 8.
    assert pandora_index(np.array([[0.0, 10.0]]), np.array([1.0]))[0] == pytest.approx(8.0)


def test_a_uniform_unit_has_its_closed_form() -> None:
    # X uniform on [0, 1]: E[(X - s)^+] = (1 - s)^2 / 2, so the index is 1 - sqrt(2c).
    draws = np.linspace(0.0, 1.0, 20001)[None, :]
    for c in (0.01, 0.05, 0.2):
        assert pandora_index(draws, np.array([c]))[0] == pytest.approx(1 - math.sqrt(2 * c), abs=1e-3)


def test_a_free_unit_is_worth_its_best_value_and_cost_lowers_the_index() -> None:
    x = np.random.default_rng(0).normal(size=(1, 500))
    idx = [float(pandora_index(x, np.array([c]))[0]) for c in (0.0, 0.1, 0.5, 1.0)]
    assert idx[0] == pytest.approx(float(x.max()))
    assert all(a > b for a, b in zip(idx, idx[1:]))


def test_spread_raises_the_index_at_a_fixed_mean() -> None:
    """The index prices the option to keep only a good outcome, so a wider predictive is worth more."""
    z = np.random.default_rng(1).normal(size=2000)
    narrow, wide = pandora_index(np.stack([0.5 * z, 2.0 * z]), np.array([0.1, 0.1]))
    assert wide > narrow


def test_the_index_refuses_a_negative_cost_and_a_mismatched_count() -> None:
    with pytest.raises(ValueError, match="cost"):
        pandora_index(np.zeros((1, 3)), np.array([-1.0]))
    with pytest.raises(ValueError, match="one cost per unit"):
        pandora_index(np.zeros((2, 3)), np.array([1.0]))


Box = tuple[float, ...]          # equally likely values


def _optimal(boxes: Sequence[Box], costs: Sequence[float]) -> float:
    """The best expected (best value taken - costs paid) over every adaptive search, an outside option of 0."""
    n = len(boxes)

    @functools.lru_cache(maxsize=None)
    def value(opened: int, best: float) -> float:
        out = best
        for i in range(n):
            if not opened >> i & 1:
                cont = -costs[i] + sum(value(opened | 1 << i, max(best, x)) for x in boxes[i]) / len(boxes[i])
                out = max(out, cont)
        return out

    return value(0, 0.0)


def _index_policy(boxes: Sequence[Box], costs: Sequence[float]) -> float:
    """The index policy's expected (best value taken - costs paid), over every joint outcome."""
    idx = pandora_index(np.array(boxes), np.array(costs))
    order = [int(i) for i in np.argsort(-idx)]
    total = 0.0
    outcomes = list(itertools.product(*boxes))
    for joint in outcomes:
        best, paid = 0.0, 0.0
        for i in order:
            if idx[i] <= best:
                break
            paid += costs[i]
            best = max(best, joint[i])
        total += best - paid
    return total / len(outcomes)


def test_the_index_policy_is_optimal_on_small_instances() -> None:
    rng = np.random.default_rng(2)
    for _ in range(40):
        boxes = [tuple(float(v) for v in rng.integers(0, 10, size=2)) for _ in range(3)]
        costs = [float(c) for c in rng.uniform(0.1, 2.0, size=3)]
        assert _index_policy(boxes, costs) == pytest.approx(_optimal(boxes, costs), abs=1e-9)


def test_the_policy_opens_the_highest_index_while_it_beats_the_best_found() -> None:
    draws = np.array([[0.0, 10.0], [4.0, 6.0], [1.0, 2.0]])   # indices at cost 1: 8, 4, 0.5
    rule = GittinsIndex(price=1.0)
    costs = np.array([1.0, 1.0, 1.0])
    assert rule.choose(draws, costs, best_found=-math.inf) == 0
    assert rule.choose(draws[1:], costs[1:], best_found=3.0) == 0          # unit 1 among the unopened two
    assert rule.choose(draws[1:], costs[1:], best_found=9.0) is None


def test_the_price_converts_cost_into_value() -> None:
    draws = np.array([[0.0, 10.0]])
    assert GittinsIndex(price=2.0).indices(draws, np.array([0.5]))[0] == pytest.approx(8.0)

