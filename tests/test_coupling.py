"""Coupling between functionals in `recalibrated_draws` (decided 2026-10-12). A decision's functionals are exchangeable
members of a group (arms against one base, at one rung), and their errors share a component (an arm correlation of
0.54 on a consumer's curves). A joint error record is one held-out group's standardized errors at one state;
a coupled draw takes one record and distinct members of it, which keeps the within-group dependence and each
member's marginal. The error source is a Strategy: `ErrorPool` draws each functional independently, `JointErrorPool`
draws them coupled, and `recalibrated_draws` reads whichever it is given."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.design.calibrate import ErrorPool, JointErrorPool, RevisionPool, recalibrated_draws


def _rows(errors_by_group: dict[str, list[float]], *, state: str) -> list[tuple[str, str, float, float, float]]:
    """(group, state, truth, center, scale) rows whose standardized errors are the given ones."""
    return [(g, state, e, 0.0, 1.0) for g, es in errors_by_group.items() for e in es]


def test_each_coupled_draw_takes_distinct_members_of_one_record() -> None:
    pool = JointErrorPool.build(_rows({"a": [10.0, 11.0, 12.0], "b": [20.0, 21.0, 22.0]}, state="s"),
                                fallback={}, min_count=2)
    d = pool.inner(["s", "s"], np.random.default_rng(0), 500)
    assert d.shape == (500, 2)
    assert np.all(d[:, 0] // 10 == d[:, 1] // 10)               # one record per draw
    assert np.all(d[:, 0] != d[:, 1])                           # distinct members of it
    assert set(np.unique(d)) == {10.0, 11.0, 12.0, 20.0, 21.0, 22.0}


def test_coupling_keeps_a_groups_shared_component_and_independent_draws_lose_it() -> None:
    rng = np.random.default_rng(1)
    shared = rng.normal(size=2000)
    errors = {f"g{i}": list(shared[i] + rng.normal(size=4)) for i in range(2000)}   # members correlate at 0.5
    joint = JointErrorPool.build(_rows(errors, state="s"), fallback={}, min_count=50)
    flat = ErrorPool.build([("s", e, 0.0, 1.0) for es in errors.values() for e in es], fallback={}, min_count=50)
    coupled = joint.inner(["s", "s"], np.random.default_rng(2), 20000)
    independent = flat.inner(["s", "s"], np.random.default_rng(2), 20000)
    assert abs(np.corrcoef(coupled.T)[0, 1] - 0.5) < 0.05
    assert abs(np.corrcoef(independent.T)[0, 1]) < 0.05


def test_a_record_with_fewer_members_than_functionals_does_not_count_and_the_fallback_is_followed() -> None:
    rows = _rows({"a": [1.0, 2.0], "b": [3.0]}, state="fine") + _rows({"c": [4.0, 5.0, 6.0]}, state="coarse")
    pool = JointErrorPool.build(rows, fallback={"fine": "coarse"}, min_count=1)
    assert set(np.unique(pool.inner(["fine", "fine"], np.random.default_rng(3), 200))) == {1.0, 2.0}
    three = pool.inner(["fine"] * 3, np.random.default_rng(3), 200)             # no record at "fine" has 3 members
    assert set(np.unique(three)) == {4.0, 5.0, 6.0}
    with pytest.raises(ValueError, match="no pool"):
        pool.inner(["coarse"] * 4, np.random.default_rng(3), 10)


def test_coupled_draws_need_one_state_and_a_record_count() -> None:
    pool = JointErrorPool.build(_rows({"a": [1.0, 2.0]}, state="s"), fallback={}, min_count=1)
    with pytest.raises(ValueError, match="one state"):
        pool.inner(["s", "t"], np.random.default_rng(4), 10)
    with pytest.raises(ValueError, match="min_count"):
        JointErrorPool.build(_rows({"a": [1.0, 2.0]}, state="s"), fallback={}, min_count=0)
    with pytest.raises(ValueError, match="scale"):
        JointErrorPool.build([("a", "s", 1.0, 0.0, 0.0)], fallback={}, min_count=1)


def test_recalibrated_draws_take_their_inner_errors_from_the_source_they_are_given() -> None:
    rev = RevisionPool.build([("k", 0.0, 1.0, 0.0, 1.0)] * 5, fallback={}, min_count=1)
    joint = JointErrorPool.build(_rows({"a": [10.0, 11.0], "b": [20.0, 21.0]}, state="k"), fallback={}, min_count=1)
    _, _, inner = recalibrated_draws(np.zeros(2), np.ones(2), revision_keys=["k", "k"], error_keys=["k", "k"],
                                     revisions=rev, errors=joint, rng=np.random.default_rng(5), outer=4, inner=300)
    assert np.all(inner[:, 0] // 10 == inner[:, 1] // 10)


def test_one_functional_draws_exactly_as_before() -> None:
    """consumer's replays read one functional: its random stream is unchanged by the error source becoming a Strategy
    (the revisions first, then the errors)."""
    rev = RevisionPool.build([("k", 0.0, 1.0, float(m), 0.5) for m in range(7)], fallback={}, min_count=1)
    err = ErrorPool.build([("k", float(e), 0.0, 1.0) for e in range(9)], fallback={}, min_count=1)
    c, s, inner = recalibrated_draws(np.array([2.0]), np.array([3.0]), revision_keys=["k"], error_keys=["k"],
                                     revisions=rev, errors=err, rng=np.random.default_rng(6), outer=50, inner=80)
    rng = np.random.default_rng(6)
    move, ratio = rev.draws("k", rng, 50)
    np.testing.assert_array_equal(c[:, 0], 2.0 + 3.0 * move)
    np.testing.assert_array_equal(s[:, 0], 3.0 * ratio)
    np.testing.assert_array_equal(inner[:, 0], err.draws("k", rng, 80))
