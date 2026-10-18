"""Escalation (`epistemetry.design.escalate`): when an adaptive campaign should stop deciding for itself and ask. A
belief cannot value repairing itself, so asking is not an action the decision layer can price; these rules are model
criticism, reading each result against the belief held just before it, in the stopping rules' shape: a flat reading
(recorded in a ledger), and a decision from the reading alone."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.design.decide import LevelSet, recorded
from epistemetry.design.escalate import (AnyOf, CalibrationDrift, DecisionChange, LevelShift, Outcome, Surprise,
                                         outcome)
from epistemetry.stats.belief import LinearGaussian

#: The price the targets here state; no stop here compares a value per cost against it.
UNREAD = 1.0


def _outcome(z, *, before=(0,), after=(0,), level_before=1.0, level_after=1.0, recent=()) -> Outcome:
    return Outcome(label="m", z=np.array(z, dtype=float), decided_before=np.array(before),
                   decided_after=np.array(after), level_before=level_before, level_after=level_after,
                   recent_z=np.array(recent, dtype=float), confidence_before=np.ones(len(before)))


def test_surprise_is_met_when_a_result_is_further_than_its_bound_from_what_the_belief_expected() -> None:
    rule = Surprise(bound=3.0)
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.5, -2.9]))))
    assert rule.met_reading(recorded(rule.reading(_outcome([0.5, -3.1]))))
    assert rule.reading(_outcome([0.5, -3.1])) == {"max_abs_z": pytest.approx(3.1)}


def test_a_decision_change_is_met_when_any_call_differs_after_the_result() -> None:
    rule = DecisionChange()
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.0], before=(1, 0, -1), after=(1, 0, -1)))))
    r = rule.reading(_outcome([0.0], before=(1, 0, -1), after=(1, 1, -1)))
    assert r == {"decisions_changed": 1.0} and rule.met_reading(recorded(r))


def test_a_level_shift_is_met_when_one_result_moves_the_objective_by_more_than_the_fraction() -> None:
    rule = LevelShift(fraction=0.2)
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.0], level_before=10.0, level_after=9.0))))
    assert rule.met_reading(recorded(rule.reading(_outcome([0.0], level_before=10.0, level_after=7.5))))


def test_calibration_drift_needs_a_full_window_and_reads_the_rms_of_recent_standardized_errors() -> None:
    rule = CalibrationDrift(window=4, too_sure=0.5, too_unsure=0.5)
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(3.0, 3.0, 3.0)))))   # window not full
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(1.0, -1.0, 1.2, -0.8)))))
    r = rule.reading(_outcome([0.0], recent=(2.0, -2.0, 2.0, -2.0)))
    assert r["rms_recent_z"] == pytest.approx(2.0) and rule.met_reading(recorded(r))
    assert rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(0.1, -0.1, 0.1, 0.0)))))  # too unsure


def test_calibration_drift_has_a_tolerance_on_each_side() -> None:
    """Too sure is a danger (calls settle early), too unsure a cost (runs spent where they teach little), so a campaign
    keeping its prior wide on purpose loosens the second side without loosening the first."""
    rule = CalibrationDrift(window=4, too_sure=0.5, too_unsure=0.9)
    assert rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(2.0, -2.0, 2.0, -2.0)))))        # 2 > 1.5
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(1.4, -1.4, 1.4, -1.4)))))
    assert not rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(0.3, -0.3, 0.3, -0.3)))))    # 0.3 > 0.1
    assert rule.met_reading(recorded(rule.reading(_outcome([0.0], recent=(0.05, -0.05, 0.05, 0.0)))))      # < 0.1
    assert rule.record() == {"type": "epistemetry.CalibrationDrift", "window": 4, "too_sure": 0.5, "too_unsure": 0.9}


def test_any_of_records_every_rule_s_reading_and_is_met_when_one_is() -> None:
    rule = AnyOf(rules=(Surprise(bound=3.0), DecisionChange()))
    r = rule.reading(_outcome([0.2], before=(0,), after=(1,)))
    assert set(r) == {"max_abs_z", "decisions_changed"} and rule.met_reading(recorded(r))
    assert rule.record()["rules"] == [{"type": "epistemetry.Surprise", "bound": 3.0},
                                      {"type": "epistemetry.DecisionChange"}]


def test_a_reading_that_could_not_be_computed_never_escalates() -> None:
    assert not Surprise(bound=3.0).met_reading({"max_abs_z": None})


@pytest.mark.parametrize("make", [lambda: Surprise(bound=0.0), lambda: LevelShift(fraction=math.inf),
                                  lambda: CalibrationDrift(window=0, too_sure=0.5, too_unsure=0.5),
                                  lambda: CalibrationDrift(window=3, too_sure=-1.0, too_unsure=0.5),
                                  lambda: CalibrationDrift(window=3, too_sure=0.5, too_unsure=0.0),
                                  lambda: CalibrationDrift(window=3, too_sure=0.5, too_unsure=1.5)])
def test_every_bound_is_required_and_checked(make) -> None:
    with pytest.raises(ValueError):
        make()


def _one_unit(value: float, *, present: bool) -> LinearGaussian:
    return LinearGaussian(prior_mean=np.array([0.0]), prior_cov=np.array([[4.0]]), rows=np.array([[1.0]]),
                          values=np.array([value if present else np.nan]), noise_cov=np.array([[0.0]]),
                          present=np.array([present]), predecessor=np.array([-1]))


def test_an_outcome_standardizes_each_result_by_the_belief_before_it_and_compares_the_decisions() -> None:
    """One unit with prior N(0, 4), read exactly: a reading of 8 is 4 sd out; the call `above 1` flips from no to
    yes; the level (the call's risk) falls."""
    before, after = _one_unit(np.nan, present=False), _one_unit(8.0, present=True)
    take = np.array([True])
    o = outcome(before, after, take, target=LevelSet(threshold=1.0, price=UNREAD), functionals=np.eye(1),
                rng=np.random.default_rng(0), draws=4000, recent_z=np.array([0.3]), label="unit 0")
    assert o.z.tolist() == pytest.approx([4.0])
    assert o.decided_before.tolist() == [False] and o.decided_after.tolist() == [True]
    assert o.level_after < o.level_before
    assert o.recent_z.tolist() == pytest.approx([0.3, 4.0])           # this result joins the recent window
    assert Surprise(bound=3.0).met_reading(recorded(Surprise(bound=3.0).reading(o)))


def test_a_settled_flip_needs_a_call_that_was_confident_before_and_changed() -> None:
    from epistemetry.design.escalate import SettledFlip
    rule = SettledFlip(confidence=0.9)
    o = Outcome(label="m", z=np.array([0.0]), decided_before=np.array([1, 0, -1]), decided_after=np.array([1, 1, 1]),
                level_before=1.0, level_after=1.0, recent_z=np.array([0.0]),
                confidence_before=np.array([0.99, 0.95, 0.6]))
    r = rule.reading(o)
    assert r == {"settled_flips": 1.0} and rule.met_reading(recorded(r))     # call 1 flipped at 0.95; call 2 was open
    calm = Outcome(label="m", z=np.array([0.0]), decided_before=np.array([1, 0]), decided_after=np.array([1, 1]),
                   level_before=1.0, level_after=1.0, recent_z=np.array([0.0]), confidence_before=np.array([0.99, 0.7]))
    assert not rule.met_reading(recorded(rule.reading(calm)))


def test_an_outcome_records_each_call_s_confidence_before_the_result() -> None:
    """The share of the draws before the result whose own decision is the decided one: one unit N(0, 4) against the
    level 1 is decided `not above` with probability P(X <= 1) = 0.69."""
    before, after = _one_unit(np.nan, present=False), _one_unit(8.0, present=True)
    o = outcome(before, after, np.array([True]), target=LevelSet(threshold=1.0, price=UNREAD), functionals=np.eye(1),
                rng=np.random.default_rng(0), draws=20000, recent_z=np.array([]), label="u")
    assert o.confidence_before.tolist() == pytest.approx([0.6915], abs=0.01)


def test_a_settled_flip_s_confidence_is_a_probability() -> None:
    from epistemetry.design.escalate import SettledFlip
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            SettledFlip(confidence=bad)


def test_an_outcome_compares_by_value() -> None:
    assert _outcome([0.5, -1.0], recent=(0.1,)) == _outcome([0.5, -1.0], recent=(0.1,))
    assert _outcome([0.5, -1.0], recent=(0.1,)) != _outcome([0.5, -1.1], recent=(0.1,))
    assert _outcome([0.5], level_before=math.nan) == _outcome([0.5], level_before=math.nan)
