"""Records (`epistemetry.stats.records`): a configuration object's record is its dataclass fields with its class's
name, and `revive` rebuilds the object from it, so a stored verdict is re-derived from the rule's record alone
(GeoffChurch/reblock's fourth replay, its note 5: `StopRule.record()` had no inverse)."""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
from types import ModuleType

import numpy as np
import pytest

from epistemetry.design import decide, escalate, replay
from epistemetry.design.decide import (AdoptKeepAsk, AdoptKeepAskByStake, AtLevel, BestArm, GittinsIndex, LevelSet,
                                       Observed, ProbabilisticRegret, StandardErrors, ThreeWay, ValueOfInformation)
from epistemetry.design.escalate import (AnyOf, CalibrationDrift, DecisionChange, LevelShift, SettledFlip, Surprise)
from epistemetry.design.replay import AsksApart, Bootstrap, EveryArm, Exact, MeanSoFar, NoVeto, VetoBelow
from epistemetry.ratings import spread_priors
from epistemetry.ratings.spread_priors import PenalizedComplexity, Pooled
from epistemetry.stats.records import Recordable, revive

STAKE = AdoptKeepAskByStake(rates=(2e-6, 6e-6, 1.9e-5), weights=(0.25, 0.5, 0.25), uses=820.0)
PRICED = ValueOfInformation(price=3e-5, margin=StandardErrors(k=1.0))

#: One instance of every recordable configuration class, nested ones included.
EXAMPLES: tuple[Recordable, ...] = (
    StandardErrors(k=2.0),
    BestArm(), ThreeWay(margin=0.5), LevelSet(threshold=-0.1), AdoptKeepAsk(low=0.01, high=0.1), STAKE,
    PRICED, AtLevel(level=0.05, margin=StandardErrors(k=0.0)),
    ProbabilisticRegret(target=STAKE, epsilon=0.01, delta=0.05, margin=StandardErrors(k=2.0)),
    Observed(rules=(PRICED, AtLevel(level=0.05, margin=StandardErrors(k=1.0)))),
    Surprise(bound=3.0), DecisionChange(), SettledFlip(confidence=0.9), LevelShift(fraction=0.1),
    CalibrationDrift(window=20, too_sure=0.5, too_unsure=0.9),
    AnyOf(rules=(Surprise(bound=3.0), DecisionChange())),
    NoVeto(), VetoBelow(threshold=-0.1, column=0, call=-1), Exact(), AsksApart(ask=0), EveryArm(rule=PRICED),
    Bootstrap(), MeanSoFar(), GittinsIndex(price=3e-5),
    PenalizedComplexity(rate=2.0), Pooled(mean=math.log(0.25), mean_sd=1.5, scale=1.0),
)


@pytest.mark.parametrize("x", EXAMPLES, ids=lambda x: type(x).__name__)
def test_a_record_revives_as_its_object(x: Recordable) -> None:
    assert revive(x.record()) == x


@pytest.mark.parametrize("x", EXAMPLES, ids=lambda x: type(x).__name__)
def test_a_record_is_json_as_it_stands(x: Recordable) -> None:
    assert revive(json.loads(json.dumps(x.record()))) == x


@pytest.mark.parametrize("x", EXAMPLES, ids=lambda x: type(x).__name__)
def test_a_record_is_the_class_name_and_every_field(x: Recordable) -> None:
    rec = x.record()
    assert rec["type"] == type(x).__name__
    assert set(rec) == {"type"} | {f.name for f in dataclasses.fields(x)}


def test_nested_objects_are_records_and_tuples_come_back_as_tuples() -> None:
    rec = ProbabilisticRegret(target=STAKE, epsilon=0.01, delta=0.05, margin=StandardErrors(k=2.0)).record()
    assert rec["target"] == {"type": "AdoptKeepAskByStake", "rates": [2e-6, 6e-6, 1.9e-5],
                             "weights": [0.25, 0.5, 0.25], "uses": 820.0}
    back = revive(json.loads(json.dumps(rec)))
    assert isinstance(back, ProbabilisticRegret) and isinstance(back.target, AdoptKeepAskByStake)
    assert isinstance(back.target.rates, tuple)


def test_numpy_scalars_record_as_numbers() -> None:
    rates = np.geomspace(2e-6, 1.9e-5, 3)
    x = AdoptKeepAskByStake(rates=tuple(rates), weights=(0.25, 0.5, 0.25), uses=820.0)
    assert revive(json.loads(json.dumps(x.record()))) == x
    veto = VetoBelow(threshold=-0.1, column=np.int64(0), call=-1)  # type: ignore[arg-type]
    assert revive(veto.record()) == VetoBelow(threshold=-0.1, column=0, call=-1)


def test_a_record_naming_no_class_or_the_wrong_fields_raises() -> None:
    with pytest.raises(ValueError, match="no recordable class"):
        revive({"type": "NoSuchRule", "price": 1.0})
    with pytest.raises(ValueError, match="type"):
        revive({"price": 1.0})
    with pytest.raises(ValueError, match="not a field"):
        revive({"type": "Surprise", "bound": 3.0, "margin_k": 1.0})
    with pytest.raises(ValueError, match="missing"):
        revive({"type": "Surprise"})


def test_a_field_a_record_cannot_hold_raises_naming_it() -> None:
    @dataclasses.dataclass(frozen=True)
    class HoldsAnArray(Recordable):
        values: np.ndarray

    with pytest.raises(TypeError, match=r"HoldsAnArray\.values"):
        HoldsAnArray(values=np.zeros(3)).record()


def test_two_recordable_classes_cannot_share_a_name() -> None:
    with pytest.raises(TypeError, match="Surprise"):
        @dataclasses.dataclass(frozen=True)
        class Surprise(Recordable):        # noqa: F811 -- the collision is the point
            bound: float


#: The dataclasses of these modules that are data rather than configuration: results, records of what was seen, and
#: a policy holding its functionals' array. Every other dataclass there is a recordable configuration class.
DATA = {decide.Value, decide.Action, decide.Valuation, decide.Pick, decide.Evidence, escalate.Outcome,
        replay.Design, replay.Order, replay.Step, replay.Judgement, replay.Prefix, replay.Seen, replay.Decision,
        replay.Run, replay.Replay, replay.Truth, replay._Valued, replay._Take, replay.ValueOfMoreUnits}


def _dataclasses(module: ModuleType) -> set[type]:
    return {c for _, c in inspect.getmembers(module, inspect.isclass)
            if c.__module__ == module.__name__ and dataclasses.is_dataclass(c)}


@pytest.mark.parametrize("module", [decide, escalate, replay, spread_priors], ids=lambda m: m.__name__)
def test_every_configuration_class_is_recordable_with_an_example(module: ModuleType) -> None:
    """Each dataclass is classed here, so a new one is a decision: configuration (recordable, with an example above)
    or data."""
    config = _dataclasses(module) - DATA
    assert config
    assert all(issubclass(c, Recordable) for c in config)
    assert not any(issubclass(c, Recordable) for c in _dataclasses(module) & DATA)
    assert config <= {type(x) for x in EXAMPLES}
    assert not any("record" in vars(c) for c in config), "a record is the fields: no class writes its own"
