"""Records (`epistemetry.stats.records`): a configuration object's record is its dataclass fields with its class's
name, and `revive` rebuilds the object from it, so a stored verdict is re-derived from the rule's record alone
(GeoffChurch/REU_Slum_Optimization's fourth replay, its note 5: `StopRule.record()` had no inverse)."""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
from types import ModuleType
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pytest

from epistemetry.design import decide, escalate, replay, schedule, screen
from epistemetry.design.decide import (AdoptKeepAsk, AdoptKeepAskByStake, AtLevel, BestArm, GittinsIndex, LevelSet,
                                       LogScore, Observed, Priced, ProbabilisticRegret, StandardErrors, ThreeWay,
                                       ValueOfInformation)
from epistemetry.design.replay import AsksApart, Design, Exact, Order
from epistemetry.design.screen import (STOP, Bootstrap, Decision, Judgment, MeanSoFar, NoVeto, ProportionalTo, Running,
                                       SameTarget, Screen, Step, Stopped, ValueOfMoreUnits, VetoBelow)
from epistemetry.design.escalate import (AnyOf, CalibrationDrift, DecisionChange, RiskRise, SettledFlip, Surprise)
from epistemetry.design.schedule import (STATEMENT_VERSION, Action, Admission, Appraisal, Capacity, Chosen,
                                         FixedModel, Launch, Plan, Quote, Refusal, StartForecast, Statement,
                                         Underway, Use, Valued)
from epistemetry.models import panel_fit
from epistemetry.models import hyperposterior, hyperpriors, laplace, posterior, subspace
from epistemetry.models import seed_tail
from epistemetry.models.laplace import Dense, EliminateSmallBlocks, Fitting, Newton, Optimizer
from epistemetry.models import spread_priors
from epistemetry.models.spread_priors import JointDivision, PenalizedComplexity, Pooled, SpreadGroup, Treatments
from epistemetry.ratings import lfo, pairwise
from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.stats.belief import FactoredGaussian, LinearGaussian, Representation
from epistemetry.stats.records import Recordable, revive
from tests._package import package_classes

STAKE = AdoptKeepAskByStake(rates=(2e-6, 6e-6, 1.9e-5), weights=(0.25, 0.5, 0.25), uses=820.0)
VALUE_STOP = ValueOfInformation(margin=StandardErrors(k=1.0))
JUDGED = Judgment(step=Step(units=4, arms=frozenset({1})), rules={0: VALUE_STOP, 1: VALUE_STOP},
                   readings={0: {"price": 3e-5, "value_per_cost[+4]": 1e-6, "value_per_cost_se[+4]": None},
                             1: {"price": 3e-5, "value_per_cost[+4]": 4e-5, "value_per_cost_se[+4]": 1e-6}})

POLICY = ValueOfMoreUnits(belief=Bootstrap(), functionals=((1.0, 0.0), (0.0, 1.0)), target=SameTarget(target=STAKE),
                          horizons=(1, 4, 16), step=1, cost=ProportionalTo(covariate="base_seconds"), stop=VALUE_STOP,
                          floor=5, outer=20, inner=50, replicates=10, draws=1000)

USE = Use(amounts={"cards": 1.0, "cpus": 8.0}, runtime=6.0)
CAPACITY = Capacity(at=100.0, free={"n1": {"cards": 2.0, "cpus": 16.0}})
#: Two units, the first measured; a later forecast of each, nested in its first, yet to take.
DENSE = LinearGaussian(prior_mean=np.zeros(2), prior_cov=np.array([[1.0, 0.5], [0.5, 1.0]]),
                       rows=np.vstack([np.eye(2), np.eye(2)]), values=np.array([0.3, math.nan, math.nan, math.nan]),
                       noise_cov=np.diag([1.0, 1.0, 0.1, 0.1]), present=np.array([True, False, False, False]),
                       predecessor=np.array([-1, -1, 0, 1]))
FACTORED = FactoredGaussian(mean=np.array([0.3, -0.1]), cov=np.array([[1.0, 0.2], [0.2, 0.5]]),
                            loadings=np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]), noise=np.array([0.1, 0.2, 0.3]),
                            present=np.array([True, False, False]))
LAUNCH = Launch(where="n1", use=USE)
ACTION = Action(label="a", take=np.array([False, False, True, False]), cost=48.0, launches=(LAUNCH,))
UNDERWAY = Underway(label="b", take=np.array([False, True, False, False]), finish=110.0)
STATEMENT = Statement(source="c", version=STATEMENT_VERSION, at=100.0, horizon=None, belief=DENSE,
                      functionals=np.eye(2), target=Priced(target=BestArm(), price=1e-4), stop=VALUE_STOP,
                      actions=(ACTION,), underway=(UNDERWAY,))
VALUED = Valued(action="a", value=0.01, se=0.001, cost=48.5, arrival=106.0)
CHOSEN = Chosen(source="c", action="a", launches=(LAUNCH,), quotes=({"gpu": Quote(fits=True, price=0.5, start=100.0)},),
                price=0.5, start=100.0, arrival=106.0, value=0.01, se=0.001, cost=48.5)

FITTING = Fitting(newton=Newton(tolerance=1e-20, max_iterations=100),
                  optimizer=Optimizer(max_iterations=500, ftol=1e-12, gtol=1e-6), elimination=Dense())

#: One instance of every recordable configuration class, nested ones included.
EXAMPLES: tuple[Recordable, ...] = (
    hyperpriors.ExchangeableLogNormal(name="pairs", spreads=("pair_sd[blend&kernel]", "pair_sd[blend&stop]"), tau=1.0),
    subspace.OwnTangents(), subspace.ExpansionTangents(),
    hyperposterior.TrustRegion(drift_sd=2.0, max_refits=3, tolerance=1e-6, max_steps=50, max_step=1.0),
    seed_tail.GaussianSeeds(), seed_tail.ContaminatedSeeds(wide=0.015, scale=4.8),
    seed_tail.EStep(passes=50, tolerance=1e-6),
    hyperpriors.NestedByAxis(name="pairs", spreads=("pair_sd[blend&kernel]", "pair_sd[blend&stop]"),
                             axes={"pair_sd[blend&kernel]": frozenset({"blend", "kernel"}),
                                   "pair_sd[blend&stop]": frozenset({"blend", "stop"})},
                             nested=frozenset({"kernel"}), tau=1.0, share_points=4),
    StandardErrors(k=2.0),
    BestArm(), ThreeWay(margin=0.5), LevelSet(threshold=-0.1), LogScore(), AdoptKeepAsk(low=0.01, high=0.1), STAKE,
    Priced(target=ThreeWay(margin=0.5), price=3e-5),
    VALUE_STOP, AtLevel(level=0.05, margin=StandardErrors(k=0.0), blocks=10),
    ProbabilisticRegret(epsilon=0.01, delta=0.05, margin=StandardErrors(k=2.0)),
    Observed(rules=(VALUE_STOP, AtLevel(level=0.05, margin=StandardErrors(k=1.0), blocks=10))),
    Surprise(bound=3.0), DecisionChange(), SettledFlip(confidence=0.9), RiskRise(tail=0.01),
    CalibrationDrift(window=20, too_sure=0.5, too_unsure=0.9),
    AnyOf(rules=(Surprise(bound=3.0), DecisionChange())),
    NoVeto(), VetoBelow(threshold=-0.1, column=0, call=-1), Exact(), AsksApart(ask=0),
    SameTarget(target=Priced(target=ThreeWay(margin=0.5), price=3e-5)), SameTarget(target=STAKE),
    Bootstrap(), MeanSoFar(), ProportionalTo(covariate="base_seconds"), GittinsIndex(price=3e-5),
    PenalizedComplexity(spreads=("u[0]", "u[1]"), rate=2.0, floor=1e-3, cap=10.0, start_spread=0.1),
    Pooled(groups=(SpreadGroup(name="u", spreads=("u[0]", "u[1]")),), mean=math.log(0.25), mean_sd=1.5, scale=1.0,
           start_spread=0.1, start_scale=0.5),
    SpreadGroup(name="u[judge=j0]", spreads=("u[0]",)),
    Treatments(treatments=(JointDivision(total="W", residual="residual", factors=("beta[a]",), total_mode=1.0,
                                         floor=1e-3, cap=10.0, start_total=1.0),
                           PenalizedComplexity(spreads=("u[0]",), rate=2.0, floor=1e-3, cap=10.0, start_spread=0.1))),
    pairwise.Priors(instruments=pairwise.InstrumentPriors(bias_sd=2.0, rate=2.0, floor=1e-3, cap=10.0,
                                                          start_spread=0.1),
                    quality=pairwise.QualityPrior(total_mode=1.0, floor=1e-3, cap=10.0, start_total=1.0),
                    spreads=pairwise.PenalizedComplexitySpreads(rate=2.0, floor=1e-3, cap=10.0, start_spread=0.1)),
    pairwise.InstrumentPriors(bias_sd=2.0, rate=2.0, floor=1e-3, cap=10.0, start_spread=0.1),
    pairwise.PooledSpreads(by=(), mean=math.log(0.25), mean_sd=1.5, scale=1.0, start_spread=0.1, start_scale=0.5),
    pairwise.PooledSpreads(by=("judge",), mean=math.log(0.25), mean_sd=1.5, scale=1.0, start_spread=0.1,
                           start_scale=0.5),
    pairwise.PenalizedComplexitySpreads(rate=2.0, floor=1e-3, cap=10.0, start_spread=0.1),
    pairwise.QualityPrior(total_mode=1.0, floor=1e-3, cap=10.0, start_total=1.0),
    JointDivision(total="W", residual="residual", factors=(), total_mode=1.0, floor=1e-3, cap=10.0, start_total=1.0),
    Step(units=4, arms=frozenset({0, 1})), STOP, JUDGED, Judgment.unjudged(STOP),
    Decision(at=5, arm_units=(5, 5), live=frozenset({0, 1}), judgment=JUDGED), Order(units=(2, 0, 1), seed=(7, 0)),
    POLICY,
    Screen(policy=POLICY, drop=VetoBelow(threshold=-0.1, column=0, call=-1), seed=(0, 3)),
    Running(decisions=(Decision(at=0, arm_units=(0,), live=frozenset({0}),
                                judgment=Judgment.unjudged(Step(units=5, arms=frozenset({0})))),),
            want={0: (4, 1, 0, 3, 2)}),
    Stopped(decisions=(Decision(at=5, arm_units=(5, 5), live=frozenset({0, 1}), judgment=JUDGED),),
            arm_units=(5, 9), vetoed={0: -1}, calls=((-1,), (1,))),
    USE, LAUNCH, Quote(fits=True, price=0.5, start=100.0), CAPACITY,
    FixedModel(owned=frozenset({"cards", "cpus"}), capacity=CAPACITY, prices={"cards": 0.5, "cpus": 0.0},
               later={"n1": 150.0}),
    DENSE, FACTORED, Representation(kind="dense", exact=True, settings={}), ACTION, UNDERWAY, STATEMENT, VALUED,
    Appraisal(valued=(VALUED,), stop=False), CHOSEN,
    Plan(statement=STATEMENT, appraisals=(Appraisal(valued=(VALUED,), stop=False),), chosen=(CHOSEN,), stopped=False),
    Admission(at=101.0, launched=(CHOSEN,), refused=(Refusal(source="c", action="b", quoted_at=100.0,
                                                             refused_at=101.0, models=("gpu",)),)),
    Refusal(source="c", action="b", quoted_at=100.0, refused_at=101.0, models=("gpu",)),
    StartForecast(source="c", action="a", where="n1", model="gpu", quoted_at=100.0, quoted=100.0,
                  actual=104.0),
    panel_fit.SpreadPrior(upper=1.0, tail=0.05),
    panel_fit.PanelPrior(offset_sd=2.0, loading_sd=1.0, covariate_sd=1.0, log_noise_mean=-1.0, log_noise_sd=0.7,
                         difficulty=panel_fit.SpreadPrior(upper=1.0, tail=0.05),
                         instrument_propensity=panel_fit.SpreadPrior(upper=2.0, tail=0.05),
                         item_propensity=panel_fit.SpreadPrior(upper=2.0, tail=0.05), intercept_mean=-3.0,
                         intercept_sd=1.0),
    panel_fit.PanelSampling(chains=4, warmup=1000, draws=2000, target_accept=0.95, max_depth=10),
    panel_fit.MixingGate(r_hat_max=1.05, bulk_ess_min=100.0, max_divergences=0),
    panel_fit.HeldOutItems(folds=5, seed=0), panel_fit.InformationCriterion(),
    panel_fit.CleanSupport(clean_share=0.1), panel_fit.DataStart(), panel_fit.UndeclaredStart(),
    panel_fit.ScoreScale(lower=-25.0, upper=0.0, resolution=1.0),
    Newton(tolerance=1e-20, max_iterations=100), Optimizer(max_iterations=500, ftol=1e-12, gtol=1e-6), Dense(),
    EliminateSmallBlocks(max_block=4), FITTING,
    posterior.NonCentered(), posterior.PartiallyCentered(fitting=FITTING),
    posterior.Sampling(chains=4, warmup=1000, draws=1000, target_accept=0.9, max_depth=10,
                       parametrization=posterior.PartiallyCentered(fitting=FITTING)),
    lfo.AboveKHat(threshold=0.7), lfo.AboveKHatOrFewDraws(threshold=0.7, effective_draws=400.0), lfo.Always(),
)


@pytest.mark.parametrize("x", EXAMPLES, ids=lambda x: type(x).__name__)
def test_a_record_revives_as_its_object(x: Recordable) -> None:
    assert revive(x.record()) == x


@pytest.mark.parametrize("x", EXAMPLES, ids=lambda x: type(x).__name__)
def test_a_record_is_json_as_it_stands(x: Recordable) -> None:
    """Strict JSON: no NaN or infinity, which other readers reject."""
    assert revive(json.loads(json.dumps(x.record(), allow_nan=False))) == x


@pytest.mark.parametrize("x", EXAMPLES, ids=lambda x: type(x).__name__)
def test_a_record_is_the_qualified_class_name_and_every_field(x: Recordable) -> None:
    rec = x.record()
    assert rec["type"] == f"epistemetry.{type(x).__name__}"
    assert set(rec) == {"type"} | {f.name for f in dataclasses.fields(x)}


def test_nested_objects_are_records_and_tuples_come_back_as_tuples() -> None:
    rec = SameTarget(target=STAKE).record()
    assert rec["target"] == {"type": "epistemetry.AdoptKeepAskByStake", "rates": [2e-6, 6e-6, 1.9e-5],
                             "weights": [0.25, 0.5, 0.25], "uses": 820.0}
    back = revive(json.loads(json.dumps(rec)))
    assert isinstance(back, SameTarget) and isinstance(back.target, AdoptKeepAskByStake)
    assert isinstance(back.target.rates, tuple)


def test_numpy_scalars_record_as_numbers() -> None:
    rates = np.geomspace(2e-6, 1.9e-5, 3)
    x = AdoptKeepAskByStake(rates=tuple(rates), weights=(0.25, 0.5, 0.25), uses=820.0)
    assert revive(json.loads(json.dumps(x.record()))) == x
    veto = VetoBelow(threshold=-0.1, column=np.int64(0), call=-1)  # type: ignore[arg-type]
    assert revive(veto.record()) == VetoBelow(threshold=-0.1, column=0, call=-1)


def test_a_record_naming_no_class_or_the_wrong_fields_raises() -> None:
    with pytest.raises(ValueError, match="no recordable class"):
        revive({"type": "epistemetry.NoSuchRule", "price": 1.0})
    with pytest.raises(ValueError, match="type"):
        revive({"price": 1.0})
    with pytest.raises(ValueError, match="not a field"):
        revive({"type": "epistemetry.Surprise", "bound": 3.0, "margin_k": 1.0})
    with pytest.raises(ValueError, match="missing"):
        revive({"type": "epistemetry.Surprise"})


def test_a_field_a_record_cannot_hold_raises_naming_it() -> None:
    @dataclasses.dataclass(frozen=True)
    class HoldsAGenerator(Recordable, namespace="tests"):
        rng: np.random.Generator

    with pytest.raises(TypeError, match=r"HoldsAGenerator\.rng"):
        HoldsAGenerator(rng=np.random.default_rng(0)).record()


# ---- arrays: a belief's record ---------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class HoldsArrays(ByValue, Recordable, namespace="tests"):
    cov: Float[np.ndarray, "n n"]
    values: Float[np.ndarray, "n"]
    present: np.ndarray
    predecessor: np.ndarray


def test_an_array_records_as_its_dtype_shape_and_data_and_revives_exactly() -> None:
    """A NaN (an absent measurement's value) is None in the record; the dtype and the shape come back as they were."""
    x = HoldsArrays(cov=np.array([[1.0, 0.1], [0.1, 2.0 / 3.0]]), values=np.array([0.5, math.nan]),
                    present=np.array([True, False]), predecessor=np.array([-1, 0]))
    rec = x.record()
    assert rec["values"] == {"dtype": "float64", "shape": [2], "data": [0.5, None]}
    assert rec["present"] == {"dtype": "bool", "shape": [2], "data": [True, False]}
    back = revive(json.loads(json.dumps(rec, allow_nan=False)))
    assert back == x
    assert isinstance(back, HoldsArrays) and back.predecessor.dtype == x.predecessor.dtype
    assert back.cov.shape == (2, 2) and back.present.dtype == np.bool_
    empty = HoldsArrays(cov=np.zeros((0, 0)), values=np.zeros(0), present=np.zeros(0, dtype=bool),
                        predecessor=np.zeros(0, dtype=np.int64))
    assert revive(json.loads(json.dumps(empty.record()))) == empty


def test_an_array_a_record_cannot_hold_is_refused_naming_its_field() -> None:
    ok = dict(cov=np.eye(1), values=np.zeros(1), present=np.zeros(1, dtype=bool), predecessor=np.zeros(1, dtype=int))
    with pytest.raises(ValueError, match=r"HoldsArrays\.values.*infinite"):
        HoldsArrays(**{**ok, "values": np.array([math.inf])}).record()
    with pytest.raises(TypeError, match=r"HoldsArrays\.values.*complex"):
        HoldsArrays(**{**ok, "values": np.array([1j])}).record()
    with pytest.raises(TypeError, match=r"HoldsArrays\.values.*list"):
        HoldsArrays(**{**ok, "values": [0.0]}).record()                      # type: ignore[arg-type]
    good = HoldsArrays(**ok).record()
    with pytest.raises(ValueError, match=r"HoldsArrays\.cov.*shape"):
        revive({**good, "cov": {"dtype": "float64", "shape": [2, 2], "data": [1.0]}})
    with pytest.raises(TypeError, match=r"HoldsArrays\.cov.*complex128"):
        revive({**good, "cov": {"dtype": "complex128", "shape": [1], "data": [1.0]}})
    with pytest.raises(ValueError, match=r"HoldsArrays\.present.*None"):
        revive({**good, "present": {"dtype": "bool", "shape": [1], "data": [None]}})
    with pytest.raises(ValueError, match=r"HoldsArrays\.cov.*dtype, shape and data"):
        revive({**good, "cov": [1.0]})


def test_two_recordable_classes_cannot_share_a_name_in_one_namespace() -> None:
    with pytest.raises(TypeError, match="epistemetry.Surprise"):
        @dataclasses.dataclass(frozen=True)
        class Surprise(Recordable, namespace="epistemetry"):        # noqa: F811 -- the collision is the point
            bound: float


# ---- namespaced record types (GeoffChurch/epistemetry#8) ------------------------------------------------------------
# A record's type is "<namespace>.<ClassName>", each consumer declaring its own namespace, so a class a later
# epistemetry adds, or another consumer imported in the same process, cannot collide with a consumer's.

def test_two_consumers_classes_of_one_name_coexist_and_each_revives_as_itself() -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class MonteCarlo(Recordable, namespace="first"):
        draws: int

    firsts = MonteCarlo

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class MonteCarlo(Recordable, namespace="second"):                        # type: ignore[no-redef]
        draws: int

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Surprise(Recordable, namespace="first"):                           # epistemetry has a Surprise too
        bound: float

    for x in (firsts(draws=10), MonteCarlo(draws=10), Surprise(bound=3.0),
              escalate.Surprise(bound=3.0)):
        assert type(revive(json.loads(json.dumps(x.record())))) is type(x)
    assert firsts(draws=10).record()["type"] == "first.MonteCarlo"
    assert MonteCarlo(draws=10).record()["type"] == "second.MonteCarlo"


def test_a_recordable_class_without_a_namespace_is_refused_where_it_is_defined() -> None:
    with pytest.raises(TypeError, match="namespace"):
        class Unplaced(Recordable):                                            # type: ignore[call-arg]
            pass


def test_a_namespace_is_dotted_names() -> None:
    for bad in ("", "my project", "myproject.", ".myproject"):
        with pytest.raises(ValueError, match="namespace"):
            class Misplaced(Recordable, namespace=bad):
                pass


def test_a_record_naming_an_unregistered_or_unqualified_type_raises() -> None:
    with pytest.raises(ValueError, match="no recordable class"):
        revive({"type": "myproject.NoSuchRule"})
    with pytest.raises(ValueError, match="<namespace>.<ClassName>"):
        revive({"type": "Surprise", "bound": 3.0})


def test_every_recordable_class_the_package_defines_is_in_its_namespace() -> None:
    recordable = {c for c in package_classes() if issubclass(c, Recordable) and c is not Recordable}
    assert {x.record()["type"] for x in EXAMPLES} == {f"epistemetry.{c.__name__}" for c in recordable}


#: The dataclasses of these modules that are data rather than configuration: results, and records of what was seen.
#: Every other dataclass there is recordable: configuration (a policy included), or a ledger's entry (a step, a
#: judgment, a decision).
DATA = {decide.Value, decide.Action, decide.Valuation, decide.Pick, decide.Evidence, escalate.Outcome,
        replay.Design, screen.Arrived, screen.Prefix, screen.Seen, replay.Run, replay.Replay, replay.Truth,
        screen._Valued, screen._Take}
# What holds live objects (a belief, a generator, a resource model): resolved where a program meets its configuration
# and passed down, never recorded; a round's record is what they state and choose.
LIVE = {schedule.Composition, schedule.Decomposed}
DATA |= {schedule.Quoted, schedule._Offer}
# The ratings' data, and what holds a fit's arrays.
DATA |= {pairwise.Decomposition, pairwise.QualityFactor, pairwise.ComparisonData, pairwise.InstrumentDecomposition,
         pairwise.InstrumentTerm, pairwise.Fixed, pairwise.Learned, pairwise._Order, pairwise._Affine}
# A Laplace posterior's coordinates and expansion: read off a model.
DATA |= {hyperposterior.Coordinates, hyperposterior.Expansion}
# A decision's subspace and the nodes over it: read off a posterior.
DATA |= {subspace.DecisionSubspace, subspace.SubspaceIntegral}
# One comparison, a held-out call with no verdict, and a forecast of either.
DATA |= {pairwise.Comparison, lfo.Unjudged, lfo.Forecast}
# A compiled model's instrument terms, and a posterior's coordinates, are read off a fit.
LIVE |= {pairwise.BradleyTerry, pairwise.CenteredCurvature, pairwise.PairwiseFit, pairwise.KeptTerm,
         pairwise.AtSd, pairwise.AtSpread, pairwise.Coordinates}
# A compiled latent model, its curvature and its fit at the mode; the weights a parametrization settled over one model.
LIVE |= {laplace.Curvature, laplace.Centering, laplace.LatentModel, laplace.LaplaceFit, posterior.Settled}


def _dataclasses(module: ModuleType) -> set[type]:
    return {c for _, c in inspect.getmembers(module, inspect.isclass)
            if c.__module__ == module.__name__ and dataclasses.is_dataclass(c)}


@pytest.mark.parametrize("module", [decide, escalate, replay, schedule, screen, spread_priors, pairwise, laplace,
                                    posterior, lfo, hyperpriors, hyperposterior, subspace],
                         ids=lambda m: m.__name__)
def test_every_configuration_class_is_recordable_with_an_example(module: ModuleType) -> None:
    """Each dataclass is classed here, so a new one is a decision: configuration (recordable, with an example above),
    data, or what holds live objects (where a computation runs is `stats.pools`', none of it here)."""
    config = _dataclasses(module) - DATA - LIVE
    assert config
    assert all(issubclass(c, Recordable) for c in config)
    assert not any(issubclass(c, Recordable) for c in _dataclasses(module) & (DATA | LIVE))
    assert config <= {type(x) for x in EXAMPLES}
    assert not any("record" in vars(c) for c in config), "a record is the fields: no class writes its own"


# ---- a record that saves must revive (GeoffChurch/epistemetry#5) ---------------------------------------------------
# Record and revive derive a field's shape from its annotation, through one function, so they cannot disagree: an
# annotation a record cannot be revived as is refused at the class's first record, before anything is stored.

class MC(NamedTuple):
    """A consumer's Monte Carlo sizes, as its replay harness first held them."""

    outer: int
    inner: int
    blocks: int
    draws: int


@dataclasses.dataclass(frozen=True)
class HoldsANamedTuple(Recordable, namespace="tests"):
    mc: MC


@dataclasses.dataclass(frozen=True)
class HoldsABareTuple(Recordable, namespace="tests"):
    sizes: tuple                                                       # type: ignore[type-arg]


@dataclasses.dataclass(frozen=True)
class HoldsAFixedTuple(Recordable, namespace="tests"):
    bracket: tuple[float, float]


@dataclasses.dataclass(frozen=True)
class HoldsAMargin(Recordable, namespace="tests"):
    margin: StandardErrors


def test_a_named_tuple_field_is_refused_before_anything_is_stored() -> None:
    """The case: `MC` recorded as a bare list, and revive could not rebuild it. A NamedTuple of configuration is
    a Recordable dataclass, and the refusal says so, naming the class, the field and the annotation."""
    with pytest.raises(TypeError, match=r"HoldsANamedTuple\.mc is annotated .*MC.*NamedTuple.*Recordable dataclass"):
        HoldsANamedTuple(mc=MC(outer=200, inner=50, blocks=10, draws=1000)).record()


def test_a_record_of_a_class_with_an_unrevivable_annotation_is_refused_by_revive_too() -> None:
    """The same derivation refuses on the way back, for a record written by hand."""
    with pytest.raises(TypeError, match=r"HoldsANamedTuple\.mc is annotated"):
        revive({"type": "tests.HoldsANamedTuple", "mc": [200, 50, 10, 1000]})


def test_a_bare_or_fixed_length_tuple_annotation_is_refused() -> None:
    """A bare `tuple` says nothing a list can become, and a tuple whose positions mean something is a NamedTuple's
    case: `tuple[X, ...]` and `frozenset[X]` are the collections a record holds."""
    with pytest.raises(TypeError, match=r"HoldsABareTuple\.sizes is annotated .*tuple\[X, \.\.\.\]"):
        HoldsABareTuple(sizes=(1, 2)).record()
    with pytest.raises(TypeError, match=r"HoldsAFixedTuple\.bracket is annotated tuple\[float, float\]"):
        HoldsAFixedTuple(bracket=(0.01, 0.1)).record()


def test_a_value_its_annotation_does_not_describe_is_refused() -> None:
    """The shape is the annotation's: a number where a recordable object is declared is refused at record, and a
    record of another class where one class is declared is refused at revive."""
    with pytest.raises(TypeError, match=r"HoldsAMargin\.margin"):
        HoldsAMargin(margin=1.0).record()                                  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"HoldsAMargin\.margin"):
        revive({"type": "tests.HoldsAMargin", "margin": {"type": "epistemetry.Surprise", "bound": 3.0}})


def test_every_recordable_class_the_package_defines_has_an_example_that_round_trips() -> None:
    """With an example above, each is checked by `test_a_record_revives_as_its_object`; a new class without one
    fails here."""
    recordable = {c for c in package_classes() if issubclass(c, Recordable) and c is not Recordable}
    assert recordable
    assert recordable <= {type(x) for x in EXAMPLES}


# ---- records for a ledger (GeoffChurch/epistemetry#3) ---------------------------------------------------------------
# A mapping keyed by int or str records as a JSON object; a record's numbers are finite, so it is strict JSON.

@dataclasses.dataclass(frozen=True, kw_only=True)
class HoldsMaps(Recordable, namespace="tests"):
    by_arm: Mapping[int, Mapping[str, float | None]]
    by_name: Mapping[str, tuple[int, ...]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class HoldsAFloatKeyedMap(Recordable, namespace="tests"):
    by_rate: Mapping[float, int]


@dataclasses.dataclass(frozen=True, kw_only=True)
class HoldsAFloat(Recordable, namespace="tests"):
    x: float


def test_a_mapping_keyed_by_int_or_str_round_trips_through_json() -> None:
    x = HoldsMaps(by_arm={2: {"a": 1.0, "b": None}, 0: {}}, by_name={"z": (1, 2), "a": ()})
    rec = x.record()
    assert rec["by_arm"] == {"0": {}, "2": {"a": 1.0, "b": None}}
    assert list(rec["by_arm"]) == ["0", "2"]
    back = revive(json.loads(json.dumps(rec, allow_nan=False)))
    assert back == x and isinstance(back, HoldsMaps) and set(back.by_arm) == {0, 2}


def test_an_int_key_must_be_spelled_canonically_and_other_key_types_are_refused() -> None:
    for bad in ("03", "3.0", " 3", "x"):
        with pytest.raises(ValueError, match="by_arm"):
            revive({"type": "tests.HoldsMaps", "by_arm": {bad: {}}, "by_name": {}})
    with pytest.raises(TypeError, match=r"HoldsAFloatKeyedMap\.by_rate"):
        HoldsAFloatKeyedMap(by_rate={0.5: 1}).record()


def test_a_non_finite_number_is_refused_at_record() -> None:
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match=r"HoldsAFloat\.x"):
            HoldsAFloat(x=bad).record()
    with pytest.raises(ValueError, match="by_arm"):
        HoldsMaps(by_arm={0: {"a": math.nan}}, by_name={}).record()


def test_a_replay_s_decisions_round_trip_through_strict_json() -> None:
    """Built as `replay` builds them: every decision of a two-arm run, floor and judgments alike."""
    from tests.test_replay import VALUE_STOP as STOP_RULE, _arms, _per_arm, _replay
    u = 30
    design = Design(outcomes=_arms([0.1, 2.0], [0.4, 0.1], u=u, seed=60), costs=np.ones((u, 2)),
                    base_costs=np.zeros(u), covariates={})
    run = _replay(design, _per_arm(STOP_RULE, price=2e-3, step=1, cost=MeanSoFar()), orders=[np.arange(u)],
                  seed=(61,), scoring=Exact(), drop=NoVeto()).runs[0]
    assert len(run.decisions) > 2
    for d in run.decisions:
        assert revive(json.loads(json.dumps(d.record(), allow_nan=False))) == d
