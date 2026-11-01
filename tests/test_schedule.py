"""One scheduling problem (`epistemetry.design.schedule`; docs/superpowers/specs/2026-11-01-joint-scheduling.md, steps 1
and 2 of its order of work): the problem's types, the resource models' composition rule, the statement (a source's
belief and menu, one route), and the `Decomposed` Strategy."""
from __future__ import annotations

import json
import math
from collections.abc import Sequence

import numpy as np
import pytest

from epistemetry.design.decide import (Action as DecideAction, BestArm, Priced, PricedTarget, StandardErrors,
                                       StopRule, ThreeWay, ValueOfInformation, greedy_batch)
from epistemetry.design.schedule import (STATEMENT_VERSION, Action, Capacity, Composition, Decomposed, FixedModel,
                                         Launch, Plan, Quote, Refusal, Shape, StatedBelief, Statement, Underway, Use, admit,
                                         admits, forecasts, refusal_rate, start_errors)
from epistemetry.stats.belief import FactoredGaussian, LinearGaussian, Representation
from epistemetry.stats.records import revive
from tests.test_belief import _factored, _latent_model

NOW = 100.0


def _gpu(*, cards: float, cpus: float, at: float = NOW, card_price: float = 0.0, later: float = NOW + 50.0,
         ) -> FixedModel:
    """One node's cards and CPUs, priced per card per unit of run time."""
    return FixedModel(owned=frozenset({"cards", "cpus"}), capacity=Capacity(at=at, free={"n1": {"cards": cards,
                                                                                               "cpus": cpus}}),
                      prices={"cards": card_price, "cpus": 0.0}, later={"n1": later})


def _disk(*, gb: float, gb_price: float = 0.0, later: float = NOW + 80.0) -> FixedModel:
    return FixedModel(owned=frozenset({"gb_disk"}), capacity=Capacity(at=NOW, free={"store": {"gb_disk": gb}}),
                      prices={"gb_disk": gb_price}, later={"store": later})


def _shape(label: str, *, cost: float = 1.0, cards: float = 1.0, cpus: float = 1.0, runtime: float = 10.0,
           gb: float | None = None) -> Shape:
    launches = [Launch(where="n1", use=Use(amounts={"cards": cards, "cpus": cpus}, runtime=runtime))]
    if gb is not None:
        launches.append(Launch(where="store", use=Use(amounts={"gb_disk": gb}, runtime=runtime)))
    return Shape(label=label, cost=cost, launches=tuple(launches))


# ---- the fixed model: its quote and its fit are one admission rule -------------------------------------------------

def test_a_fixed_model_quotes_from_its_capacity_prices_and_forecast() -> None:
    m = _gpu(cards=2, cpus=8, card_price=0.5)
    assert m.resources() == frozenset({"cards", "cpus"})
    assert m.snapshot() == Capacity(at=NOW, free={"n1": {"cards": 2, "cpus": 8}})
    fits = m.quote(Use(amounts={"cards": 1, "cpus": 8}, runtime=6.0), where="n1")
    assert fits == Quote(fits=True, price=0.5 * 1 * 6.0, start=NOW)
    over = m.quote(Use(amounts={"cards": 1, "cpus": 9}, runtime=6.0), where="n1")
    assert over == Quote(fits=False, price=3.0, start=NOW + 50.0)


def test_a_fixed_model_fits_a_set_by_the_same_rule_its_quote_uses() -> None:
    """Fitting is not additive: one use fits, two on one node do not."""
    m = _gpu(cards=1, cpus=8)
    one = Use(amounts={"cards": 1, "cpus": 4}, runtime=1.0)
    assert m.fits({"n1": (one,)}) and m.quote(one, where="n1").fits
    assert not m.fits({"n1": (one, one)})
    assert admits(m.snapshot(), {"n1": (one, one)}) is False


def test_a_fixed_model_refuses_what_it_does_not_own_or_know() -> None:
    m = _gpu(cards=1, cpus=8)
    with pytest.raises(ValueError, match="gb_disk"):
        m.quote(Use(amounts={"gb_disk": 1.0}, runtime=1.0), where="n1")
    with pytest.raises(ValueError, match="n9"):
        m.fits({"n9": (Use(amounts={"cards": 1}, runtime=1.0),)})
    with pytest.raises(ValueError, match="later"):
        FixedModel(owned=frozenset({"cards"}), capacity=Capacity(at=NOW, free={"n1": {"cards": 1}}),
                   prices={"cards": 0.0}, later={})
    with pytest.raises(ValueError, match="prices"):
        FixedModel(owned=frozenset({"cards"}), capacity=Capacity(at=NOW, free={"n1": {"cards": 1}}),
                   prices={}, later={"n1": NOW})
    with pytest.raises(ValueError, match="free"):
        FixedModel(owned=frozenset({"cards"}), capacity=Capacity(at=NOW, free={"n1": {}}),
                   prices={"cards": 0.0}, later={"n1": NOW})


def test_a_use_and_a_shape_are_checked_where_they_are_made() -> None:
    with pytest.raises(ValueError, match="runtime"):
        Use(amounts={"cards": 1}, runtime=-1.0)
    with pytest.raises(ValueError, match="amount"):
        Use(amounts={"cards": -1}, runtime=1.0)
    with pytest.raises(ValueError, match="cost"):
        Shape(label="s", cost=0.0, launches=(Launch(where="n1", use=Use(amounts={"cards": 1}, runtime=1.0)),))
    with pytest.raises(ValueError, match="launch"):
        Shape(label="s", cost=1.0, launches=())


# ---- the composition rule ------------------------------------------------------------------------------------------

def test_prices_add_every_model_must_fit_and_the_start_is_the_latest() -> None:
    models = Composition(models={"gpu": _gpu(cards=1, cpus=8, card_price=0.5), "disk": _disk(gb=10, gb_price=0.1)})
    q = models.quote(_shape("s", gb=4.0, runtime=6.0), now=NOW)
    assert q.price == pytest.approx(0.5 * 6.0 + 0.1 * 4.0 * 6.0)
    assert q.fits and q.start == NOW and q.arrival == NOW + 6.0
    assert q.quotes == ({"gpu": Quote(fits=True, price=3.0, start=NOW)},
                        {"disk": Quote(fits=True, price=0.1 * 4.0 * 6.0, start=NOW)})
    full = models.quote(_shape("s", gb=40.0, runtime=6.0), now=NOW)               # the disk refuses
    assert not full.fits and full.start == NOW + 80.0 and full.arrival == NOW + 86.0
    assert models.fits(_shape("s", gb=4.0).launches) and not models.fits(_shape("s", gb=40.0).launches)
    assert models.refusing(_shape("s", gb=40.0).launches + _shape("t").launches) == ("disk", "gpu")


def test_a_start_is_never_before_now() -> None:
    """A model's snapshot is read before the round: a fitting quote's start is the snapshot's moment, and a job
    cannot start in the past."""
    models = Composition(models={"gpu": _gpu(cards=1, cpus=8, at=NOW - 30.0)})
    assert models.quote(_shape("s", runtime=6.0), now=NOW).start == NOW


def test_two_models_owning_one_resource_are_refused_when_composed() -> None:
    with pytest.raises(ValueError, match=r"cpus.*(gpu.*other|other.*gpu)"):
        Composition(models={"gpu": _gpu(cards=1, cpus=8), "other": FixedModel(
            owned=frozenset({"cpus"}), capacity=Capacity(at=NOW, free={"n1": {"cpus": 4}}), prices={"cpus": 0.0},
            later={"n1": NOW})})


def test_a_resource_no_model_owns_is_refused() -> None:
    models = Composition(models={"gpu": _gpu(cards=1, cpus=8)})
    with pytest.raises(ValueError, match="gb_disk"):
        models.quote(_shape("s", gb=1.0), now=NOW)
    with pytest.raises(ValueError, match="gb_disk"):
        models.fits(_shape("s", gb=1.0).launches)


def test_the_problem_s_records_revive() -> None:
    for x in (_shape("s", gb=2.0), Quote(fits=True, price=0.0, start=NOW), _gpu(cards=1, cpus=8),
              Capacity(at=NOW, free={"n1": {"cards": 1.0}})):
        assert revive(x.record()) == x


# ---- the statement: the source's belief and menu, one route -------------------------------------------------------

VOI = ValueOfInformation(margin=StandardErrors(k=0.0))


def _statement(belief: StatedBelief, actions: Sequence[Action], *, functionals: np.ndarray, name: str = "c",
               horizon: float | None = None, underway: tuple[Underway, ...] = (),
               target: PricedTarget = Priced(target=BestArm(), price=1e-12), stop: StopRule = VOI) -> Statement:
    return Statement(source=name, version=STATEMENT_VERSION, at=NOW, horizon=horizon, belief=belief,
                     functionals=functionals, target=target, stop=stop, actions=tuple(actions), underway=underway)


def _decomposed(models: Composition, *, outer: int = 200, inner: int = 50, blocks: int = 10) -> Decomposed:
    return Decomposed(models=models, outer=outer, inner=inner, blocks=blocks)


def _independent(sds: Sequence[float]) -> LinearGaussian:
    """Independent units, prior sd `sds[u]`, each with one potential measurement of noise sd 0.5, none taken."""
    n = len(sds)
    return LinearGaussian(prior_mean=np.zeros(n), prior_cov=np.diag(np.square(sds)), rows=np.eye(n),
                          values=np.full(n, np.nan), noise_cov=0.25 * np.eye(n), present=np.zeros(n, dtype=bool),
                          predecessor=np.full(n, -1))


def _measures(n: int, unit: int) -> np.ndarray:
    return np.arange(n) == unit


# ---- Decomposed: no behaviour change where there is nothing new to weigh --------------------------------------------

def _units(seed: int, n: int = 5) -> LinearGaussian:
    """n units with a correlated prior, each measured once and with a later forecast (nested in the first) to take."""
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(n, n)) / math.sqrt(n)
    prior = L @ L.T + 0.3 * np.eye(n)
    A = np.zeros((2 * n, 2 * n))
    for u in range(n):
        A[u, u] = A[u, n + u] = A[n + u, n + u] = 0.6
    values = np.concatenate([rng.normal(scale=0.3, size=n), np.full(n, np.nan)])
    return LinearGaussian(prior_mean=np.zeros(n), prior_cov=prior, rows=np.vstack([np.eye(n), np.eye(n)]),
                          values=values, noise_cov=A @ A.T, present=np.arange(2 * n) < n,
                          predecessor=np.concatenate([np.full(n, -1), np.arange(n)]))


def _one_card(cost: float) -> tuple[Shape, ...]:
    """The single shape of today's actions: a card, no run time (so nothing is waited for), at the action's cost."""
    return (Shape(label="only", cost=cost, launches=(Launch(where="n1", use=Use(amounts={"cards": 1.0},
                                                                                   runtime=0.0)),)),)


def _cards(n: float) -> Composition:
    return Composition(models={"gpu": FixedModel(owned=frozenset({"cards"}), capacity=Capacity(
        at=NOW, free={"n1": {"cards": n}}), prices={"cards": 0.0}, later={"n1": NOW})})


COSTS = (1.0, 1.5, 2.0, 1.2, 3.0)


def _anchor_statement(seed: int, target: PricedTarget) -> Statement:
    return _statement(_units(seed), [Action(label=f"u{u}", take=np.arange(10) == 5 + u, shapes=_one_card(COSTS[u]))
                                     for u in range(5)], functionals=np.eye(5), target=target)


@pytest.mark.parametrize(("seed", "capacity", "target"), [
    (0, 3, Priced(target=BestArm(), price=1e-12)),
    (1, 5, Priced(target=ThreeWay(margin=0.2), price=1e-12)),
    (2, 2, Priced(target=BestArm(), price=1e-12)),
    (3, 5, Priced(target=BestArm(), price=0.02)),                  # the stop is met before the capacity is full
])
def test_decomposed_picks_what_greedy_batch_picks(seed: int, capacity: int, target: PricedTarget) -> None:
    """One shape per action, zero prices, no delay and no horizon: the same picks, in the same order, at the same
    values, on the same random numbers (the no-behaviour-change anchor), valued from the statement's belief."""
    b = _units(seed)
    takes = [np.arange(10) == 5 + u for u in range(5)]
    old = greedy_batch(b, np.eye(5), target, [DecideAction(label=f"u{u}", take=takes[u], cost=COSTS[u])
                                               for u in range(5)], VOI, capacity=capacity,
                       rng=np.random.default_rng(seed + 10), outer=400, inner=60, blocks=10)
    st = _anchor_statement(seed, target)
    assert st.belief == b
    (plan,) = _decomposed(_cards(capacity), outer=400, inner=60, blocks=10).choose(
        [st], now=NOW, rng=np.random.default_rng(seed + 10))
    assert [c.action for c in plan.chosen] == [p.action.label for p in old]
    assert [c.value for c in plan.chosen] == [p.valuation.value for p in old]
    assert all(c.fits_now() for c in plan.chosen)
    if seed == 3:
        assert 0 < len(old) < capacity


def test_the_solver_reads_the_statement_s_belief_in_process_with_no_copy() -> None:
    b = _units(0)
    st = _statement(b, [Action(label="u0", take=np.arange(10) == 5, shapes=_one_card(1.0))], functionals=np.eye(5))
    assert st.belief is b


def test_a_statement_records_its_belief_and_menu_and_revives_to_the_same_picks() -> None:
    """Through strict JSON and back: the same statement, and the same picks at the same values."""
    st = _anchor_statement(0, Priced(target=BestArm(), price=1e-12))
    back = revive(json.loads(json.dumps(st.record(), allow_nan=False)))
    assert isinstance(back, Statement) and back == st and back.belief is not st.belief
    assert back.representation() == st.representation() == Representation(kind="dense", exact=True, settings={})
    solver = _decomposed(_cards(3))
    (here,) = solver.choose([st], now=NOW, rng=np.random.default_rng(5))
    (there,) = solver.choose([back], now=NOW, rng=np.random.default_rng(5))
    assert [(c.action, c.value) for c in there.chosen] == [(c.action, c.value) for c in here.chosen]
    assert len(here.chosen) == 3
    assert revive(json.loads(json.dumps(here.record(), allow_nan=False))) == here


def test_a_statement_is_checked_against_its_belief_where_it_is_made() -> None:
    b = _independent([1.0, 1.0])
    with pytest.raises(ValueError, match="mask"):
        _statement(b, [Action(label="a", take=np.ones(3, dtype=bool), shapes=_one_card(1.0))], functionals=np.eye(2))
    with pytest.raises(ValueError, match="labelled once"):
        _statement(b, [Action(label="a", take=_measures(2, 0), shapes=_one_card(1.0)),
                       Action(label="a", take=_measures(2, 1), shapes=_one_card(1.0))], functionals=np.eye(2))
    with pytest.raises(ValueError, match="shape"):
        Action(label="a", take=_measures(2, 0), shapes=())


def test_a_solver_refuses_a_statement_of_another_version() -> None:
    st = _statement(_independent([1.0, 1.0]), [Action(label="a", take=_measures(2, 0), shapes=_one_card(1.0))],
                    functionals=np.eye(2))
    old = Statement(source="old", version=STATEMENT_VERSION + 1, at=NOW, horizon=None, belief=st.belief,
                    functionals=st.functionals, target=st.target, stop=st.stop, actions=st.actions, underway=())
    with pytest.raises(ValueError, match="version"):
        _decomposed(_cards(1)).choose([old], now=NOW, rng=np.random.default_rng(0))


# ---- one model, several representations: the solver cannot tell them apart ------------------------------------------

def _joint_predictive(fac: FactoredGaussian, functionals: np.ndarray) -> tuple[LinearGaussian, np.ndarray]:
    """The same model held as the dense joint predictive the spec first named, and the decisions' rows over it: its
    units are the m candidates' measurements and the q decisions' functionals, one (m + q) x (m + q) covariance, and a
    candidate taken is its unit read exactly. Built from a belief with nothing taken."""
    assert not fac.present.any()
    m, q = len(fac.loadings), len(functionals)
    W = np.vstack([fac.loadings, functionals])
    cov = W @ fac.cov @ W.T
    cov[:m, :m] += np.diag(fac.noise)
    return LinearGaussian(prior_mean=W @ fac.mean, prior_cov=(cov + cov.T) / 2, rows=np.eye(m, m + q),
                          values=np.full(m, np.nan), noise_cov=np.zeros((m, m)), present=np.zeros(m, dtype=bool),
                          predecessor=np.full(m, -1)), np.eye(q, m + q, k=m)


def test_dense_and_factored_representations_of_one_model_value_and_pick_alike() -> None:
    """A linear-Gaussian model held three ways (dense over its latents, factored, and the dense joint predictive of
    its candidates and decisions): the same values to float tolerance, and the same picks, with a job underway that
    lands before the slower shapes arrive, so the redundancy conditioning is exercised too."""
    dense = _latent_model(7, p=6, m=12, taken=4)
    fac = _factored(dense)
    F = np.random.default_rng(8).normal(size=(3, 6))
    fresh = FactoredGaussian(mean=fac.mean, cov=fac.cov, loadings=fac.loadings, noise=fac.noise,
                             present=np.zeros(12, dtype=bool))
    joint, G = _joint_predictive(fresh, F)
    slow = Shape(label="slow", cost=1.0, launches=(Launch(where="n1", use=Use(amounts={"cards": 1.0},
                                                                               runtime=10.0)),))

    def stated(belief: StatedBelief, functionals: np.ndarray) -> Statement:
        actions = [Action(label=f"c{j}", take=_measures(12, j), shapes=(*_one_card(1.0 + 0.1 * j), slow))
                   for j in range(5, 12)]
        return _statement(belief, actions, functionals=functionals,
                          underway=(Underway(label="u", take=_measures(12, 4), finish=NOW + 5.0),))

    solver = _decomposed(_cards(4))
    plans = [solver.choose([stated(b, f)], now=NOW, rng=np.random.default_rng(9))[0]
             for b, f in ((dense, F), (fac, F), (joint, G))]
    assert [st.statement.representation().kind for st in plans] == ["dense", "factored", "dense"]
    picks = [[(c.action, c.shape.label) for c in plan.chosen] for plan in plans]
    assert picks[0] == picks[1] == picks[2] and len(picks[0]) == 4
    # Float tolerance through a square root: a shift of rank k has p - k eigenvalues that are zero exactly and about
    # eps in floating point, each read through its square root (`psd_root`), so the draws agree to about sqrt(eps).
    values = [[v.value for ap in plan.appraisals for v in ap.valued] for plan in plans]
    np.testing.assert_allclose(values[1], values[0], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(values[2], values[0], rtol=1e-6, atol=1e-8)
    assert len({v for v in values[0]}) > 7                       # the shapes' delays are valued apart


# ---- the value of time ---------------------------------------------------------------------------------------------
# The builder's case: one job, the same result as 1 CPU for 18 or 8 CPUs for 6, priced per CPU per unit of time.
# Units A and R are correlated, U is independent of both; the source decides on A and R.

CPU_PRICE = 0.01


def _three() -> LinearGaussian:
    prior = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
    noise = np.diag([1.0, 1.0, 1.0, 0.04, 0.04, 0.04])
    return LinearGaussian(prior_mean=np.zeros(3), prior_cov=prior, rows=np.vstack([np.eye(3), np.eye(3)]),
                          values=np.array([0.1, -0.1, 0.05, np.nan, np.nan, np.nan]), noise_cov=noise,
                          present=np.arange(6) < 3, predecessor=np.array([-1, -1, -1, 0, 1, 2]))


def _take(unit: int) -> np.ndarray:
    return np.arange(6) == 3 + unit


BUILDER = (Shape(label="1cpu", cost=1.0, launches=(Launch(where="n1", use=Use(amounts={"cpus": 1.0}, runtime=18.0)),)),
           Shape(label="8cpu", cost=1.0, launches=(Launch(where="n1", use=Use(amounts={"cpus": 8.0}, runtime=6.0)),)))


def _cpus() -> Composition:
    return Composition(models={"cpu": FixedModel(owned=frozenset({"cpus"}), capacity=Capacity(
        at=NOW, free={"n1": {"cpus": 8.0}}), prices={"cpus": CPU_PRICE}, later={"n1": NOW})})


def _builder(*, underway: tuple[Underway, ...], horizon: float | None, price: float = 1e-12,
             shapes: tuple[Shape, ...] = BUILDER) -> Statement:
    return _statement(_three(), [Action(label="A", take=_take(0), shapes=shapes)], functionals=np.eye(3)[:2],
                      target=Priced(target=ThreeWay(margin=0.3), price=price), underway=underway, horizon=horizon)


def _builder_round(*, underway: tuple[Underway, ...], horizon: float | None, price: float = 1e-12) -> Plan:
    (plan,) = _decomposed(_cpus(), outer=2000, inner=200, blocks=20).choose(
        [_builder(underway=underway, horizon=horizon, price=price)], now=NOW, rng=np.random.default_rng(1))
    return plan


def _values(plan: Plan) -> dict[str, float]:
    return {v.shape: v.value for v in plan.appraisals[0].valued}


def test_equivalent_shapes_whose_delays_tie_go_to_the_cheaper() -> None:
    """Nothing the source is waiting on lands between the two arrivals, so both are worth the same, and the cheaper
    (1 CPU for 18: 1.18 against 1.48) is chosen."""
    plan = _builder_round(underway=(), horizon=None)
    assert _values(plan)["1cpu"] == _values(plan)["8cpu"]
    assert [(c.action, c.shape.label) for c in plan.chosen] == [("A", "1cpu")]
    assert plan.chosen[0].cost == pytest.approx(1.0 + CPU_PRICE * 18.0)


def test_a_related_job_landing_first_makes_the_later_shape_worth_less() -> None:
    """R's job lands at +10: the 8-CPU shape (arriving at +6) is valued on the belief now, the 1-CPU shape (+18) on the
    belief with R measured at its predictive mean, which has already answered most of the question (redundancy), so
    the dearer, earlier shape is chosen."""
    plan = _builder_round(underway=(Underway(label="R", take=_take(1), finish=NOW + 10.0),), horizon=None)
    v = _values(plan)
    assert v["1cpu"] < 0.5 * v["8cpu"]
    assert [c.shape.label for c in plan.chosen] == ["8cpu"]
    alone = _values(_builder_round(underway=(), horizon=None))
    assert v["8cpu"] == pytest.approx(alone["8cpu"], abs=1e-12)            # R lands after it: no effect


def test_an_unrelated_job_landing_first_costs_nothing() -> None:
    """U is independent of what the source decides on, so waiting past it loses nothing: the values tie and the
    cheaper shape is chosen."""
    plan = _builder_round(underway=(Underway(label="U", take=_take(2), finish=NOW + 10.0),), horizon=None)
    v = _values(plan)
    assert v["1cpu"] == pytest.approx(v["8cpu"], abs=1e-12)
    assert [c.shape.label for c in plan.chosen] == ["1cpu"]


def test_a_horizon_zeroes_the_value_of_what_arrives_past_it() -> None:
    plan = _builder_round(underway=(), horizon=NOW + 12.0)
    v = _values(plan)
    assert v["1cpu"] == 0.0 and v["8cpu"] > 0.0
    assert [c.shape.label for c in plan.chosen] == ["8cpu"]
    late = _builder_round(underway=(), horizon=NOW + 5.0, price=1e-3)
    assert _values(late) == {"1cpu": 0.0, "8cpu": 0.0} and late.stopped and late.chosen == ()


def test_a_shape_that_cannot_start_now_is_an_option_scored_at_its_expected_start() -> None:
    """The node is full now and frees at +30: the 8-CPU shape waits for it (arriving at +36), the 1-CPU shape fits now
    (arriving at +18). Both are scored at their own arrival; one chosen to wait is not launched (`fits_now`)."""
    full = Composition(models={"cpu": FixedModel(owned=frozenset({"cpus"}), capacity=Capacity(
        at=NOW, free={"n1": {"cpus": 4.0}}), prices={"cpus": CPU_PRICE}, later={"n1": NOW + 30.0})})
    (plan,) = _decomposed(full).choose([_builder(underway=(), horizon=NOW + 20.0)], now=NOW,
                                       rng=np.random.default_rng(1))
    assert {o.shape: o.arrival for o in plan.appraisals[0].valued} == {"1cpu": NOW + 18.0, "8cpu": NOW + 36.0}
    assert _values(plan)["8cpu"] == 0.0 and _values(plan)["1cpu"] > 0.0
    assert [(c.shape.label, c.fits_now()) for c in plan.chosen] == [("1cpu", True)]
    (plan,) = _decomposed(full).choose([_builder(underway=(), horizon=None, shapes=BUILDER[1:])], now=NOW,
                                       rng=np.random.default_rng(1))
    assert [(c.shape.label, c.fits_now(), c.start) for c in plan.chosen] == [("8cpu", False, NOW + 30.0)]


# ---- the launch check, and what it records ---------------------------------------------------------------------------

def _card_statement(name: str, sds: Sequence[float], labels: Sequence[str]) -> Statement:
    """Independent units, one action per unit measuring it, each on one card; the first unit most uncertain."""
    return _statement(_independent(sds), [Action(label=x, take=_measures(len(sds), u), shapes=_one_card(1.0))
                                          for u, x in enumerate(labels)], functionals=np.eye(len(sds)), name=name)


def test_a_launch_is_refused_after_a_fitting_quote_only_when_capacity_changed_between() -> None:
    """The quote is the read and admission at launch the commit, one rule evaluated twice: against the models as
    quoted every chosen job launches; after the node lost a card, the second is refused, and the refusal names the
    model, the round it was quoted in and the moment it was refused."""
    models = _cards(2)
    (plan,) = _decomposed(models).choose([_card_statement("c", [2.0, 1.0], ["a", "b"])], now=NOW,
                                         rng=np.random.default_rng(0))
    assert [c.action for c in plan.chosen] == ["a", "b"]
    same = admit([plan], models=models, at=NOW + 1.0)
    assert [c.action for c in same.launched] == ["a", "b"] and same.refused == ()
    moved = admit([plan], models=_cards(1), at=NOW + 1.0)
    assert [c.action for c in moved.launched] == ["a"]
    assert moved.refused == (Refusal(source="c", action="b", shape="only", quoted_at=NOW, refused_at=NOW + 1.0,
                                     models=("gpu",)),)
    assert refusal_rate([same, moved]) == pytest.approx(1 / 4)
    assert revive(moved.record()) == moved


def test_two_deciders_on_one_snapshot_can_choose_the_last_card_and_the_launch_check_serialises_them() -> None:
    """Under `Decomposed` each source solves against the same quotes, so both may choose the one free card; each was
    right about what it saw, and admission launches one and records the other's refusal: an observation, not an
    error."""
    models = _cards(1)
    plans = _decomposed(models).choose([_card_statement("c1", [1.0, 1.0], ["a"]),
                                        _card_statement("c2", [1.0, 1.0], ["b"])], now=NOW,
                                       rng=np.random.default_rng(0))
    assert [[c.action for c in p.chosen] for p in plans] == [["a"], ["b"]]
    adm = admit(plans, models=models, at=NOW)
    assert [c.source for c in adm.launched] == ["c1"] and [r.source for r in adm.refused] == ["c2"]


def test_a_job_chosen_to_wait_is_neither_launched_nor_refused() -> None:
    full = Composition(models={"cpu": FixedModel(owned=frozenset({"cpus"}), capacity=Capacity(
        at=NOW, free={"n1": {"cpus": 4.0}}), prices={"cpus": 0.0}, later={"n1": NOW + 30.0})})
    (plan,) = _decomposed(full).choose([_builder(underway=(), horizon=None, shapes=BUILDER[1:])], now=NOW,
                                       rng=np.random.default_rng(1))
    adm = admit([plan], models=full, at=NOW)
    assert len(plan.chosen) == 1 and adm.launched == () and adm.refused == ()
    assert refusal_rate([adm]) is None                                    # nothing was launched: nothing to read


def test_each_quoted_start_is_recorded_beside_the_actual_start() -> None:
    """One record per launch and model, so a model whose forecasts are wrong is read apart from the others."""
    models = Composition(models={"gpu": _gpu(cards=0, cpus=8, later=NOW + 50.0), "disk": _disk(gb=10)})
    (plan,) = _decomposed(models).choose([_statement(_independent([1.0, 1.0]), [Action(
        label="a", take=_measures(2, 0), shapes=(_shape("s", gb=1.0),))], functionals=np.eye(2))], now=NOW,
                                         rng=np.random.default_rng(0))
    (c,) = plan.chosen
    assert not c.fits_now() and c.start == NOW + 50.0
    records = forecasts(c, quoted_at=plan.statement.at, actual=NOW + 65.0)
    assert {(r.model, r.where, r.quoted, r.actual) for r in records} == {("gpu", "n1", NOW + 50.0, NOW + 65.0),
                                                                        ("disk", "store", NOW, NOW + 65.0)}
    assert start_errors(records) == {"disk": (65.0,), "gpu": (15.0,)}
    assert all(revive(r.record()) == r for r in records)
