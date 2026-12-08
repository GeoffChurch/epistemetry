"""One scheduling problem (`epistemetry.design.schedule`): the problem's types, the resource models' composition rule,
the statement (a source's belief and menu, one route), and the `Decomposed` Strategy."""
from __future__ import annotations

import json
import math
from collections.abc import Sequence

import numpy as np
import pytest

from epistemetry.design.decide import (Action as DecideAction, BestArm, Priced, PricedTarget, StandardErrors,
                                       StopRule, ThreeWay, ValueOfInformation, greedy_batch, replicated,
                                       value)
from epistemetry.design.schedule import (STATEMENT_VERSION, Action, Capacity, Composition, Decomposed, FixedModel,
                                         Launch, Plan, Quote, Refusal, StatedBelief, Statement, Underway, Use, admit,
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


def _launches(*, cards: float = 1.0, cpus: float = 1.0, runtime: float = 10.0, gb: float | None = None,
              ) -> tuple[Launch, ...]:
    """One job on a card and CPUs of node n1, and with `gb` a second holding disk on the store."""
    launches = [Launch(where="n1", use=Use(amounts={"cards": cards, "cpus": cpus}, runtime=runtime))]
    if gb is not None:
        launches.append(Launch(where="store", use=Use(amounts={"gb_disk": gb}, runtime=runtime)))
    return tuple(launches)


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


def test_a_use_and_an_action_are_checked_where_they_are_made() -> None:
    with pytest.raises(ValueError, match="runtime"):
        Use(amounts={"cards": 1}, runtime=-1.0)
    with pytest.raises(ValueError, match="amount"):
        Use(amounts={"cards": -1}, runtime=1.0)
    with pytest.raises(ValueError, match="cost"):
        Action(label="a", take=np.ones(1, dtype=bool), cost=0.0, launches=_launches())
    with pytest.raises(ValueError, match="launch"):
        Action(label="a", take=np.ones(1, dtype=bool), cost=1.0, launches=())


# ---- the composition rule ------------------------------------------------------------------------------------------

def test_prices_add_every_model_must_fit_and_the_start_is_the_latest() -> None:
    models = Composition(models={"gpu": _gpu(cards=1, cpus=8, card_price=0.5), "disk": _disk(gb=10, gb_price=0.1)})
    q = models.quote(_launches(gb=4.0, runtime=6.0), now=NOW)
    assert q.price == pytest.approx(0.5 * 6.0 + 0.1 * 4.0 * 6.0)
    assert q.fits and q.start == NOW and q.arrival == NOW + 6.0
    assert q.quotes == ({"gpu": Quote(fits=True, price=3.0, start=NOW)},
                        {"disk": Quote(fits=True, price=0.1 * 4.0 * 6.0, start=NOW)})
    full = models.quote(_launches(gb=40.0, runtime=6.0), now=NOW)                 # the disk refuses
    assert not full.fits and full.start == NOW + 80.0 and full.arrival == NOW + 86.0
    assert models.fits(_launches(gb=4.0)) and not models.fits(_launches(gb=40.0))
    assert models.refusing(_launches(gb=40.0) + _launches()) == ("disk", "gpu")


def test_a_start_is_never_before_now() -> None:
    """A model's snapshot is read before the round: a fitting quote's start is the snapshot's moment, and a job
    cannot start in the past."""
    models = Composition(models={"gpu": _gpu(cards=1, cpus=8, at=NOW - 30.0)})
    assert models.quote(_launches(runtime=6.0), now=NOW).start == NOW


def test_two_models_owning_one_resource_are_refused_when_composed() -> None:
    with pytest.raises(ValueError, match=r"cpus.*(gpu.*other|other.*gpu)"):
        Composition(models={"gpu": _gpu(cards=1, cpus=8), "other": FixedModel(
            owned=frozenset({"cpus"}), capacity=Capacity(at=NOW, free={"n1": {"cpus": 4}}), prices={"cpus": 0.0},
            later={"n1": NOW})})


def test_a_resource_no_model_owns_is_refused() -> None:
    models = Composition(models={"gpu": _gpu(cards=1, cpus=8)})
    with pytest.raises(ValueError, match="gb_disk"):
        models.quote(_launches(gb=1.0), now=NOW)
    with pytest.raises(ValueError, match="gb_disk"):
        models.fits(_launches(gb=1.0))


def test_the_problem_s_records_revive() -> None:
    for x in (*_launches(gb=2.0), Quote(fits=True, price=0.0, start=NOW), _gpu(cards=1, cpus=8),
              Capacity(at=NOW, free={"n1": {"cards": 1.0}})):
        assert revive(x.record()) == x


# ---- the statement: the source's belief and menu, one route -------------------------------------------------------

VOI = ValueOfInformation(margin=StandardErrors(k=0.0))


def _statement(belief: StatedBelief, actions: Sequence[Action], *, functionals: np.ndarray, name: str = "c",
               horizon: float | None = None, underway: tuple[Underway, ...] = (),
               target: PricedTarget = Priced(target=BestArm(), price=1e-12), stop: StopRule = VOI) -> Statement:
    return Statement(source=name, version=STATEMENT_VERSION, at=NOW, horizon=horizon, belief=belief,
                     functionals=functionals, target=target, stop=stop, actions=tuple(actions), underway=underway)


def _decomposed(models: Composition, *, outer: int = 20, inner: int = 50, replicates: int = 10) -> Decomposed:
    return Decomposed(models=models, outer=outer, inner=inner, replicates=replicates, stop_draws=4 * inner)


def _independent(sds: Sequence[float]) -> LinearGaussian:
    """Independent units, prior sd `sds[u]`, each with one potential measurement of noise sd 0.5, none taken."""
    n = len(sds)
    return LinearGaussian(prior_mean=np.zeros(n), prior_cov=np.diag(np.square(sds)), rows=np.eye(n),
                          values=np.full(n, np.nan), noise_cov=0.25 * np.eye(n), present=np.zeros(n, dtype=bool),
                          predecessor=np.full(n, -1))


def _measures(n: int, unit: int) -> np.ndarray:
    return np.arange(n) == unit


# ---- Decomposed: no behavior change where there is nothing new to weigh --------------------------------------------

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


ONE_CARD = (Launch(where="n1", use=Use(amounts={"cards": 1.0}, runtime=0.0)),)
"""What today's actions launch: one job on a card, no run time (so nothing is waited for)."""


def _on_a_card(label: str, take: np.ndarray, cost: float) -> Action:
    return Action(label=label, take=take, cost=cost, launches=ONE_CARD)


def _cards(n: float) -> Composition:
    return Composition(models={"gpu": FixedModel(owned=frozenset({"cards"}), capacity=Capacity(
        at=NOW, free={"n1": {"cards": n}}), prices={"cards": 0.0}, later={"n1": NOW})})


COSTS = (1.0, 1.5, 2.0, 1.2, 3.0)


def _anchor_statement(seed: int, target: PricedTarget) -> Statement:
    return _statement(_units(seed), [_on_a_card(f"u{u}", np.arange(10) == 5 + u, COSTS[u]) for u in range(5)],
                      functionals=np.eye(5), target=target)


@pytest.mark.parametrize(("seed", "capacity", "target"), [
    (0, 3, Priced(target=BestArm(), price=1e-12)),
    (1, 5, Priced(target=ThreeWay(margin=0.2), price=1e-12)),
    (2, 2, Priced(target=BestArm(), price=1e-12)),
    (3, 5, Priced(target=BestArm(), price=0.02)),                  # the stop is met before the capacity is full
])
def test_decomposed_picks_what_greedy_batch_picks(seed: int, capacity: int, target: PricedTarget) -> None:
    """One action per job, zero prices, no delay and no horizon: the same picks, in the same order, at the same
    values, on the same random numbers (the no-behavior-change anchor), valued from the statement's belief."""
    b = _units(seed)
    takes = [np.arange(10) == 5 + u for u in range(5)]
    old = greedy_batch(b, np.eye(5), target, [DecideAction(label=f"u{u}", take=takes[u], cost=COSTS[u])
                                               for u in range(5)], VOI, draws=b.draw(np.eye(5), np.random.default_rng(seed + 20), draws=60),
                       capacity=capacity,
                       rng=np.random.default_rng(seed + 10), outer=40, inner=60, replicates=10)
    st = _anchor_statement(seed, target)
    assert st.belief == b
    (plan,) = _decomposed(_cards(capacity), outer=40, inner=60, replicates=10).choose(
        [st], now=NOW, rng=np.random.default_rng(seed + 10))
    assert [c.action for c in plan.chosen] == [p.action.label for p in old]
    assert [c.value for c in plan.chosen] == [p.valuation.value for p in old]
    assert all(c.fits_now() for c in plan.chosen)
    if seed == 3:
        assert 0 < len(old) < capacity


def test_the_solver_reads_the_statement_s_belief_in_process_with_no_copy() -> None:
    b = _units(0)
    st = _statement(b, [_on_a_card("u0", np.arange(10) == 5, 1.0)], functionals=np.eye(5))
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
        _statement(b, [_on_a_card("a", np.ones(3, dtype=bool), 1.0)], functionals=np.eye(2))
    with pytest.raises(ValueError, match="labeled once"):
        _statement(b, [_on_a_card("a", _measures(2, 0), 1.0), _on_a_card("a", _measures(2, 1), 1.0)],
                   functionals=np.eye(2))


def test_a_solver_refuses_a_statement_of_another_version() -> None:
    st = _statement(_independent([1.0, 1.0]), [_on_a_card("a", _measures(2, 0), 1.0)], functionals=np.eye(2))
    old = Statement(source="old", version=STATEMENT_VERSION + 1, at=NOW, horizon=None, belief=st.belief,
                    functionals=st.functionals, target=st.target, stop=st.stop, actions=st.actions, underway=())
    with pytest.raises(ValueError, match="version"):
        _decomposed(_cards(1)).choose([old], now=NOW, rng=np.random.default_rng(0))


# ---- one model, several representations: the solver cannot tell them apart ------------------------------------------

def _joint_predictive(fac: FactoredGaussian, functionals: np.ndarray) -> tuple[LinearGaussian, np.ndarray]:
    """The same model held as the dense joint predictive, and the decisions' rows over it: its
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
    lands before the slower alternatives arrive, so the redundancy conditioning is exercised too. Each candidate is
    offered two ways, at once on a card or later and cheaper, two actions naming one measurement (the exact case)."""
    dense = _latent_model(7, p=6, m=12, taken=4)
    fac = _factored(dense)
    F = np.random.default_rng(8).normal(size=(3, 6))
    fresh = FactoredGaussian(mean=fac.mean, cov=fac.cov, loadings=fac.loadings, noise=fac.noise,
                             present=np.zeros(12, dtype=bool))
    joint, G = _joint_predictive(fresh, F)
    slow = (Launch(where="n1", use=Use(amounts={"cards": 1.0}, runtime=10.0)),)

    def stated(belief: StatedBelief, functionals: np.ndarray) -> Statement:
        actions = [a for j in range(5, 12) for a in (
            _on_a_card(f"c{j}", _measures(12, j), 1.0 + 0.1 * j),
            Action(label=f"c{j}/slow", take=_measures(12, j), cost=1.0, launches=slow))]
        return _statement(belief, actions, functionals=functionals,
                          underway=(Underway(label="u", take=_measures(12, 4), finish=NOW + 5.0),))

    solver = _decomposed(_cards(4))
    plans = [solver.choose([stated(b, f)], now=NOW, rng=np.random.default_rng(9))[0]
             for b, f in ((dense, F), (fac, F), (joint, G))]
    assert [st.statement.representation().kind for st in plans] == ["dense", "factored", "dense"]
    picks = [[c.action for c in plan.chosen] for plan in plans]
    assert picks[0] == picks[1] == picks[2] and len(picks[0]) == 4
    # Float tolerance through a square root: a shift of rank k has p - k eigenvalues that are zero exactly and about
    # eps in floating point, each read through its square root (`psd_root`), so the draws agree to about sqrt(eps).
    values = [[v.value for ap in plan.appraisals for v in ap.valued] for plan in plans]
    np.testing.assert_allclose(values[1], values[0], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(values[2], values[0], rtol=1e-6, atol=1e-8)
    assert len({v for v in values[0]}) > 7                       # the alternatives' delays are valued apart


# ---- the value of time ---------------------------------------------------------------------------------------------
# The builder's case: one job, the same result as 1 CPU for 18 or 8 CPUs for 6, priced per CPU per unit of time. Its
# alternatives are proven byte-exact, so they are two actions naming one measurement (the exact case, below).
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


BUILDER = {"1cpu": (Launch(where="n1", use=Use(amounts={"cpus": 1.0}, runtime=18.0)),),
           "8cpu": (Launch(where="n1", use=Use(amounts={"cpus": 8.0}, runtime=6.0)),)}


def _cpus() -> Composition:
    return Composition(models={"cpu": FixedModel(owned=frozenset({"cpus"}), capacity=Capacity(
        at=NOW, free={"n1": {"cpus": 8.0}}), prices={"cpus": CPU_PRICE}, later={"n1": NOW})})


def _builder(*, underway: tuple[Underway, ...], horizon: float | None, price: float = 1e-12,
             alternatives: Sequence[str] = ("1cpu", "8cpu")) -> Statement:
    return _statement(_three(), [Action(label=x, take=_take(0), cost=1.0, launches=BUILDER[x]) for x in alternatives],
                      functionals=np.eye(3)[:2], target=Priced(target=ThreeWay(margin=0.3), price=price),
                      underway=underway, horizon=horizon)


def _builder_round(*, underway: tuple[Underway, ...], horizon: float | None, price: float = 1e-12) -> Plan:
    (plan,) = _decomposed(_cpus(), outer=100, inner=200, replicates=20).choose(
        [_builder(underway=underway, horizon=horizon, price=price)], now=NOW, rng=np.random.default_rng(1))
    return plan


def _values(plan: Plan) -> dict[str, float]:
    return {v.action: v.value for v in plan.appraisals[0].valued}


def test_equivalent_actions_whose_delays_tie_go_to_the_cheaper() -> None:
    """Nothing the source is waiting on lands between the two arrivals, so both are worth the same, and the cheaper
    (1 CPU for 18: 1.18 against 1.48) is chosen."""
    plan = _builder_round(underway=(), horizon=None)
    assert _values(plan)["1cpu"] == _values(plan)["8cpu"]
    assert [c.action for c in plan.chosen] == ["1cpu"]
    assert plan.chosen[0].cost == pytest.approx(1.0 + CPU_PRICE * 18.0)


def test_a_related_job_landing_first_makes_the_later_alternative_worth_less() -> None:
    """R's job lands at +10: the 8-CPU action (arriving at +6) is valued on the belief now, the 1-CPU action (+18) on
    the belief with R measured at its predictive mean, which has already answered most of the question (redundancy),
    so the dearer, earlier action is chosen."""
    plan = _builder_round(underway=(Underway(label="R", take=_take(1), finish=NOW + 10.0),), horizon=None)
    v = _values(plan)
    assert v["1cpu"] < 0.5 * v["8cpu"]
    assert [c.action for c in plan.chosen] == ["8cpu"]
    alone = _values(_builder_round(underway=(), horizon=None))
    assert v["8cpu"] == pytest.approx(alone["8cpu"], abs=1e-12)            # R lands after it: no effect


def test_an_unrelated_job_landing_first_costs_nothing() -> None:
    """U is independent of what the source decides on, so waiting past it loses nothing: the values tie and the
    cheaper action is chosen."""
    plan = _builder_round(underway=(Underway(label="U", take=_take(2), finish=NOW + 10.0),), horizon=None)
    v = _values(plan)
    assert v["1cpu"] == pytest.approx(v["8cpu"], abs=1e-12)
    assert [c.action for c in plan.chosen] == ["1cpu"]


def test_a_horizon_zeroes_the_value_of_what_arrives_past_it() -> None:
    plan = _builder_round(underway=(), horizon=NOW + 12.0)
    v = _values(plan)
    assert v["1cpu"] == 0.0 and v["8cpu"] > 0.0
    assert [c.action for c in plan.chosen] == ["8cpu"]
    late = _builder_round(underway=(), horizon=NOW + 5.0, price=1e-3)
    assert _values(late) == {"1cpu": 0.0, "8cpu": 0.0} and late.stopped and late.chosen == ()


def test_an_action_that_cannot_start_now_is_an_option_scored_at_its_expected_start() -> None:
    """The node is full now and frees at +30: the 8-CPU action waits for it (arriving at +36), the 1-CPU action fits
    now (arriving at +18). Both are scored at their own arrival; one chosen to wait is not launched (`fits_now`)."""
    full = Composition(models={"cpu": FixedModel(owned=frozenset({"cpus"}), capacity=Capacity(
        at=NOW, free={"n1": {"cpus": 4.0}}), prices={"cpus": CPU_PRICE}, later={"n1": NOW + 30.0})})
    (plan,) = _decomposed(full).choose([_builder(underway=(), horizon=NOW + 20.0)], now=NOW,
                                       rng=np.random.default_rng(1))
    assert {o.action: o.arrival for o in plan.appraisals[0].valued} == {"1cpu": NOW + 18.0, "8cpu": NOW + 36.0}
    assert _values(plan)["8cpu"] == 0.0 and _values(plan)["1cpu"] > 0.0
    assert [(c.action, c.fits_now()) for c in plan.chosen] == [("1cpu", True)]
    (plan,) = _decomposed(full).choose([_builder(underway=(), horizon=None, alternatives=("8cpu",))], now=NOW,
                                       rng=np.random.default_rng(1))
    assert [(c.action, c.fits_now(), c.start) for c in plan.chosen] == [("8cpu", False, NOW + 30.0)]


# ---- alternatives of one run: the equivalence is the belief's, and soft ---------------------------------------------
# Two arms, whose comparison is the decision, and two seeds. A run of arm a at seed s measures mu_a + d_s + r_as: d_s
# the seed's line draw, shared by every arm's run at that seed, and r_as the run's own residual, shared only by
# alternatives of that run. Each candidate adds only its own deviation, of variance tau^2 (its `noise`). Run (0, 0) is
# offered two ways, "x" and "y" (two card models, say); the other runs one way each.

RUNS = ((0, 0), (0, 1), (1, 0), (1, 1))
CANDIDATES = (("x", (0, 0)), ("y", (0, 0)), ("r01", (0, 1)), ("r10", (1, 0)), ("r11", (1, 1)))
TAU = 0.1                                       # 10% of the residual's sd: a variance ratio of 1e-2


def _runs(*, tau: float, shared: bool) -> FactoredGaussian:
    """The latents mu_0, mu_1, d_0, d_1 and, with `shared`, each run's residual (the rule: a shared error is a latent).
    Without it each candidate's residual is its own independent noise, the error the rule forbids, under which the two
    alternatives of run (0, 0) are as two runs."""
    p = 4 + (len(RUNS) if shared else 0)
    loadings = np.zeros((len(CANDIDATES), p))
    for j, (_, (a, s)) in enumerate(CANDIDATES):
        loadings[j, a] = loadings[j, 2 + s] = 1.0
        if shared:
            loadings[j, 4 + RUNS.index((a, s))] = 1.0
    return FactoredGaussian(mean=np.zeros(p), cov=np.diag([1.0, 1.0, 0.25, 0.25] + [1.0] * (p - 4)),
                            loadings=loadings, noise=np.full(len(CANDIDATES), tau ** 2 + (0.0 if shared else 1.0)),
                            present=np.zeros(len(CANDIDATES), dtype=bool))


def _candidate(label: str) -> np.ndarray:
    return _measures(len(CANDIDATES), [x for x, _ in CANDIDATES].index(label))


def _runs_statement(belief: FactoredGaussian, labels: Sequence[str]) -> Statement:
    return _statement(belief, [_on_a_card(x, _candidate(x), 1.0) for x in labels],
                      functionals=np.eye(len(belief.mean))[:2])


def test_a_second_alternative_of_a_run_is_not_taken_while_better_work_exists() -> None:
    """Room for four jobs, and four distinct runs on offer: the solver takes one alternative of run (0, 0) and the
    three other runs. Once one alternative is chosen, the other is worth less than any other run at every step, and a
    small fraction of the best."""
    (plan,) = _decomposed(_cards(4)).choose([_runs_statement(_runs(tau=TAU, shared=True),
                                                             [x for x, _ in CANDIDATES])],
                                            now=NOW, rng=np.random.default_rng(0))
    chosen = [c.action for c in plan.chosen]
    assert len(chosen) == 4 and len({"x", "y"} & set(chosen)) == 1
    (first,) = {"x", "y"} & set(chosen)
    (second,) = {"x", "y"} - {first}
    later = plan.appraisals[chosen.index(first) + 1:]
    assert later
    for ap in later:
        v = {x.action: x.value for x in ap.valued}
        others = [w for a, w in v.items() if a != second]
        assert v[second] < min(others) and v[second] < 0.2 * max(others)


def test_with_nothing_else_worth_taking_the_second_alternative_is_taken() -> None:
    """The equivalence is soft: offered only the two alternatives, the solver takes both, the second for a small but
    positive value (tau > 0: it does tell the run's residual from the first's deviation), so the solver rediscovers
    the equivalence at the bottom of the barrel. The draws are many because the value is small."""
    (plan,) = _decomposed(_cards(2), outer=100, inner=2000, replicates=20).choose(
        [_runs_statement(_runs(tau=TAU, shared=True), ["x", "y"])], now=NOW, rng=np.random.default_rng(0))
    assert [c.action for c in plan.chosen] == ["x", "y"]
    first, second = plan.chosen
    assert 0.0 < second.value < 0.05 * first.value


def test_a_shared_residual_held_as_independent_noise_makes_a_second_alternative_look_like_a_fresh_seed() -> None:
    """Why a shared error must be a latent: after "x" is believed, "y" is worth a small fraction of arm 0's run at the
    other seed when the run's residual is a latent, and over half of it when the residual is each candidate's own
    noise, as if "y" were a fresh run."""
    def after_x(shared: bool) -> dict[str, float]:
        b = _runs(tau=TAU, shared=shared).believe(_candidate("x"))
        F = np.eye(len(b.mean))[:2]
        return {x: value(BestArm(), replicated(b.revise(_candidate(x), F), np.random.default_rng(3), outer=40,
                                               inner=60, replicates=10)).value for x in ("y", "r01")}
    latent, independent = after_x(True), after_x(False)
    assert latent["y"] < 0.05 * latent["r01"]
    assert independent["y"] > 0.5 * independent["r01"]


def test_two_actions_naming_one_measurement_are_the_exact_case() -> None:
    """tau = 0, which only a typed guarantee licenses, is one measurement both actions name (one take), never two
    candidates with no deviation: once one is believed the other measures nothing new and is not offered, however
    much room is free."""
    st = _statement(_runs(tau=TAU, shared=True), [_on_a_card("x", _candidate("x"), 1.0),
                                                  _on_a_card("x'", _candidate("x"), 1.0)], functionals=np.eye(8)[:2])
    (plan,) = _decomposed(_cards(2)).choose([st], now=NOW, rng=np.random.default_rng(0))
    assert [c.action for c in plan.chosen] == ["x"]
    assert plan.appraisals[-1].valued == ()


# ---- the launch check, and what it records ---------------------------------------------------------------------------

def _card_statement(name: str, sds: Sequence[float], labels: Sequence[str]) -> Statement:
    """Independent units, one action per unit measuring it, each on one card; the first unit most uncertain."""
    return _statement(_independent(sds), [_on_a_card(x, _measures(len(sds), u), 1.0) for u, x in enumerate(labels)],
                      functionals=np.eye(len(sds)), name=name)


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
    assert moved.refused == (Refusal(source="c", action="b", quoted_at=NOW, refused_at=NOW + 1.0,
                                     models=("gpu",)),)
    assert refusal_rate([same, moved]) == pytest.approx(1 / 4)
    assert revive(moved.record()) == moved


def test_two_deciders_on_one_snapshot_can_choose_the_last_card_and_the_launch_check_serializes_them() -> None:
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
    (plan,) = _decomposed(full).choose([_builder(underway=(), horizon=None, alternatives=("8cpu",))], now=NOW,
                                       rng=np.random.default_rng(1))
    adm = admit([plan], models=full, at=NOW)
    assert len(plan.chosen) == 1 and adm.launched == () and adm.refused == ()
    assert refusal_rate([adm]) is None                                    # nothing was launched: nothing to read


def test_each_quoted_start_is_recorded_beside_the_actual_start() -> None:
    """One record per launch and model, so a model whose forecasts are wrong is read apart from the others."""
    models = Composition(models={"gpu": _gpu(cards=0, cpus=8, later=NOW + 50.0), "disk": _disk(gb=10)})
    (plan,) = _decomposed(models).choose([_statement(_independent([1.0, 1.0]), [Action(
        label="a", take=_measures(2, 0), cost=1.0, launches=_launches(gb=1.0))], functionals=np.eye(2))], now=NOW,
                                         rng=np.random.default_rng(0))
    (c,) = plan.chosen
    assert not c.fits_now() and c.start == NOW + 50.0
    records = forecasts(c, quoted_at=plan.statement.at, actual=NOW + 65.0)
    assert {(r.model, r.where, r.quoted, r.actual) for r in records} == {("gpu", "n1", NOW + 50.0, NOW + 65.0),
                                                                        ("disk", "store", NOW, NOW + 65.0)}
    assert start_errors(records) == {"disk": (65.0,), "gpu": (15.0,)}
    assert all(revive(r.record()) == r for r in records)
