"""One scheduling problem (`epistemetry.design.schedule`; docs/superpowers/specs/2026-11-01-joint-scheduling.md, step 1
of its order of work): the problem's types, the resource models' composition rule, and the `Decomposed` Strategy."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.design.decide import (Action as DecideAction, BestArm, Priced, PricedTarget, StandardErrors,
                                       ThreeWay, ValueOfInformation, greedy_batch)
from epistemetry.design.schedule import (STATEMENT_VERSION, Action, BeliefSource, Capacity, Composition, Decomposed,
                                         FixedModel, FixedSource, Launch, Quote, Shape, Statement, Use, admits)
from epistemetry.stats.belief import LinearGaussian
from epistemetry.stats.records import revive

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


@pytest.mark.parametrize(("seed", "capacity", "target"), [
    (0, 3, Priced(target=BestArm(), price=1e-12)),
    (1, 5, Priced(target=ThreeWay(margin=0.2), price=1e-12)),
    (2, 2, Priced(target=BestArm(), price=1e-12)),
    (3, 5, Priced(target=BestArm(), price=0.02)),                  # the stop is met before the capacity is full
])
def test_decomposed_picks_what_greedy_batch_picks(seed: int, capacity: int, target: PricedTarget) -> None:
    """One shape per action, zero prices, no delay and no horizon: the same picks, in the same order, at the same
    values, on the same random numbers (the no-behaviour-change anchor)."""
    b = _units(seed)
    stop = ValueOfInformation(margin=StandardErrors(k=0.0))
    takes = [np.arange(10) == 5 + u for u in range(5)]
    old = greedy_batch(b, np.eye(5), target, [DecideAction(label=f"u{u}", take=takes[u], cost=COSTS[u])
                                               for u in range(5)], stop, capacity=capacity,
                       rng=np.random.default_rng(seed + 10), outer=400, inner=60, blocks=10)
    source = BeliefSource(name="c", belief=b, functionals=np.eye(5), target=target, stop=stop,
                          actions=tuple(Action(label=f"u{u}", take=takes[u], shapes=_one_card(COSTS[u]))
                                        for u in range(5)),
                          underway=(), horizon=None, rng=np.random.default_rng(seed + 10), outer=400, inner=60,
                          blocks=10)
    (plan,) = Decomposed(models=_cards(capacity)).choose([source], now=NOW)
    assert [c.action for c in plan.chosen] == [p.action.label for p in old]
    assert [c.value for c in plan.chosen] == [p.valuation.value for p in old]
    assert all(c.fits_now() for c in plan.chosen)
    if seed == 3:
        assert 0 < len(old) < capacity


def test_a_statement_is_the_source_s_menu_versioned() -> None:
    source = FixedSource(name="c", horizon=None, price=0.1, values={"a": 1.0},
                         shapes={"a": _one_card(1.0)})
    st = source.statement(now=NOW)
    assert st == Statement(source="c", version=STATEMENT_VERSION, at=NOW, horizon=None, actions={"a": _one_card(1.0)})
    assert revive(st.record()) == st


def test_a_solver_refuses_a_statement_of_another_version() -> None:
    class Old:
        def statement(self, *, now: float) -> Statement:
            return Statement(source="old", version=STATEMENT_VERSION + 1, at=now, horizon=None, actions={})

        def value(self, offers: object, *, pending: object) -> object:
            raise AssertionError("never valued")

    with pytest.raises(ValueError, match="version"):
        Decomposed(models=_cards(1)).choose([Old()], now=NOW)  # type: ignore[list-item]


def test_a_fixed_source_picks_by_value_per_cost_until_its_price_and_the_capacity() -> None:
    source = FixedSource(name="c", horizon=None, price=0.5, values={"a": 1.0, "b": 3.0, "c": 0.2, "d": 2.0},
                         shapes={k: _one_card(1.0) for k in "abcd"})
    (plan,) = Decomposed(models=_cards(2)).choose([source], now=NOW)
    assert [c.action for c in plan.chosen] == ["b", "d"]
    (plan,) = Decomposed(models=_cards(9)).choose([source], now=NOW)
    assert [c.action for c in plan.chosen] == ["b", "d", "a"]                    # c is worth 0.2 per cost, below 0.5
    assert plan.stopped and revive(plan.record()) == plan
