"""One scheduling problem (`epistemetry.design.schedule`; docs/superpowers/specs/2026-11-01-joint-scheduling.md, step 1
of its order of work): the problem's types, the resource models' composition rule, and the `Decomposed` Strategy."""
from __future__ import annotations

import pytest

from epistemetry.design.schedule import (Capacity, Composition, FixedModel, Launch, Quote, Shape, Use, admits)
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
