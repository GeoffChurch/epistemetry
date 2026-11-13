"""An item covariate's slope (`pairwise.Slope`): b_s * (x_first - x_second), b_s a common slope plus the instruments'
terms. Hand-checked where the arithmetic is short, recovered from simulated verdicts where it is not, and absent
from every digest and fit of a model that declares none."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from epistemetry.ratings import lfo, selection
from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings.pairwise import (
    INSTRUMENT, Comparison, ComparisonData, Decomposition, Fixed, InstrumentDecomposition, InstrumentTerm,
    ItemCovariate, Learned, Slope, covariate_difference, fit, observations,
)
from epistemetry.ratings.posterior import input_digest, sample
from tests.pairwise_sim import FITTING, PRIORS
from tests.test_instruments import SMALL

JUDGES = ("j0", "j0", "j1", "j1", "j2", "j2")
#: Each judge's true slope on the covariate, in logits per unit.
TRUE_SLOPE = {"j0": 1.0, "j1": 0.0, "j2": -0.8}


def _pooled(slopes: tuple[Slope, ...]) -> InstrumentDecomposition:
    return replace(InstrumentDecomposition.pooled_by("judge", JUDGES), slopes=slopes)


def _by_judge(sd: float) -> Slope:
    return Slope(covariate="length", sd=sd,
                 terms=(InstrumentTerm(name="slope_judge", parts=("judge",), effect=Learned()),))


def _simulated(seed: int, *, n_items: int, n: int, slopes: tuple[Slope, ...]) -> ComparisonData[str, str]:
    """Items of quality N(0, 0.5^2) and covariate N(0, 1); each judge's verdicts read its `TRUE_SLOPE` of the
    covariate difference, its two instruments alike, with no order advantage."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 0.5, n_items)
    x = rng.normal(0.0, 1.0, n_items)
    cs = []
    for _ in range(n):
        s = int(rng.integers(len(JUDGES)))
        a, b = (int(t) for t in rng.choice(n_items, 2, replace=False))
        eta = q[a] - q[b] + TRUE_SLOPE[JUDGES[s]] * (x[a] - x[b])
        cs.append(Comparison(instrument=s, first=a, second=b, first_won=float(rng.random() < expit(eta)),
                             first_affine=0.0, second_affine=0.0))
    items = [f"item{t:03d}" for t in range(n_items)]
    seen = sorted({t for c in cs for t in (c.first, c.second)})
    decomposition = replace(Decomposition.none(n_items),
                            covariates=(ItemCovariate(name="length", values=tuple(float(v) for v in x)),))
    data = ComparisonData.of(items, [f"s{s}" for s in range(len(JUDGES))], cs, decomposition,
                             instrument_decomposition=_pooled(slopes))
    return data if len(seen) == n_items else data.restricted(cs)


# -- declaring one -----------------------------------------------------------------------------------------------------

def test_a_comparison_reads_the_two_items_difference() -> None:
    """Items valued 2, 5 and -1: a comparison of item 1 shown first against item 2 reads 5 - (-1) = 6."""
    d = replace(Decomposition.none(3), covariates=(ItemCovariate(name="length", values=(2.0, 5.0, -1.0)),))
    cs = [Comparison(instrument=0, first=1, second=2, first_won=1.0, first_affine=0.0, second_affine=0.0),
          Comparison(instrument=0, first=0, second=1, first_won=0.0, first_affine=0.0, second_affine=0.0)]
    data = ComparisonData.of(["a", "b", "c"], ["s"], cs, d, instrument_decomposition=replace(
        InstrumentDecomposition.independent(1), slopes=(Slope(covariate="length", sd=1.0, terms=()),)))
    got = [o.covariates[covariate_difference("length")] for o in observations(data)]
    assert got == [2.0 - 5.0, 5.0 - (-1.0)]                 # the comparisons sorted: (0, 1) first


def test_an_item_covariate_and_a_slope_check_themselves() -> None:
    with pytest.raises(ValueError, match="not finite"):
        ItemCovariate(name="length", values=(1.0, math.nan))
    with pytest.raises(ValueError, match="one value per item"):
        replace(Decomposition.none(3), covariates=(ItemCovariate(name="length", values=(1.0, 2.0)),))
    with pytest.raises(ValueError, match="declared twice"):
        replace(Decomposition.none(1), covariates=(ItemCovariate(name="x", values=(1.0,)),) * 2)
    with pytest.raises(ValueError, match="positive and finite"):
        Slope(covariate="length", sd=0.0, terms=())
    with pytest.raises(ValueError, match="two slopes"):
        replace(InstrumentDecomposition.independent(1), slopes=(Slope(covariate="x", sd=1.0, terms=()),) * 2)
    cs = [Comparison(instrument=0, first=0, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0)]
    with pytest.raises(ValueError, match="which the items do not carry"):
        ComparisonData.of(["a", "b"], ["s"], cs, Decomposition.none(2), instrument_decomposition=replace(
            InstrumentDecomposition.independent(1), slopes=(Slope(covariate="length", sd=1.0, terms=()),)))


def test_restricting_the_data_carries_the_items_values() -> None:
    data = _simulated(0, n_items=8, n=40, slopes=(_by_judge(1.0),))
    first = data.comparisons[:5]
    sub = data.restricted(first)
    old = dict(zip(data.items, data.decomposition.covariate("length").values, strict=True))
    assert sub.decomposition.covariate("length").values == tuple(old[t] for t in sub.items)


def test_a_model_without_covariates_digests_as_one_that_never_had_them() -> None:
    """Declaring none adds nothing to what a decomposition is digested as: the tuples are the two- and five-part ones
    they were, so every stored fit's digest is unchanged."""
    data = _simulated(1, n_items=6, n=30, slopes=())
    plain = replace(data, decomposition=replace(data.decomposition, covariates=()))
    d, di = plain.decomposition, plain.instrument_decomposition
    assert d.declared == (d.attributes, d.implications, d.nestings, d.factors)
    assert d.canonical() == (repr(d.declared), tuple(tuple(sorted(r.items())) for r in d.levels))
    assert di.declared == (di.attributes, di.implications, di.nestings, di.order, di.affinity)
    with_slope = _simulated(1, n_items=6, n=30, slopes=(_by_judge(1.0),))
    assert input_digest(with_slope, SMALL, PRIORS) != input_digest(data, SMALL, PRIORS)


# -- the fit at the mode -------------------------------------------------------------------------------------------------

def test_the_mode_reads_each_instrument_s_slope_at_the_difference() -> None:
    """Two unseen items under a held instrument: their forecasts differ only by the instrument's slope times the
    covariate difference, every unseen effect's variance the same."""
    data = _simulated(2, n_items=20, n=600, slopes=(_by_judge(1.0),))
    f = fit(data, priors=PRIORS, fitting=FITTING)
    c = Candidate(instrument="s0", first="new a", second="new b", first_affine=0.0, second_affine=0.0)
    at = {"new a": {"length": 1.5}, "new b": {"length": -0.5}}
    level = {"new a": {"length": 0.25}, "new b": {"length": 0.25}}
    eta, flat = f._linear(c, {}, at), f._linear(c, {}, level)
    assert eta.mean - flat.mean == pytest.approx(f.slope(0, "length") * 2.0, abs=1e-12)
    assert eta.variance == pytest.approx(flat.variance, abs=1e-12)
    with pytest.raises(ValueError, match="no finite value of 'length'"):
        f.predict([c], new={}, covariates={"new a": {"length": 1.0}})


def test_the_mode_recovers_each_judge_s_slope() -> None:
    data = _simulated(3, n_items=60, n=4000, slopes=(_by_judge(1.0),))
    f = fit(data, priors=PRIORS, fitting=FITTING)
    for s, judge in enumerate(JUDGES):
        assert f.slope(s, "length") == pytest.approx(TRUE_SLOPE[judge], abs=0.2), judge


def test_a_slope_with_fixed_terms_compiles_and_reads() -> None:
    """A fixed term per instrument, no pooling: each instrument's slope is the common one plus its own column."""
    slope = Slope(covariate="length", sd=1.0, terms=(InstrumentTerm(name="slope_s", parts=(INSTRUMENT,),
                                                                     effect=Fixed()),))
    data = _simulated(4, n_items=40, n=2000, slopes=(slope,))
    f = fit(data, priors=PRIORS, fitting=FITTING)
    k = f.kept_slope("length")
    assert len(k.instruments) == len(JUDGES) and all(len(cols) == 1 for cols in k.instruments)
    assert f.slope(0, "length") > f.slope(5, "length")


# -- the posterior, and forecasting a held-out sequence --------------------------------------------------------------

@pytest.fixture(scope="module")
def posterior():  # type: ignore[no-untyped-def]
    data = _simulated(5, n_items=40, n=1500, slopes=(_by_judge(1.0),))
    return data, sample(data, sampling=SMALL, priors=PRIORS, seed=0)


def test_the_posterior_covers_each_judge_s_slope(posterior) -> None:  # type: ignore[no-untyped-def]
    _, post = posterior
    for s, judge in enumerate(JUDGES):
        lo, hi = np.percentile(post.slope_draws(s, "length"), [0.5, 99.5])
        assert lo < TRUE_SLOPE[judge] < hi, judge
    assert math.isfinite(post.diagnostics().r_hat_max)


def test_the_posterior_s_forecast_reads_the_slope_per_draw(posterior) -> None:  # type: ignore[no-untyped-def]
    """Two held items under instrument s0 with every effect a column: each draw's log-odds is the seen terms plus
    that draw's slope times the difference, so the win draws are expit of it."""
    data, post = posterior
    c = data.comparisons[0]
    a, b = data.items[c.first], data.items[c.second]
    s = data.instruments[c.instrument]
    cand = Candidate(instrument=s, first=a, second=b, first_affine=0.0, second_affine=0.0)
    w = post.win_draws([cand], np.random.default_rng(0), new={}, covariates={})[:, 0]
    x = data.decomposition.covariate("length").values
    m = post.model
    eff = post._eff
    i, ti, tj = c.instrument, c.first, c.second
    lo, hi = min(ti, tj), max(ti, tj)
    eta = (post._q[:, ti] - post._q[:, tj] + post._offset(ti, i) - post._offset(tj, i) + post._sum(m.alpha[i])
           + post._sensitivity(ti, i) + (1.0 if ti == lo else -1.0) * eff[:, m.w[(lo, hi, i)]]
           + eff[:, m.z[(lo, hi, i)]] + post.slope_draws(i, "length") * (x[ti] - x[tj]))
    np.testing.assert_allclose(w, expit(eta), rtol=1e-12)


def test_a_held_out_sequence_is_forecast_with_its_items_values() -> None:
    """The first forecast of a sequence whose items the base never saw is the base fit's predict, given those items'
    values from the data: lfo carries them, as it carries a new instrument's levels. Every comparison of items 0 and 1
    is held out, so the base holds neither; an infinite k-hat threshold forecasts the rest from that one fit."""
    data = _simulated(6, n_items=30, n=300, slopes=(_by_judge(1.0),))
    held = [c for c in data.comparisons if {c.first, c.second} & {0, 1}]
    asked = []

    def fit_(d: ComparisonData[str, str]):  # type: ignore[no-untyped-def]
        post = sample(d, sampling=SMALL, priors=PRIORS, seed=1)
        asked.append(post)
        return post

    out = lfo.forecasts(data, held, fit=fit_, refit=lfo.AboveKHat(threshold=math.inf))
    assert len(asked) == 1 and {data.items[0], data.items[1]}.isdisjoint(asked[0].data.items)
    first = held[0]
    x = data.decomposition.covariate("length").values
    unseen = {data.items[t]: {"length": x[t]} for t in (first.first, first.second) if t in (0, 1)}
    cand = Candidate(instrument=data.instruments[first.instrument], first=data.items[first.first],
                     second=data.items[first.second], first_affine=0.0, second_affine=0.0)
    assert out[0].p == float(asked[0].predict([cand], new={}, covariates=unseen)[0])


def test_choosing_comparisons_under_a_slope_is_refused() -> None:
    data = _simulated(7, n_items=12, n=200, slopes=(_by_judge(1.0),))
    f = fit(data, priors=PRIORS, fitting=FITTING)
    cand = Candidate(instrument="s0", first=data.items[0], second=data.items[1], first_affine=0.0, second_affine=0.0)
    with pytest.raises(ValueError, match="slope"):
        selection._row(selection.Space(f), cand)
