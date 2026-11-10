"""`ratings.lfo.forecasts`: one-step-ahead forecasts of a held-out sequence, from weighted draws or from a refit
(docs/superpowers/specs/2026-11-09-psis-lfo.md §6), on simulated tournament stores."""
from __future__ import annotations

import math
from dataclasses import replace
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
import pytest

from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings.lfo import AboveKHat, AboveKHatOrFewDraws, Always, Forecast, Unjudged, forecasts
from epistemetry.ratings.pairwise import Comparison, ComparisonData
from epistemetry.ratings.posterior import Posterior, input_digest, sample_gated
from epistemetry.stats import psis
from epistemetry.stats.diagnostics import Gate
from tests.pairwise_sim import GATE, PRIORS, Tournaments, tournament_store

#: For a claim that holds for any draws (an identity, a refusal, which fits are made): 400 draws, so the tail of
#: weights `psis` fits is 60 of them, under a gate that passes every fit.
SMALL = Sampling(chains=2, warmup=200, draws=200, target_accept=0.9, max_depth=10, parametrization=NonCentered())
ANY = Gate(r_hat_max=math.inf, ess_min=0.0, max_divergences=10 ** 9)
#: For an identity that holds draw for draw, where the sampler only has to run.
FEW = Sampling(chains=1, warmup=60, draws=40, target_accept=0.9, max_depth=10, parametrization=NonCentered())
#: For a claim about the forecasts' values: fits that pass the gate a stored rating must.
MIXED = Sampling(chains=4, warmup=500, draws=500, target_accept=0.9, max_depth=10, parametrization=NonCentered())
#: No finite k-hat is above it, and neither is a tail that could not be fitted: the sequence is forecast from one fit.
NEVER = AboveKHat(threshold=math.inf)

Fit = Callable[[ComparisonData[str, str]], Posterior[str, str]]


def _store(seed: int, *, new: bool, held: int, calls: int = 20) -> Tournaments:
    """Three tournaments of five items by two judges' four instruments, the last one's first `held` calls held out and
    its later calls left out of the store; with `new`, the last tournament is judged by a fifth instrument, a new slot
    of judge j0, which no fit of the base holds."""
    t = tournament_store(seed, tournaments=3, items=5, calls=calls, judges=("j0", "j0", "j1", "j1", *(["j0"] * new)),
                         base_instruments=(0, 1, 2, 3), held_out_instruments=(4,) if new else (0, 1, 2, 3),
                         quality_spread=1.0, judge_sd=0.5, deviation_spread=0.3, instrument_spread=0.3)
    kept = Counter(t.data.comparisons)
    kept.subtract(t.held_out[held:])
    data = t.data.restricted(sorted(kept.elements()))
    # `restricted` renumbers the items and instruments it keeps; the held-out calls are re-read in the new numbering
    item = {label: k for k, label in enumerate(data.items)}
    instrument = {label: k for k, label in enumerate(data.instruments)}
    return Tournaments(data=data, held_out=tuple(
        replace(c, instrument=instrument[t.data.instruments[c.instrument]], first=item[t.data.items[c.first]],
                   second=item[t.data.items[c.second]]) for c in t.held_out[:held]))


class Fits:
    """A caller's fit, as a consumer would pass it: `sample_gated` at stated settings, each fit kept by its
    digest, and every one asked for listed in order."""

    def __init__(self, sampling: Sampling, gate: Gate) -> None:
        self.sampling = sampling
        self.sample = partial(sample_gated, sampling=sampling, priors=PRIORS, gate=gate, check=Posterior.diagnostics)
        self.held: dict[str, Posterior[str, str]] = {}
        self.asked: list[Posterior[str, str]] = []

    def __call__(self, data: ComparisonData[str, str]) -> Posterior[str, str]:
        digest = input_digest(data, self.sampling, PRIORS)
        if digest not in self.held:
            self.held[digest] = self.sample(data)
        self.asked.append(self.held[digest])
        return self.held[digest]


@pytest.fixture(scope="module")
def fits() -> Fits:
    return Fits(SMALL, ANY)


def _candidate(data: ComparisonData[str, str], c: Comparison | Unjudged) -> Candidate[str, str]:
    return Candidate(instrument=data.instruments[c.instrument], first=data.items[c.first],
                     second=data.items[c.second], first_affine=c.first_affine, second_affine=c.second_affine)


def _base(t: Tournaments) -> list[Comparison]:
    spare = Counter(t.data.comparisons)
    spare.subtract(t.held_out)
    return sorted(spare.elements())


# ---- exact where it should be exact ---------------------------------------------------------------------------------

@pytest.mark.parametrize("new", [False, True], ids=["seen instruments", "a new instrument"])
def test_refitting_always_is_sample_gated_on_each_prefix_then_predict_bit_for_bit(new: bool) -> None:
    """The reference procedure, written out: for call i, `sample_gated` on the base and the calls before i, then
    `Posterior.predict` of call i, its instrument declared new with the store's levels where the prefix lacks it."""
    t = _store(1, new=new, held=3)
    fit = partial(sample_gated, sampling=FEW, priors=PRIORS, gate=ANY, check=Posterior.diagnostics)
    got = forecasts(t.data, t.held_out, fit=fit, refit=Always())
    assert [f.comparison for f in got] == list(t.held_out)
    for i, f in enumerate(got):
        prefix = t.data.restricted([*_base(t), *t.held_out[:i]])
        label = t.data.instruments[f.comparison.instrument]
        declared = {} if label in prefix.instruments else {label: {"judge": "j0"}}
        assert (label not in prefix.instruments) == (new and i == 0)
        expected = fit(prefix).predict([_candidate(t.data, f.comparison)], new=declared)
        assert f.p == float(expected[0])
        assert f.k_hat is None and f.refitted and f.effective_draws == 40.0


# ---- the weighted forecasts -----------------------------------------------------------------------------------------

def _weighted(post: Posterior[str, str], t: Tournaments, calls: Sequence[Comparison], new: dict[str, dict[str, str]]
              ) -> list[tuple[float, float | None, float]]:
    """The spec's §2 written out for one fit: each of `calls`' forecast (p, k-hat, effective draws) from `post`'s
    draws, weighted by the likelihood of the verdicts before it among `calls` and Pareto-smoothed; the first is the
    fit's own."""
    win = post.win_draws([_candidate(t.data, c) for c in calls], np.random.default_rng(int(post.digest[8:16], 16)),
                         new=new)
    out: list[tuple[float, float | None, float]] = [(float(post.predict([_candidate(t.data, calls[0])], new=new)[0]),
                                                     None, float(post.n_draws))]
    for i in range(1, len(calls)):
        likelihood = np.prod([win[:, j] if calls[j].first_won == 1.0 else 1.0 - win[:, j] for j in range(i)], axis=0)
        smoothed = psis.smooth(np.log(likelihood))
        w = np.exp(smoothed.log_weights)
        out.append((float(np.sum(w * win[:, i])), smoothed.k_hat, float(1.0 / np.sum(w ** 2))))
    return out


@pytest.mark.parametrize("new", [False, True], ids=["seen instruments", "a new instrument"])
def test_a_forecast_between_fits_is_the_last_fit_s_draws_weighted_by_the_verdicts_since(new: bool, fits: Fits) -> None:
    """Every forecast, recomputed from the fits `forecasts` asked for: the calls from one fit to the next are forecast
    from that fit, their unseen effects drawn once for all of them; and each fit is of the base and the calls before
    its call. At a threshold of 0.2 these sequences are refitted more than once and not at every call."""
    t = _store(2, new=new, held=12)
    rule = AboveKHat(threshold=0.2)
    fits.asked.clear()
    got = forecasts(t.data, t.held_out, fit=fits, refit=rule)
    at = [i for i, f in enumerate(got) if f.refitted]
    assert at[0] == 0 and 1 < len(at) < len(got) and len(fits.asked) == len(at)
    assert [f.comparison for f in got] == list(t.held_out)
    for post, start, stop in zip(fits.asked, at, [*at[1:], len(got)], strict=True):
        assert post.data == t.data.restricted([*_base(t), *t.held_out[:start]])
        declared = {t.data.instruments[c.instrument]: {"judge": "j0"} for c in t.held_out[start:stop]
                    if t.data.instruments[c.instrument] not in post.data.instruments}
        assert bool(declared) == (new and start == 0)
        for f, (p, k_hat, effective) in zip(got[start:stop], _weighted(post, t, t.held_out[start:stop], declared),
                                            strict=True):
            assert f.p == pytest.approx(p, abs=1e-12)
            assert f.k_hat == (None if k_hat is None else pytest.approx(k_hat, abs=1e-9))
            assert f.effective_draws == pytest.approx(effective, rel=1e-9)
    # the rule: no returned forecast's k-hat is above the threshold, and each refit is where the weights' was
    assert all(f.k_hat is not None and f.k_hat <= rule.threshold for f in got if not f.refitted)
    for post, start, stop in zip(fits.asked, at, at[1:], strict=False):
        declared = {t.data.instruments[c.instrument]: {"judge": "j0"} for c in t.held_out[start:stop + 1]
                    if t.data.instruments[c.instrument] not in post.data.instruments}
        k_hat = _weighted(post, t, t.held_out[start:stop + 1], declared)[-1][1]
        assert k_hat is not None and k_hat > rule.threshold


def test_a_new_instrument_is_declared_from_the_data_s_decomposition_and_forecast_at_its_first_call(fits: Fits) -> None:
    """The base holds no comparison by the held-out tournament's instrument, so its first forecast is from the prior
    draws of its terms around its judge's fitted ones; the caller declares nothing. A refit's data hold it."""
    t = _store(2, new=True, held=12)
    fits.asked.clear()
    got = forecasts(t.data, t.held_out, fit=fits, refit=AboveKHat(threshold=0.2))
    assert "instrument4" not in fits.asked[0].data.instruments
    assert all("instrument4" in post.data.instruments for post in fits.asked[1:]) and len(fits.asked) > 1
    assert all(0.0 < f.p < 1.0 for f in got)
    first = fits.asked[0].predict([_candidate(t.data, t.held_out[0])], new={"instrument4": {"judge": "j0"}})
    assert got[0].p == float(first[0])


# ---- unseen effects are shared across the sequence ------------------------------------------------------------------

@pytest.mark.parametrize("verdict", [1.0, 0.0])
def test_a_pair_the_base_never_compared_is_drawn_once_and_the_second_call_moves_toward_the_first_verdict(
        verdict: float, fits: Fits) -> None:
    """The same call made twice, of a pair no fit of the base holds: under each draw the two calls have one win
    probability, so the second forecast is the first's draws weighted by the first verdict's likelihood, E[p^2] / E[p]
    after a win, above E[p] by the draws' variance over their mean. Were the pair's effects drawn afresh for the
    second call, its forecast would move by less."""
    t = _store(3, new=False, held=1)
    base = _base(t)
    (call,) = t.held_out
    pair = {call.first, call.second}
    assert not any({c.first, c.second} == pair for c in base)
    again = replace(call, first_won=verdict)
    data = ComparisonData.of(t.data.items, t.data.instruments, [*base, again, again], t.data.decomposition,
                             instrument_decomposition=t.data.instrument_decomposition)
    fits.asked.clear()
    first, second = forecasts(data, [again, again], fit=fits, refit=NEVER)
    (post,) = fits.asked
    assert second.k_hat is not None and not second.refitted and second.effective_draws < first.effective_draws
    win = post.win_draws([_candidate(data, again)], np.random.default_rng(int(post.digest[8:16], 16)), new={})[:, 0]
    assert first.p == pytest.approx(float(win.mean()), abs=1e-12)
    raw = win if verdict == 1.0 else 1.0 - win
    shared = float(np.sum(raw * win) / np.sum(raw))                # the unsmoothed weighted forecast
    assert abs(shared - first.p) > 0.02
    assert (second.p - first.p) * (2.0 * verdict - 1.0) > 0.02
    assert second.p == pytest.approx(shared, abs=0.01)             # the smoothing moves it by less than this


# ---- order ----------------------------------------------------------------------------------------------------------

def test_the_forecasts_follow_the_held_out_order_not_the_data_s_sorted_one(fits: Fits) -> None:
    """A sequence and its reverse are forecast in the order given, from the same base fit: the call made first is
    forecast by the fit alone, and the same call made last by the weights of every other verdict."""
    t = _store(2, new=False, held=6)
    assert list(t.held_out) != sorted(t.held_out) and list(t.held_out[::-1]) != sorted(t.held_out)
    forward = forecasts(t.data, t.held_out, fit=fits, refit=NEVER)
    backward = forecasts(t.data, t.held_out[::-1], fit=fits, refit=NEVER)
    assert [f.comparison for f in forward] == list(t.held_out)
    assert [f.comparison for f in backward] == list(t.held_out[::-1])
    assert forward[0].k_hat is None and backward[-1].k_hat is not None
    assert forward[0].comparison == backward[-1].comparison and forward[0].p != backward[-1].p
    assert backward[0].p == float(fits.asked[-1].predict([_candidate(t.data, t.held_out[-1])], new={})[0])


def test_a_sequence_s_forecasts_are_a_function_of_the_data_the_fit_and_the_order(fits: Fits) -> None:
    t = _store(2, new=True, held=6)
    assert forecasts(t.data, t.held_out, fit=fits, refit=NEVER) == forecasts(t.data, t.held_out, fit=fits, refit=NEVER)


# ---- refusals -------------------------------------------------------------------------------------------------------

def test_what_is_not_a_held_out_sequence_of_the_data_is_refused_before_any_fit(fits: Fits) -> None:
    t = _store(2, new=False, held=6)
    fits.asked.clear()
    stranger = replace(t.held_out[0], first_won=1.0 - t.held_out[0].first_won)
    assert stranger not in t.data.comparisons
    with pytest.raises(ValueError, match="not among the data's comparisons"):
        forecasts(t.data, [stranger], fit=fits, refit=NEVER)
    with pytest.raises(ValueError, match="not among the data's comparisons"):
        forecasts(t.data, [t.held_out[0], t.held_out[0]], fit=fits, refit=NEVER)
    tie = replace(t.held_out[0], first_won=0.5)
    tied = ComparisonData.of(t.data.items, t.data.instruments, [*_base(t), tie, *t.held_out[1:]], t.data.decomposition,
                             instrument_decomposition=t.data.instrument_decomposition)
    with pytest.raises(ValueError, match="a Bernoulli verdict is 0 or 1"):
        forecasts(tied, [*t.held_out[1:], tie], fit=fits, refit=NEVER)
    assert forecasts(t.data, [], fit=fits, refit=NEVER) == ()
    assert fits.asked == []


# ---- agreement with the exact forecasts (slow) ----------------------------------------------------------------------

def _log_loss(made: Sequence[Forecast]) -> float:
    judged = [(f.p, f.comparison.first_won) for f in made if isinstance(f.comparison, Comparison)]
    return -sum(math.log(p if won == 1.0 else 1.0 - p) for p, won in judged)


@pytest.mark.slow
@pytest.mark.parametrize("new", [False, True], ids=["seen instruments", "a new instrument"])
def test_the_approximate_forecasts_agree_with_refitting_every_prefix(new: bool) -> None:
    """On a store where every prefix fit passes the gate (`NotMixed` would raise), `AboveKHat(0.7)` against `Always`,
    call by call. Two exact fits of one prefix would differ by Monte Carlo error alone, about 0.01 in p at 2,000 draws;
    a weighted forecast at k-hat near 0.7 rests on fifty to a hundred effective draws, several times that. The bounds
    are two to three times what experiments/psis_lfo.py measured at 4,000 draws over four seeds of each shape (largest
    gap 0.056, mean 0.009, log-loss within 0.006 a call; the spec's "Decided in the build")."""
    t = _store(0, new=new, held=20)
    fit = Fits(MIXED, GATE)
    exact = forecasts(t.data, t.held_out, fit=fit, refit=Always())
    approximate = forecasts(t.data, t.held_out, fit=fit, refit=AboveKHat(threshold=0.7))
    gaps = np.abs([a.p - e.p for a, e in zip(approximate, exact, strict=True)])
    refits = sum(f.refitted for f in approximate)
    assert 1 <= refits <= len(exact) // 2
    assert [a.p for a, e in zip(approximate, exact, strict=True) if a.refitted] == [
        e.p for a, e in zip(approximate, exact, strict=True) if a.refitted]
    assert float(gaps.max()) < 0.12 and float(gaps.mean()) < 0.03
    assert abs(_log_loss(approximate) - _log_loss(exact)) < 0.02 * len(exact)


def test_a_floor_on_effective_draws_refits_where_k_hat_alone_would_not(fits: Fits) -> None:
    """Under no k-hat threshold the sequence is forecast from one fit, its effective draws falling as verdicts
    accumulate; a floor above the least of them refits there, and no returned forecast is below the floor. Where no
    forecast is below the floor, the rule is `AboveKHat`'s."""
    t = _store(2, new=False, held=12)
    one = forecasts(t.data, t.held_out, fit=fits, refit=NEVER)
    least = min(f.effective_draws for f in one)
    assert [f.refitted for f in one] == [True, *[False] * 11] and least < one[0].effective_draws
    floor = (least + one[0].effective_draws) / 2
    got = forecasts(t.data, t.held_out, fit=fits, refit=AboveKHatOrFewDraws(threshold=math.inf, effective_draws=floor))
    assert sum(f.refitted for f in got) > 1
    assert all(f.effective_draws >= floor for f in got)
    first = next(i for i, f in enumerate(one) if f.effective_draws < floor)
    assert got[:first] == one[:first] and got[first].refitted
    assert forecasts(t.data, t.held_out, fit=fits,
                     refit=AboveKHatOrFewDraws(threshold=math.inf, effective_draws=0.0)) == one


def test_a_call_with_no_verdict_is_forecast_and_tells_the_later_calls_nothing(fits: Fits) -> None:
    """A failed call stands in the sequence as `Unjudged`: it gets the forecast a call there would, the calls after it
    are weighted as if it were not there, and a refit's data do not hold it."""
    t = _store(2, new=False, held=8)
    c = t.held_out[3]
    # the call that follows it, failed once first: it names no effect the sequence would not, so the unseen effects'
    # draws are the same with it and without it, and the comparison below is exact
    failed = Unjudged(instrument=c.instrument, first=c.first, second=c.second, first_affine=c.first_affine,
                      second_affine=c.second_affine)
    sequence: list[Comparison | Unjudged] = [*t.held_out[:3], failed, *t.held_out[3:]]
    without = forecasts(t.data, t.held_out, fit=fits, refit=NEVER)
    got = forecasts(t.data, sequence, fit=fits, refit=NEVER)
    assert [f.comparison for f in got] == sequence
    assert got[3].k_hat == without[3].k_hat and got[3].effective_draws == without[3].effective_draws
    assert got[3].p == without[3].p
    for f, g in zip([*got[:3], *got[4:]], without, strict=True):
        assert f.k_hat == g.k_hat and f.effective_draws == g.effective_draws and f.refitted == g.refitted
    fits.asked.clear()
    exact = forecasts(t.data, sequence, fit=fits, refit=Always())
    assert all(f.refitted for f in exact) and len(fits.asked) == len(sequence)
    assert fits.asked[4].data == t.data.restricted([*_base(t), *t.held_out[:3]])
    assert fits.asked[5].data == t.data.restricted([*_base(t), *t.held_out[:4]])


def test_an_unjudged_call_is_never_a_comparison() -> None:
    """The two are distinct types, not tuples: neither equals a tuple of its values, and they do not order against
    each other, so a failed call cannot be counted among the data's comparisons."""
    c = Comparison(instrument=0, first=0, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0)
    failed = Unjudged(instrument=0, first=0, second=1, first_affine=0.0, second_affine=0.0)
    assert failed != (0, 0, 1, 0.0, 0.0) and c != (0, 0, 1, 1.0, 0.0, 0.0)      # type: ignore[comparison-overlap]
    assert Counter[object]([c])[failed] == 0
    with pytest.raises(TypeError):
        sorted([c, failed])               # type: ignore[type-var]
