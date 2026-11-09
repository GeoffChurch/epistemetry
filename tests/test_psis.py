"""`stats.psis.smooth` against the reference implementation's values, and on weights whose tail is known.

The expected values are ArviZ 0.23.4's `arviz.psislw(log_weights)` (its default relative efficiency of 1, normalized),
generated 2026-11-09 in a scratch environment on the inputs `_cases` builds and committed here as literals: k-hat, the
smoothed log weight of four draws (the first, the median, the fifth largest and the largest raw weight), and the
smoothed weights' effective sample size. ArviZ is not a dependency. Over every draw of every case the two agreed to
2e-15 when generated."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.stats.psis import smooth, tail_size


def _cases() -> dict[str, np.ndarray]:
    """Fixed log weights: a lognormal's, a Pareto tail of shape 3, bounded ones, five Bernoulli verdicts' likelihood
    under Beta(2, 2) win probabilities (what `ratings.lfo` smooths), and a sample of 40."""
    return {"lognormal": np.random.default_rng(1).normal(0.0, 1.5, 400),
            "heavy": 3.0 * np.random.default_rng(2).exponential(1.0, 1000),
            "bounded": np.log(np.random.default_rng(3).uniform(0.5, 1.5, 250)),
            "verdicts": np.log(np.random.default_rng(4).beta(2.0, 2.0, (600, 5))).sum(axis=1),
            "small": np.random.default_rng(5).normal(0.0, 1.0, 40)}


#: name -> (k-hat, the draws read, their smoothed log weights, the effective sample size), from ArviZ 0.23.4.
REFERENCE: dict[str, tuple[float, tuple[int, ...], tuple[float, ...], float]] = {
    "lognormal": (1.0674108621943776, (0, 142, 30, 273),
                  (-6.352866877611593, -6.951019496166783, -3.636309108197514, -2.2211797173368946),
                  38.23526790178118),
    "heavy": (2.1482602260693993, (0, 606, 774, 923),
              (-17.75941898867401, -16.16208768681222, -4.886204980878673, -0.16563237151587717),
              1.3785388496794821),
    "bounded": (-0.5403011043182782, (0, 203, 185, 156),
                (-6.068271599500443, -5.496980949307574, -5.127903454918055, -5.127903454918055),
                233.35479068546763),
    "verdicts": (0.1671762656577973, (0, 232, 169, 358),
                 (-8.716224632254946, -6.8898940157933755, -4.608241181251534, -4.174184526513018),
                 256.5336974166776),
    "small": (0.4179444146092901, (0, 33, 8, 9),
              (-4.517144593662323, -4.019550919367365, -3.002624468662714, -2.0804301254502984),
              19.95978489694735),
}


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_the_smoothed_weights_and_k_hat_are_the_reference_implementation_s(name: str) -> None:
    k_hat, draws, log_weights, effective = REFERENCE[name]
    raw = _cases()[name]
    order = np.argsort(raw)
    assert draws == (0, int(order[len(raw) // 2]), int(order[-5]), int(order[-1])), "the inputs are the generated ones"
    got = smooth(raw)
    assert got.k_hat == pytest.approx(k_hat, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(got.log_weights[list(draws)], log_weights, rtol=0.0, atol=1e-12)
    assert 1.0 / float(np.exp(2.0 * got.log_weights).sum()) == pytest.approx(effective, rel=1e-12)


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_only_the_tail_is_changed_and_no_weight_exceeds_the_largest_raw_one(name: str) -> None:
    """The body keeps its raw weights' ratios, the tail keeps its order, and the smoothed weights sum to one."""
    raw = _cases()[name]
    got = smooth(raw)
    order = np.argsort(raw)
    m = tail_size(len(raw))
    body, tail = order[:-m], order[-m:]
    shift = got.log_weights[body] - raw[body]
    np.testing.assert_allclose(shift, shift[0], rtol=0.0, atol=1e-12)
    assert np.all(np.diff(got.log_weights[tail]) >= 0.0)
    assert np.all(got.log_weights[tail] - shift[0] <= raw.max() + 1e-12)
    assert not np.allclose(got.log_weights[tail] - shift[0], raw[tail])
    assert float(np.exp(got.log_weights).sum()) == pytest.approx(1.0, abs=1e-12)


def test_a_heavy_tail_s_k_hat_is_above_the_paper_s_threshold_and_a_bounded_one_s_is_below() -> None:
    assert smooth(_cases()["heavy"]).k_hat > 0.7
    assert smooth(_cases()["bounded"]).k_hat < 0.0


@pytest.mark.parametrize("shape", [0.3, 0.7, 1.2])
def test_k_hat_recovers_the_shape_of_weights_drawn_from_a_pareto(shape: float) -> None:
    """Weights (1 - U)^(-k) are Pareto with tail shape k exactly, so their excesses over any cut are generalized
    Pareto of shape k: an independent check of the fit, on a tail whose answer is known. The tail is 190 weights of
    4,000, whose shape the estimate's standard error puts within about 0.1; its prior pulls 5% of the way to 0.5."""
    estimates = [smooth(-shape * np.log1p(-np.random.default_rng(seed).random(4000))).k_hat for seed in range(20)]
    assert float(np.mean(estimates)) == pytest.approx(shape + 0.05 * (0.5 - shape), abs=0.05)
    assert float(np.std(estimates)) < 0.15


def test_uniform_weights_are_left_as_they_are_and_report_no_shape() -> None:
    """Nothing lies above the cut, so no tail is fitted: the weights come back uniform, and k-hat is infinite, which
    no threshold passes (`ratings.lfo` reports None straight after a fit and does not smooth there)."""
    got = smooth(np.full(200, -3.0))
    np.testing.assert_allclose(got.log_weights, -math.log(200.0), rtol=0.0, atol=1e-13)
    assert got.k_hat == math.inf


def test_a_tail_of_fewer_than_five_weights_is_not_fitted() -> None:
    raw = np.random.default_rng(0).normal(size=20)              # a tail of four
    got = smooth(raw)
    assert tail_size(20) == 4 and got.k_hat == math.inf
    np.testing.assert_allclose(got.log_weights, raw - np.logaddexp.reduce(raw), rtol=0.0, atol=1e-13)


def test_the_smoothing_follows_the_draws_whatever_their_order() -> None:
    raw = _cases()["verdicts"]
    shuffle = np.random.default_rng(9).permutation(len(raw))
    a, b = smooth(raw), smooth(raw[shuffle])
    assert a.k_hat == pytest.approx(b.k_hat, abs=1e-12)
    np.testing.assert_allclose(a.log_weights[shuffle], b.log_weights, rtol=0.0, atol=1e-12)


def test_a_draw_of_weight_zero_stays_at_zero() -> None:
    """A draw that gave the recorded verdicts no probability in floating point has log weight -inf."""
    raw = _cases()["verdicts"].copy()
    raw[:3] = -math.inf
    got = smooth(raw)
    assert np.all(got.log_weights[:3] == -math.inf) and math.isfinite(got.k_hat)
    assert float(np.exp(got.log_weights).sum()) == pytest.approx(1.0, abs=1e-12)


def test_the_input_is_not_changed_and_what_is_no_weight_is_refused() -> None:
    raw = _cases()["small"]
    before = raw.copy()
    smooth(raw)
    np.testing.assert_array_equal(raw, before)
    with pytest.raises(ValueError, match="NaN"):
        smooth(np.array([0.0, math.nan, 1.0]))
    with pytest.raises(ValueError, match="none is finite"):
        smooth(np.full(50, -math.inf))
    with pytest.raises(ValueError, match="one log weight per draw"):
        smooth(np.zeros(1))
