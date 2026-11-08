"""Escalation (`epistemetry.design.escalate`): when an adaptive campaign should stop deciding for itself and ask. A
belief cannot value repairing itself, so asking is not an action the decision layer can price; these rules are model
criticism, reading each result against the belief held just before it, in the stopping rules' shape: a flat reading
(recorded in a ledger), and a decision from the reading alone."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.design.decide import LevelSet, recorded
from epistemetry.design.escalate import (AnyOf, CalibrationDrift, DecisionChange, Outcome, RiskRise, Surprise,
                                         outcome)
from epistemetry.stats.belief import LinearGaussian


def _outcome(z, *, before=(0,), after=(0,), level_before=1.0, level_after=1.0, predicted=(1.0,),
             recent=()) -> Outcome:
    return Outcome(label="m", z=np.array(z, dtype=float), decided_before=np.array(before),
                   decided_after=np.array(after), level_before=level_before, level_after=level_after,
                   level_predicted=np.array(predicted, dtype=float), recent_z=np.array(recent, dtype=float),
                   confidence_before=np.ones(len(before)))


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


def test_a_risk_rise_reads_where_the_risk_after_falls_among_the_risks_after_the_belief_predicted() -> None:
    """The reading is the predictive probability that the risk after is at least the one found, (1 + k) / (1 + o) over
    o predicted risks of which k are at least it (the realized risk is exchangeable with them under the belief): met at
    or below the tail. A fall in risk, however large, reads as the campaign learning."""
    rule = RiskRise(tail=0.05)
    predicted = np.linspace(0.1, 0.3, 99)
    r = rule.reading(_outcome([0.0], level_before=0.3, level_after=0.31, predicted=predicted))
    assert r == {"risk_upper_tail": pytest.approx(0.01), "risk_change": pytest.approx(0.01)}
    assert rule.met_reading(recorded(r))
    fell = rule.reading(_outcome([0.0], level_before=0.3, level_after=0.0, predicted=predicted))
    assert fell["risk_upper_tail"] == pytest.approx(1.0) and not rule.met_reading(recorded(fell))
    within = rule.reading(_outcome([0.0], level_before=0.3, level_after=0.2, predicted=predicted))
    assert not rule.met_reading(recorded(within))
    assert rule.record() == {"type": "epistemetry.RiskRise", "tail": 0.05}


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


@pytest.mark.parametrize("make", [lambda: Surprise(bound=0.0), lambda: RiskRise(tail=0.0), lambda: RiskRise(tail=1.0),
                                  lambda: RiskRise(tail=math.nan),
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
    o = outcome(before, after, take, measurement_var=np.zeros(1), target=LevelSet(threshold=1.0),
                functionals=np.eye(1), rng=np.random.default_rng(0), draws=4000, outer=200, recent_z=np.array([0.3]),
                label="unit 0")
    assert o.z.tolist() == pytest.approx([4.0])
    assert o.decided_before.tolist() == [False] and o.decided_after.tolist() == [True]
    assert o.level_after < o.level_before
    assert o.recent_z.tolist() == pytest.approx([0.3, 4.0])           # this result joins the recent window
    assert Surprise(bound=3.0).met_reading(recorded(Surprise(bound=3.0).reading(o)))


def test_a_settled_flip_needs_a_call_that_was_confident_before_and_changed() -> None:
    from epistemetry.design.escalate import SettledFlip
    rule = SettledFlip(confidence=0.9)
    o = Outcome(label="m", z=np.array([0.0]), decided_before=np.array([1, 0, -1]), decided_after=np.array([1, 1, 1]),
                level_before=1.0, level_after=1.0, level_predicted=np.ones(1), recent_z=np.array([0.0]),
                confidence_before=np.array([0.99, 0.95, 0.6]))
    r = rule.reading(o)
    assert r == {"settled_flips": 1.0} and rule.met_reading(recorded(r))     # call 1 flipped at 0.95; call 2 was open
    calm = Outcome(label="m", z=np.array([0.0]), decided_before=np.array([1, 0]), decided_after=np.array([1, 1]),
                   level_before=1.0, level_after=1.0, level_predicted=np.ones(1), recent_z=np.array([0.0]),
                   confidence_before=np.array([0.99, 0.7]))
    assert not rule.met_reading(recorded(rule.reading(calm)))


def test_an_outcome_records_each_call_s_confidence_before_the_result() -> None:
    """The share of the draws before the result whose own decision is the decided one: one unit N(0, 4) against the
    level 1 is decided `not above` with probability P(X <= 1) = 0.69."""
    before, after = _one_unit(np.nan, present=False), _one_unit(8.0, present=True)
    o = outcome(before, after, np.array([True]), measurement_var=np.zeros(1), target=LevelSet(threshold=1.0),
                functionals=np.eye(1), rng=np.random.default_rng(0), draws=20000, outer=50, recent_z=np.array([]),
                label="u")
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
    assert _outcome([0.5], predicted=(0.1, 0.2)) != _outcome([0.5], predicted=(0.1, 0.3))


def _noisy_unit(value: float, *, mean: float, var: float) -> LinearGaussian:
    """One unit with prior N(mean, var), measured once with noise of variance 1 (present when `value` is not nan)."""
    present = not math.isnan(value)
    return LinearGaussian(prior_mean=np.array([mean]), prior_cov=np.array([[var]]), rows=np.array([[1.0]]),
                          values=np.array([value]), noise_cov=np.array([[1.0]]), present=np.array([present]),
                          predecessor=np.array([-1]))


def _risk_rise(value: float, *, mean: float, var: float, threshold: float) -> tuple[Outcome, dict[str, float]]:
    before, after = _noisy_unit(math.nan, mean=mean, var=var), _noisy_unit(value, mean=mean, var=var)
    o = outcome(before, after, np.array([True]), measurement_var=np.zeros(1), target=LevelSet(threshold=threshold),
                functionals=np.eye(1), rng=np.random.default_rng(0), draws=4000, outer=4000, recent_z=np.array([]),
                label="u")
    return o, RiskRise(tail=0.01).reading(o)


def test_a_result_that_lowers_the_risk_sharply_does_not_escalate() -> None:
    """The issue's case (GeoffChurch/epistemetry#12): N(0, 4) against the level 0 at risk 0.5; a reading of 4 moves the
    mean to 3.2 with sd 0.89, so the risk falls to about 0.0002. Read as a relative shift it is 100%, past any
    fraction; it is the result a measurement is chosen for, and the belief before it gave the risk after a chance of at
    least P(|m| <= 3.2) = 0.93 to be as high (m ~ N(0, 3.2), the mean after; more where the risks tie at 0)."""
    o, r = _risk_rise(4.0, mean=0.0, var=4.0, threshold=0.0)
    assert o.level_before == pytest.approx(0.5, abs=0.02) and o.level_after < 0.01
    assert r["risk_upper_tail"] >= 0.9
    assert not RiskRise(tail=0.01).met_reading(recorded(r))


def test_a_risk_far_above_what_the_belief_predicted_escalates() -> None:
    """N(5, 1) against the level 1, all but decided; a reading of -1 moves the mean to 2 with sd 0.71, so the risk rises
    to 0.08. The belief before gave the mean after N(5, 0.5), so a risk that high had P(m <= 2) = 1e-5: outside every
    one of the 4000 outcomes predicted, read at its floor 1 / 4001."""
    o, r = _risk_rise(-1.0, mean=5.0, var=1.0, threshold=1.0)
    assert o.level_after == pytest.approx(0.079, abs=0.01)
    assert r["risk_upper_tail"] == pytest.approx(1 / 4001)
    assert RiskRise(tail=0.01).met_reading(recorded(r))


def test_a_risk_rise_is_read_where_the_level_before_is_zero() -> None:
    """N(6, 1) against the level 1: no draw of 4000 is below it, so the risk before is 0 and a shift relative to it is
    undefined. The predictive is not: a reading of 6.5 leaves the risk at 0, as the belief expected (not met); a reading
    of 0 moves the mean to 3 with sd 0.71, the risk to 0.002, where the belief gave the mean after N(6, 0.5) and so
    P(m <= 3) = 1e-5 (met)."""
    calm, r = _risk_rise(6.5, mean=6.0, var=1.0, threshold=1.0)
    assert calm.level_before == 0.0 and calm.level_after == 0.0
    assert r["risk_upper_tail"] == pytest.approx(1.0) and not RiskRise(tail=0.01).met_reading(recorded(r))
    rose, r = _risk_rise(0.0, mean=6.0, var=1.0, threshold=1.0)
    assert rose.level_before == 0.0 and rose.level_after > 0.0
    assert r["risk_upper_tail"] <= 2 / 4001
    assert RiskRise(tail=0.01).met_reading(recorded(r))


def test_the_risks_after_are_read_on_the_same_random_numbers_as_the_one_found() -> None:
    """A measurement that teaches nothing (noise far above the prior) leaves the risk where it was whatever it reads;
    read on fresh draws the risk found would differ from every predicted one by its Monte Carlo error alone, above
    them half the time. On the draws they share, it sits among them."""
    before = LinearGaussian(prior_mean=np.array([0.0]), prior_cov=np.array([[1.0]]), rows=np.array([[1.0]]),
                            values=np.array([np.nan]), noise_cov=np.array([[1e8]]), present=np.array([False]),
                            predecessor=np.array([-1]))
    tails = []
    for seed in range(20):
        after = LinearGaussian(prior_mean=np.array([0.0]), prior_cov=np.array([[1.0]]), rows=np.array([[1.0]]),
                               values=np.array([1e4]), noise_cov=np.array([[1e8]]), present=np.array([True]),
                               predecessor=np.array([-1]))
        o = outcome(before, after, np.array([True]), measurement_var=np.zeros(1), target=LevelSet(threshold=0.3),
                    functionals=np.eye(1), rng=np.random.default_rng(seed), draws=500, outer=200,
                    recent_z=np.array([]), label="u")
        tails.append(RiskRise(tail=0.01).reading(o)["risk_upper_tail"])
    assert min(tails) > 0.01


def _partial(value: float, *, var: float) -> LinearGaussian:
    """One unit with prior N(0, 1), measured once with noise of variance 1 plus `var` (a forecast reading's own error);
    present when `value` is not nan."""
    present = not math.isnan(value)
    return LinearGaussian(prior_mean=np.array([0.0]), prior_cov=np.array([[1.0]]), rows=np.array([[1.0]]),
                          values=np.array([value]), noise_cov=np.array([[1.0 + var]]), present=np.array([present]),
                          predecessor=np.array([-1]))


def test_a_reading_s_measurement_variance_enters_z_and_the_preposterior_alike() -> None:
    """The belief before read with the reading's variance added is the belief built with it by hand: z's denominator
    and the predicted levels after (on the same random numbers) are that belief's exactly."""
    before, by_hand, after = _partial(math.nan, var=0.0), _partial(math.nan, var=3.0), _partial(2.0, var=3.0)
    take = np.array([True])
    common = dict(target=LevelSet(threshold=0.5), functionals=np.eye(1), draws=300, outer=50,
                  recent_z=np.array([]), label="u")
    read = outcome(before, after, take, measurement_var=np.array([3.0]), rng=np.random.default_rng(1), **common)
    built = outcome(by_hand, after, take, measurement_var=np.zeros(1), rng=np.random.default_rng(1), **common)
    assert read.z.tolist() == pytest.approx([2.0 / math.sqrt(1.0 + 1.0 + 3.0)])
    assert read == built
    assert before.with_measurement_var(take, np.array([3.0])) == by_hand


def test_an_after_that_conditioned_on_other_noise_is_refused() -> None:
    """A belief after that took the reading's realized variance, paired with a belief before read as if it were exact:
    the preposterior would be an exact reading's, narrower than the level found, and RiskRise's tail not exact."""
    before, after = _partial(math.nan, var=0.0), _partial(2.0, var=3.0)
    with pytest.raises(ValueError, match="another noise"):
        outcome(before, after, np.array([True]), measurement_var=np.zeros(1), target=LevelSet(threshold=0.5),
                functionals=np.eye(1), rng=np.random.default_rng(0), draws=100, outer=10, recent_z=np.array([]),
                label="u")


def test_a_measurement_variance_is_one_per_new_measurement_finite_and_not_negative() -> None:
    before, take = _partial(math.nan, var=0.0), np.array([True])
    for bad in (np.zeros(2), np.array([-1.0]), np.array([np.inf])):
        with pytest.raises(ValueError):
            before.with_measurement_var(take, bad)


@pytest.mark.slow
def test_risk_rise_stays_exact_and_z_normal_on_readings_with_realized_measurement_variances() -> None:
    """Readings drawn from the belief, each with its own realized error variance (uniform on [0, 6], a partial curve's
    forecast variance): with that variance in the belief before, RiskRise's upper-tail reading is uniform and z is
    N(0, 1), each by a Kolmogorov-Smirnov test at 1% on 24 of 25 seeds. Standardized by the expected variance instead
    (3, what a consumer's executor read before), z has unit variance but heavy tails: 1.65% of readings past
    2.5 sd against a normal's 1.24%, past the normal's one-sided 1% bar on 20,000 readings (no outcome is read for
    those) on 24 of 25 seeds; 300 readings cannot tell them apart (2026-11-08)."""
    from scipy import stats

    passed = heavy = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        tails, zs = [], []
        for _ in range(300):
            var = float(rng.uniform(0.0, 6.0))
            value = float(rng.normal(0.0, math.sqrt(1.0 + 1.0 + var)))
            o = outcome(_partial(math.nan, var=0.0), _partial(value, var=var), np.array([True]),
                        measurement_var=np.array([var]), target=LevelSet(threshold=0.3), functionals=np.eye(1),
                        rng=rng, draws=300, outer=200, recent_z=np.array([]), label="u")
            tails.append(RiskRise(tail=0.01).reading(o)["risk_upper_tail"])
            zs.append(float(o.z[0]))
        passed += (stats.kstest(tails, "uniform").pvalue > 0.01) and (stats.kstest(zs, "norm").pvalue > 0.01)
        n, normal = 20_000, 2.0 * stats.norm.sf(2.5)
        var = rng.uniform(0.0, 6.0, n)
        z_expected = rng.normal(0.0, np.sqrt(1.0 + 1.0 + var)) / math.sqrt(1.0 + 1.0 + 3.0)
        heavy += float(np.mean(np.abs(z_expected) > 2.5)) > normal + 2.33 * math.sqrt(normal * (1.0 - normal) / n)
    assert passed >= 24 and heavy >= 24
