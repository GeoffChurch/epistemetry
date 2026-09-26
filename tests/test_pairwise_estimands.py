"""The pairwise model's estimands: percentile (both orders, bonus removed), instrument terms,
intervals.

Ported with a consumer's prototype (its plan
`docs/superpowers/plans/2026-09-25-benchmark-5-joint-model.md`, Task 3). The thresholds
are the prototype's, measured on this code: a failure means the code is wrong, not the threshold.
"""
from __future__ import annotations

from typing import assert_type

import numpy as np
import pytest
from scipy.special import expit, logit

from kernelcore.pairwise import (
    INTEGRATED,
    PLUG_IN,
    SPREAD_CAP,
    SPREAD_FLOOR,
    Z95,
    Comparison,
    ComparisonData,
    Estimate,
    GridPoint,
    PairwiseFit,
    fit,
)
from tests.pairwise_sim import data_of, simulate, true_percentiles


def _fit(cs: list[Comparison], n_item: int, n_inst: int) -> PairwiseFit[str, str]:
    return fit(data_of(cs, n_item, n_inst))


def _bradley_terry_percentile(q: dict[str, float]) -> dict[str, float]:
    """The reference: each item's mean over the others of expit(q_a - q_b)."""
    return {a: float(np.mean([expit(q[a] - q[b]) for b in q if b != a])) for a in q}


def test_under_plain_bradley_terry_it_is_the_plain_percentile() -> None:
    """Defined without the model, so with every other term zero it is plain Bradley-Terry's."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 12, ((0.0, 0.0, 9),), 400)
    f = _fit(cs, 12, 1)
    th = f.theta.copy()
    th[f.design.o_a:] = 0.0                      # every term but quality zeroed
    zeroed = PairwiseFit(f.data, f.design, th, f.quality_spread, f.spreads, f.curvature, 0,
                         (GridPoint(1.0, f.quality_spread, th, f.curvature),))
    rated = zeroed.rated(0)
    q = {t: float(th[f.data.items.index(t)]) for t in rated}
    got = {t: e.value for t, e in zeroed.percentiles(0).items()}
    want = _bradley_terry_percentile(q)
    assert max(abs(got[t] - want[t]) for t in rated) < 1e-12


def test_percentiles_match_the_simulated_truth_and_cover_it() -> None:
    """Prototype: coverage 0.87 / 0.95, mean absolute error 0.049 / 0.044."""
    rng = np.random.default_rng(1)
    cs, truth = simulate(rng, 60, ((0.8, 1.0, 0), (-0.4, 0.0, 1)), 4000, su=0.4, sv=0.3)
    f = _fit(cs, 60, 2)
    for s in (0, 1):
        est = f.percentiles(s)
        rated = [f.data.items.index(t) for t in est]
        tru = true_percentiles(truth, s, rated)
        keyed = {f.data.items.index(t): e for t, e in est.items()}
        cover = np.mean([keyed[t].lo <= tru[t] <= keyed[t].hi for t in rated])
        mae = np.mean([abs(keyed[t].value - tru[t]) for t in rated])
        assert cover >= 0.8 and mae < 0.07


def test_removing_the_affinity_bonus_moves_percentiles_as_simulated() -> None:
    """Prototype: bonus 1.491 for a true 1.5; mean error to the bonus-free truth 0.027, to the
    biased one 0.117."""
    rng = np.random.default_rng(6)
    grp = np.array([0] * 20 + [1] * 20)
    cs, truth = simulate(rng, 40, ((0.0, 1.5, 0), (0.0, 0.0, 1), (0.0, 0.0, 2)), 4000, group=grp)
    f = _fit(cs, 40, 3)
    terms = f.terms(0)
    assert terms.affinity_bonus is not None and abs(terms.affinity_bonus.value - 1.5) < 0.3
    est = {f.data.items.index(t): e.value for t, e in f.percentiles(0).items()}
    rated = sorted(est)
    clean = true_percentiles(truth, 0, rated)
    q = truth.q
    biased = {t: np.mean([expit(q[t] - q[r] + 1.5 * (float(grp[t] == 0) - float(grp[r] == 0)))
                          for r in rated if r != t]) for t in rated}
    to_clean = np.mean([abs(est[t] - clean[t]) for t in rated])
    to_biased = np.mean([abs(est[t] - biased[t]) for t in rated])
    assert to_clean < to_biased / 2


def test_a_pair_compared_many_times_converges_to_its_observed_rate() -> None:
    """Prototype: fitted 0.786, observed 0.800, the qualities alone predict 0.383."""
    rng = np.random.default_rng(4)
    cs, truth = simulate(rng, 20, ((0.0, 0.0, 9),), 1500)
    extra = []
    for k in range(400):
        a, b = (0, 1) if k % 2 == 0 else (1, 0)
        zero_wins = rng.random() < 0.8
        extra.append(Comparison(0, a, b, float(zero_wins) if a == 0 else float(not zero_wins), 0.0, 0.0))
    f = _fit(cs + extra, 20, 1)
    pair = [c for c in cs + extra if {c.first, c.second} == {0, 1}]
    observed = np.mean([c.first_won if c.first == 0 else 1 - c.first_won for c in pair])
    fitted = f.win_probability(0, f.data.items[0], f.data.items[1])
    assert abs(fitted - observed) < 0.05
    assert abs(fitted - expit(truth.q[0] - truth.q[1])) > 0.2


def test_a_group_nothing_links_gets_wide_intervals() -> None:
    """Prototype: mean width 0.155 linked, 0.344 unlinked."""
    rng = np.random.default_rng(5)
    cs, _ = simulate(rng, 30, ((0.0, 0.0, 9),), 2000)
    extra = [Comparison(0, int(a), int(b), float(rng.random() < 0.5), 0.0, 0.0)
             for a, b in (rng.choice(np.arange(30, 35), 2, replace=False) for _ in range(100))]
    f = _fit(cs + extra, 35, 1)
    est = {f.data.items.index(t): e for t, e in f.percentiles(0).items()}
    linked = np.mean([est[t].hi - est[t].lo for t in range(30)])
    unlinked = np.mean([est[t].hi - est[t].lo for t in range(30, 35)])
    assert unlinked > 2 * linked


def test_one_judgment_leaves_its_pair_undetermined() -> None:
    """Whether quality or the order advantage won one judgment is not in the data. By symmetry
    its marginal likelihood is flat in the quality spread, so only a prior on the spread decides
    how far apart the two items may be (kernelcore 7290493, with none: 0.500 in (0.497, 0.503))."""
    f = fit(data_of([Comparison(0, 0, 1, 1.0, 0.0, 0.0)], 2, 1))
    for e in f.percentiles(0).values():
        assert e.lo < 0.2 and e.hi > 0.8


def test_a_one_point_grid_is_the_plug_in() -> None:
    """`PLUG_IN` reads the fit at the most plausible quality spread alone, as every fit did at
    kernelcore b09f040: these are that commit's numbers."""
    f = fit(data_of([Comparison(0, 0, 1, 1.0, 0.0, 0.0)], 2, 1), PLUG_IN)
    assert np.allclose([tuple(e) for e in f.percentiles(0).values()],
                       [(0.587151905, 0.126467631, 0.933203119),
                        (0.412848095, 0.066796881, 0.873532369)], atol=1e-8)
    assert np.allclose(tuple(f.terms(0).order_advantage),
                       (0.865583256, -2.324454585, 4.055621096), atol=1e-8)
    assert abs(f.win_probability(0, "item000", "item001") - 0.587151905) < 1e-8
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 12, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 200)
    f = fit(data_of(cs, 12, 2), PLUG_IN)
    pct = f.percentiles(0)
    assert np.allclose(tuple(pct["item000"]), (0.808605328, 0.589665637, 0.92548816), atol=1e-8)
    assert np.allclose(tuple(pct["item005"]), (0.688965884, 0.52072874, 0.818707597), atol=1e-8)
    terms = f.terms(0)
    assert terms.affinity_bonus is not None
    assert np.allclose(tuple(terms.order_advantage), (0.404860679, -0.099190947, 0.908912305),
                       atol=1e-8)
    assert np.allclose(tuple(terms.affinity_bonus), (0.295210315, -1.469956768, 2.060377398),
                       atol=1e-8)
    assert abs(f.win_probability(0, "item000", "item005") - 0.680555199) < 1e-8


def test_integrating_over_the_spread_widens_what_it_leaves_undetermined() -> None:
    """One judgment: the spread is barely determined, so the grid spans it widely and the
    intervals widen. Measured: the first item 0.587 in (0.126, 0.933) plugged in, 0.705 in
    (0.035, 0.999) integrated, whose posterior puts the spread nearer 2 than the prior's mode 1
    (the log scale's Jacobian). No point lies outside the spread's bounds (here the highest was
    dropped), and the weights are a distribution."""
    data = data_of([Comparison(0, 0, 1, 1.0, 0.0, 0.0)], 2, 1)
    plug, integrated = fit(data, PLUG_IN), fit(data, INTEGRATED)
    for item, e in integrated.percentiles(0).items():
        p = plug.percentiles(0)[item]
        assert e.hi - e.lo > p.hi - p.lo + 0.02
    a, b = integrated.terms(0).order_advantage, plug.terms(0).order_advantage
    assert a.hi - a.lo > b.hi - b.lo
    spreads = [g.quality_spread for g in integrated.points]
    assert all(SPREAD_FLOOR <= s <= SPREAD_CAP for s in spreads) and len(set(spreads)) == len(spreads)
    assert abs(sum(g.weight for g in integrated.points) - 1.0) < 1e-12


def test_where_the_data_determine_the_spread_the_presets_agree() -> None:
    """Integration changes an interval only by the spread's own uncertainty, which enough data
    remove. Measured: values within 0.0005, widths within 0.8%."""
    rng = np.random.default_rng(4)
    cs, _ = simulate(rng, 20, ((0.4, 0.0, 9),), 1500)
    data = data_of(cs, 20, 1)
    plug, integrated = fit(data, PLUG_IN).percentiles(0), fit(data, INTEGRATED).percentiles(0)
    for item, e in integrated.items():
        p = plug[item]
        assert abs(e.value - p.value) < 0.002
        assert 1.0 <= (e.hi - e.lo) / (p.hi - p.lo) < 1.02


@pytest.mark.parametrize(("n_item", "order", "n", "spread", "floor"), [
    (8, 1.0, 12, 1.0, 0.9),         # sparse
    (8, 2.5, 30, 1.0, 0.9),         # an order advantage strong enough to confound quality
    (8, 0.5, 30, 0.3, 0.9),         # a small true spread, which the prior's mode overstates
])
def test_sparse_percentiles_cover_the_simulated_truth(n_item: int, order: float, n: int,
                                                      spread: float, floor: float) -> None:
    """Coverage of the 95% intervals over simulated stores too sparse to determine the quality
    spread, integrated over it: 0.97, 0.96 and 0.98 on these 40 stores each. Plugging in the
    most plausible spread (`PLUG_IN`) covered 0.86, 0.88 and 0.96; with no prior on the spread
    (kernelcore 7290493), the sparse and small-spread stores covered 0.48 and 0.63, its estimate
    having fallen toward zero and taken every interval with it. Coverage is clustered by store,
    so 40 stores measure it to about 0.05; the larger measurement is
    `experiments/quality_spread_coverage.py`."""
    rng = np.random.default_rng(11)
    covered = []
    for _ in range(40):
        cs, truth = simulate(rng, n_item, ((order, 0.0, 9),), n, sq=spread)
        f = _fit(cs, n_item, 1)
        est = {f.data.items.index(t): e for t, e in f.percentiles(0).items()}
        tru = true_percentiles(truth, 0, sorted(est))
        covered += [est[t].lo <= tru[t] <= est[t].hi for t in est]
    assert np.mean(covered) >= floor


def test_an_instrument_that_never_compared_across_affinity_has_no_bonus() -> None:
    rng = np.random.default_rng(8)
    cs, _ = simulate(rng, 20, ((0.2, 0.0, 9),), 600, group=np.zeros(20, dtype=int))
    f = _fit(cs, 20, 1)
    terms = f.terms(0)
    assert terms.affinity_bonus is None
    assert terms.order_advantage.lo < 0.2 < terms.order_advantage.hi


def test_an_instrument_that_rated_two_items_still_gets_percentiles() -> None:
    rng = np.random.default_rng(9)
    cs, _ = simulate(rng, 10, ((0.0, 0.0, 9), (0.0, 0.0, 8)), 300)
    cs = [c for c in cs if c.instrument == 0] + [Comparison(1, 0, 1, 1.0, 0.0, 0.0)]
    f = _fit(cs, 10, 2)
    est = f.percentiles(1)
    assert len(est) == 2
    for e in est.values():
        assert 0.0 < e.value < 1.0 and e.lo < e.value < e.hi


def test_spreads_carry_approximate_intervals_where_determined() -> None:
    """Prototype: intransitivity 0.829 in (0.699, 0.952); a spread at the floor has none."""
    rng = np.random.default_rng(2)
    n = 16
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    cs, _ = simulate(rng, n, ((0.2, 0.0, 9),), 4800, sw=1.0, sz=0.5, pairs=pairs)
    f = _fit(cs, n, 1)
    s = f.terms(0).spreads
    lo, hi = s.intransitivity.lo, s.intransitivity.hi
    assert lo is not None and hi is not None and lo < s.intransitivity.value < hi
    assert s.quality_offset.lo is None and s.quality_offset.value <= 0.01


def test_labels_are_opaque_and_looked_up_by_label() -> None:
    """Items and instruments are whatever hashable labels the caller chose, and come back typed
    as the caller's (the `assert_type`s are checked by mypy, which CI runs over this file)."""
    rng = np.random.default_rng(3)
    cs, _ = simulate(rng, 6, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 300)
    items = tuple(("q", k) for k in range(6))
    instruments = (("grader", "a"), ("grader", "b"))
    f = fit(ComparisonData.of(items, instruments, cs))
    assert_type(f, PairwiseFit[tuple[str, int], tuple[str, str]])
    i = f.index(("grader", "b"))
    assert i == 1 and f.count(i) == sum(1 for c in cs if c.instrument == 1)
    pct = f.percentiles(i)
    assert_type(pct, dict[tuple[str, int], Estimate])
    assert set(f.rated(i)) == set(pct) <= set(items)


def test_a_percentile_needs_two_rated_items_and_names_the_instrument() -> None:
    cs = [Comparison(0, 0, 1, 1.0, 0.0, 0.0), Comparison(0, 1, 0, 0.0, 0.0, 0.0)]
    f = fit(data_of(cs, 2, 2))
    with pytest.raises(ValueError, match="instrument1"):
        f.percentiles(1)


def test_percentile_intervals_are_the_delta_method_through_the_curvature() -> None:
    """The vectorized gradients against a numerical one: at a single grid point the interval is
    expit(logit(value) +- Z95 * sd), and sd is sqrt(g H^-1 g^T) / (v (1 - v)), with g the
    percentile's gradient in theta."""
    rng = np.random.default_rng(5)
    cs, _ = simulate(rng, 7, ((0.4, 0.8, 0), (0.0, 0.0, 1)), 120, sw=0.4, su=0.3, sv=0.3)
    f = fit(data_of(cs, 7, 2), PLUG_IN)
    g0 = f.points[0]

    def at(th: np.ndarray) -> dict[str, float]:
        one = PairwiseFit(f.data, f.design, th, f.quality_spread, f.spreads, f.curvature, 0,
                          (GridPoint(1.0, g0.quality_spread, th, g0.curvature),))
        return {t: e.value for t, e in one.percentiles(0).items()}

    dense = np.linalg.inv(f.design.hessian(g0.theta, f.design.precision(
        g0.quality_spread, f.spreads)).toarray())
    est = f.percentiles(0)
    eps = 1e-6
    for t, e in est.items():
        g = np.array([(at(g0.theta + eps * u)[t] - at(g0.theta - eps * u)[t]) / (2 * eps)
                      for u in np.eye(f.design.n)])
        sd = float(np.sqrt(g @ dense @ g)) / (e.value * (1 - e.value))
        assert abs((logit(e.hi) - logit(e.value)) / Z95 - sd) < 1e-6
