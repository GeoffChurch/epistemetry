"""The factor model at the mode (a consumer's benchmark spec §5, decisions
28-36): the factors' checks, the design, recovery and shrinkage, and the no-factor fit against the
old hand-built one's record. The evidence's gradient with factors is the general model's
(`tests/test_models_laplace.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from epistemetry.ratings.pairwise import (
    BradleyTerry, Comparison, ComparisonData, ItemFactors, PairwiseFit, fit, refit_parameters,
)
from tests.pairwise_sim import FITTING, PRIORS, data_of, factor_store, simulate

NO_FACTOR_FIT = Path(__file__).parent / "data" / "no_factor_fit.json"


def _fit(data: ComparisonData[str, str]) -> PairwiseFit[str, str]:
    return fit(data, priors=PRIORS, fitting=FITTING)


def _old_columns(f: PairwiseFit[str, str]) -> np.ndarray:
    """Each latent column's place in the old hand-built design (blocks q, alpha, gamma, u and v over the sorted
    (item, instrument) pairs, beta, w and z over the sorted (lo, hi, instrument) pairs), for a fit without factors."""
    m, d = f.model, f.data
    n_item, n_inst = len(d.items), len(d.instruments)
    ts = {k: j for j, k in enumerate(sorted(m.rated))}
    pairs = {k: j for j, k in enumerate(sorted({(min(c.first, c.second), max(c.first, c.second), c.instrument)
                                                 for c in d.comparisons}))}
    o_u = n_item + 2 * n_inst
    o_v, o_w = o_u + len(ts), o_u + 2 * len(ts)
    old = np.full(m.latent.n, -1, dtype=np.int64)
    old[m.epsilon] = np.arange(n_item)
    old[m.alpha] = n_item + np.arange(n_inst)
    old[m.gamma] = n_item + n_inst + np.arange(n_inst)
    for rated, col in m.u.items():
        old[col] = o_u + ts[rated]
    for rated, col in m.v.items():
        old[col] = o_v + ts[rated]
    for pair, col in m.w.items():
        old[col] = o_w + pairs[pair]
    for pair, col in m.z.items():
        old[col] = o_w + len(pairs) + pairs[pair]
    assert np.all(old >= 0) and len(set(old.tolist())) == len(old)
    return old


def test_without_factors_the_fit_is_the_old_fit_s() -> None:
    """The record the hand-built fit made of this store (`data/no_factor_fit.json`), to the optimiser's tolerance:
    the effects and the spreads; the old design's v columns that read no verdict were zero."""
    ref = json.loads(NO_FACTOR_FIT.read_text())
    cs, _ = simulate(np.random.default_rng(11), 10, ((0.3, 0.5, 0), (0.0, 0.0, 1)), 400,
                     su=0.3, sw=0.2)
    f = _fit(data_of(cs, 10, 2))
    old = np.array(ref["theta"])
    cols = _old_columns(f)
    assert np.allclose(f.theta, old[cols], rtol=0.0, atol=1e-6)
    assert np.allclose(np.delete(old, cols), 0.0, atol=1e-9)
    assert f.total == pytest.approx(ref["total_spread"], rel=1e-6)
    assert f.residual == f.total and f.model.factors == ()
    assert np.allclose(f.spreads, ref["spreads"], rtol=1e-6, atol=1e-9)


def test_the_factors_check_themselves() -> None:
    with pytest.raises(ValueError, match="repeat"):
        ItemFactors.of(("a", "a"), [{"a": "x"}, {"a": "y"}])
    with pytest.raises(ValueError, match="the model's own"):
        ItemFactors.of(("u",), [{"u": "x"}, {"u": "y"}])
    with pytest.raises(ValueError, match="not among the factors"):
        ItemFactors.of(("a",), [{"a": "x"}, {"b": "y"}])
    with pytest.raises(ValueError, match="'absent'"):
        ItemFactors.of(("a",), [{"a": "x"}, {"a": "absent"}])
    with pytest.raises(ValueError, match="items"):
        ComparisonData.of(("i0", "i1", "i2"), ("s",), [Comparison(0, 0, 1, 1.0, 0.0, 0.0)],
                          ItemFactors.of(("a",), [{"a": "x"}, {"a": "y"}]))


def test_an_unrecorded_factor_is_the_absent_level() -> None:
    f = ItemFactors.of(("a",), [{"a": "x"}, {}])
    assert f.level(0, "a") == "x" and f.level(1, "a") == "absent"


def test_shared_levels_cancel_in_the_design() -> None:
    data = ComparisonData.of(("i0", "i1", "i2"), ("s",),
                             [Comparison(0, 0, 1, 1.0, 0.0, 0.0), Comparison(0, 0, 2, 1.0, 0.0, 0.0)],
                             ItemFactors.of(("a",), [{"a": "x"}, {"a": "x"}, {"a": "y"}]))
    m = BradleyTerry.of(data, PRIORS)
    j = m.latent.unit.toarray()
    x, y = m.levels["a"]["x"], m.levels["a"]["y"]
    assert j[:, x].tolist() == [0.0, 1.0] and j[:, y].tolist() == [0.0, -1.0]


def _effects(f: PairwiseFit[str, str], factor: str, labels: tuple[str, ...]) -> np.ndarray:
    return np.asarray(f.theta[[f.model.levels[factor][lv] for lv in labels]])


def test_factor_effects_are_recovered() -> None:
    data, truth = factor_store()
    f = _fit(data)
    for name, labels, true in (("a", ("a0", "a1", "a2"), truth.beta[0]), ("b", ("b0", "b1"), truth.beta[1])):
        got = _effects(f, name, labels)
        assert np.allclose(got - got.mean(), true - true.mean(), atol=0.35)


def test_a_null_factor_leaves_the_other_factors() -> None:
    """Adding a factor with no effect does not move a real factor's contrasts: factor `a`'s
    centered effects, fitted with and without the null factor on the same comparisons, differ by
    at most a tenth of `a`'s range.

    It does not assert that the null factor shrinks, because at the mode it barely does. The data
    cannot determine a two-level factor's spread, so the prior holds it near an equal share: its
    spread stayed at 0.50-0.68 of `a`'s over six seeds, and its effects were shrunk only
    0.69-0.91x relative to the realized group imbalance of the residuals. The posterior's wide
    contrast carries that uncertainty; the mode does not. What the shared prior on the spreads
    guarantees (a consumer's benchmark spec §5, decision 36) is that a factor
    added does not move the others, and that is what this test pins. Measured over seeds 0-5,
    the largest change was 0.033 of `a`'s range."""
    plain, _ = factor_store()
    noisy, _ = factor_store(noise=True)
    assert plain.comparisons == noisy.comparisons

    def centered_a(data: ComparisonData[str, str]) -> np.ndarray:
        effects = _effects(_fit(data), "a", ("a0", "a1", "a2"))
        return np.asarray(effects - effects.mean())

    without, with_null = centered_a(plain), centered_a(noisy)
    assert float(np.max(np.abs(with_null - without))) <= 0.1 * float(np.ptp(without))


def test_the_win_probability_includes_the_factor_effects() -> None:
    data, _ = factor_store()
    f = _fit(data)
    # item002 holds a2 and item000 holds a0; both hold b0
    assert f.win_probability(0, "item002", "item000") > 0.7


def test_refit_parameters_holds_the_spreads_of_the_same_factors_only() -> None:
    data, _ = factor_store(n=300)
    f = _fit(data)
    same = refit_parameters(data, f, fitting=FITTING)
    assert same.total == f.total
    assert [same.factor(n) for n in f.model.factors] == [f.factor(n) for n in f.model.factors]
    other, _ = factor_store(n=300, noise=True)
    with pytest.raises(ValueError, match="factors"):
        refit_parameters(other, f, fitting=FITTING)
