"""The factor model at the mode: the factors' checks, the design, recovery and shrinkage. The evidence's gradient with
factors is the general model's (`tests/test_models_laplace.py`)."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.models.declarations import AbsentLevel, Categorical, Implied, NotApplicable, Otherwise, Part, Raw
from epistemetry.models.kernels import Identity
from epistemetry.ratings.pairwise import (
    BradleyTerry, Comparison, ComparisonData, Decomposition, InstrumentDecomposition, PairwiseFit, QualityFactor, fit, refit_parameters,
)
from tests.pairwise_sim import FITTING, PRIORS, factor_store


def _fit(data: ComparisonData[str, str]) -> PairwiseFit[str, str]:
    return fit(data, priors=PRIORS, fitting=FITTING)


def test_the_decomposition_checks_itself() -> None:
    with pytest.raises(ValueError, match="declared twice"):
        Decomposition.categorical(("a", "a"), [{"a": "x"}, {"a": "y"}])
    with pytest.raises(ValueError, match="the model's own"):
        Decomposition.categorical(("u",), [{"u": "x"}, {"u": "y"}])
    with pytest.raises(ValueError, match="the model's own"):
        Decomposition.categorical(("a",), [{"a": "x", "item": "0"}, {"a": "y"}])
    with pytest.raises(ValueError, match="not declared attributes"):
        Decomposition.categorical(("a",), [{"a": "x"}, {"b": "y"}])
    with pytest.raises(ValueError, match="'absent'"):
        Decomposition.categorical(("a",), [{"a": "x"}, {"a": "absent"}])
    with pytest.raises(ValueError, match="may not apply to an item"):
        Decomposition(attributes=(Categorical(name="a", absent=NotApplicable()),), implications=(), nestings=(),
                      factors=(QualityFactor(name="a", parts=(Part(attribute="a", kernel=Identity()),), centering=Raw()),),
                      levels=({"a": "x"}, {}), covariates=())
    with pytest.raises(ValueError, match="items"):
        ComparisonData.of(("i0", "i1", "i2"), ("s",), [Comparison(instrument=0, first=0, second=1,
                                                                  first_won=1.0, first_affine=0.0, second_affine=0.0)],
                          Decomposition.categorical(("a",), [{"a": "x"}, {"a": "y"}]), instrument_decomposition=InstrumentDecomposition.independent(1))


def test_an_unrecorded_attribute_is_the_absent_level() -> None:
    data = ComparisonData.of(("i0", "i1"), ("s",), [Comparison(instrument=0, first=0, second=1,
                                                               first_won=1.0, first_affine=0.0, second_affine=0.0)],
                             Decomposition.categorical(("a",), [{"a": "x"}, {}]), instrument_decomposition=InstrumentDecomposition.independent(1))
    assert set(BradleyTerry.of(data, PRIORS).levels["a"]) == {"x", "absent"}


def test_shared_levels_cancel_in_the_design() -> None:
    data = ComparisonData.of(("i0", "i1", "i2"), ("s",),
                             [Comparison(instrument=0, first=0, second=1,
                                         first_won=1.0, first_affine=0.0, second_affine=0.0),
                              Comparison(instrument=0, first=0, second=2,
                                         first_won=1.0, first_affine=0.0, second_affine=0.0)],
                             Decomposition.categorical(("a",), [{"a": "x"}, {"a": "x"}, {"a": "y"}]),
                             instrument_decomposition=InstrumentDecomposition.independent(1))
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
    guarantees is that a factor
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


# -- the decomposition as declarations ----------------------------------------------------------------------------

def _two_way(levels: list[dict[str, str]], *, implications: tuple[Implied, ...] = (),
             implied: tuple[str, ...] = ()) -> Decomposition:
    """Attributes `a` and `b` (and any implied), each a main factor, and the joint factor `a:b`."""
    def part(n: str) -> Part:
        return Part(attribute=n, kernel=Identity())
    names = ("a", "b", *implied)
    return Decomposition(attributes=tuple(Categorical(name=n, absent=AbsentLevel()) for n in names),
                         implications=implications, nestings=(),
                         factors=(*(QualityFactor(name=n, parts=(part(n),), centering=Raw()) for n in names),
                                  QualityFactor(name="a:b", parts=(part("a"), part("b")), centering=Raw())),
                         levels=tuple(levels), covariates=())


def _compare_all(decomposition: Decomposition) -> ComparisonData[str, str]:
    n = len(decomposition.levels)
    cs = [Comparison(instrument=0, first=t, second=r,
                     first_won=float((t + r) % 2), first_affine=0.0, second_affine=0.0)
          for t in range(n) for r in range(t + 1, n)]
    return ComparisonData.of(tuple(f"i{t}" for t in range(n)), ("s",), cs, decomposition, instrument_decomposition=InstrumentDecomposition.independent(1))


def test_a_joint_factor_is_a_factor_over_its_parts_levels() -> None:
    rows = [{"a": a, "b": b} for a in ("x", "y") for b in ("p", "q") for _ in range(2)]  # two items per cell
    m = BradleyTerry.of(_compare_all(_two_way(rows)), PRIORS)
    assert m.factors == ("a", "b", "a:b")
    assert set(m.levels["a:b"]) == {"x | p", "x | q", "y | p", "y | q"}
    assert m.quality_columns(2)[1:] == (m.levels["a"]["x"], m.levels["b"]["q"], m.levels["a:b"]["x | q"])


def test_factors_of_one_structure_are_read_by_every_name() -> None:
    """`b` splits the items as `a` does, and `a:b` as both: one factor, one spread, three names, each reading the
    kept factor's columns through its own labels."""
    rows = [{"a": "x", "b": "p"}, {"a": "x", "b": "p"}, {"a": "y", "b": "q"}, {"a": "y", "b": "q"}]
    f = fit(_compare_all(_two_way(rows)), priors=PRIORS, fitting=FITTING)
    m = f.model
    assert m.factors == ("a",) and dict(m.kept_as) == {"a": "a", "b": "a", "a:b": "a"}
    assert m.structure.factors[1] == ("a", "b", "a:b")
    assert m.levels["b"] == {"p": m.levels["a"]["x"], "q": m.levels["a"]["y"]}
    assert m.levels["a:b"]["y | q"] == m.levels["a"]["y"]
    assert f.factor("b") == f.factor("a") == f.factor("a:b")
    assert len(m.quality_columns(0)) == 2


def test_a_factor_that_splits_the_items_as_they_split_themselves_is_the_residual() -> None:
    rows = [{"a": str(t), "b": "p" if t < 2 else "q"} for t in range(4)]
    f = fit(_compare_all(_two_way(rows)), priors=PRIORS, fitting=FITTING)
    assert f.model.kept_as["a"] == "epsilon" and f.model.kept_as["a:b"] == "epsilon"
    assert f.model.factors == ("b",) and f.factor("a") == f.residual


def test_an_implied_attribute_is_a_factor_of_its_own() -> None:
    """An implied attribute: a level declared as a function of another attribute's, which no item records."""
    family = Implied(name="family", sources=("a",), table=((("x",), "f1"), (("y",), "f1")),
                     elsewhere=Otherwise(level="f2"))
    rows = [{"a": a, "b": b} for a in ("x", "y", "z") for b in ("p", "q")]
    m = BradleyTerry.of(_compare_all(_two_way(rows, implications=(family,), implied=("family",))), PRIORS)
    assert set(m.levels["family"]) == {"f1", "f2"}
    assert m.quality_columns(4)[3] == m.levels["family"]["f2"]


def test_a_quality_factor_the_items_do_not_separate_is_left_out_by_name() -> None:
    rows = [{"a": "x", "b": b} for b in ("p", "q", "p")]
    m = BradleyTerry.of(_compare_all(_two_way(rows)), PRIORS)
    assert "a" in m.structure.left_out and "a" not in m.kept_as
    with pytest.raises(ValueError, match="no quality factor 'a'"):
        m.factor_spread("a")


def test_the_aliasing_readout_reads_one_row_per_item() -> None:
    """The aliasing readout on the comparison model's own decomposition: no second design with one row per item."""
    rows = [{"a": "x", "b": "p"}, {"a": "x", "b": "p"}, {"a": "y", "b": "q"}, {"a": "y", "b": "q"}]
    complete = _two_way(rows).aliasing(threshold=0.7).complete
    assert [set(a.levels) for a in complete] == [{"a=y", "b=q"}]


def test_restricted_data_keeps_the_items_and_instruments_its_comparisons_involve() -> None:
    rows = [{"a": a, "b": "p"} for a in ("x", "y", "z")]
    cs = [Comparison(instrument=0, first=0, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0),
          Comparison(instrument=1, first=1, second=2, first_won=0.0, first_affine=1.0, second_affine=0.0),
          Comparison(instrument=1, first=2, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0)]
    data = ComparisonData.of(("i0", "i1", "i2"), ("s0", "s1"), cs, _two_way(rows), instrument_decomposition=InstrumentDecomposition.independent(2))
    held = data.restricted(cs[1:])
    assert held.items == ("i1", "i2") and held.instruments == ("s1",)
    assert held.comparisons == (Comparison(instrument=0, first=0, second=1,
                                           first_won=0.0, first_affine=1.0, second_affine=0.0),
                                Comparison(instrument=0, first=1, second=0,
                                           first_won=1.0, first_affine=0.0, second_affine=0.0))
    assert held.decomposition.levels == (rows[1], rows[2]) and held.decomposition.declared == data.decomposition.declared
    with pytest.raises(ValueError, match="not among the data's comparisons"):
        data.restricted([cs[0], cs[0]])


def test_the_decomposition_names_its_merges_before_any_comparison() -> None:
    rows = [{"a": "x", "b": "p"}, {"a": "x", "b": "p"}, {"a": "y", "b": "q"}, {"a": "z", "b": "q"}]
    s = _two_way(rows).structure()
    assert s.factors == (("a", "a:b"), ("b",)) and s.left_out == ()
